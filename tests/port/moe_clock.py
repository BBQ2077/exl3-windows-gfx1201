"""Clock-state check for the fused MoE decode: same call timed cold (light loop only) vs right behind a heavy
copy burst, which forces the memory and shader clocks up."""
import os, sys
if sys.path and os.path.abspath(sys.path[0] or os.curdir) == os.path.dirname(os.path.abspath(__file__)):
    sys.path.pop(0)
import argparse, torch
from exllamav3 import model_init

parser = argparse.ArgumentParser()
model_init.add_args(parser, cache = True, default_cache_size = 4096)
args = parser.parse_args()
model, config, cache, tokenizer = model_init.init(args, override_dynamic_seq_len = args.cache_size)[:4]
moes = []
def find(m):
    for c in getattr(m, "modules", []) or []:
        if type(c).__name__ == "BlockSparseMLP":
            moes.append(c)
        find(c)
for m in model.modules:
    find(m)
moe = moes[12]
H = config.hidden_size
big = torch.empty(256 * 1024 * 1024, dtype = torch.uint8, device = "cuda")
big2 = torch.empty_like(big)
evs = [torch.cuda.Event(enable_timing = True) for _ in range(4)]
with torch.inference_mode():
    moe.forward(torch.zeros(1, 1, H, device = "cuda", dtype = torch.half), {})
    for bsz in (1, 8):
        y = torch.randn(bsz, H, device = "cuda", dtype = torch.half) * 0.5
        w = torch.full((bsz, 8), 0.125, device = "cuda", dtype = torch.half)
        sel = torch.randperm(128, device = "cuda")[:8 * bsz].view(bsz, 8).long()
        f = lambda: moe.bc.run_bszN(y, sel, w)
        for _ in range(50): f()
        for trial in range(3):
            torch.cuda.synchronize()
            evs[0].record()
            for _ in range(200): f()
            evs[1].record()
            for _ in range(10): big2.copy_(big)
            evs[2].record()
            for _ in range(200): f()
            evs[3].record()
            torch.cuda.synchronize()
            print(f"CK b{bsz} t{trial}: light-loop {evs[0].elapsed_time(evs[1]) / 200 * 1000:6.1f}us  "
                  f"after-copy {evs[2].elapsed_time(evs[3]) / 200 * 1000:6.1f}us  "
                  f"copy {2 * big.numel() * 10 / (evs[1].elapsed_time(evs[2]) / 1000) / 1e9:4.0f}GB/s")
        # interleaved: one decode between copies, decode timed alone
        e = [torch.cuda.Event(enable_timing = True) for _ in range(40)]
        torch.cuda.synchronize()
        for i in range(20):
            big2[: 64 << 20].copy_(big[: 64 << 20])
            e[2 * i].record(); f(); e[2 * i + 1].record()
        torch.cuda.synchronize()
        ts = sorted(e[2 * i].elapsed_time(e[2 * i + 1]) * 1000 for i in range(20))
        print(f"CK b{bsz} single-call between copies: min {ts[0]:.1f} med {ts[10]:.1f} max {ts[-1]:.1f} us")
