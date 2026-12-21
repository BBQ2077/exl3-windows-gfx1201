"""Per-expert decode time (bsz 1, all 8 slots on one expert) over every expert of a few layers: a slow outlier
group means those weights are not in local VRAM (WDDM placement), not a kernel problem."""
import os, sys
if sys.path and os.path.abspath(sys.path[0] or os.curdir) == os.path.dirname(os.path.abspath(__file__)):
    sys.path.pop(0)
import argparse, torch
from exllamav3 import model_init

parser = argparse.ArgumentParser()
model_init.add_args(parser, cache = True, default_cache_size = 4096)
parser.add_argument("--layers", type = str, default = "0,12,23")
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
H = config.hidden_size
ev0, ev1 = torch.cuda.Event(enable_timing = True), torch.cuda.Event(enable_timing = True)
print("EX mem_alloc", torch.cuda.memory_allocated() / 2**30, "reserved", torch.cuda.memory_reserved() / 2**30)
with torch.inference_mode():
    for li in [int(x) for x in args.layers.split(",")]:
        moe = moes[li]
        moe.forward(torch.zeros(1, 1, H, device = "cuda", dtype = torch.half), {})
        y = torch.randn(1, H, device = "cuda", dtype = torch.half) * 0.5
        w = torch.full((1, 8), 0.125, device = "cuda", dtype = torch.half)
        ts = []
        for e in range(moe.num_experts):
            sel = torch.full((1, 8), e, device = "cuda", dtype = torch.long)
            for _ in range(5): moe.bc.run_bszN(y, sel, w)
            ev0.record()
            for _ in range(20): moe.bc.run_bszN(y, sel, w)
            ev1.record(); torch.cuda.synchronize()
            ts.append(ev0.elapsed_time(ev1) / 20 * 1000)
        s = sorted(ts)
        slow = [i for i, t in enumerate(ts) if t > 2 * s[len(s) // 4]]
        print(f"EX L{li}: min {s[0]:.1f} p25 {s[32]:.1f} med {s[64]:.1f} p75 {s[96]:.1f} max {s[-1]:.1f} us; "
              f"slow(>2x p25) {len(slow)}: {slow[:40]}")
        print("EX L%d all:" % li, " ".join(f"{t:.0f}" for t in ts))
