"""GPU-bound MoE decode timing without events: bc.run_bszN (~3 us host enqueue) cycled over all 24 layers with a
fixed random distinct-expert selection per layer (220 MB of experts > 64 MB MALL), wall clock over a long run
with one sync. Same for a router-only loop."""
import os, sys, time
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
        if type(c).__name__ == "BlockSparseMLP": moes.append(c)
        find(c)
for m in model.modules: find(m)
H = config.hidden_size
EXPERT_BYTES = 9.236e9 / 24 / 128
g = torch.Generator(device = "cuda"); g.manual_seed(3)
with torch.inference_mode():
    for moe in moes:
        moe.forward(torch.zeros(1, 1, H, device = "cuda", dtype = torch.half), {})
    for bsz in [int(b) for b in os.environ.get("BSZ", "1,2,4,8").split(",")]:
        calls = []
        for moe in moes:
            y = torch.randn(bsz, H, device = "cuda", dtype = torch.half) * 0.5
            w = torch.full((bsz, 8), 0.125, device = "cuda", dtype = torch.half)
            sel = torch.stack([torch.randperm(128, device = "cuda", generator = g)[:8] for _ in range(bsz)]).long()
            calls.append((moe.bc, y, sel, w))
        def sweep():
            for bc, y, sel, w in calls: bc.run_bszN(y, sel, w)
        for _ in range(5): sweep()
        torch.cuda.synchronize()
        n = 100
        h0 = time.perf_counter()
        for _ in range(n): sweep()
        h1 = time.perf_counter()
        torch.cuda.synchronize()
        h2 = time.perf_counter()
        per = (h2 - h0) / n / len(calls) * 1e6
        enq = (h1 - h0) / n / len(calls) * 1e6
        uniq = sum(len(set(s.flatten().tolist())) for _, _, s, _ in calls) / len(calls)
        print(f"WL b{bsz}: {per:6.1f} us/layer (enqueue {enq:5.1f})  experts/layer {uniq:.0f}  "
              f"{EXPERT_BYTES * uniq / (per / 1e6) / 1e9:4.0f} GB/s  x48 = {per * 48 / 1000:.2f} ms/step")
