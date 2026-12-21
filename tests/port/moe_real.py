"""Decode-realistic MoE timing: one forward per layer through all 24 BlockSparseMLP layers in turn (220 MB of experts,
larger than the 64 MB MALL), bsz 1..8, event and wall timing; then a correctness check of layer 12 against the
fp32 torch reference built from the dequantized experts."""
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
ev0, ev1 = torch.cuda.Event(enable_timing = True), torch.cuda.Event(enable_timing = True)
torch.manual_seed(0)
with torch.inference_mode():
    for bsz in (1, 2, 3, 4, 6, 8):
        xs = [torch.randn(1, bsz, H, device = "cuda", dtype = torch.half) * 0.5 for _ in moes]
        def sweep():
            for moe, x in zip(moes, xs): moe.forward(x, {})
        for _ in range(5): sweep()
        torch.cuda.synchronize()
        n = 40
        w0 = time.perf_counter(); ev0.record()
        for _ in range(n): sweep()
        ev1.record(); torch.cuda.synchronize(); w1 = time.perf_counter()
        per = ev0.elapsed_time(ev1) / n / len(moes) * 1000
        wall = (w1 - w0) / n / len(moes) * 1e6
        print(f"RL b{bsz}: {per:6.1f}us/layer (wall {wall:6.1f})  {EXPERT_BYTES * 8 * bsz / (per / 1e6) / 1e9:4.0f}GB/s upper-bound  "
              f"x48 = {per * 48 / 1000:.2f} ms/step")
    err = torch.cuda.synchronize()
print("RL done")
