"""Fused MoE decode per stage (EXL3_MOE_DEC_STAGES mask) at bsz 1/2/8, distinct experts, event timing."""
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
        if type(c).__name__ == "BlockSparseMLP": moes.append(c)
        find(c)
for m in model.modules: find(m)
moe = moes[12]
H = config.hidden_size
ev0, ev1 = torch.cuda.Event(enable_timing = True), torch.cuda.Event(enable_timing = True)
def timeit(fn, n = 500):
    for _ in range(30): fn()
    torch.cuda.synchronize(); ev0.record()
    for _ in range(n): fn()
    ev1.record(); torch.cuda.synchronize()
    return ev0.elapsed_time(ev1) / n * 1000
g = torch.Generator(device = "cuda"); g.manual_seed(1)
with torch.inference_mode():
    moe.forward(torch.zeros(1, 1, H, device = "cuda", dtype = torch.half), {})
    for bsz in (1, 2, 8):
        y = torch.randn(bsz, H, device = "cuda", dtype = torch.half) * 0.5
        w = torch.full((bsz, 8), 0.125, device = "cuda", dtype = torch.half)
        sel = torch.randperm(128, device = "cuda", generator = g)[:8 * bsz].view(bsz, 8).long()
        row = []
        for m in (15, 1, 2, 4, 8, 0):
            os.environ["EXL3_MOE_DEC_STAGES"] = str(m)
            row.append(f"m{m}={timeit(lambda: moe.bc.run_bszN(y, sel, w)):6.1f}")
        os.environ.pop("EXL3_MOE_DEC_STAGES")
        print(f"ST b{bsz}:", " ".join(row), "us")
