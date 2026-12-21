"""One BlockSparseMLP layer in a tight loop (no per-call sync): GPU time per call at bsz 1..8 and the effective
bandwidth over the expert weights it touches; plus the whole-model 1-token forward for scale."""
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
        if type(c).__name__ == "BlockSparseMLP":
            moes.append(c)
        find(c)
for m in model.modules:
    find(m)
moe = moes[len(moes) // 2]
E, k = moe.num_experts, moe.num_experts_per_tok
wbytes = sum(t.numel() * t.element_size() for n, t in [(n, t) for mod in [moe] for n, t in mod.get_tensors().items()]
             if "experts" in n) if hasattr(moe, "get_tensors") else None
print("MB moe", moe.key, "experts", E, "top", k, "expert bytes total", wbytes)
H = config.hidden_size
ev0, ev1 = torch.cuda.Event(enable_timing = True), torch.cuda.Event(enable_timing = True)
EXPERT_BYTES = 9.236e9 / 24 / 128           # sc_3.10: 8.602 GiB of experts over 24 layers x 128

def bench(bsz, n = 300):
    x = torch.randn(1, bsz, H, device = "cuda", dtype = torch.half) * 0.5
    for _ in range(20):
        moe.forward(x, {})
    torch.cuda.synchronize()
    ev0.record()
    for _ in range(n):
        moe.forward(x, {})
    ev1.record(); torch.cuda.synchronize()
    return ev0.elapsed_time(ev1) / n * 1000

sweep = [{}]
if os.environ.get("SWEEP"):
    sweep = [{}, {"EXL3_GEMV_SPLITK_WARPS": "4"}, {"EXL3_GEMV_SPLITK_WARPS": "8"}, {"EXL3_GEMV_SPLITK_WARPS": "16"},
             {"EXL3_GEMV_TILES_T": "1"}, {"EXL3_GEMV_TILES_T": "2"}, {"EXL3_ROCM_GEMV_TILES": "0"}]
with torch.inference_mode():
    for env in sweep:
        for k in ("EXL3_GEMV_SPLITK_WARPS", "EXL3_GEMV_TILES_T", "EXL3_ROCM_GEMV_TILES"):
            os.environ.pop(k, None)
        os.environ.update(env)
        res = []
        for bsz in (1, 2, 4, 8):
            us = bench(bsz)
            res.append(f"b{bsz} {us:6.1f}us {EXPERT_BYTES * 8 * bsz / (us / 1e6) / 1e9:5.0f}GB/s")
        print("MB", (" ".join(f"{k[5:]}={v}" for k, v in env.items()) or "default").ljust(22), " | ".join(res))
