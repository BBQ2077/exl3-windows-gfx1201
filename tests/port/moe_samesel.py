"""Fused decode (bc.run_bszN) with distinct vs identical expert selections: separates DRAM traffic from per-slot
kernel structure. Same slot count, the identical case reads one expert's weights (L2 / MALL resident)."""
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
ev0, ev1 = torch.cuda.Event(enable_timing = True), torch.cuda.Event(enable_timing = True)
def timeit(fn, n = 1000):
    for _ in range(50): fn()
    torch.cuda.synchronize()
    ev0.record()
    for _ in range(n): fn()
    ev1.record(); torch.cuda.synchronize()
    return ev0.elapsed_time(ev1) / n * 1000
big = torch.empty(256 * 1024 * 1024, dtype = torch.uint8, device = "cuda")
big2 = torch.empty_like(big)
with torch.inference_mode():
    moe.forward(torch.zeros(1, 1, H, device = "cuda", dtype = torch.half), {})
    for bsz in (1, 8):
        y = torch.randn(bsz, H, device = "cuda", dtype = torch.half) * 0.5
        w = torch.full((bsz, 8), 0.125, device = "cuda", dtype = torch.half)
        sels = {
            "distinct": torch.randperm(128, device = "cuda")[:8 * bsz].view(bsz, 8).long() if bsz * 8 <= 128 else None,
            "same1": torch.zeros(bsz, 8, device = "cuda", dtype = torch.long),
            "tok-shared8": torch.arange(8, device = "cuda").repeat(bsz, 1).long(),
        }
        for name, sel in sels.items():
            for rep in range(2):
                t = timeit(lambda: moe.bc.run_bszN(y, sel, w))
                print(f"SS b{bsz} {name:12s} rep{rep} {t:7.1f}us")
    import time
    for bsz in (1, 2, 4, 8, 1):
        y = torch.randn(bsz, H, device = "cuda", dtype = torch.half) * 0.5
        w = torch.full((bsz, 8), 0.125, device = "cuda", dtype = torch.half)
        sel = torch.zeros(bsz, 8, device = "cuda", dtype = torch.long)
        t = timeit(lambda: moe.bc.run_bszN(y, sel, w))
        torch.cuda.synchronize()
        h0 = time.perf_counter()
        for _ in range(200): moe.bc.run_bszN(y, sel, w)
        h1 = time.perf_counter()
        torch.cuda.synchronize()
        h2 = time.perf_counter()
        print(f"SS same1 b{bsz} gpu {t:7.1f}us host-enqueue {(h1 - h0) / 200 * 1e6:6.1f}us wall {(h2 - h0) / 200 * 1e6:6.1f}us")
    KN = ("EXL3_GEMV_SPLITK_WARPS", "EXL3_GEMV_TILES_T", "EXL3_ROCM_GEMV_TILES")
    for env in [{}, {"EXL3_GEMV_TILES_T": "2"}, {"EXL3_GEMV_TILES_T": "1"}, {"EXL3_GEMV_SPLITK_WARPS": "4"},
                {"EXL3_GEMV_SPLITK_WARPS": "8"}, {"EXL3_GEMV_SPLITK_WARPS": "16"}, {"EXL3_ROCM_GEMV_TILES": "0"}]:
        for k in KN: os.environ.pop(k, None)
        os.environ.update(env)
        res = []
        for bsz in (1, 2):
            y = torch.randn(bsz, H, device = "cuda", dtype = torch.half) * 0.5
            w = torch.full((bsz, 8), 0.125, device = "cuda", dtype = torch.half)
            sel = torch.randperm(128, device = "cuda")[:8 * bsz].view(bsz, 8).long()
            res.append(f"b{bsz} {timeit(lambda: moe.bc.run_bszN(y, sel, w)):6.1f}us")
        print("SS env", (" ".join(f"{k}={v}" for k, v in env.items()) or "default").ljust(28), " ".join(res))
    for k in KN: os.environ.pop(k, None)
    t = timeit(lambda: big2.copy_(big), 50)
    print(f"SS copy 256MB {t:.1f}us {2 * big.numel() / (t / 1e6) / 1e9:.0f}GB/s (r+w)")
