"""m = 1 / 2 EXL3 GEMV time on synthetic trellises (timing only): K x n sweep at k = 2304."""
import os, sys, time
if sys.path and os.path.abspath(sys.path[0] or os.curdir) == os.path.dirname(os.path.abspath(__file__)):
    sys.path.pop(0)
import torch
from exllamav3.ext import exllamav3_ext as ext

def t(fn, n = 10):
    fn(); torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n): fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / n * 1000

k = int(os.environ.get("K_IN", "2304"))
for K in [int(v) for v in os.environ.get("KS", "3,5").split(",")]:
    for n in [int(v) for v in os.environ.get("NS", "16384,32768,65536,201088").split(",")]:
        tr = torch.randint(-32768, 32767, (k // 16, n // 16, 16 * K), dtype = torch.int16, device = "cuda")
        suh = torch.ones(k, dtype = torch.half, device = "cuda"); svh = torch.ones(n, dtype = torch.half, device = "cuda")
        for m in (1, 2):
            x = torch.randn((m, k), dtype = torch.half, device = "cuda"); y = torch.empty((m, n), dtype = torch.half, device = "cuda")
            xh = torch.empty_like(x)
            tag = ext.exl3_gemm(x, tr, y, suh, xh, svh, -1, False, True, 0)
            ms = t(lambda: ext.exl3_gemm(x, tr, y, suh, xh, svh, -1, False, True, 0))
            print(f"K={K} n={n} m={m} tag={tag} {ms:.3f} ms {tr.numel() * 2 / 1e6 / ms:.0f} GB/s", flush = True)
        del tr
