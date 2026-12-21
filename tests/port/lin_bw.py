"""m = 1 time and effective bandwidth of each distinct EXL3 linear shape."""
import os, sys, time
if sys.path and os.path.abspath(sys.path[0] or os.curdir) == os.path.dirname(os.path.abspath(__file__)):
    sys.path.pop(0)
import argparse, torch
from exllamav3 import model_init
from exllamav3.ext import exllamav3_ext as ext

parser = argparse.ArgumentParser()
model_init.add_args(parser, cache = True, default_cache_size = 4096)
args = parser.parse_args()
model, config, cache, tokenizer = model_init.init(args, override_dynamic_seq_len = args.cache_size)

def walk(m):
    yield m
    for c in getattr(m, "modules", []) or []:
        yield from walk(c)
    for c in getattr(m, "submodules", []) or []:
        yield from walk(c)

def t(fn, n = 20):
    fn(); torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n): fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / n * 1000

seen = set()
for mod in model.modules:
    for m in walk(mod):
        inn = getattr(m, "inner", None)
        if inn is None or not hasattr(inn, "trellis") or inn.trellis is None:
            continue
        key = (inn.in_features, inn.out_features, inn.K, inn.mcg, inn.mul1)
        if key in seen:
            continue
        seen.add(key)
        x = torch.randn((1, inn.in_features), dtype = torch.half, device = inn.trellis.device)
        y = torch.empty((1, inn.out_features), dtype = torch.half, device = inn.trellis.device)
        xh = torch.empty_like(x)
        tag = ext.exl3_gemm(x, inn.trellis, y, inn.suh, xh, inn.svh, -1, inn.mcg, inn.mul1, 0)
        ms = t(lambda: ext.exl3_gemm(x, inn.trellis, y, inn.suh, xh, inn.svh, -1, inn.mcg, inn.mul1, 0))
        gb = inn.trellis.numel() * 2 / 1e9
        print(f"{m.key:60s} k={inn.in_features} n={inn.out_features} K={inn.K} cb={'mul1' if inn.mul1 else 'mcg' if inn.mcg else '3inst'} "
              f"tag={tag} {ms * 1000:.0f} us {gb / ms * 1000:.0f} GB/s", flush = True)
