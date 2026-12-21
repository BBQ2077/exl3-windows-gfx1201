"""Time the output head alone (m = 1..8) and its pieces."""
import os, sys, time
if sys.path and os.path.abspath(sys.path[0] or os.curdir) == os.path.dirname(os.path.abspath(__file__)):
    sys.path.pop(0)
import argparse, torch
from exllamav3 import model_init

parser = argparse.ArgumentParser()
model_init.add_args(parser, cache = True, default_cache_size = 4096)
args = parser.parse_args()
model, config, cache, tokenizer = model_init.init(args, override_dynamic_seq_len = args.cache_size)
import gc; gc.collect(); torch.cuda.empty_cache()
print(f"after empty_cache reserved {torch.cuda.memory_reserved()/2**30:.2f} alloc {torch.cuda.memory_allocated()/2**30:.2f}", flush=True)
lm = model.modules[model.logit_layer_idx]
inn = lm.inner
for a in ("trellis","suh","svh","mcg","mul1"):
    v = getattr(inn, a, None)
    print(a, v if not hasattr(v, "device") else (v.device, v.dtype, tuple(v.shape), v.is_pinned() if v.device.type == "cpu" else ""))
print(type(lm).__name__, type(lm.inner).__name__, lm.in_features, lm.out_features, lm.softcap, flush = True)

def t(fn, n = 20):
    fn(); torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n): fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / n * 1000

from exllamav3.ext import exllamav3_ext as ext
print([n for n in dir(inn) if not n.startswith("__")][:80])
for m in (1, 2, 4, 8):
    x = torch.randn((1, m, lm.in_features), dtype = torch.half, device = lm.device)
    p = {}
    print(f"m={m} head {t(lambda: lm.forward(x, p)):.2f} ms  inner {t(lambda: lm.inner.forward(x, p)):.2f} ms", flush = True)

for m in (1, 2):
    x = torch.randn((m, inn.in_features), dtype = torch.half, device = lm.device)
    y = torch.empty((m, inn.out_features), dtype = torch.half, device = lm.device)
    xh = torch.empty_like(x)
    for fs in (-1, 0):
        tag = ext.exl3_gemm(x, inn.trellis, y, inn.suh, xh, inn.svh, fs, inn.mcg, inn.mul1, 0)
        ms = t(lambda: ext.exl3_gemm(x, inn.trellis, y, inn.suh, xh, inn.svh, fs, inn.mcg, inn.mul1, 0))
        print(f"direct m={m} force={fs} tag={tag} {ms:.2f} ms", flush = True)
    if m == 1:
        ms = t(lambda: ext.exl3_gemv(x, inn.trellis, y, inn.suh, xh, inn.svh, inn.mcg, inn.mul1) if hasattr(ext, "exl3_gemv") else None)
        print(f"exl3_gemv direct {ms:.2f} ms")

tr2 = inn.trellis.clone()
x = torch.randn((1, inn.in_features), dtype = torch.half, device = lm.device)
y = torch.empty((1, inn.out_features), dtype = torch.half, device = lm.device); xh = torch.empty_like(x)
print("clone", f"{t(lambda: ext.exl3_gemm(x, tr2, y, inn.suh, xh, inn.svh, -1, inn.mcg, inn.mul1, 0)):.3f} ms",
      "orig", f"{t(lambda: ext.exl3_gemm(x, inn.trellis, y, inn.suh, xh, inn.svh, -1, inn.mcg, inn.mul1, 0)):.3f} ms",
      "stride", inn.trellis.stride(), inn.trellis.is_contiguous(), hex(inn.trellis.data_ptr()), flush = True)
print("copy bw orig->clone", f"{t(lambda: tr2.copy_(inn.trellis)):.3f} ms")
f, tot = torch.cuda.mem_get_info()
print(f"mem free {f/2**30:.2f} total {tot/2**30:.2f} alloc {torch.cuda.memory_allocated()/2**30:.2f} reserved {torch.cuda.memory_reserved()/2**30:.2f} GiB")
print(torch.cuda.get_device_properties(0))
