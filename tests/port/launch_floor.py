"""Back-to-back tiny kernel rate on this GPU/driver (per-launch floor), and a large copy for peak bandwidth."""
import time, torch
x = torch.zeros(256, device = "cuda", dtype = torch.half)
for n in (2000, 20000):
    torch.cuda.synchronize(); t = time.perf_counter()
    for _ in range(n):
        x.add_(1)
    torch.cuda.synchronize()
    print(f"LF tiny add x{n}: {(time.perf_counter() - t) / n * 1e6:.2f} us/launch")
a = torch.empty(512 * 1024 * 1024 // 2, device = "cuda", dtype = torch.half); b = torch.empty_like(a)
for _ in range(3):
    b.copy_(a)
torch.cuda.synchronize(); t = time.perf_counter()
for _ in range(20):
    b.copy_(a)
torch.cuda.synchronize(); dt = (time.perf_counter() - t) / 20
print(f"LF copy 512MB: {2 * a.numel() * 2 / dt / 1e9:.0f} GB/s (read+write)")
