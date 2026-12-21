"""Host cost per call of the attn_residual decode calls (bsz 1, q_len 1): BC mix (first / later pass), BC apply
without conv, a bare ext.attn_res_apply, a torch add. Loops without sync; host us/call = loop time / N, and
wall us/call after the final sync."""
import sys, time, torch, argparse
from exllamav3 import model_init
from exllamav3.modules.attn_residual import AttnResidual, SLOT_STATE
from exllamav3.ext import exllamav3_ext as ext

parser = argparse.ArgumentParser()
model_init.add_args(parser, cache = True)
args = parser.parse_args()
model, config, cache, tokenizer = model_init.init(args)[:4]

sites = []
def walk(m):
    if isinstance(m, AttnResidual):
        sites.append(m)
    for s in getattr(m, "modules", []) or []:
        walk(s)
for m in model.modules:
    walk(m)
print("sites", len(sites), "with gates", sum(1 for s in sites if s.gates), "with conv", sum(1 for s in sites if s.conv is not None))
print("gate rank", config.loop_gate_rank if hasattr(config, "loop_gate_rank") else "?")

N = 2000
def bench(name, fn):
    for _ in range(50): fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(N): fn()
    t1 = time.perf_counter()
    torch.cuda.synchronize()
    t2 = time.perf_counter()
    # short burst from an idle queue: host enqueue cost only
    hs = []
    for _ in range(5):
        torch.cuda.synchronize()
        h0 = time.perf_counter()
        for _ in range(32): fn()
        hs.append(time.perf_counter() - h0)
    torch.cuda.synchronize()
    print(f"AR {name:28s} host(32) {1e6 * min(hs) / 32:6.1f}  loop(N) {1e6 * (t1 - t0) / N:6.1f}  wall(N) {1e6 * (t2 - t0) / N:6.1f} us/call", flush = True)

s1 = next(s for s in sites if s.use_kernels and not s.gates and s.queries is not None)
s2 = next(s for s in sites if s.use_kernels and s.gates)
slots = max(max(s.src_slots + s.prev_slots) for s in sites) + 1
x = torch.randn((1, 1, slots, s1.hidden_size), device = "cuda", dtype = torch.float) * 0.1
y = torch.randn((1, 1, s1.hidden_size), device = "cuda", dtype = torch.float) * 0.01
sa = next(s for s in sites if s.conv is None and s.queries is not None) if any(s.conv is None and s.queries is not None for s in sites) else sites[0]

bench("torch add_", lambda: y.add_(0.0))
bench("ext.attn_res_apply", lambda: ext.attn_res_apply(y, x, -1))
bench("bc mix first pass (1 launch)", lambda: s1._bc_mix(x, False, True))
bench("bc mix later pass (4 launch)", lambda: s2._bc_mix(x, True, True))
b2 = s2._bc_site()
roles2 = len(s2.gates)
out2 = torch.empty((roles2, 1, 1, s2.hidden_size), dtype = torch.half, device = "cuda")
sc2 = s2._bc_scratch(b2, 1)
bench("bc.mix later direct (C++ only)", lambda: b2.mix(x, out2, True, sc2))
b1 = s1._bc_site()
out1 = torch.empty((s1.queries.shape[0], 1, 1, s1.hidden_size), dtype = torch.half, device = "cuda")
bench("bc.mix first direct (C++ only)", lambda: b1.mix(x, out1, False, None))
bench("torch.empty (1,1,2304) half", lambda: torch.empty((1, 1, 1, 2304), dtype = torch.half, device = "cuda"))
scs = next(s for s in sites if s.conv is not None)
bcc = scs._bc_site()
cw = scs.conv.weight
state = torch.zeros((1, scs.conv.tail_offset + cw.shape[0], cw.shape[1]), dtype = torch.half, device = "cuda")
slots_t = torch.zeros((1,), dtype = torch.int, device = "cuda")
scr = scs._bc_scratch(bcc, 1)
print("conv weight", tuple(cw.shape), cw.dtype, "offset", scs.conv.tail_offset)
bench("bc.apply with conv (2 launch)", lambda: bcc.apply(y, x, state, slots_t, 0, scr))
bench("bc.apply with conv mode 1", lambda: bcc.apply(y, x, state, slots_t, 1, scr))
bc = sa._bc_site()
bench("bc apply no conv (1 launch)", lambda: bc.apply(y, x, None, None, 0, None))
