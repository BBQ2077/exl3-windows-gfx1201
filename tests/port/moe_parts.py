"""One BlockSparseMLP layer split into router (routing_ds3_nogroup) and the fused decode (bc.run_bszN), GPU time
per call at bsz 1..8 with event timing (no per-call sync). Optional MOE_CHECK=1: compare run_bszN output against
a stored reference file (MOE_REF=path; written if missing) for kernel-change validation."""
import os, sys
if sys.path and os.path.abspath(sys.path[0] or os.curdir) == os.path.dirname(os.path.abspath(__file__)):
    sys.path.pop(0)
import argparse, torch
from exllamav3 import model_init
from exllamav3.ext import exllamav3_ext as ext
import exllamav3.modules.block_sparse_mlp as bsm

parser = argparse.ArgumentParser()
model_init.add_args(parser, cache = True, default_cache_size = 4096)
parser.add_argument("--layers", type = str, default = "12")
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
H = config.hidden_size
EXPERT_BYTES = 9.236e9 / 24 / 128
ev0, ev1 = torch.cuda.Event(enable_timing = True), torch.cuda.Event(enable_timing = True)

def timeit(fn, n = 400):
    for _ in range(20): fn()
    torch.cuda.synchronize()
    ev0.record()
    for _ in range(n): fn()
    ev1.record(); torch.cuda.synchronize()
    return ev0.elapsed_time(ev1) / n * 1000

torch.manual_seed(0)
ref_path = os.environ.get("MOE_REF", "")
ref = torch.load(ref_path) if ref_path and os.path.exists(ref_path) else {}
new_ref = {}
with torch.inference_mode():
    for li in [int(x) for x in args.layers.split(",")]:
        moe = moes[li]
        cfg = moe.routing_cfg
        x0 = torch.randn(1, 8, H, device = "cuda", dtype = torch.half) * 0.5
        moe.forward(x0[:, :1], {})            # arm the routed path
        for bsz in (1, 2, 4, 8):
            x = x0[:, :bsz].contiguous()
            y = x.view(-1, H)
            if bsz == 1:
                logits, sel, w = cfg.router_logits_bsz1, cfg.selected_experts_bsz1, cfg.routing_weights_bsz1
            else:
                logits, sel, w = bsm._routing_buffers(cfg, bsz, y.device)
            route = lambda: ext.routing_ds3_nogroup(
                y, cfg.gate_tensor, logits, bsm._esb_h(cfg), sel, w, cfg.routed_scaling_factor, cfg.gate_tensor_t,
                bsm.ROUTING_ACT_SIGMOID, cfg.gate_i8, cfg.gate_sb)
            route()
            sel_f, w_f = sel.clone(), w.clone()
            def dec():
                sel.copy_(sel_f); w.copy_(w_f)
                moe.bc.run_bszN(y, sel, w)
            def dec_only():
                moe.bc.run_bszN(y, sel, w)
            t_full = timeit(lambda: moe.forward(x, {}))
            sel.copy_(sel_f); w.copy_(w_f)
            t_route = timeit(route)
            sel.copy_(sel_f); w.copy_(w_f)
            t_dec = timeit(dec_only)
            dec()
            out = moe.experts_cfg.out_bszn[:bsz].float().clone()
            key = f"{li}_{bsz}"
            new_ref[key] = (sel_f.cpu(), out.cpu())
            err = ""
            if key in ref:
                rs, ro = ref[key]
                same_sel = torch.equal(rs, sel_f.cpu())
                d = (out.cpu() - ro).abs()
                err = f" sel_same={same_sel} maxdiff={d.max().item():.3e} rel={(d.norm() / ro.norm()).item():.3e}"
            print(f"MP L{li} b{bsz}: full {t_full:6.1f}us route {t_route:6.1f}us decode {t_dec:6.1f}us "
                  f"({EXPERT_BYTES * 8 * bsz / (t_dec / 1e6) / 1e9:4.0f}GB/s){err}")
if ref_path and not os.path.exists(ref_path):
    torch.save(new_ref, ref_path)
    print("MP wrote", ref_path)
