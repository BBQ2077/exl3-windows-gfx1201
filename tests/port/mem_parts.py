import os, sys
if sys.path and os.path.abspath(sys.path[0] or os.curdir) == os.path.dirname(os.path.abspath(__file__)):
    sys.path.pop(0)
import argparse, torch, collections
from exllamav3 import model_init
parser = argparse.ArgumentParser()
model_init.add_args(parser, cache = True, default_cache_size = 4096)
args = parser.parse_args()
model, config, cache, tokenizer = model_init.init(args, override_dynamic_seq_len = args.cache_size)
print(f"reserved {torch.cuda.memory_reserved()/2**30:.2f} alloc {torch.cuda.memory_allocated()/2**30:.2f} free {torch.cuda.mem_get_info()[0]/2**30:.2f}")
seen = set(); acc = collections.Counter()
def walk(m, top):
    for k, v in vars(m).items():
        if isinstance(v, torch.Tensor) and v.device.type == "cuda" and v.data_ptr() not in seen:
            seen.add(v.data_ptr()); acc[top] += v.untyped_storage().nbytes()
        elif hasattr(v, "__dict__") and not isinstance(v, (type, torch.nn.Module)) and k in ("inner",):
            walk(v, top)
    for c in (getattr(m, "modules", None) or []):
        walk(c, top)
for i, mod in enumerate(model.modules):
    top = mod.key.split(".")[2] if mod.key.count(".") >= 2 else mod.key
    walk(mod, mod.key if "layers" not in mod.key else "layers")
for k, v in acc.most_common(): print(f"{k:40s} {v/2**30:.3f} GiB")
print("models:", [type(m).__name__ for m in getattr(model, "submodels", [])] if hasattr(model, "submodels") else "")
