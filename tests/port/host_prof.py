"""Host time per decode token by function, inclusive, perf_counter only (no sync, no profiler): greedy, no draft,
--tokens new tokens after a short prompt. The device runs asynchronously, so for a host-bound step these are the
host's own costs."""
import time, collections, argparse, torch
from exllamav3 import Generator, Job, model_init, GreedySampler
from exllamav3.model.model import Model
from exllamav3.modules.attention_fn.bc_attn import BCAttn
from exllamav3.modules.sliding_attn import SlidingAttention
from exllamav3.modules.attn import Attention
from exllamav3.modules.block_sparse_mlp import BlockSparseMLP
from exllamav3.modules.transformer import TransformerBlock
from exllamav3.modules.attn_residual import AttnResidual
from exllamav3.generator import generator as genmod

parser = argparse.ArgumentParser()
model_init.add_args(parser, cache = True)
parser.add_argument("--tokens", type = int, default = 200)
args = parser.parse_args()
model, config, cache, tokenizer = model_init.init(args)[:4]
gen = Generator(model = model, cache = cache, tokenizer = tokenizer, max_batch_size = 1)

acc = collections.defaultdict(float)
cnt = collections.defaultdict(int)
active = [False]

def wrap(cls, name, label):
    f = getattr(cls, name)
    def w(*a, **k):
        if not active[0]:
            return f(*a, **k)
        t0 = time.perf_counter()
        try:
            return f(*a, **k)
        finally:
            acc[label] += time.perf_counter() - t0
            cnt[label] += 1
    setattr(cls, name, w)

wrap(genmod.Generator, "iterate", "Generator.iterate")
wrap(Model, "forward", "Model.forward")
wrap(TransformerBlock, "forward", "TransformerBlock.forward")
wrap(SlidingAttention, "forward", "SlidingAttention.forward")
wrap(Attention, "forward", "Attention.forward")
wrap(BCAttn, "step", "BCAttn.step")
wrap(BlockSparseMLP, "forward", "BlockSparseMLP.forward")
wrap(AttnResidual, "mix_norm", "AttnResidual.mix_norm")
wrap(AttnResidual, "apply_", "AttnResidual.apply_")
wrap(AttnResidual, "forward", "AttnResidual.forward")
wrap(torch.cuda.Stream, "synchronize", "Stream.synchronize")

def run(n):
    ids = tokenizer.encode(model.default_chat_prompt("Write a long Python module with many functions.") + "<|message_model|>", encode_special_tokens = True)
    job = Job(input_ids = ids, max_new_tokens = n, sampler = GreedySampler(), stop_conditions = [])
    gen.enqueue(job)
    toks = 0
    while gen.num_remaining_jobs():
        for r in gen.iterate():
            if r.get("stage") == "streaming":
                toks += r.get("token_ids", torch.empty(0)).numel() if isinstance(r.get("token_ids"), torch.Tensor) else 0
    return toks

run(32)
torch.cuda.synchronize()

class _BCProxy:
    # times the C++ apply of a site (the mix call is cached by the site as a bound method of the real object)
    def __init__(self, bc): self.bc = bc
    def __getattr__(self, k): return getattr(self.bc, k)
    def apply(self, *a):
        t0 = time.perf_counter()
        r = self.bc.apply(*a)
        acc["bc.apply (C++)"] += time.perf_counter() - t0
        cnt["bc.apply (C++)"] += 1
        return r
def _walk(m):
    if isinstance(m, AttnResidual) and m.bc is not None:
        m.bc = _BCProxy(m.bc)
    for s in getattr(m, "modules", []) or []:
        _walk(s)
for m in model.modules:
    _walk(m)
wrap(AttnResidual, "_bc_apply", "AttnResidual._bc_apply")
active[0] = True
t0 = time.perf_counter()
run(args.tokens)
torch.cuda.synchronize()
wall = time.perf_counter() - t0
active[0] = False
n = args.tokens
print(f"HP wall {1e3 * wall / n:.2f} ms/token ({n / wall:.1f} tok/s, includes prefill of a short prompt)")
for k, v in sorted(acc.items(), key = lambda kv: -kv[1]):
    print(f"HP {k:28s} {1e3 * v / n:7.2f} ms/token  calls/token {cnt[k] / n:6.1f}  {1e6 * v / max(cnt[k], 1):8.1f} us/call")
