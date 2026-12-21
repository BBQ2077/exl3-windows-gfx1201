"""Where a speculative round's time goes: synchronized time of target forwards by row count, draft forwards,
and the rest of Generator.iterate, over a greedy decode. Prints ms per round and tokens per round."""
import os, sys, time, collections
if sys.path and os.path.abspath(sys.path[0] or os.curdir) == os.path.dirname(os.path.abspath(__file__)):
    sys.path.pop(0)
import argparse, torch
from exllamav3 import Generator, Job, model_init, GreedySampler

parser = argparse.ArgumentParser()
model_init.add_args(parser, cache = True, add_draft_model_args = True, default_cache_size = 8192)
parser.add_argument("--new", type = int, default = 384)
parser.add_argument("--tag", default = "")
parser.add_argument("--deep", action = "store_true", help = "also time target submodules by class")
args = parser.parse_args()
model, config, cache, tokenizer, draft_model, _, draft_cache = model_init.init(args, override_dynamic_seq_len = args.cache_size)
gen = Generator(model = model, cache = cache, tokenizer = tokenizer, draft_model = draft_model, draft_cache = draft_cache,
                num_draft_tokens = args.num_draft_tokens, max_batch_size = 1, max_chunk_size = args.chunk_size)

acc = collections.defaultdict(float)
cnt = collections.Counter()
on = [False]

def wrap(m, who):
    f = m.forward
    first = [True]
    def g(x, *a, **k):
        if not on[0]:
            return f(x, *a, **k)
        torch.cuda.synchronize(); t = time.perf_counter()
        r = f(x, *a, **k)
        torch.cuda.synchronize()
        rows = x.shape[1] if x.dim() >= 2 else x.shape[0]
        acc[(who, rows)] += time.perf_counter() - t
        if m is mods[who][0]:
            cnt[(who, rows)] += 1
        return r
    m.forward = g

mods = {"target": list(model.modules)}
if draft_model is not None and draft_model is not model and hasattr(draft_model, "modules"):
    mods["draft"] = list(draft_model.modules)
for who, ms in mods.items():
    for m in ms:
        wrap(m, who)

def wrap_sub(m, label):
    f = m.forward
    def g(x, *a, **k):
        if not on[0]:
            return f(x, *a, **k)
        torch.cuda.synchronize(); t = time.perf_counter()
        r = f(x, *a, **k)
        torch.cuda.synchronize()
        rows = (x.shape[1] if x.dim() >= 3 else x.shape[0]) if isinstance(x, torch.Tensor) else -1
        sub[(label, rows)] += time.perf_counter() - t
        subn[(label, rows)] += 1
        return r
    m.forward = g

sub = collections.defaultdict(float)
subn = collections.Counter()
if args.deep:
    for m in model.modules:
        for c in getattr(m, "modules", []) or []:
            wrap_sub(c, type(c).__name__)

prompt = ("Write a complete Python module implementing a thread-safe LRU cache with TTL expiry, "
          "type hints, docstrings, and unit tests using unittest.")
ids = tokenizer.encode(model.default_chat_prompt(prompt) + "<|message_model|>", encode_special_tokens = True)

def run(n):
    gen.enqueue(Job(input_ids = ids, max_new_tokens = n, sampler = GreedySampler()))
    rounds, got = 0, 0
    while gen.num_remaining_jobs():
        for r in gen.iterate():
            got += len(r.get("token_ids", [[]])[0]) if r.get("token_ids") is not None else 0
            if r.get("eos"): print("EOS", r.get("eos_reason"), r.get("new_tokens"))
        rounds += 1
    return rounds

run(48)
acc.clear(); cnt.clear()
on[0] = True
torch.cuda.synchronize(); t0 = time.perf_counter()
it = run(args.new)
torch.cuda.synchronize(); wall = time.perf_counter() - t0
on[0] = False
dec = {k: v for k, v in acc.items() if k[1] <= 32}
rounds = max([c for k, c in cnt.items() if k[0] == "target" and k[1] <= 32] or [it])
pre = sum(v for k, v in acc.items() if k[1] > 32)
print(f"RT {args.tag} wall {wall:.2f}s new {args.new} iterate {it} -> {args.new / (wall - pre):.1f} tok/s decode, "
      f"{args.new / max(1, sum(c for k, c in cnt.items() if k[0] == 'target' and k[1] <= 32)):.2f} tok/round")
for k in sorted(dec):
    c = cnt[k] or 1
    print(f"RT {args.tag} {k[0]:6s} rows {k[1]:3d}: calls {cnt[k]:5d}  {dec[k] * 1000 / c:7.2f} ms/call  total {dec[k]:.2f}s")
other = wall - pre - sum(dec.values())
for k in sorted(sub, key = lambda k: -sub[k]):
    if k[1] <= 32:
        print(f"RT {args.tag} sub {k[0]:22s} rows {k[1]:3d}: calls {subn[k]:6d} {sub[k] * 1000 / subn[k]:7.3f} ms/call  total {sub[k]:.2f}s")
print(f"RT {args.tag} other (host, sampling, bookkeeping) {other:.2f}s")
