"""Synchronized wall time per module class for one long prefill (env PF_TOKENS, default 4096)."""
import os, sys, time, collections
if sys.path and os.path.abspath(sys.path[0] or os.curdir) == os.path.dirname(os.path.abspath(__file__)):
    sys.path.pop(0)
import argparse, torch
from exllamav3 import Generator, Job, model_init, GreedySampler

parser = argparse.ArgumentParser()
model_init.add_args(parser, cache = True, default_cache_size = 16384)
args = parser.parse_args()
model, config, cache, tokenizer = model_init.init(args, override_dynamic_seq_len = args.cache_size)
gen = Generator(model = model, cache = cache, tokenizer = tokenizer, max_batch_size = 1, max_chunk_size = args.chunk_size)

acc = collections.defaultdict(float); cnt = collections.Counter(); on = [False]
def wrap(m, label):
    f = m.forward
    def g(*a, **k):
        if not on[0]:
            return f(*a, **k)
        torch.cuda.synchronize(); t = time.perf_counter()
        r = f(*a, **k)
        torch.cuda.synchronize(); acc[label] += time.perf_counter() - t; cnt[label] += 1
        return r
    m.forward = g
def walk(m, depth):
    for c in getattr(m, "modules", []) or []:
        wrap(c, ("  " * depth) + type(c).__name__ + ("" if depth < 2 else ""))
        walk(c, depth + 1)
for m in model.modules:
    wrap(m, type(m).__name__); walk(m, 1)

n = int(os.environ.get("PF_TOKENS", "4096"))
def run(tok):
    ids = torch.randint(1000, 100000, (1, tok))
    gen.enqueue(Job(input_ids = ids, max_new_tokens = 1, sampler = GreedySampler()))
    while gen.num_remaining_jobs():
        gen.iterate()
run(512)
torch.cuda.synchronize(); t0 = time.perf_counter(); run(n); torch.cuda.synchronize()
print(f"UNSYNCED prefill {n} tok {n / (time.perf_counter() - t0):.0f} tok/s")
on[0] = True
torch.cuda.synchronize(); t0 = time.perf_counter(); run(n); torch.cuda.synchronize()
print(f"SYNCED wall {time.perf_counter() - t0:.2f}s")
for k, v in sorted(acc.items(), key = lambda x: -x[1])[:28]:
    print(f"{v * 1000:9.1f} ms  {cnt[k]:6d}  {k}")
