"""Synchronized wall time per module (and per submodule class) over a short greedy decode."""
import os, sys, time, collections
if sys.path and os.path.abspath(sys.path[0] or os.curdir) == os.path.dirname(os.path.abspath(__file__)):
    sys.path.pop(0)
import argparse, torch
from exllamav3 import Generator, Job, model_init, GreedySampler

parser = argparse.ArgumentParser()
model_init.add_args(parser, cache = True, add_draft_model_args = True, default_cache_size = 8192)
parser.add_argument("--deep", action = "store_true")
args = parser.parse_args()
model, config, cache, tokenizer, draft_model, _, draft_cache = model_init.init(args, override_dynamic_seq_len = args.cache_size)
gen = Generator(model = model, cache = cache, tokenizer = tokenizer, draft_model = draft_model, draft_cache = draft_cache,
                num_draft_tokens = args.num_draft_tokens, max_batch_size = 1, max_chunk_size = args.chunk_size)

acc = collections.defaultdict(float)
cnt = collections.Counter()
on = [False]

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
        wrap(c, ("  " * depth) + type(c).__name__)
        if args.deep:
            walk(c, depth + 1)

for m in model.modules:
    wrap(m, type(m).__name__)
    walk(m, 1)

def run(n):
    ids = tokenizer.encode(model.default_chat_prompt("Count from 1 to 200.") + "<|message_model|>", encode_special_tokens = True)
    gen.enqueue(Job(input_ids = ids, max_new_tokens = n, sampler = GreedySampler()))
    while gen.num_remaining_jobs():
        gen.iterate()

run(32)
on[0] = True
torch.cuda.synchronize(); t0 = time.perf_counter()
run(24)
torch.cuda.synchronize(); wall = time.perf_counter() - t0
print(f"wall {wall:.3f}s for 24 tokens + prefill")
for k, v in sorted(acc.items(), key = lambda x: -x[1])[:30]:
    print(f"{v * 1000:9.1f} ms  {cnt[k]:6d}  {k}")
