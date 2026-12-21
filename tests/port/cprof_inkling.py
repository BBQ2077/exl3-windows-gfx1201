"""Host-side profile (cProfile) of greedy decode: where the Python time per token goes."""
import os, sys, time, cProfile, pstats, io
if sys.path and os.path.abspath(sys.path[0] or os.curdir) == os.path.dirname(os.path.abspath(__file__)):
    sys.path.pop(0)
import argparse, torch
from exllamav3 import Generator, Job, model_init, GreedySampler

parser = argparse.ArgumentParser()
model_init.add_args(parser, cache = True, add_draft_model_args = True, default_cache_size = 8192)
parser.add_argument("--tokens", type = int, default = 100)
parser.add_argument("--sort", default = "tottime")
args = parser.parse_args()
model, config, cache, tokenizer, draft_model, _, draft_cache = model_init.init(args, override_dynamic_seq_len = args.cache_size)
gen = Generator(model = model, cache = cache, tokenizer = tokenizer, draft_model = draft_model, draft_cache = draft_cache,
                num_draft_tokens = args.num_draft_tokens, max_batch_size = 1)

def run(n):
    p = model.default_chat_prompt("Write a long story about a lighthouse keeper.") + "<|message_model|>"
    ids = tokenizer.encode(p, encode_special_tokens = True)
    gen.enqueue(Job(input_ids = ids, max_new_tokens = n, sampler = GreedySampler(), stop_conditions = []))
    while gen.num_remaining_jobs():
        gen.iterate()

run(20)
torch.cuda.synchronize()
pr = cProfile.Profile()
t0 = time.perf_counter()
pr.enable()
run(args.tokens)
torch.cuda.synchronize()
pr.disable()
dt = time.perf_counter() - t0
print(f"WALL {dt:.2f}s {args.tokens / dt:.1f} tok/s")
s = io.StringIO()
pstats.Stats(pr, stream = s).sort_stats(args.sort).print_stats(35)
print(s.getvalue())
