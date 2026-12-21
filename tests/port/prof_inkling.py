"""Top GPU/CPU ops of a short greedy decode (Inkling 2 Mini, no draft)."""
import os, sys, time
if sys.path and os.path.abspath(sys.path[0] or os.curdir) == os.path.dirname(os.path.abspath(__file__)):
    sys.path.pop(0)
import argparse, torch
from torch.profiler import profile, ProfilerActivity
from exllamav3 import Generator, Job, model_init, GreedySampler

parser = argparse.ArgumentParser()
model_init.add_args(parser, cache = True, add_draft_model_args = True, default_cache_size = 8192)
args = parser.parse_args()
model, config, cache, tokenizer, draft_model, _, draft_cache = model_init.init(args, override_dynamic_seq_len = args.cache_size)
gen = Generator(model = model, cache = cache, tokenizer = tokenizer, draft_model = draft_model, draft_cache = draft_cache,
                num_draft_tokens = args.num_draft_tokens, max_batch_size = 1, max_chunk_size = args.chunk_size)

def run(n):
    ids = tokenizer.encode(model.default_chat_prompt("Count from 1 to 200.") + "<|message_model|>", encode_special_tokens = True)
    gen.enqueue(Job(input_ids = ids, max_new_tokens = n, sampler = GreedySampler()))
    while gen.num_remaining_jobs():
        gen.iterate()

run(32)
torch.cuda.synchronize()
with profile(activities = [ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
    run(24)
    torch.cuda.synchronize()
print(prof.key_averages().table(sort_by = "self_cuda_time_total", row_limit = 25, max_name_column_width = 70))
print(prof.key_averages().table(sort_by = "self_cpu_time_total", row_limit = 20, max_name_column_width = 70))
