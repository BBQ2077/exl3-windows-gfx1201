"""Prefill / decode speed for one load configuration (Inkling 2 Mini, any draft mode).

Run:  python/python.exe -I -X utf8 -u runtime.py script tests/port/bench_inkling.py -m <model> [-mtp | -dm <draft>] [-ndt N] ...
Prints prefill tok/s on a long prompt, then decode tok/s and draft acceptance on a code prompt and a prose prompt
(greedy, so outputs of different draft modes are comparable token for token; the first tokens are printed).
"""
import os, sys, time, json, hashlib
if sys.path and os.path.abspath(sys.path[0] or os.curdir) == os.path.dirname(os.path.abspath(__file__)):
    sys.path.pop(0)
import argparse, torch
from exllamav3 import Generator, Job, model_init, GreedySampler

def _sampler():
    # SAMPLE=1: the server's ComboSampler at temperature 1, min_p 0.08
    if os.environ.get("SAMPLE", "0") != "0":
        from exllamav3.generator.sampler import ComboSampler
        return ComboSampler(temperature = 1.0, min_p = 0.08)
    return GreedySampler()

parser = argparse.ArgumentParser()
model_init.add_args(parser, cache = True, add_draft_model_args = True, default_cache_size = 32768)
parser.add_argument("--gen", type = int, default = 768)
parser.add_argument("--prefill", type = int, default = 8192)
parser.add_argument("--tag", default = "")
args = parser.parse_args()

model, config, cache, tokenizer, draft_model, _, draft_cache = model_init.init(args, override_dynamic_seq_len = args.cache_size)
gen = Generator(model = model, cache = cache, tokenizer = tokenizer, draft_model = draft_model, draft_cache = draft_cache,
                num_draft_tokens = args.num_draft_tokens, max_batch_size = 1, max_chunk_size = args.chunk_size,
                dynamic_draft_tokens = args.dynamic_draft, draft_confidence = args.draft_confidence,
                sparse_draft_head = args.sparse_draft_head, hybrid_draft_tokens = args.hybrid_draft_tokens)
f_, t_ = torch.cuda.mem_get_info(); print(f"MEM free {f_/2**30:.2f} reserved {torch.cuda.memory_reserved()/2**30:.2f} alloc {torch.cuda.memory_allocated()/2**30:.2f}")
print("num_draft_tokens", gen.num_draft_tokens, "draft", type(gen.draft_model).__name__ if gen.draft_model else None, flush = True)

PROMPTS = {
    "code": "Write a complete Python module implementing an LRU cache with TTL expiry, thread safety, type hints, "
            "docstrings and a pytest test suite. Output only the code.",
    "prose": "寫一篇約一千字的散文，描寫一個老人在颱風前夕整理漁港小屋的一個下午，細節要具體，不要條列。",
}

def run(text, max_new, add_think = True):
    p = model.default_chat_prompt(text) + "<|message_model|>"
    ids = tokenizer.encode(p, encode_special_tokens = True)
    job = Job(input_ids = ids, max_new_tokens = max_new, sampler = _sampler(),
              stop_conditions = [200006, tokenizer.eos_token_id])
    gen.enqueue(job)
    out, last = "", None
    t0 = time.perf_counter()
    while gen.num_remaining_jobs():
        for r in gen.iterate():
            out += r.get("text", "")
            if r.get("eos"):
                last = r
    return ids.shape[-1], out, last, time.perf_counter() - t0

# warm the kernels once (short)
run("Hi", 16)

# prefill: a long natural prompt (repository docs and source, mixed prose and code), one new token
src = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "app", "exllamav3")
parts = []
for rel in ("generator/generator.py", "model/model.py", "modules/attn.py", "../../BUILD.md"):
    fp = os.path.join(src, rel)
    if os.path.isfile(fp):
        parts.append(open(fp, encoding = "utf-8", errors = "ignore").read())
corpus = chr(10).join(parts)
ids_all = tokenizer.encode(corpus)
# long prefills: more of the package source until the prompt is long enough
if ids_all.shape[-1] < args.prefill:
    for root, _, files in sorted(os.walk(src)):
        for f in sorted(files):
            if f.endswith(".py"):
                parts.append(open(os.path.join(root, f), encoding = "utf-8", errors = "ignore").read())
        if sum(len(p) for p in parts) > args.prefill * 4:
            break
    corpus = chr(10).join(parts)
    ids_all = tokenizer.encode(corpus)
text = tokenizer.decode(ids_all[0, :args.prefill]) + chr(10) + "Summarize the above in one sentence."
plen, _, r, _ = run(text, 1)
print(f"PREFILL {args.tag} tokens={plen} {plen / r['time_prefill']:.1f} tok/s ({r['time_prefill']:.2f}s)", flush = True)

for name, text in PROMPTS.items():
    plen, out, r, wall = run(text, args.gen)
    nt = r["new_tokens"]
    acc, rej = r.get("accepted_draft_tokens", 0), r.get("rejected_draft_tokens", 0)
    rate = acc / (acc + rej) if acc + rej else 0.0
    h = hashlib.sha1(out.encode()).hexdigest()[:10]
    print(f"GEN {args.tag} {name} new={nt} {nt / r['time_generate']:.1f} tok/s accept={rate:.2f} "
          f"prefill={plen / r['time_prefill']:.0f} tok/s hash={h}", flush = True)
    print("   ", out[:int(os.environ.get("SHOWN","160"))].replace("\n", " "), flush = True)
