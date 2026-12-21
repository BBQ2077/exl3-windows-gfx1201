"""DF2 on Inkling: print the drafted blocks next to the greedy output for a short generation."""
import os, sys
if sys.path and os.path.abspath(sys.path[0] or os.curdir) == os.path.dirname(os.path.abspath(__file__)):
    sys.path.pop(0)
import argparse, torch
from exllamav3 import Generator, Job, model_init, GreedySampler
from exllamav3.architecture.dflash2 import DFlash2Model

parser = argparse.ArgumentParser()
model_init.add_args(parser, cache = True, add_draft_model_args = True, default_cache_size = 8192)
args = parser.parse_args()
model, config, cache, tokenizer, draft_model, _, draft_cache = model_init.init(args, override_dynamic_seq_len = args.cache_size)
print("verifier params", draft_model.draft_verifier_params)
print("modules before head:", [m.key for m in model.modules[model.logit_layer_idx - 3: model.logit_layer_idx + 1]])

calls = []
orig = DFlash2Model.sample_from_state
def wrapped(self, state, params):
    out = orig(self, state, params)
    if len(calls) < 6:
        lm = self.attached_model().modules[self.attached_model().logit_layer_idx]
        lg = lm.forward(lm.prepare_for_device(state.half(), params), params)
        am = torch.argmax(lg[0, :, :200058], dim = -1)
        print("HEAD_ARGMAX", am.tolist(), repr(tokenizer.decode(am.view(1, -1).cpu(), decode_special_tokens = True)))
        hs = params.get("target_hidden_cc")
        calls.append(out[0].tolist())
        print("STATE", tuple(state.shape), state.float().abs().mean().item(), "anchor/draft", out[0].tolist(),
              repr(tokenizer.decode(out[0:1, :].cpu(), decode_special_tokens = True)))
    return out
DFlash2Model.sample_from_state = wrapped

orig_upd = DFlash2Model.update_kv_from_target
def upd(self, target_hidden, cache, params, lengths = None):
    if len(calls) < 2:
        print("TARGET_HIDDEN", [(tuple(t.shape), round(t.float().abs().mean().item(), 3)) for t in target_hidden])
    return orig_upd(self, target_hidden, cache, params, lengths)
DFlash2Model.update_kv_from_target = upd

gen = Generator(model = model, cache = cache, tokenizer = tokenizer, draft_model = draft_model, draft_cache = draft_cache,
                num_draft_tokens = args.num_draft_tokens, max_batch_size = 1)
print("AFTER ATTACH", draft_model.draft_verifier_params)
print("first modules", [type(m).__name__ + ":" + m.key for m in model.modules[:3]])
if os.environ.get("DF2_EMBNORM") == "1":
    from exllamav3.modules.arch_specific.dflash import DFlashInputLayer
    _f = DFlashInputLayer.forward
    def f2(self, x, params, out_dtype = None):
        y = _f(self, x, params, out_dtype)
        n = self.attached_model().modules[1]
        return n.forward(y, {})
    DFlashInputLayer.forward = f2
p = model.default_chat_prompt("Write a Python function that reverses a string.") + "<|message_model|>"
ids = tokenizer.encode(p, encode_special_tokens = True)
job = Job(input_ids = ids, max_new_tokens = 40, sampler = GreedySampler(), stop_conditions = [200006])
gen.enqueue(job)
out = ""
while gen.num_remaining_jobs():
    for r in gen.iterate():
        out += r.get("text", "")
        if r.get("eos"):
            print("ACC", r.get("accepted_draft_tokens"), "REJ", r.get("rejected_draft_tokens"))
print("OUT", repr(out))
