"""server.py Inkling pieces without a GPU: template render (generation tag, effort, tool history) and stream parsing."""
import os, sys, runpy, json
root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
srv = runpy.run_path(os.path.join(root, "server.py"), run_name = "server_test")
M = os.environ.get("EXL3_INKLING_MODEL", r"D:/Models/Inkling-2-Mini-exl3-sc_3.10bpw")
src = open(os.path.join(M, "chat_template.jinja"), encoding = "utf-8").read()
tpl = srv["HFTemplate"](src, "", "<|content_model_end_sampling|>")
msgs = srv["template_messages"]([
    {"role": "system", "content": "Be brief."},
    {"role": "user", "content": "What is 2+2?"},
    {"role": "assistant", "content": "", "reasoning_content": "Add.", "tool_calls": [
        {"id": "call_1", "type": "function", "function": {"name": "calc", "arguments": "{\"x\": \"2+2\"}"}}]},
    {"role": "tool", "tool_call_id": "call_1", "content": "4"},
])
out = tpl.render(msgs, True, {"reasoning_effort": "none"})
print(out)
assert "Thinking effort level: 0<|end_message|>" in out
assert "<|message_tool|>calc<|content_text|>4" in out and "<|content_invoke_tool_json|>" in out
out2 = tpl.render(msgs[:2], True, {})
assert "Thinking effort level: 0.9" in out2

stream = ('<|message_model|><|content_thinking|>Let me think.<|end_message|><|message_model|><|content_text|>'
          'It is 4.<|end_message|><|message_model|>calc<|content_invoke_tool_json|>{"name":"calc","args":{"x":"2+2"}}'
          '<|end_message|>')
for step in (1, 3, 7, 1000):
    p = srv["InklingParser"](); res = []
    for i in range(0, len(stream), step):
        res += p.feed(stream[i:i + step])
    res += p.feed("", final = True)
    agg = {}
    calls = [c for k, c in res if k == "tool_call"]
    for k, c in res:
        if k != "tool_call":
            agg[k] = agg.get(k, "") + c
    assert agg == {"reasoning_content": "Let me think.", "content": "It is 4."}, (step, agg)
    assert len(calls) == 1 and json.loads(calls[0]["function"]["arguments"]) == {"x": "2+2"}, calls
print("SERVER_INKLING_OK")
