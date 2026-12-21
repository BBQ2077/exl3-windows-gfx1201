"""POST one chat request to the local server; print reasoning/content heads, tool calls, timings."""
import json, sys, time, urllib.request, glob, os
port = int(os.environ.get("PORT", "18437"))
mode = sys.argv[1] if len(sys.argv) > 1 else "short"
body = {"model": "x", "stream": False, "max_tokens": 1024, "temperature": 0}
if mode == "short":
    body["messages"] = [{"role": "user", "content": "用繁體中文寫一個 Python 函式，計算費氏數列第 n 項，並簡短說明。"}]
elif mode == "nothink":
    body["messages"] = [{"role": "user", "content": "台灣的首都是哪裡？一句話回答。"}]
    body["chat_template_kwargs"] = {"enable_thinking": False}
elif mode == "tool":
    body["messages"] = [{"role": "user", "content": "台北現在天氣如何？"}]
    body["tools"] = [{"type": "function", "function": {"name": "get_weather", "description": "查詢城市天氣",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
elif mode == "long":
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    text = "".join(open(os.path.join(root, "app", "exllamav3", "generator", f), encoding="utf-8").read()
                   for f in ("generator.py", "job.py"))[int(os.environ.get("OFF", "0")):int(os.environ.get("OFF", "0")) + 30000]
    body["messages"] = [{"role": "user", "content": text + "\n\n用三句話總結上面程式碼做什麼。"}]
    body["max_tokens"] = 768
t0 = time.time()
req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
r = json.loads(urllib.request.urlopen(req, timeout=900).read())
m = r["choices"][0]["message"]
print("WALL", round(time.time() - t0, 1), "s finish", r["choices"][0]["finish_reason"])
print("REASONING", repr((m.get("reasoning_content") or "")[:200]))
print("CONTENT", repr((m.get("content") or "")[:400]))
print("TOOLS", json.dumps(m.get("tool_calls"), ensure_ascii=False))
print("TIMINGS", json.dumps(r.get("timings"), ensure_ascii=False))
