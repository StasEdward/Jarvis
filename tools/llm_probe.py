"""Quick probe: tool calling + latency of a local Ollama model (Russian prompts).

Usage: uv run python tools/llm_probe.py qwen3.5:9b
"""

from __future__ import annotations

import json
import sys
import time
import urllib.request

MODEL = sys.argv[1] if len(sys.argv) > 1 else "qwen3.5:9b"
URL = "http://127.0.0.1:11434/api/chat"

TOOLS = [
    {"type": "function", "function": {
        "name": "set_volume", "description": "Set system volume in percent",
        "parameters": {"type": "object", "properties": {"percent": {"type": "integer"}}, "required": ["percent"]}}},
    {"type": "function", "function": {
        "name": "launch_app", "description": "Launch an application by its id",
        "parameters": {"type": "object", "properties": {"app": {"type": "string", "enum": ["notepad", "calculator", "steam", "browser"]}}, "required": ["app"]}}},
    {"type": "function", "function": {
        "name": "get_time", "description": "Get current local time", "parameters": {"type": "object", "properties": {}}}},
]

SYSTEM = ("Ты Джарвис, голосовой помощник на компьютере. Отвечай по-русски, коротко, одной фразой. "
          "Если просьбу можно выполнить инструментом, вызови инструмент.")

PROMPTS = ["сделай громкость тридцать процентов", "запусти стим", "который час", "расскажи анекдот про программиста"]

for prompt in PROMPTS:
    body = {"model": MODEL, "stream": False, "think": False, "tools": TOOLS, "keep_alive": "30m",
            "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}],
            "options": {"temperature": 0.2}}
    req = urllib.request.Request(URL, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    t = time.perf_counter()
    with urllib.request.urlopen(req, timeout=300) as r:
        msg = json.load(r)["message"]
    dt = time.perf_counter() - t
    calls = [(c["function"]["name"], c["function"]["arguments"]) for c in msg.get("tool_calls") or []]
    print(f"{dt:5.2f}s | {prompt} -> calls={calls} text={msg.get('content','').strip()[:120]!r}")
