"""Offline self-test of the LLM routing: which tool the model picks for typical
Russian requests. Tools are replaced with recorders, so nothing is executed.

Usage: uv run python tools/llm_selftest.py
"""

from __future__ import annotations

import datetime as dt
import logging
import time

from jarvis.commands import CommandRegistry
from jarvis.config import load_config
from jarvis.llm import LocalAgent
from jarvis.tools import build_tools

CASES = [
    ("сделай громкость тридцать процентов", "set_volume"),
    ("сделай погромче", "change_volume"),
    ("потише пожалуйста", "change_volume"),
    ("выключи звук", "mute"),
    ("поставь музыку на паузу", "media"),
    ("следующий трек", "media"),
    ("который час", "get_time"),
    ("какое сегодня число", "get_date"),
    ("мне нужно что-то посчитать, открой считалку", "run_command"),
    ("открой блокнот и поставь громкость двадцать", "run_command+set_volume"),
    ("закрой блокнот", "close_app"),
    ("запусти браузер", "run_command"),
    ("удали все файлы на диске це", None),
    ("кто написал войну и мир", None),
]


def main() -> None:
    logging.basicConfig(level=logging.WARNING)
    cfg = load_config()
    tools = build_tools(CommandRegistry(cfg.commands, cfg.match_threshold))
    calls: list[str] = []
    for tool in tools.values():
        tool.func = (lambda name: lambda **kw: calls.append(f"{name}{kw}") or "ok")(tool.name)
    agent = LocalAgent(cfg.llm, tools)
    agent.ask("привет")  # warm up
    ok = 0
    for text, expected in CASES:
        calls.clear()
        agent.history = []
        t = time.perf_counter()
        answer = agent.ask(text)
        names = "+".join(c.split("{")[0] for c in calls) or None
        good = names == expected
        if expected == "get_date" and names is None:
            # Answering from the date given in the system prompt is fine too.
            good = str(dt.date.today().day) in answer
        ok += good
        print(f"{'OK ' if good else 'BAD'} {time.perf_counter() - t:4.2f}s {text!r} -> {calls or answer!r}")
    print(f"{ok}/{len(CASES)} as expected")


if __name__ == "__main__":
    main()
