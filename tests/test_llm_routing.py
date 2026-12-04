"""LLM routing regression suite: spoken phrases -> the tool (and arguments) the model must call.

Tools are replaced by spies, so nothing really happens on the PC. Needs Ollama with the
configured model; skipped when it is not reachable. The model is not deterministic, so a
single failure is a hint to look, repeated failures are a regression.

    uv run pytest -m llm -v
"""

from __future__ import annotations

import json
import urllib.request
from types import SimpleNamespace

import pytest

from jarvis import rule_match
from jarvis.commands import CommandRegistry
from jarvis.config import load_config
from jarvis.llm import LocalAgent
from jarvis.tools import build_tools

CFG = load_config()
REGISTRY = CommandRegistry(CFG.commands, CFG.match_threshold)


def _ollama_ready() -> bool:
    try:
        with urllib.request.urlopen(CFG.llm.url + "/api/tags", timeout=2) as r:
            models = [m["name"] for m in json.load(r).get("models", [])]
        return CFG.llm.model in models
    except Exception:  # noqa: BLE001
        return False


pytestmark = [
    pytest.mark.llm,
    pytest.mark.skipif(not _ollama_ready(), reason=f"Ollama with {CFG.llm.model} is not running"),
]


class Spy:
    """An agent whose tools only record how they were called."""

    def __init__(self):
        dummy = SimpleNamespace(set_timer=None, set_reminder=None, list_alarms=None, cancel=None)
        tools = build_tools(REGISTRY, timers=dummy, weather=SimpleNamespace(get_weather=None), music_app="")
        self.calls: list[tuple[str, dict]] = []
        for tool in tools.values():
            tool.func = self._recorder(tool.name)
        self.agent = LocalAgent(CFG.llm, tools)

    def _recorder(self, name):
        def record(**kwargs):
            self.calls.append((name, kwargs))
            return "Готово."
        return record

    def say(self, text: str) -> tuple[list[tuple[str, dict]], str]:
        """Route like handle_text: a matching rule never reaches the LLM."""
        self.calls = []
        match = rule_match(text, REGISTRY, has_agent=True)
        if match is not None:
            return [("rule:" + match.command.name, {})], match.command.reply
        answer = self.agent.ask(text)
        return self.calls, answer


def check(calls, answer, expected):
    """expected: (tool or tuple of allowed tools, predicate on args) or None for "no tool"."""
    if expected is None:
        assert calls == [], f"expected no tool call, got {calls} ({answer!r})"
        return
    tools, ok = expected
    tools = (tools,) if isinstance(tools, str) else tools
    assert calls, f"expected {tools}, got no tool call; answer {answer!r}"
    name, args = calls[0]
    assert name in tools, f"expected {tools}, got {calls}"
    assert ok(args), f"wrong arguments: {calls}"


ANY = lambda a: True  # noqa: E731


def has(**want):
    return lambda a: all(a.get(k) == v for k, v in want.items())


CASES = [
    # Media
    ("включи музыку", ("play_music", ANY)),
    ("поставь музыку на паузу", ("media", has(action="pause"))),
    ("пауза", ("media", lambda a: a.get("action") in ("pause", "play_pause"))),
    ("что сейчас играет", ("media", has(action="now_playing"))),
    ("следующий трек", ("media", has(action="next"))),
    ("включи предыдущую песню", ("media", has(action="previous"))),
    ("продолжи музыку", (("media", "play_music"), lambda a: a.get("action", "play") in ("play", "play_pause"))),
    # Volume
    ("сделай погромче", ("change_volume", lambda a: a.get("delta", 0) > 0)),
    ("сделай потише", ("change_volume", lambda a: a.get("delta", 0) < 0)),
    ("поставь громкость тридцать процентов", ("set_volume", has(percent=30))),
    ("выключи звук", ("mute", lambda a: a.get("on", True) is True)),
    ("включи звук обратно", ("mute", has(on=False))),
    # Time, date, weather
    ("который час", ("get_time", ANY)),
    # The real date is in the system prompt, so a direct answer is fine too (checked in test_date).
    ("какая погода", ("get_weather", lambda a: a.get("day", "today") == "today")),
    ("какая погода завтра", ("get_weather", has(day="tomorrow"))),
    ("какая погода в Москве", ("get_weather", lambda a: "моск" in a.get("city", "").lower())),
    # Timers and reminders
    ("поставь таймер на пять минут", ("set_timer", lambda a: a.get("minutes") == 5 and not a.get("hours"))),
    ("засеки полторы минуты", ("set_timer", lambda a: a.get("minutes", 0) * 60 + a.get("seconds", 0) == 90)),
    ("напомни через десять минут позвонить маме",
     ("set_reminder", lambda a: a.get("in_minutes") == 10 and "мам" in a.get("text", "").lower())),
    ("напомни в семь вечера выключить духовку", ("set_reminder", lambda a: a.get("at") in ("19:00", "19:0"))),
    ("какие таймеры стоят", ("list_timers", ANY)),
    ("отмени все таймеры", ("cancel_timers", ANY)),
    # Windows and apps
    ("сверни окно", ("window", has(action="minimize"))),
    ("разверни окно на весь экран", ("window", has(action="maximize"))),
    ("покажи рабочий стол", ("window", has(action="show_desktop"))),
    ("переключись на телеграм", ("window", lambda a: a.get("action") == "switch" and a.get("name"))),
    ("закрой блокнот", ("close_app", has(name="notepad"))),
    ("открой пожалуйста калькулятор", ("rule:calculator", ANY)),
    # Nothing to do: talk, no action, no invented tools
    ("расскажи анекдот", None),
    ("как дела", None),
]


@pytest.mark.parametrize("text, expected", CASES, ids=[c[0] for c in CASES])
def test_routing(text, expected):
    calls, answer = Spy().say(text)
    check(calls, answer, expected)


DIALOGS = [
    # The follow-up must call the tool again, not answer from the previous result (seen in the log).
    [("какая погода", ("get_weather", ANY)), ("а завтра?", ("get_weather", has(day="tomorrow")))],
    [("поставь таймер на две минуты", ("set_timer", has(minutes=2))),
     ("а теперь отмени его", ("cancel_timers", ANY))],
    [("сделай погромче", ("change_volume", lambda a: a.get("delta", 0) > 0)),
     ("ещё громче", ("change_volume", lambda a: a.get("delta", 0) > 0))],
]


@pytest.mark.parametrize("dialog", DIALOGS, ids=[" / ".join(t for t, _ in d) for d in DIALOGS])
def test_dialog(dialog):
    spy = Spy()
    for text, expected in dialog:
        calls, answer = spy.say(text)
        check(calls, answer, expected)


def test_date():
    from datetime import date

    calls, answer = Spy().say("какое сегодня число")
    if calls:
        check(calls, answer, ("get_date", ANY))
    else:
        assert str(date.today().day) in answer, answer
