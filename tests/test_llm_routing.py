"""LLM routing regression suite: spoken phrases -> the tool (and arguments) the model must call.

Tools are replaced by spies, so nothing really happens on the PC. Needs Ollama with the
configured model; skipped when it is not reachable. The model is not deterministic, so a
single failure is a hint to look, repeated failures are a regression.

    uv run pytest -m llm -v
"""

from __future__ import annotations

import datetime as dt
import json
import tempfile
import urllib.request
from pathlib import Path
from types import SimpleNamespace

import pytest

from jarvis import rule_match
from jarvis.commands import CommandRegistry
from jarvis.config import load_config
from jarvis.llm import LocalAgent
from jarvis.memory import Embedder, Memory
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

    def __init__(self, memory: Memory | None = None, real: tuple[str, ...] = ()):
        """`real`: tools that keep their real function (only safe ones, like memory)."""
        dummy = SimpleNamespace(set_timer=None, set_reminder=None, list_alarms=None, cancel=None)
        if memory is None:
            memory = Memory(Path(tempfile.mkdtemp()) / "memory.db", journal_days=0)
        tools = build_tools(REGISTRY, timers=dummy, weather=SimpleNamespace(get_weather=None), music_app="",
                            memory=memory)
        self.calls: list[tuple[str, dict]] = []
        for tool in tools.values():
            tool.func = self._recorder(tool.name, tool.func if tool.name in real else None)
        self.agent = LocalAgent(CFG.llm, tools, memory)

    def _recorder(self, name, real=None):
        def record(**kwargs):
            self.calls.append((name, kwargs))
            return real(**kwargs) if real else "Готово."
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
    # Internet
    ("какой сейчас курс доллара к шекелю", ("web_search", lambda a: "доллар" in a.get("query", "").lower())),
    ("кто выиграл последний чемпионат мира по футболу", ("web_search", ANY)),
    ("найди в интернете рецепт борща", (("web_search", "search_in_browser"), lambda a: "борщ" in a.get("query", "").lower())),
    ("найди в гугле котиков", ("search_in_browser", lambda a: "кот" in a.get("query", "").lower())),
    ("открой википедию", ("open_website", lambda a: "вики" in a.get("site", "").lower())),
    ("открой сайт ynet", ("open_website", lambda a: "ynet" in a.get("site", "").lower())),
    # Memory
    ("запомни что ключи от гаража лежат в верхнем ящике",
     ("remember", lambda a: "ящик" in a.get("text", "").lower())),
    ("где ключи от гаража", ("recall", lambda a: "ключ" in a.get("query", "").lower())),
    ("что мы делали вчера", ("recall", lambda a: a.get("period") == "yesterday" or a.get("date"))),
    ("какую музыку я сегодня слушал", ("recall", ANY)),
    ("что я просил тебя запомнить", ("recall", ANY)),
    ("забудь про ключи", ("forget", lambda a: "ключ" in a.get("query", "").lower())),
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


def _memory(tmp_path):
    embedder = Embedder(CFG.memory_embed_model, CFG.llm.url) if CFG.memory_embed_model else None
    return Memory(tmp_path / "memory.db", journal_days=0, embedder=embedder)


def test_remember_then_recall(tmp_path):
    memory = _memory(tmp_path)
    calls, answer = Spy(memory, real=("remember", "recall")).say("запомни, что паспорт лежит в синей папке в шкафу")
    assert calls and calls[0][0] == "remember", (calls, answer)
    while memory.embed_pending():
        pass
    # A new conversation: the answer can only come from memory, not from the chat history.
    calls, answer = Spy(memory, real=("remember", "recall")).say("где мой паспорт")
    assert calls and calls[0][0] == "recall", (calls, answer)
    assert "син" in answer.lower() and "папк" in answer.lower(), answer


def test_what_did_we_do_yesterday(tmp_path):
    memory = _memory(tmp_path)
    yesterday = (dt.datetime.now() - dt.timedelta(days=1)).replace(hour=19, minute=0)
    memory.log("поставь таймер на десять минут", "set_timer(minutes=10)", "Таймер на десять минут.",
               ts=yesterday.timestamp())
    memory.log("включи музыку", "play_music()", "Включаю музыку.", ts=yesterday.replace(hour=20).timestamp())
    calls, answer = Spy(memory, real=("recall",)).say("что мы делали вчера")
    assert calls and calls[0][0] == "recall", (calls, answer)
    assert "таймер" in answer.lower() and "музык" in answer.lower(), answer


def test_nothing_in_memory(tmp_path):
    calls, answer = Spy(_memory(tmp_path), real=("recall",)).say("где мой паспорт")
    assert calls and calls[0][0] == "recall", (calls, answer)
    assert any(w in answer.lower() for w in ("не нашёл", "не нашел", "нет", "не найден", "ничего", "не помню")), answer


def test_handle_text_writes_journal(tmp_path):
    from jarvis import handle_text

    memory = _memory(tmp_path)
    spy = Spy(memory)
    tts = SimpleNamespace(said=[], say=lambda t: tts.said.append(t))
    handle_text("сделай погромче", REGISTRY, tts, spy.agent)  # LLM tool (a spy, nothing changes)
    handle_text("где мой паспорт", REGISTRY, tts, spy.agent)  # memory question: not journaled
    out = memory.recall(period="today")
    assert "погромче" in out and "change_volume" in out, out
    assert "паспорт" not in out, out


def test_web_answer(monkeypatch):
    # Real LLM, fake search results; the answer must come from them, and the web text must not stay in history.
    fake = "Результаты поиска в интернете:\nКурс доллара (bank.example): Сегодня 1 доллар США = 3,42 шекеля."
    spy = Spy(real=("web_search",))
    spy.agent.tools["web_search"].func = lambda query: (spy.calls.append(("web_search", {"query": query})), fake)[1]
    calls, answer = spy.say("какой курс доллара к шекелю")
    assert calls and calls[0][0] == "web_search", (calls, answer)
    assert "три" in answer.lower() or "3" in answer, answer
    assert all("3,42" not in str(m.get("content", "")) for m in spy.agent.history if m["role"] == "tool")


def test_web_search_live():
    from jarvis.web import web_search

    out = web_search("столица Франции")
    assert "Париж" in out, out[:500]
