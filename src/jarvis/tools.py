"""Whitelisted actions the LLM may call.

Every tool is a plain Python function with a JSON schema. There is deliberately
no tool that runs arbitrary shell commands, deletes files or shuts the PC down.
"""

from __future__ import annotations

import datetime as dt
import logging
from dataclasses import dataclass
from typing import Any, Callable

from .commands import CommandRegistry, execute
from .desktop import window
from .media import play_music
from .web import open_website, search_in_browser, web_search
from .phrases import time_text, volume_text

log = logging.getLogger(__name__)

MONTHS = [
    "января", "февраля", "марта", "апреля", "мая", "июня",
    "июля", "августа", "сентября", "октября", "ноября", "декабря",
]
WEEKDAYS = ["понедельник", "вторник", "среда", "четверг", "пятница", "суббота", "воскресенье"]


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict[str, Any]
    func: Callable[..., str]
    # The result is data for the LLM to answer from, not a ready phrase to speak.
    answer_from_result: bool = False
    # The result comes from the internet: never kept in the chat history, where it could steer later tool calls.
    untrusted: bool = False
    # Said before a slow tool runs, so the user is not left in silence.
    notice: str = ""

    def schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


# --- System volume (Windows Core Audio via pycaw) ---------------------------

def _speakers():
    from pycaw.pycaw import AudioUtilities

    return AudioUtilities.GetSpeakers()


def set_volume(percent: int) -> str:
    percent = max(0, min(100, int(percent)))
    dev = _speakers()
    dev.EndpointVolume.SetMute(0, None)
    dev.volume_percent = percent
    return volume_text(percent)


def change_volume(delta: int) -> str:
    dev = _speakers()
    current = round(dev.volume_percent)
    return set_volume(current + int(delta))


def mute(on: bool = True) -> str:
    _speakers().EndpointVolume.SetMute(1 if on else 0, None)
    return "Звук выключен." if on else "Звук включён."


# --- Closing applications -------------------------------------------------------

def close_process(process: str) -> bool:
    """Ask the application to close (like clicking X), so it can offer to save work.

    taskkill without /F sends WM_CLOSE; nothing is force-killed.
    """
    import subprocess

    result = subprocess.run(
        ["taskkill", "/IM", process],
        capture_output=True,
        text=True,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    log.info("taskkill /IM %s -> %s %s", process, result.returncode, result.stdout.strip() or result.stderr.strip())
    return result.returncode == 0


# --- Media keys ---------------------------------------------------------------

def media(action: str) -> str:
    from .media import control

    return control(action)


# --- Time and date --------------------------------------------------------------

def get_time() -> str:
    now = dt.datetime.now()
    return time_text(now.hour, now.minute)


def get_date() -> str:
    now = dt.datetime.now()
    return f"Сегодня {WEEKDAYS[now.weekday()]}, {now.day} {MONTHS[now.month - 1]} {now.year} года."


# --- Registry -------------------------------------------------------------------

def build_tools(registry: CommandRegistry, timers=None, weather=None, music_app: str = "",
                memory=None) -> dict[str, Tool]:
    """Create the tool set; configured commands are exposed through run_command."""
    names = [c.name for c in registry.commands]
    described = "; ".join(f"{c.name}: {c.phrases[0]}" for c in registry.commands)
    by_name = {c.name: c for c in registry.commands}

    def run_command(name: str) -> str:
        cmd = by_name[name]
        return execute(cmd) or "Готово."

    closable = {c.name: c.process for c in registry.commands if c.process}

    def close_app(name: str) -> str:
        if close_process(closable[name]):
            return "Закрываю."
        return "Эта программа сейчас не запущена."

    tools = [
        Tool(
            "close_app",
            "Close (politely, like clicking X) one of these applications: " + ", ".join(closable),
            {"type": "object", "properties": {"name": {"type": "string", "enum": list(closable)}},
             "required": ["name"]},
            close_app,
        ),
        Tool(
            "run_command",
            f"Run one of the user's configured commands. Available: {described}",
            {"type": "object", "properties": {"name": {"type": "string", "enum": names}},
             "required": ["name"]},
            run_command,
        ),
        Tool(
            "set_volume",
            "Set the system volume to an absolute level in percent (0-100).",
            {"type": "object", "properties": {"percent": {"type": "integer", "minimum": 0, "maximum": 100}},
             "required": ["percent"]},
            set_volume,
        ),
        Tool(
            "change_volume",
            "Make the system louder (positive delta) or quieter (negative delta), in percent points. "
            "Use 10 for a plain 'louder' and -10 for 'quieter'.",
            {"type": "object", "properties": {"delta": {"type": "integer", "minimum": -100, "maximum": 100}},
             "required": ["delta"]},
            change_volume,
        ),
        Tool(
            "mute",
            "Mute (on=true) or unmute (on=false) the system sound. 'Включи звук' means unmute.",
            {"type": "object", "properties": {"on": {"type": "boolean"}}, "required": ["on"]},
            mute,
        ),
        Tool(
            "media",
            "Control the current media player: play, pause, next or previous track, "
            "or tell what is playing now (now_playing).",
            {"type": "object", "properties": {"action": {"type": "string",
             "enum": ["play", "pause", "play_pause", "next", "previous", "now_playing"]}},
             "required": ["action"]},
            media,
        ),
        Tool(
            "play_music",
            "Turn music on: resume the current player, or start the music app if nothing is open.",
            {"type": "object", "properties": {}},
            lambda: play_music(music_app),
        ),
        Tool(
            "open_website",
            "Open a website in the browser by its name or address (YouTube, Википедия, почта, ynet.co.il ...).",
            {"type": "object", "properties": {"site": {"type": "string", "description": "site name or address"}},
             "required": ["site"]},
            open_website,
        ),
        Tool(
            "search_in_browser",
            "Open a Google search page in the browser, when the user wants to SEE results (найди в гугле, покажи в браузере).",
            {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]},
            search_in_browser,
        ),
        Tool(
            "web_search",
            "Search the internet and answer by voice: facts, news, prices, exchange rates, sports results, "
            "people, anything recent or that you do not know for sure.",
            {"type": "object", "properties": {"query": {"type": "string", "description": "search query in Russian"}},
             "required": ["query"]},
            web_search,
            answer_from_result=True,
            untrusted=True,
            notice="Сейчас поищу.",
        ),
        Tool("get_time", "Get the current local time.", {"type": "object", "properties": {}}, get_time),
        Tool("get_date", "Get today's date and weekday.", {"type": "object", "properties": {}}, get_date),
        Tool(
            "window",
            "Control program windows. minimize, maximize, restore, close: the active window, no name needed. "
            "switch: bring an already open program to the front by name (e.g. Telegram, Chrome). "
            "show_desktop: minimize everything.",
            {"type": "object", "properties": {
                "action": {"type": "string", "enum": ["minimize", "maximize", "restore", "close", "switch", "show_desktop"]},
                "name": {"type": "string", "description": "part of the window title, for switch"}},
             "required": ["action"]},
            window,
        ),
    ]
    if timers is not None:
        tools += [
            Tool(
                "set_timer",
                "Start a countdown timer. Jarvis says when it is over.",
                {"type": "object", "properties": {
                    "hours": {"type": "integer", "minimum": 0},
                    "minutes": {"type": "integer", "minimum": 0},
                    "seconds": {"type": "integer", "minimum": 0}}},
                timers.set_timer,
            ),
            Tool(
                "set_reminder",
                "Remind the user about something later: either in N minutes or at a clock time HH:MM (24h).",
                {"type": "object", "properties": {
                    "text": {"type": "string", "description": "what to remind about, in Russian"},
                    "in_minutes": {"type": "integer", "minimum": 1},
                    "at": {"type": "string", "description": "clock time HH:MM, 24-hour"}},
                 "required": ["text"]},
                timers.set_reminder,
            ),
            Tool("list_timers", "Tell which timers and reminders are active.",
                 {"type": "object", "properties": {}}, timers.list_alarms),
            Tool("cancel_timers", "Cancel all timers and reminders.",
                 {"type": "object", "properties": {}}, timers.cancel),
        ]
    if weather is not None:
        tools.append(Tool(
            "get_weather",
            "Weather now and today's forecast, or tomorrow's forecast. City is optional (default: the user's city).",
            {"type": "object", "properties": {
                "city": {"type": "string", "description": "city name, e.g. Москва"},
                "day": {"type": "string", "enum": ["today", "tomorrow"]}}},
            weather.get_weather,
        ))
    if memory is not None:
        tools += [
            Tool(
                "remember",
                "Save a note when the user explicitly asks to remember something (запомни ...).",
                {"type": "object", "properties": {
                    "text": {"type": "string", "description": "the fact to keep, in Russian, understandable on its own"}},
                 "required": ["text"]},
                memory.remember,
            ),
            Tool(
                "recall",
                "Search memory: the user's notes and the journal of all past conversations and actions. "
                "Use for questions about the past: what the user asked to remember, where something is, "
                "what we did or talked about, when something was done.",
                {"type": "object", "properties": {
                    "query": {"type": "string", "description": "key words in Russian; empty to list a whole period"},
                    "period": {"type": "string", "enum": ["today", "yesterday", "week", "month", "all"]},
                    "date": {"type": "string", "description": "a specific day YYYY-MM-DD, instead of period"}}},
                memory.recall,
                answer_from_result=True,
            ),
            Tool(
                "forget",
                "Delete the user's notes about something (забудь ...).",
                {"type": "object", "properties": {"query": {"type": "string", "description": "what to forget, key words"}},
                 "required": ["query"]},
                memory.forget,
            ),
        ]
    if not closable:
        tools = [t for t in tools if t.name != "close_app"]
    if not names:
        tools = [t for t in tools if t.name != "run_command"]
    return {t.name: t for t in tools}


def call_tool(tools: dict[str, Tool], name: str, arguments: dict[str, Any] | None) -> str:
    tool = tools.get(name)
    if tool is None:
        log.warning("LLM asked for unknown tool %r", name)
        return "Такой команды у меня нет."
    log.info("Tool call: %s(%s)", name, arguments or {})
    return tool.func(**(arguments or {}))
