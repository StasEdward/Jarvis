"""Rule-based command matching and execution.

Only actions declared in config.yaml can run. There is deliberately no
"run arbitrary shell command" action.
"""

from __future__ import annotations

import logging
import os
import re
import subprocess
import webbrowser
from dataclasses import dataclass, field
from typing import Any

from rapidfuzz import fuzz

log = logging.getLogger(__name__)

ACTION_TYPES = {"launch", "open", "url", "say"}


def normalize(text: str) -> str:
    text = text.lower().replace("ё", "е")
    text = re.sub(r"[^\w\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def strip_wake_phrase(text: str, phrase: str) -> str:
    """Remove the wake phrase if the user repeated it at the start ("Джарвис, ...")."""
    words = text.split()
    target = normalize(phrase)
    while words and fuzz.ratio(normalize(words[0]), target) >= 80:
        words = words[1:]
    return " ".join(words).strip(" ,.!?")


def phrase_score(phrase_tokens: list[str], query_tokens: list[str]) -> float:
    """Score how well every word of the phrase is present in the query.

    Each phrase word is fuzzily matched to its closest query word, and the
    weakest word decides the score. Extra query words ("please", "Jarvis")
    do not hurt, but a wrong verb ("close" vs "open") does.
    """
    if not phrase_tokens or not query_tokens:
        return 0.0
    return min(max(fuzz.ratio(p, q) for q in query_tokens) for p in phrase_tokens)


@dataclass
class Command:
    name: str
    phrases: list[str]
    action: dict[str, Any]
    reply: str = ""
    # Windows process name used by the close_app tool (e.g. "Notepad.exe").
    process: str = ""
    _normalized: list[str] = field(default_factory=list, repr=False)

    def __post_init__(self):
        self._normalized = [normalize(p) for p in self.phrases]
        kind = self.action.get("type")
        if kind not in ACTION_TYPES:
            raise ValueError(f"Command {self.name!r}: unknown action type {kind!r}")


@dataclass
class Match:
    command: Command
    score: float
    phrase: str


class CommandRegistry:
    def __init__(self, raw_commands: list[dict[str, Any]], threshold: int = 80):
        self.threshold = threshold
        self.commands = [
            Command(
                name=c["name"],
                phrases=list(c["phrases"]),
                action=dict(c["action"]),
                reply=c.get("reply", ""),
                process=c.get("process", ""),
            )
            for c in raw_commands
        ]
        log.info("Loaded %d commands", len(self.commands))

    def match(self, text: str) -> Match | None:
        query = normalize(text)
        if not query:
            return None
        query_tokens = query.split()
        best: Match | None = None
        best_key = (-1.0, 0)
        for cmd in self.commands:
            for phrase in cmd._normalized:
                score = phrase_score(phrase.split(), query_tokens)
                # Prefer the higher score, then the longer (more specific) phrase.
                key = (score, len(phrase))
                if key > best_key:
                    best, best_key = Match(cmd, score, phrase), key
        if best and best.score >= self.threshold:
            log.info("Matched %r (score %.0f, phrase %r)", best.command.name, best.score, best.phrase)
            return best
        if best:
            log.info("No match above threshold (best %r, score %.0f)", best.command.name, best.score)
        return None


def execute(cmd: Command) -> str:
    """Run the command's action. Returns the text to speak back."""
    action = cmd.action
    kind = action["type"]
    if kind == "launch":
        path = os.path.expandvars(action["path"])
        args = [str(a) for a in action.get("args", [])]
        subprocess.Popen([path, *args], close_fds=True)
    elif kind == "open":
        os.startfile(os.path.expandvars(action["target"]))  # type: ignore[attr-defined]
    elif kind == "url":
        webbrowser.open(action["url"])
    elif kind == "say":
        pass
    return cmd.reply or action.get("text", "")
