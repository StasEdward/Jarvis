"""Rule layer: which phrases run a configured command directly, without the LLM."""

import pytest

from jarvis import rule_match
from jarvis.commands import CommandRegistry, strip_wake_phrase
from jarvis.config import load_config

CFG = load_config()
REGISTRY = CommandRegistry(CFG.commands, CFG.match_threshold)

CASES = [
    ("открой блокнот", "notepad"),
    ("запусти калькулятор", "calculator"),
    ("покажи загрузки", "explorer"),
    ("открой браузер", "browser"),
    ("открой ютуб", "youtube"),
    ("привет", "hello"),
    ("ты тут", "hello"),
    # Must go to the LLM, not to a similar-looking rule.
    ("закрой блокнот", None),
    ("расскажи анекдот", None),
    ("включи музыку", None),
    ("какая погода завтра", None),
    ("открой блокнот и поставь громкость на тридцать процентов", None),
]


@pytest.mark.parametrize("text, expected", CASES)
def test_rule_match(text, expected):
    match = rule_match(text, REGISTRY, has_agent=True)
    assert (match.command.name if match else None) == expected


@pytest.mark.parametrize("raw, text", [
    ("Джарвис, который час?", "который час"),
    ("Джарвис", ""),
    ("джарвис джарвис открой блокнот", "открой блокнот"),
    ("Открой блокнот.", "Открой блокнот"),
])
def test_strip_wake_phrase(raw, text):
    assert strip_wake_phrase(raw, "Джарвис") == text
