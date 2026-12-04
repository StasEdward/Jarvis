"""Memory: notes and the journal, search by words, by period and (with Ollama) by meaning."""

import datetime as dt
import json
import urllib.request

import pytest

from jarvis.config import load_config
from jarvis.memory import Embedder, Memory, when_words

CFG = load_config()
NOW = dt.datetime(2026, 12, 4, 17, 0)
TODAY = NOW.replace(hour=10).timestamp()
YESTERDAY = (NOW - dt.timedelta(days=1)).replace(hour=19).timestamp()


def _embedder_ready() -> bool:
    try:
        with urllib.request.urlopen(CFG.llm.url + "/api/tags", timeout=2) as r:
            names = [m["name"] for m in json.load(r).get("models", [])]
        return CFG.memory_embed_model in names
    except Exception:  # noqa: BLE001
        return False


@pytest.fixture
def mem(tmp_path):
    m = Memory(tmp_path / "m.db", journal_days=0)
    yield m
    m.close()


def test_note_found_by_word_form(mem):
    mem.remember("ключи от гаража лежат в верхнем ящике", ts=TODAY)
    mem.remember("пароль от вайфая на наклейке под роутером", ts=TODAY)
    out = mem.recall("где мои ключи", now=NOW)
    assert "ящике" in out and "роутер" not in out


def test_journal_by_period(mem):
    mem.log("поставь таймер на пять минут", "set_timer(minutes=5)", "Таймер на пять минут.", ts=YESTERDAY)
    mem.log("какая погода", "get_weather()", "Сейчас плюс шестнадцать.", ts=TODAY)
    yesterday = mem.recall(period="yesterday", now=NOW)
    assert "таймер" in yesterday and "погода" not in yesterday
    assert "вчера в девятнадцать часов" in yesterday
    today = mem.recall("погода", period="today", now=NOW)
    assert "плюс шестнадцать" in today and "таймер" not in today


def test_specific_date(mem):
    mem.log("открой калькулятор", "command calculator", "Открываю калькулятор.", ts=YESTERDAY)
    day = dt.datetime.fromtimestamp(YESTERDAY).strftime("%Y-%m-%d")
    assert "калькулятор" in mem.recall(date=day, now=NOW)
    assert "ничего не найдено" in mem.recall(date="2020-01-01", now=NOW)


def test_forget(mem):
    mem.remember("ключи в верхнем ящике", ts=TODAY)
    mem.remember("день рождения мамы двенадцатого марта", ts=TODAY)
    assert mem.forget("ключи") == "Забыл."
    out = mem.recall("ключи", now=NOW)
    assert "ящике" not in out
    assert "марта" in mem.recall("день рождения", now=NOW)
    assert mem.forget("ключи") == "Такой заметки нет."


def test_old_journal_is_purged(tmp_path):
    m = Memory(tmp_path / "m.db", journal_days=0)
    m.log("старое", "", "старый ответ", ts=(dt.datetime.now() - dt.timedelta(days=100)).timestamp())
    m.log("новое", "", "новый ответ")
    m.close()
    m = Memory(tmp_path / "m.db", journal_days=90)
    out = m.recall(period="all")
    m.close()
    assert "новое" in out and "старое" not in out


def test_when_words():
    assert when_words(NOW.replace(hour=9, minute=0).timestamp(), NOW) == "сегодня в девять часов ровно"
    assert when_words((NOW - dt.timedelta(days=5)).timestamp(), NOW) == "пять дней назад"


@pytest.mark.llm
@pytest.mark.skipif(not _embedder_ready(), reason=f"Ollama with {CFG.memory_embed_model} is not running")
def test_search_by_meaning(tmp_path):
    m = Memory(tmp_path / "m.db", journal_days=0, embedder=Embedder(CFG.memory_embed_model, CFG.llm.url))
    for text in ["записался на техосмотр в пятницу", "ключи от гаража в верхнем ящике",
                 "Серёжа должен мне двести шекелей", "лекарство для кота давать два раза в день"]:
        m.remember(text, ts=TODAY)
    m.log("включи музыку", "play_music()", "Включаю музыку.", ts=YESTERDAY)
    while m.embed_pending():
        pass
    assert "техосмотр" in m.recall("что там с машиной", now=NOW)
    assert "Серёжа" in m.recall("кто мне должен денег", now=NOW)
    assert "музык" in m.recall("какие песни я слушал", now=NOW)
    assert "ничего не найдено" in m.recall("какая столица Франции", now=NOW)
    m.close()
