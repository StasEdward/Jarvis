"""Long-term memory: a journal of every conversation turn plus notes the user asked to keep.

Everything is stored locally in memory.db (SQLite, git-ignored). Search is hybrid:
- by words: FTS5 with the trigram tokenizer, so a stem finds its Russian forms ("ключ" -> "ключи");
- by meaning: embeddings from a small Ollama model on the CPU ("машина" finds "техосмотр").
The two result lists are merged with reciprocal rank fusion.
The journal holds raw facts (what was said, which tool ran, what Jarvis answered), never an
LLM retelling, so recall cannot return something that did not happen.
"""

from __future__ import annotations

import datetime as dt
import json
import logging
import re
import sqlite3
import threading
import urllib.request
from pathlib import Path

import numpy as np

from .config import PROJECT_ROOT
from .timers import clock_words, count_words

log = logging.getLogger(__name__)

DB_FILE = PROJECT_ROOT / "memory.db"

# Words that carry no meaning for search ("что я делал", "где мои").
STOPWORDS = {
    "что", "где", "когда", "как", "кто", "какой", "какая", "какие", "какое", "мой", "моя", "мои", "мое",
    "мне", "меня", "мы", "вы", "ты", "я", "он", "она", "они", "это", "про", "для", "был", "была", "были",
    "было", "есть", "или", "его", "её", "ее", "уже", "там", "тут", "вчера", "сегодня", "делал", "делали",
    "запомни", "напомни", "помнишь", "скажи", "просил", "говорил", "джарвис",
}

PERIODS = ("today", "yesterday", "week", "month", "all")

# Below this cosine similarity a meaning match is treated as noise. Measured on qwen3-embedding:
# right answers scored 0.37-0.64, unrelated questions up to 0.43, so the scales overlap: meaning
# search adds at most MAX_BY_MEANING candidates and the LLM decides what really fits.
MIN_SIMILARITY = 0.35
MAX_BY_MEANING = 3
RRF_K = 60


class Embedder:
    """Sentence embeddings from Ollama, computed on the CPU so they take no VRAM (~50 ms a query)."""

    QUERY_PREFIX = "Instruct: Найди запись в памяти, отвечающую на вопрос\nQuery: "

    def __init__(self, model: str, url: str = "http://127.0.0.1:11434", keep_alive: str = "2h"):
        self.model = model
        self.url = url
        self.keep_alive = keep_alive

    def embed(self, texts: list[str], query: bool = False) -> np.ndarray:
        if query:
            texts = [self.QUERY_PREFIX + t for t in texts]
        body = {"model": self.model, "input": texts, "keep_alive": self.keep_alive, "options": {"num_gpu": 0}}
        req = urllib.request.Request(self.url + "/api/embed", json.dumps(body).encode("utf-8"),
                                     {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            vectors = np.array(json.load(resp)["embeddings"], np.float32)
        return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def _stems(query: str) -> list[str]:
    """Search terms: word stems without the usual Russian endings, 3+ letters (trigram minimum)."""
    words = re.findall(r"\w+", query.lower().replace("ё", "е"))
    stems = []
    for w in words:
        if w in STOPWORDS or len(w) < 3:
            continue
        if len(w) >= 6:
            w = w[:-2]
        elif len(w) >= 4:
            w = w[:-1]
        stems.append(w)
    return list(dict.fromkeys(stems))


def when_words(ts: float, now: dt.datetime | None = None) -> str:
    """A spoken time reference: "сегодня в девятнадцать часов ровно", "вчера в ...", "пять дней назад"."""
    now = now or dt.datetime.now()
    t = dt.datetime.fromtimestamp(ts)
    days = (now.date() - t.date()).days
    at = clock_words(t)
    if days <= 0:
        return f"сегодня в {at}"
    if days == 1:
        return f"вчера в {at}"
    if days == 2:
        return f"позавчера в {at}"
    return f"{count_words(days, 'день', 'дня', 'дней')} назад"


class Memory:
    def __init__(self, path: Path | str = DB_FILE, journal_days: int = 90, embedder: Embedder | None = None):
        self.path = Path(path)
        self.embedder = embedder
        self._lock = threading.Lock()
        self._embed_wanted = threading.Event()
        self.db = sqlite3.connect(self.path, check_same_thread=False)
        self.db.executescript(
            """
            CREATE TABLE IF NOT EXISTS journal (id INTEGER PRIMARY KEY, ts REAL, said TEXT, tools TEXT, answer TEXT, emb BLOB);
            CREATE TABLE IF NOT EXISTS notes (id INTEGER PRIMARY KEY, ts REAL, text TEXT, emb BLOB);
            CREATE VIRTUAL TABLE IF NOT EXISTS journal_fts USING fts5(said, tools, answer, tokenize='trigram');
            CREATE VIRTUAL TABLE IF NOT EXISTS notes_fts USING fts5(text, tokenize='trigram');
            """
        )
        if journal_days > 0:
            self._purge(journal_days)
        if embedder is not None:
            # Embeds new rows in the background (and old ones if Ollama was down when they were written).
            threading.Thread(target=self._embed_loop, daemon=True, name="memory-embed").start()
            self._embed_wanted.set()

    # -- embeddings ------------------------------------------------------------------------

    def _embed_loop(self) -> None:
        while True:
            self._embed_wanted.wait()
            self._embed_wanted.clear()
            try:
                self.embed_pending()
            except Exception as exc:  # noqa: BLE001 - Ollama may be off; retry on the next write
                log.warning("Could not embed memory entries: %s", exc)

    def embed_pending(self) -> int:
        """Compute missing embeddings; returns how many rows were updated."""
        done = 0
        for table, text_sql in (("notes", "text"), ("journal", "said || ' — ' || answer")):
            with self._lock:
                rows = self.db.execute(f"SELECT id, {text_sql} FROM {table} WHERE emb IS NULL LIMIT 64").fetchall()
            if not rows:
                continue
            vectors = self.embedder.embed([t for _, t in rows])
            with self._lock, self.db:
                self.db.executemany(f"UPDATE {table} SET emb = ? WHERE id = ?",
                                    [(v.tobytes(), i) for (i, _), v in zip(rows, vectors)])
            done += len(rows)
        if done:
            log.info("Embedded %d memory entries", done)
            self._embed_wanted.set()  # there may be more than one batch
        return done

    def _nearest(self, table: str, qvec: np.ndarray, start: float, end: float | None, limit: int) -> list[int]:
        with self._lock:
            rows = self.db.execute(f"SELECT id, emb FROM {table} WHERE emb IS NOT NULL AND ts >= ? AND ts < ?",
                                   (start, end or 1e12)).fetchall()
        if not rows:
            return []
        matrix = np.frombuffer(b"".join(e for _, e in rows), np.float32).reshape(len(rows), -1)
        sims = matrix @ qvec
        order = np.argsort(-sims)[:limit]
        return [rows[i][0] for i in order if sims[i] >= MIN_SIMILARITY]

    # -- writing ------------------------------------------------------------------------

    def log(self, said: str, tools: str, answer: str, ts: float | None = None) -> None:
        """Add one conversation turn to the journal."""
        ts = ts if ts is not None else dt.datetime.now().timestamp()
        with self._lock, self.db:
            cur = self.db.execute("INSERT INTO journal (ts, said, tools, answer) VALUES (?, ?, ?, ?)",
                                  (ts, said, tools, answer))
            self.db.execute("INSERT INTO journal_fts (rowid, said, tools, answer) VALUES (?, ?, ?, ?)",
                            (cur.lastrowid, said.lower(), tools.lower(), answer.lower()))
        self._embed_wanted.set()

    def remember(self, text: str, ts: float | None = None) -> str:
        text = text.strip().rstrip(".")
        if not text:
            return "Что запомнить?"
        ts = ts if ts is not None else dt.datetime.now().timestamp()
        with self._lock, self.db:
            cur = self.db.execute("INSERT INTO notes (ts, text) VALUES (?, ?)", (ts, text))
            self.db.execute("INSERT INTO notes_fts (rowid, text) VALUES (?, ?)", (cur.lastrowid, text.lower()))
        self._embed_wanted.set()
        log.info("Remembered %r", text)
        return "Запомнил."

    def forget(self, query: str) -> str:
        """Delete the notes that match the query."""
        ids = self._find("notes", query, 0.0, None, limit=10, strict=True)
        if not ids:
            return "Такой заметки нет."
        marks = ",".join("?" * len(ids))
        with self._lock, self.db:
            self.db.execute(f"DELETE FROM notes WHERE id IN ({marks})", ids)
            self.db.execute(f"DELETE FROM notes_fts WHERE rowid IN ({marks})", ids)
        log.info("Forgot %d note(s) for %r", len(ids), query)
        return "Забыл." if len(ids) == 1 else f"Забыл {count_words(len(ids), 'заметку', 'заметки', 'заметок', feminine=True)}."

    def _purge(self, days: int) -> None:
        cutoff = (dt.datetime.now() - dt.timedelta(days=days)).timestamp()
        with self._lock, self.db:
            self.db.execute("DELETE FROM journal_fts WHERE rowid IN (SELECT id FROM journal WHERE ts < ?)", (cutoff,))
            self.db.execute("DELETE FROM journal WHERE ts < ?", (cutoff,))

    # -- searching ----------------------------------------------------------------------

    @staticmethod
    def _range(period: str, date: str, now: dt.datetime) -> tuple[float, float | None]:
        if date:
            try:
                day = dt.datetime.strptime(date, "%Y-%m-%d")
                return day.timestamp(), (day + dt.timedelta(days=1)).timestamp()
            except ValueError:
                log.warning("Bad recall date %r", date)
        midnight = now.replace(hour=0, minute=0, second=0, microsecond=0)
        if period == "today":
            return midnight.timestamp(), None
        if period == "yesterday":
            return (midnight - dt.timedelta(days=1)).timestamp(), midnight.timestamp()
        if period == "week":
            return (midnight - dt.timedelta(days=7)).timestamp(), None
        if period == "month":
            return (midnight - dt.timedelta(days=31)).timestamp(), None
        return 0.0, None

    @staticmethod
    def _match_expr(query: str) -> str:
        return " OR ".join(f'"{s}"' for s in _stems(query))

    def _by_words(self, table: str, query: str, start: float, end: float | None, limit: int) -> list[int]:
        expr = self._match_expr(query)
        if not expr:
            return []
        sql = (f"SELECT t.id FROM {table}_fts f JOIN {table} t ON t.id = f.rowid "
               f"WHERE {table}_fts MATCH ? AND t.ts >= ? AND t.ts < ? ORDER BY bm25({table}_fts), t.ts DESC LIMIT ?")
        with self._lock:
            return [i for (i,) in self.db.execute(sql, (expr, start, end or 1e12, limit))]

    def _find(self, table: str, query: str, start: float, end: float | None, limit: int,
              strict: bool = False) -> list[int]:
        """Row ids ranked by words and meaning together (reciprocal rank fusion)."""
        lists = [self._by_words(table, query, start, end, limit * 2)]
        if self.embedder is not None and query.strip():
            try:
                qvec = self.embedder.embed([query], query=True)[0]
                near = self._nearest(table, qvec, start, end, MAX_BY_MEANING)
                if strict:  # forgetting: only clear meaning matches, never "something similar"
                    near = near[:1]
                lists.append(near)
            except Exception as exc:  # noqa: BLE001 - fall back to word search
                log.warning("Meaning search unavailable: %s", exc)
        scores: dict[int, float] = {}
        for ranked in lists:
            for rank, row_id in enumerate(ranked):
                scores[row_id] = scores.get(row_id, 0.0) + 1.0 / (RRF_K + rank)
        return sorted(scores, key=scores.get, reverse=True)[:limit]

    def _rows(self, table: str, ids: list[int]) -> list[tuple]:
        if not ids:
            return []
        cols = "id, ts, text" if table == "notes" else "id, ts, said, tools, answer"
        with self._lock:
            rows = {r[0]: r for r in self.db.execute(
                f"SELECT {cols} FROM {table} WHERE id IN ({','.join('?' * len(ids))})", ids)}
        return [rows[i] for i in ids if i in rows]

    def recall(self, query: str = "", period: str = "all", date: str = "", now: dt.datetime | None = None) -> str:
        """Notes and journal entries for the query and period, as text for the LLM."""
        now = now or dt.datetime.now()
        start, end = self._range(period if period in PERIODS else "all", date, now)
        if query.strip():
            notes = self._rows("notes", self._find("notes", query, start, end, limit=5))
            turns = self._rows("journal", self._find("journal", query, start, end, limit=8))
        else:
            # No search words: everything of the period, the latest turns, oldest first.
            with self._lock:
                notes = self.db.execute("SELECT id, ts, text FROM notes WHERE ts >= ? AND ts < ? ORDER BY ts",
                                        (start, end or 1e12)).fetchall()[-5:]
                turns = self.db.execute(
                    "SELECT id, ts, said, tools, answer FROM journal WHERE ts >= ? AND ts < ? ORDER BY ts DESC LIMIT 15",
                    (start, end or 1e12)).fetchall()[::-1]
        lines = [f"Заметка ({when_words(ts, now)}): {text}" for _, ts, text in notes]
        for _, ts, said, tools, answer in turns:
            action = f" [{tools}]" if tools else ""
            lines.append(f"{when_words(ts, now)}: пользователь сказал «{said}»{action}, ответ: «{answer}»")
        log.info("Recall %r period=%s date=%s: %d note(s), %d turn(s)", query, period, date, len(notes), len(turns))
        if not lines:
            return "В памяти ничего не найдено."
        return "Найдено в памяти:\n" + "\n".join(lines)

    def close(self) -> None:
        self.db.close()
