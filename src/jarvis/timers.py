"""Timers and reminders, kept in timers.json so reminders survive a restart."""

from __future__ import annotations

import datetime as dt
import json
import logging
import threading
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

from .config import PROJECT_ROOT
from .phrases import number_words, plural

log = logging.getLogger(__name__)

STORE = PROJECT_ROOT / "timers.json"


@dataclass
class Alarm:
    id: str
    due: str  # ISO local time
    kind: str  # "timer" | "reminder"
    text: str  # what to say when it fires


def count_words(n: int, one: str, few: str, many: str, feminine: bool = False) -> str:
    """"пять минут", "одна минута"; digits above 100 (the TTS reads them fine)."""
    number = number_words(n, feminine) if 0 <= n <= 100 else str(n)
    return f"{number} {plural(n, one, few, many)}"


def duration_words(total_seconds: int) -> str:
    h, rest = divmod(total_seconds, 3600)
    m, s = divmod(rest, 60)
    parts = []
    if h:
        parts.append(count_words(h, "час", "часа", "часов"))
    if m:
        parts.append(count_words(m, "минута", "минуты", "минут", feminine=True))
    if s:
        parts.append(count_words(s, "секунда", "секунды", "секунд", feminine=True))
    return " ".join(parts) or "ноль секунд"


def accusative(phrase: str) -> str:
    """"одна минута" -> "одну минуту" (after "на" / "через")."""
    return phrase.replace("одна минута", "одну минуту").replace("одна секунда", "одну секунду")


def clock_words(when: dt.datetime) -> str:
    """19:05 -> "девятнадцать часов пять минут" (digits like 19:00 are read badly by the TTS)."""
    hours = count_words(when.hour, "час", "часа", "часов")
    if when.minute == 0:
        return f"{hours} ровно"
    return f"{hours} {count_words(when.minute, 'минута', 'минуты', 'минут', feminine=True)}"


class TimerManager:
    """Fires `on_fire(text)` from a background thread when a timer or reminder is due."""

    def __init__(self, on_fire: Callable[[str], None], store: Path = STORE):
        self.on_fire = on_fire
        self.store = store
        self._lock = threading.Lock()
        self._alarms: dict[str, Alarm] = {}
        self._threads: dict[str, threading.Timer] = {}
        self._load()

    # --- persistence ---------------------------------------------------------------

    def _load(self) -> None:
        if not self.store.exists():
            return
        try:
            items = json.loads(self.store.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            log.warning("Cannot read %s: %s", self.store, exc)
            return
        now = dt.datetime.now()
        for item in items:
            alarm = Alarm(**item)
            due = dt.datetime.fromisoformat(alarm.due)
            if due < now - dt.timedelta(hours=12):
                continue  # long overdue: drop silently
            self._schedule(alarm)
        log.info("Timers: %d restored", len(self._alarms))

    def _save(self) -> None:
        data = [asdict(a) for a in sorted(self._alarms.values(), key=lambda a: a.due)]
        self.store.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")

    # --- scheduling ------------------------------------------------------------------

    def _schedule(self, alarm: Alarm) -> None:
        delay = max(0.0, (dt.datetime.fromisoformat(alarm.due) - dt.datetime.now()).total_seconds())
        thread = threading.Timer(delay, self._fire, args=(alarm.id,))
        thread.daemon = True
        self._alarms[alarm.id] = alarm
        self._threads[alarm.id] = thread
        thread.start()

    def _fire(self, alarm_id: str) -> None:
        with self._lock:
            alarm = self._alarms.pop(alarm_id, None)
            self._threads.pop(alarm_id, None)
            self._save()
        if alarm is None:
            return
        log.info("%s fired: %s", alarm.kind, alarm.text)
        try:
            self.on_fire(alarm.text)
        except Exception:  # noqa: BLE001 - never kill the timer thread silently
            log.exception("Speaking the %s failed", alarm.kind)

    def add(self, due: dt.datetime, kind: str, text: str) -> Alarm:
        alarm = Alarm(uuid.uuid4().hex[:8], due.isoformat(timespec="seconds"), kind, text)
        with self._lock:
            self._schedule(alarm)
            self._save()
        log.info("%s set for %s: %s", kind, alarm.due, text)
        return alarm

    def pending(self) -> list[Alarm]:
        with self._lock:
            return sorted(self._alarms.values(), key=lambda a: a.due)

    def cancel_all(self) -> int:
        with self._lock:
            for thread in self._threads.values():
                thread.cancel()
            count = len(self._alarms)
            self._alarms.clear()
            self._threads.clear()
            self._save()
        return count

    # --- tool functions (return text to speak) ---------------------------------------

    def set_timer(self, minutes: int = 0, seconds: int = 0, hours: int = 0) -> str:
        total = int(hours) * 3600 + int(minutes) * 60 + int(seconds)
        if total <= 0:
            return "Не понял, на сколько поставить таймер."
        if total > 24 * 3600:
            return "Таймер можно поставить максимум на сутки."
        span = accusative(duration_words(total))
        self.add(dt.datetime.now() + dt.timedelta(seconds=total), "timer", f"Сэр, таймер на {span} истёк.")
        return f"Таймер на {span} поставлен."

    def set_reminder(self, text: str, in_minutes: int = 0, at: str = "") -> str:
        text = text.strip().rstrip(".")
        if not text:
            return "Не понял, о чём напомнить."
        now = dt.datetime.now()
        if at:
            try:
                hour, minute = (int(x) for x in at.strip().split(":"))
                due = now.replace(hour=hour, minute=minute, second=0, microsecond=0)
            except ValueError:
                return "Не понял время напоминания."
            if due <= now:
                due += dt.timedelta(days=1)
            when = f"в {clock_words(due)}" + (" завтра" if due.date() > now.date() else "")
        elif int(in_minutes) > 0:
            due = now + dt.timedelta(minutes=int(in_minutes))
            when = "через " + accusative(duration_words(int(in_minutes) * 60))
        else:
            return "Не понял, когда напомнить."
        self.add(due, "reminder", f"Сэр, напоминаю: {text}.")
        return f"Хорошо, напомню {when}."

    def list_alarms(self) -> str:
        items = self.pending()
        if not items:
            return "Активных таймеров и напоминаний нет."
        now = dt.datetime.now()
        parts = []
        for a in items[:5]:
            due = dt.datetime.fromisoformat(a.due)
            seconds = max(0, int((due - now).total_seconds()))
            # Round up to whole minutes; show seconds only for the last minute.
            left = accusative(duration_words(seconds if seconds < 60 else -(-seconds // 60) * 60))
            what = "таймер" if a.kind == "timer" else "напоминание: " + a.text.split(": ", 1)[-1].rstrip(".")
            parts.append(f"{what}, через {left}")
        return "Активно: " + "; ".join(parts) + "."

    def cancel(self) -> str:
        count = self.cancel_all()
        if not count:
            return "Отменять нечего."
        return "Всё отменил."
