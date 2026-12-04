"""Russian number wording and the list of phrases Jarvis can say ahead of time.

Pure Python with no dependencies, so the voice cache builder (which runs in the
separate Qwen3-TTS environment) can import this file directly.
"""

from __future__ import annotations

ONES_M = ["ноль", "один", "два", "три", "четыре", "пять", "шесть", "семь", "восемь", "девять"]
ONES_F = ["ноль", "одна", "две", "три", "четыре", "пять", "шесть", "семь", "восемь", "девять"]
TEENS = [
    "десять", "одиннадцать", "двенадцать", "тринадцать", "четырнадцать",
    "пятнадцать", "шестнадцать", "семнадцать", "восемнадцать", "девятнадцать",
]
TENS = ["", "", "двадцать", "тридцать", "сорок", "пятьдесят", "шестьдесят", "семьдесят", "восемьдесят", "девяносто"]

# Fixed replies spoken by the code (keep in sync when adding new ones).
STATIC_PHRASES = [
    "Слушаю.",
    "Готово.",
    "Не расслышал.",
    "Не понял.",
    "Не знаю такой команды.",
    "Не получилось выполнить команду.",
    "Такой команды у меня нет.",
    "Закрываю.",
    "Эта программа сейчас не запущена.",
    "Звук выключен.",
    "Звук включён.",
    "Языковая модель недоступна. Проверь, что Ollama запущена.",
]


def plural(n: int, one: str, few: str, many: str) -> str:
    """Russian plural form: 1 процент, 2 процента, 5 процентов."""
    n = abs(n)
    if n % 10 == 1 and n % 100 != 11:
        return one
    if 2 <= n % 10 <= 4 and not 12 <= n % 100 <= 14:
        return few
    return many


def number_words(n: int, feminine: bool = False) -> str:
    """0..100 as Russian words (masculine by default: "два часа", feminine: "две минуты")."""
    if not 0 <= n <= 100:
        raise ValueError(n)
    ones = ONES_F if feminine else ONES_M
    if n == 100:
        return "сто"
    if n < 10:
        return ones[n]
    if n < 20:
        return TEENS[n - 10]
    tens, rest = divmod(n, 10)
    return TENS[tens] + (f" {ones[rest]}" if rest else "")


def volume_text(percent: int) -> str:
    return f"Громкость {percent} {plural(percent, 'процент', 'процента', 'процентов')}."


def volume_spoken(percent: int) -> str:
    return f"Громкость {number_words(percent)} {plural(percent, 'процент', 'процента', 'процентов')}."


def time_text(hour: int, minute: int) -> str:
    return f"Сейчас {hour}:{minute:02d}."


def time_spoken(hour: int, minute: int) -> str:
    hours = f"{number_words(hour)} {plural(hour, 'час', 'часа', 'часов')}"
    if minute == 0:
        return f"Сейчас {hours} ровно."
    minutes = f"{number_words(minute, feminine=True)} {plural(minute, 'минута', 'минуты', 'минут')}"
    return f"Сейчас {hours} {minutes}."


def cacheable_phrases(command_replies: list[str]) -> dict[str, str]:
    """Map every phrase Jarvis may print to the text the voice should actually read."""
    phrases = {p: p for p in STATIC_PHRASES}
    for reply in command_replies:
        if reply:
            phrases[reply] = reply
    for percent in range(101):
        phrases[volume_text(percent)] = volume_spoken(percent)
    for hour in range(24):
        for minute in range(60):
            phrases[time_text(hour, minute)] = time_spoken(hour, minute)
    return phrases
