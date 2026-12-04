"""Weather from Open-Meteo (free, no API key). Needs internet; everything else in Jarvis is offline."""

from __future__ import annotations

import json
import logging
import urllib.parse
import urllib.request

from .phrases import number_words, plural

log = logging.getLogger(__name__)

GEOCODE_URL = "https://geocoding-api.open-meteo.com/v1/search"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"

# WMO weather codes -> short Russian description.
CODES = {
    0: "ясно", 1: "в основном ясно", 2: "переменная облачность", 3: "пасмурно",
    45: "туман", 48: "туман с изморосью",
    51: "лёгкая морось", 53: "морось", 55: "сильная морось", 56: "ледяная морось", 57: "ледяная морось",
    61: "небольшой дождь", 63: "дождь", 65: "сильный дождь", 66: "ледяной дождь", 67: "ледяной дождь",
    71: "небольшой снег", 73: "снег", 75: "сильный снег", 77: "снежная крупа",
    80: "ливни", 81: "ливни", 82: "сильные ливни", 85: "снегопад", 86: "сильный снегопад",
    95: "гроза", 96: "гроза с градом", 99: "гроза с сильным градом",
}


def _get(url: str, params: dict) -> dict:
    with urllib.request.urlopen(f"{url}?{urllib.parse.urlencode(params)}", timeout=8) as resp:
        return json.load(resp)


def degrees(t: float) -> str:
    """-3.6 -> "минус четыре градуса"."""
    n = round(t)
    sign = "минус " if n < 0 else ("плюс " if n > 0 else "")
    value = number_words(abs(n)) if abs(n) <= 100 else str(abs(n))
    return f"{sign}{value} {plural(abs(n), 'градус', 'градуса', 'градусов')}"


class Weather:
    def __init__(self, default_city: str = ""):
        self.default_city = default_city
        self._places: dict[str, tuple[float, float, str]] = {}

    def _place(self, city: str) -> tuple[float, float, str] | None:
        key = city.strip().lower()
        if key not in self._places:
            data = _get(GEOCODE_URL, {"name": city, "count": 1, "language": "ru", "format": "json"})
            results = data.get("results") or []
            if not results:
                return None
            r = results[0]
            self._places[key] = (r["latitude"], r["longitude"], r.get("name", city))
        return self._places[key]

    def get_weather(self, city: str = "", day: str = "today") -> str:
        city = (city or self.default_city).strip()
        if not city:
            return "Не знаю, для какого города. Назовите город или укажите его в настройках."
        try:
            place = self._place(city)
            if place is None:
                return f"Не нашёл город {city}."
            lat, lon, name = place
            data = _get(FORECAST_URL, {
                "latitude": lat, "longitude": lon, "timezone": "auto", "forecast_days": 2,
                "current": "temperature_2m,weather_code",
                "daily": "temperature_2m_max,temperature_2m_min,precipitation_probability_max,weather_code",
            })
        except OSError as exc:
            log.warning("Weather request failed: %s", exc)
            return "Не могу узнать погоду: нет связи с интернетом."
        daily = data["daily"]
        i = 1 if day == "tomorrow" else 0
        low, high = daily["temperature_2m_min"][i], daily["temperature_2m_max"][i]
        rain = daily["precipitation_probability_max"][i] or 0
        sky = CODES.get(daily["weather_code"][i], "")
        rain_text = f"вероятность осадков {number_words(rain)} {plural(rain, 'процент', 'процента', 'процентов')}" if rain >= 20 else "без осадков"
        if i == 0:
            cur = data["current"]
            now_sky = CODES.get(cur["weather_code"], "")
            return (f"Сейчас в городе {name} {degrees(cur['temperature_2m'])}, {now_sky}. "
                    f"Днём от {degrees(low)} до {degrees(high)}, {rain_text}.")
        return f"Завтра в городе {name} от {degrees(low)} до {degrees(high)}, {sky}, {rain_text}."
