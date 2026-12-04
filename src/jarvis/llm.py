"""Local LLM (Ollama) that turns free-form requests into whitelisted tool calls."""

from __future__ import annotations

import json
import logging
import re
import threading
import time
from datetime import datetime
import urllib.error
import urllib.request
from typing import Any

from .config import LlmConfig
from .tools import Tool, call_tool

log = logging.getLogger(__name__)

SYSTEM_PROMPT = (
    "Ты Джарвис, голосовой помощник на компьютере пользователя под Windows. "
    "Тебе пишут распознанную речь, в ней бывают ошибки распознавания. "
    "Если просьбу можно выполнить инструментом, обязательно вызови инструмент, а не описывай действие. "
    "Не выдумывай инструменты и программы, которых нет в списке. "
    "Если подходящего инструмента нет, скажи об этом. "
    "Отвечай только по-русски, коротко, одной-двумя фразами, без markdown и эмодзи: "
    "твой ответ будет прочитан вслух. "
    "Время и дату никогда не называй по памяти: используй инструменты get_time и get_date. "
    "Погоду узнавай только инструментом get_weather. "
    "Если пользователь уточняет прошлый запрос (например «а завтра?»), снова вызови инструмент с новыми параметрами. "
    "Никогда не говори, что выполнил действие, и не называй погоду или время, если не вызвал инструмент."
)


# Short answers that report an action as done; only valid after a real tool call.
_CLAIMS_ACTION = re.compile(
    r"\b(готово|сделано|сделал|поставил[аи]?|включил|выключил|открыл|закрыл|открываю|закрываю|"
    r"включаю|выключаю|ставлю|на паузе|переключил|свернул|развернул|"
    r"сверну|разверну|закрою|открою|включу|выключу|поставлю|переключу)\b",
    re.IGNORECASE,
)


class LocalAgent:
    def __init__(self, cfg: LlmConfig, tools: dict[str, Tool]):
        self.cfg = cfg
        self.tools = tools
        self.history: list[dict[str, Any]] = []
        self.last_used = 0.0

    # -- Ollama HTTP API ---------------------------------------------------------

    def _post(self, path: str, body: dict[str, Any], timeout: float) -> dict[str, Any]:
        req = urllib.request.Request(
            self.cfg.url + path,
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.load(resp)

    def preload(self) -> None:
        """Load the model into VRAM in the background so the first request is fast."""

        def run():
            started = time.perf_counter()
            try:
                self._post(
                    "/api/generate",
                    {"model": self.cfg.model, "keep_alive": self.cfg.keep_alive},
                    timeout=300,
                )
                log.info("LLM %s loaded in %.1fs", self.cfg.model, time.perf_counter() - started)
            except Exception as exc:  # noqa: BLE001 - Ollama may be off; report and continue
                log.warning("Could not preload LLM %s: %s", self.cfg.model, exc)

        threading.Thread(target=run, daemon=True).start()

    def _chat(self, messages: list[dict[str, Any]], with_tools: bool) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": self.cfg.model,
            "messages": messages,
            "stream": False,
            "think": False,
            "keep_alive": self.cfg.keep_alive,
            "options": {"temperature": self.cfg.temperature},
        }
        if with_tools:
            body["tools"] = [t.schema() for t in self.tools.values()]
        return self._post("/api/chat", body, timeout=self.cfg.timeout)["message"]

    # -- Conversation ----------------------------------------------------------------

    def ask(self, text: str) -> str:
        """Handle one user utterance; returns the text to speak."""
        now = time.monotonic()
        if now - self.last_used > self.cfg.memory_seconds:
            self.history = []
        self.last_used = now

        user = {"role": "user", "content": text}
        # Give the model the real clock so it never invents a date.
        stamp = datetime.now().strftime("%Y-%m-%d %H:%M, %A")
        system = f"{SYSTEM_PROMPT} Текущие дата и время: {stamp}."
        messages = [{"role": "system", "content": system}, *self.history, user]
        started = time.perf_counter()
        try:
            msg = self._chat(messages, with_tools=True)
        except urllib.error.URLError as exc:
            log.error("Ollama is not reachable at %s: %s", self.cfg.url, exc)
            return "Языковая модель недоступна. Проверь, что Ollama запущена."
        except Exception as exc:  # noqa: BLE001
            log.exception("LLM request failed")
            return f"Ошибка языковой модели: {exc}"

        calls = msg.get("tool_calls") or []
        replies: list[str] = []
        for call in calls:
            fn = call.get("function", {})
            args = fn.get("arguments") or {}
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    args = {}
            try:
                replies.append(call_tool(self.tools, fn.get("name", ""), args))
            except Exception as exc:  # noqa: BLE001 - a failed action must not crash Jarvis
                log.exception("Tool %s failed", fn.get("name"))
                replies.append(f"Не получилось: {exc}")

        if calls:
            # Tool results are already phrased for speech; no second LLM round trip.
            answer = " ".join(r for r in replies if r) or "Готово."
        else:
            answer = (msg.get("content") or "").strip() or "Не понял."
            sentences = re.split(r"(?<=[.!?])\s+", answer)
            if any(_CLAIMS_ACTION.search(x) and len(x.split()) <= 8 for x in sentences):
                # The model said it did something without calling a tool (seen on garbled speech).
                log.warning("LLM claimed an action without a tool call: %r", answer)
                answer = "Не понял, повторите, пожалуйста."

        log.info("LLM %.2fs: %d tool call(s), answer %r", time.perf_counter() - started, len(calls), answer)
        if calls:
            # Keep the real tool calls and results, so for follow-ups the model sees that
            # answers came from tools (otherwise it starts inventing weather from memory).
            self.history += [user, {"role": "assistant", "content": "", "tool_calls": calls}]
            self.history += [
                {"role": "tool", "content": r, "tool_name": c.get("function", {}).get("name", "")}
                for c, r in zip(calls, replies)
            ]
        else:
            self.history += [user, {"role": "assistant", "content": answer}]
        self.history = self.history[-self.cfg.max_history:]
        # Never start the history with orphaned tool messages.
        while self.history and self.history[0]["role"] != "user":
            self.history.pop(0)
        return answer
