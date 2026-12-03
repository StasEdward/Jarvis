"""Jarvis: offline desktop voice assistant (stage 1, push-to-talk)."""

from __future__ import annotations

import argparse
import logging
import queue
import threading

from pynput import keyboard

from .audio import Recorder, list_devices
from .commands import CommandRegistry, execute
from .config import load_config
from .stt import SpeechToText
from .tts import TextToSpeech

log = logging.getLogger("jarvis")


def parse_key(name: str):
    """Turn a config string like "f9" or "ctrl_r" into a pynput key."""
    name = name.strip().lower()
    if hasattr(keyboard.Key, name):
        return getattr(keyboard.Key, name)
    if len(name) == 1:
        return keyboard.KeyCode.from_char(name)
    raise ValueError(f"Unsupported hotkey: {name!r}")


def handle_text(text: str, registry: CommandRegistry, tts: TextToSpeech) -> None:
    if not text:
        tts.say("Не расслышал.")
        return
    match = registry.match(text)
    if match is None:
        tts.say("Не знаю такой команды.")
        return
    try:
        reply = execute(match.command)
    except Exception as exc:  # noqa: BLE001 - report any action failure by voice
        log.exception("Command %s failed", match.command.name)
        tts.say("Не получилось выполнить команду.")
        print(f"Error: {exc}")
        return
    tts.say(reply or "Готово.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Jarvis offline voice assistant")
    parser.add_argument("--list-devices", action="store_true", help="list audio devices and exit")
    parser.add_argument("--text", help="process a typed command instead of using the microphone")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    if args.list_devices:
        print(list_devices())
        return

    cfg = load_config()
    registry = CommandRegistry(cfg.commands, cfg.match_threshold)
    tts = TextToSpeech(cfg.tts)

    if args.text:
        handle_text(args.text, registry, tts)
        return

    stt = SpeechToText(cfg.stt)
    recorder = Recorder(cfg.audio)
    hotkey = parse_key(cfg.hotkey)
    jobs: queue.Queue = queue.Queue()
    recording = threading.Event()

    def on_press(key):
        if key == hotkey and not recording.is_set():
            try:
                recorder.start()
            except Exception as exc:  # noqa: BLE001 - keep the hotkey listener alive
                log.error("Microphone error: %s", exc)
                return
            recording.set()
            print("Listening... (release the key to stop)")

    def on_release(key):
        if key == hotkey and recording.is_set():
            recording.clear()
            jobs.put(recorder.stop())

    listener = keyboard.Listener(on_press=on_press, on_release=on_release)
    listener.start()
    print(f"Jarvis is ready. Hold [{cfg.hotkey.upper()}] and speak. Ctrl+C to quit.")

    try:
        while True:
            audio = jobs.get()
            text = stt.transcribe(audio)
            print(f"You: {text}")
            handle_text(text, registry, tts)
    except KeyboardInterrupt:
        print("Bye.")
    finally:
        listener.stop()
