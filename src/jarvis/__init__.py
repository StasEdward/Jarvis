"""Jarvis: offline desktop voice assistant (wake word + push-to-talk)."""

from __future__ import annotations

import argparse
import logging
import threading

import numpy as np
from pynput import keyboard

from .audio import BLOCK_SAMPLES, MicStream, beep, list_devices
from .commands import CommandRegistry, execute, normalize, strip_wake_phrase
from .config import load_config
from .llm import LocalAgent
from .stt import SpeechToText
from .tools import build_tools
from .tts import TextToSpeech
from .wake import StreamingVad, UtteranceCollector, WakeWordDetector

log = logging.getLogger("jarvis")


def parse_key(name: str):
    """Turn a config string like "f9" or "ctrl_r" into a pynput key."""
    name = name.strip().lower()
    if hasattr(keyboard.Key, name):
        return getattr(keyboard.Key, name)
    if len(name) == 1:
        return keyboard.KeyCode.from_char(name)
    raise ValueError(f"Unsupported hotkey: {name!r}")


def handle_text(text: str, registry: CommandRegistry, tts: TextToSpeech, agent=None) -> None:
    if not text:
        tts.say("Не расслышал.")
        return
    match = registry.match(text)
    # A long request with a rule phrase inside ("open notepad and set volume to 30")
    # is better understood by the LLM than by the rule.
    extra_words = len(normalize(text).split()) - len(match.phrase.split()) if match else 0
    if match is not None and (agent is None or extra_words <= 3):
        try:
            reply = execute(match.command)
        except Exception as exc:  # noqa: BLE001 - report any action failure by voice
            log.exception("Command %s failed", match.command.name)
            tts.say("Не получилось выполнить команду.")
            print(f"Error: {exc}")
            return
        tts.say(reply or "Готово.")
        return
    if agent is not None:
        tts.say(agent.ask(text))
        return
    tts.say("Не знаю такой команды.")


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
    stt = None
    if not args.text:
        # Load Whisper before the Qwen3-TTS server starts: its int8 cuBLAS kernels fail
        # (CUBLAS_STATUS_NOT_SUPPORTED) while the server is warming up on the GPU.
        stt = SpeechToText(cfg.stt)
        stt.add_hotwords([p for c in registry.commands for p in c.phrases])
    tts = TextToSpeech(cfg.tts)
    agent = None
    if cfg.llm.enabled:
        agent = LocalAgent(cfg.llm, build_tools(registry))
        agent.preload()

    try:
        if args.text:
            handle_text(args.text, registry, tts, agent)
            return
        run_loop(cfg, stt, registry, tts, agent)
    finally:
        tts.close()  # stops the Qwen3-TTS server if Jarvis started it


def run_loop(cfg, stt: SpeechToText, registry: CommandRegistry, tts: TextToSpeech, agent=None) -> None:
    """Main loop: wake word or push-to-talk -> speech recognition -> command."""
    detector = None
    collector = None
    if cfg.wake.enabled:
        try:
            detector = WakeWordDetector(cfg.wake)
            collector = UtteranceCollector(cfg.wake, cfg.audio.max_seconds, StreamingVad())
        except Exception as exc:  # noqa: BLE001 - fall back to push-to-talk only
            log.error("Wake word disabled: %s", exc)
            detector = None

    mic = MicStream(cfg.audio)
    mic.start()

    hotkey = parse_key(cfg.hotkey)
    ptt_down = threading.Event()

    def on_press(key):
        if key == hotkey:
            ptt_down.set()

    def on_release(key):
        if key == hotkey:
            ptt_down.clear()

    listener = keyboard.Listener(on_press=on_press, on_release=on_release)
    listener.start()

    if detector:
        print(
            f'Jarvis is listening: say "{cfg.wake.phrase}, <command>" '
            f"(or hold [{cfg.hotkey.upper()}] and speak). Ctrl+C to quit."
        )
    else:
        print(f"Jarvis is ready: hold [{cfg.hotkey.upper()}] and speak. Ctrl+C to quit.")

    ptt_chunks: list[np.ndarray] = []
    max_ptt = int(cfg.audio.max_seconds * 16000 / BLOCK_SAMPLES)
    listening = False  # collecting a command after the wake word
    peak = 0.0  # highest wake score in the current burst (for near-miss logging)

    def process(audio: np.ndarray) -> bool:
        """Transcribe and handle a command. Returns True if Jarvis should keep listening."""
        raw = stt.transcribe(audio)
        text = strip_wake_phrase(raw, cfg.wake.phrase)
        print(f"You: {raw}")
        keep_listening = bool(raw) and not text
        if keep_listening:
            # Only the wake word was heard ("Джарвис" ... pause): ask for the command.
            tts.say("Слушаю.")
        else:
            handle_text(text, registry, tts, agent)
        # Ignore whatever the mic heard while we were busy (including our own voice).
        mic.flush()
        if detector:
            detector.reset()
        return keep_listening

    try:
        while True:
            block = mic.blocks.get()

            # Push-to-talk has priority over the wake word.
            if ptt_down.is_set() or ptt_chunks:
                if ptt_down.is_set() and len(ptt_chunks) < max_ptt:
                    if not ptt_chunks:
                        print("Listening... (release the key to stop)")
                    ptt_chunks.append(block)
                    continue
                audio = np.concatenate(ptt_chunks)
                ptt_chunks = []
                listening = False
                process(audio)
                continue

            if detector is None:
                continue

            if listening:
                utterance = collector.feed(block)
                if utterance is None:
                    continue
                listening = False
                if utterance.had_speech:
                    if process(utterance.audio) and collector is not None:
                        collector.reset()
                        listening = True
                        print("Listening...")
                else:
                    print("(no command heard)")
                    detector.reset()
                continue

            score = detector.process(block)
            if score > peak:
                peak = score
            elif peak >= 0.2 and score < 0.05:
                # Report the peak of each near miss so the threshold can be tuned.
                if peak < cfg.wake.threshold:
                    log.info("Wake word near miss (peak %.2f < threshold %.2f)", peak, cfg.wake.threshold)
                peak = 0.0
            if score >= cfg.wake.threshold:
                peak = 0.0
                log.info("Wake word detected (score %.2f)", score)
                detector.reset()
                if cfg.wake.beep:
                    beep(cfg.tts.output_device)
                mic.flush()
                collector.reset()
                listening = True
                print("Listening...")
    except KeyboardInterrupt:
        print("Bye.")
    finally:
        listener.stop()
        mic.stop()
