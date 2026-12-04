"""Jarvis: offline desktop voice assistant (wake word + push-to-talk)."""

from __future__ import annotations

import argparse
import logging
import logging.handlers
import queue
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

# Saying one of these ends the conversation quietly.
CANCEL = {"не надо", "отмена", "стоп", "хватит", "ничего", "забудь", "неважно", "все", "никак", "нет спасибо"}
THANKS = {"спасибо", "спасибо большое", "благодарю", "спасибо джарвис"}
# Heard in the follow-up window, these are noise, not a question.
FILLERS = {"и", "а", "э", "ээ", "м", "мм", "ну", "че", "что", "так", "вот", "ой", "ага", "угу", "ок", "хм"}


def parse_key(name: str):
    """Turn a config string like "f9" or "ctrl_r" into a pynput key."""
    name = name.strip().lower()
    if hasattr(keyboard.Key, name):
        return getattr(keyboard.Key, name)
    if len(name) == 1:
        return keyboard.KeyCode.from_char(name)
    raise ValueError(f"Unsupported hotkey: {name!r}")


def rule_match(text: str, registry: CommandRegistry, has_agent: bool):
    """The configured command to run directly, or None to ask the LLM (or give up)."""
    match = registry.match(text)
    if match is None or not has_agent:
        return match
    # A long request with a rule phrase inside ("open notepad and set volume to 30")
    # is better understood by the LLM than by the rule.
    extra_words = len(normalize(text).split()) - len(match.phrase.split())
    return match if extra_words <= 3 else None


# Turns that use these tools are not written to the journal (the note itself is stored,
# and memory questions in the journal would only clutter later searches).
MEMORY_TOOLS = ("remember(", "recall(", "forget(")


def journal(agent, said: str, tools: list[str], answer: str) -> None:
    memory = getattr(agent, "memory", None)
    if memory is None or any(t.startswith(MEMORY_TOOLS) for t in tools):
        return
    try:
        memory.log(said, ", ".join(tools), answer)
    except Exception:  # noqa: BLE001 - memory must never break a command
        log.exception("Could not write the journal")


def handle_text(text: str, registry: CommandRegistry, tts: TextToSpeech, agent=None) -> None:
    if not text:
        tts.say("Не расслышал.")
        return
    match = rule_match(text, registry, agent is not None)
    if match is not None:
        try:
            reply = execute(match.command)
        except Exception as exc:  # noqa: BLE001 - report any action failure by voice
            log.exception("Command %s failed", match.command.name)
            tts.say("Не получилось выполнить команду.")
            print(f"Error: {exc}")
            return
        reply = reply or "Готово."
        journal(agent, text, [f"command {match.command.name}"], reply)
        tts.say(reply)
        return
    if agent is not None:
        reply = agent.ask(text)
        journal(agent, text, agent.last_tools, reply)
        tts.say(reply)
        return
    tts.say("Не знаю такой команды.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Jarvis offline voice assistant")
    parser.add_argument("--list-devices", action="store_true", help="list audio devices and exit")
    parser.add_argument("--text", help="process a typed command instead of using the microphone")
    parser.add_argument("-v", "--verbose", action="store_true")
    parser.add_argument("--tray", action="store_true", help="show a system tray icon (mute / log / quit)")
    parser.add_argument("--install-autostart", action="store_true", help="start Jarvis with Windows, hidden, with the tray icon")
    parser.add_argument("--remove-autostart", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    if args.list_devices:
        print(list_devices())
        return
    if args.install_autostart or args.remove_autostart:
        from .tray import install_autostart, remove_autostart

        if args.install_autostart:
            print(f"Autostart installed: {install_autostart()}")
        else:
            print("Autostart removed." if remove_autostart() else "Autostart was not installed.")
        return
    tray = None
    if not args.text:
        from .tray import LOG_FILE, Tray, acquire_single_instance

        if not acquire_single_instance():
            print("Jarvis is already running (check the tray icon).")
            return
        handler = logging.handlers.RotatingFileHandler(LOG_FILE, maxBytes=2_000_000, backupCount=2, encoding="utf-8")
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
        logging.getLogger().addHandler(handler)
        if args.tray:
            tray = Tray()

    cfg = load_config()
    registry = CommandRegistry(cfg.commands, cfg.match_threshold)
    tts = TextToSpeech(cfg.tts)
    agent = None
    if cfg.llm.enabled:
        from .timers import TimerManager
        from .weather import Weather

        def announce(text: str) -> None:
            tts.reset_interrupt()
            if cfg.wake.beep:
                beep(cfg.tts.output_device)
            tts.say(text)

        timers = TimerManager(announce)
        from .memory import Embedder, Memory

        embedder = Embedder(cfg.memory_embed_model, cfg.llm.url) if cfg.memory_embed_model else None
        memory = Memory(journal_days=cfg.memory_days, embedder=embedder)
        tools = build_tools(registry, timers, Weather(cfg.weather_city), cfg.music_app, memory)
        agent = LocalAgent(cfg.llm, tools, memory)
        # Spoken in the background while the tool works; the answer waits for it (TextToSpeech lock).
        agent.on_notice = lambda text: threading.Thread(target=tts.say, args=(text,), daemon=True).start()
        agent.preload()

    try:
        if args.text:
            handle_text(args.text, registry, tts, agent)
            return
        stt = SpeechToText(cfg.stt)
        stt.add_hotwords([p for c in registry.commands for p in c.phrases])
        run_loop(cfg, stt, registry, tts, agent, tray)
    finally:
        tts.close()  # stops the Qwen3-TTS server if Jarvis started it
        if tray is not None:
            tray.stop()


def run_loop(cfg, stt: SpeechToText, registry: CommandRegistry, tts: TextToSpeech, agent=None, tray=None) -> None:
    """Main loop: wake word or push-to-talk -> speech recognition -> command.

    Commands run in a worker thread so the microphone keeps being read while Jarvis
    thinks and speaks: saying the wake word (or pressing the hotkey) interrupts him.
    """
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
    follow_up = False  # listening without the wake word right after an answer
    peak = 0.0  # highest wake score in the current burst (for near-miss logging)
    worker: threading.Thread | None = None
    results: queue.Queue[str] = queue.Queue()
    interrupted = False  # the user cut Jarvis off; listen for the new command afterwards

    def show(state: str) -> None:
        if tray is not None:
            tray.set_state(state)

    def process(audio: np.ndarray, from_follow_up: bool) -> None:
        """Transcribe and handle a command (worker thread).

        Puts what to do next into results: "listen" (wait for the command), "follow"
        (open the follow-up window) or "idle".
        """
        next_state = "idle"
        try:
            tts.reset_interrupt()
            raw = stt.transcribe(audio)
            text = strip_wake_phrase(raw, cfg.wake.phrase)
            print(f"You: {raw}")
            norm = normalize(text)
            if raw and not text:
                # Only the wake word was heard ("Джарвис" ... pause): ask for the command.
                tts.say("Слушаю.")
                next_state = "listen"
            elif not norm or (from_follow_up and (norm in FILLERS or len(norm) < 3)):
                log.info("Ignored %r", raw)  # noise in the follow-up window
            elif norm in CANCEL:
                log.info("Conversation cancelled by %r", raw)
            elif norm in THANKS:
                tts.say("Всегда пожалуйста.")
            else:
                handle_text(text, registry, tts, agent)
                next_state = "follow"
        except Exception:  # noqa: BLE001 - a failed command must not stop the main loop
            log.exception("Command failed")
        finally:
            results.put(next_state)

    def start(audio: np.ndarray, from_follow_up: bool = False) -> None:
        nonlocal worker
        show("busy")
        worker = threading.Thread(target=process, args=(audio, from_follow_up), daemon=True)
        worker.start()

    def start_listening(timeout: float | None = None, beep_first: bool = True) -> None:
        nonlocal listening
        if beep_first and cfg.wake.beep:
            beep(cfg.tts.output_device)
            mic.flush()  # do not record the beep
        collector.reset(timeout)
        listening = True
        show("listening")
        print("Listening...")

    try:
        while tray is None or not tray.quit.is_set():
            try:
                block = mic.blocks.get(timeout=0.5)
            except queue.Empty:
                block = None

            # A finished command: decide what to listen for next.
            if worker is not None and not worker.is_alive():
                worker = None
                next_state = results.get()
                if detector:
                    detector.reset()
                if detector is None:
                    show("idle")
                elif interrupted or next_state == "listen":
                    start_listening(beep_first=interrupted)
                elif next_state == "follow" and cfg.wake.follow_up_seconds > 0:
                    # Let the user ask a follow-up question without the wake word.
                    follow_up = True
                    start_listening(cfg.wake.follow_up_seconds, beep_first=False)
                else:
                    show("idle")
                interrupted = False

            if block is None:
                continue
            if tray is not None and tray.muted.is_set():
                # Muted from the tray: drop audio and forget any half-heard command.
                ptt_chunks = []
                if listening or peak:
                    listening = follow_up = False
                    peak = 0.0
                    if detector:
                        detector.reset()
                    show("idle")
                continue

            if worker is not None:
                # Busy thinking or speaking: only watch for an interruption.
                if ptt_down.is_set() and not interrupted:
                    interrupted = True
                    tts.interrupt()
                    log.info("Interrupted with the hotkey")
                elif detector is not None and not interrupted:
                    if detector.process(block) >= cfg.wake.threshold:
                        interrupted = True
                        tts.interrupt()
                        detector.reset()
                        log.info("Interrupted with the wake word")
                continue

            # Push-to-talk has priority over the wake word.
            if ptt_down.is_set() or ptt_chunks:
                if ptt_down.is_set() and len(ptt_chunks) < max_ptt:
                    if not ptt_chunks:
                        tts.interrupt()  # e.g. stop a timer announcement
                        listening = follow_up = False
                        show("listening")
                        print("Listening... (release the key to stop)")
                    ptt_chunks.append(block)
                    continue
                audio = np.concatenate(ptt_chunks)
                ptt_chunks = []
                listening = follow_up = False
                start(audio)
                continue

            if detector is None:
                continue

            if listening:
                utterance = collector.feed(block)
                if utterance is not None:
                    listening = False
                    was_follow_up, follow_up = follow_up, False
                    if utterance.had_speech:
                        start(utterance.audio, from_follow_up=was_follow_up)
                    else:
                        if not was_follow_up:
                            print("(no command heard)")
                        detector.reset()
                        show("idle")
                    continue
                if not follow_up:
                    continue
                # In follow-up mode the wake word still works (and restarts listening).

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
                follow_up = False
                log.info("Wake word detected (score %.2f)", score)
                detector.reset()
                tts.interrupt()  # e.g. stop a timer announcement
                start_listening()
    except KeyboardInterrupt:
        print("Bye.")
    finally:
        tts.interrupt()
        listener.stop()
        mic.stop()
