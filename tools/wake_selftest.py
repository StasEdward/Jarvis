"""Offline self-test: synthesize phrases with Piper and run them through the wake word
detector and end-of-speech detector, without a microphone.

Usage: uv run python tools/wake_selftest.py
"""

from __future__ import annotations

import logging

import numpy as np
from piper import PiperVoice

from jarvis.audio import BLOCK_SAMPLES, resample
from jarvis.config import load_config
from jarvis.tts import TextToSpeech
from jarvis.wake import StreamingVad, UtteranceCollector, WakeWordDetector

PHRASES = [
    ("Эй, Джарвис, открой блокнот.", True),
    ("Джарвис, открой калькулятор.", True),
    ("Привет, как у тебя дела сегодня?", False),
    ("Открой калькулятор, пожалуйста.", False),
    ("Жарко сегодня, правда?", False),
    ("Дарвин написал книгу о происхождении видов.", False),
    ("Джерри и Том опять поссорились.", False),
]


def synth(voice: PiperVoice, text: str) -> np.ndarray:
    chunks = list(voice.synthesize(text))
    audio = np.concatenate([c.audio_float_array for c in chunks])
    return resample(audio, chunks[0].sample_rate, 16000)


def main() -> None:
    logging.basicConfig(level=logging.WARNING)
    cfg = load_config()
    tts = TextToSpeech(cfg.tts)
    detector = WakeWordDetector(cfg.wake)
    collector = UtteranceCollector(cfg.wake, cfg.audio.max_seconds, StreamingVad())
    silence = np.zeros(16000, np.float32)
    rng = np.random.default_rng(0)

    for text, expected in PHRASES:
        speech = synth(tts.voice, text)
        audio = np.concatenate([silence, speech, silence, silence])
        audio = audio + rng.normal(0, 0.002, audio.size).astype(np.float32)  # light room noise
        detector.reset()
        best, fired_at, utt = 0.0, None, None
        blocks = [audio[i : i + BLOCK_SAMPLES] for i in range(0, audio.size - BLOCK_SAMPLES, BLOCK_SAMPLES)]
        for i, block in enumerate(blocks):
            if fired_at is None:
                score = detector.process(block)
                best = max(best, score)
                if score >= cfg.wake.threshold:
                    fired_at = i
                    collector.reset()
            elif utt is None:
                utt = collector.feed(block)
        status = "OK " if (fired_at is not None) == expected else "BAD"
        tail = ""
        if utt is not None:
            tail = f", command audio {utt.audio.size / 16000:.1f}s, speech={utt.had_speech}"
        print(f"{status} max score {best:.2f} expected={expected}: {text}{tail}")


if __name__ == "__main__":
    main()
