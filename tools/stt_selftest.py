"""Compare speech recognition settings on Piper-synthesized commands with noise.

Usage: uv run python tools/stt_selftest.py
"""

from __future__ import annotations

import dataclasses
import logging
import time

import numpy as np

from jarvis.audio import resample
from jarvis.commands import CommandRegistry
from jarvis.config import load_config
from jarvis.stt import SpeechToText
from jarvis.tts import TextToSpeech

PHRASES = [
    "Открой проводник.",
    "Сколько сейчас времени?",
    "Сделай потише.",
    "Запусти калькулятор.",
    "Поставь громкость сорок.",
    "Следующий трек.",
]


def main() -> None:
    logging.basicConfig(level=logging.WARNING)
    cfg = load_config()
    voice = TextToSpeech(cfg.tts).voice
    rng = np.random.default_rng(1)
    clips = []
    for text in PHRASES:
        chunks = list(voice.synthesize(text))
        audio = resample(np.concatenate([c.audio_float_array for c in chunks]), chunks[0].sample_rate, 16000)
        audio = audio + rng.normal(0, 0.02, audio.size).astype(np.float32)  # noticeable noise
        clips.append((text, audio))
    silence = rng.normal(0, 0.003, 16000 * 2).astype(np.float32)

    registry = CommandRegistry(cfg.commands, cfg.match_threshold)
    variants = {
        "beam1, no hotwords": dataclasses.replace(cfg.stt, beam_size=1, hotwords=""),
        "beam5 + hotwords": cfg.stt,
    }
    for label, stt_cfg in variants.items():
        stt = SpeechToText(stt_cfg)
        if stt_cfg.hotwords:
            stt.add_hotwords([p for c in registry.commands for p in c.phrases])
        print(f"== {label}")
        for text, audio in clips:
            t = time.perf_counter()
            out = stt.transcribe(audio)
            print(f"  {time.perf_counter() - t:4.2f}s  {text!r:32} -> {out!r}")
        print(f"  silence -> {stt.transcribe(silence)!r}")


if __name__ == "__main__":
    main()
