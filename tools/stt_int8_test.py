"""Compare Whisper float16 and int8_float16 on the GPU: VRAM, speed, transcripts.

Usage: uv run --no-sync python tools/stt_int8_test.py
"""

from __future__ import annotations

import dataclasses
import gc
import logging
import subprocess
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
    "Закрой блокнот.",
    "Какое сегодня число?",
    "Расскажи, какая погода бывает в декабре в Москве.",
]


def vram_used_mb() -> int:
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True
    )
    return int(out.stdout.strip().splitlines()[0])


def main() -> None:
    logging.basicConfig(level=logging.WARNING)
    cfg = load_config()
    cfg.tts.qwen_server = False
    voice = TextToSpeech(cfg.tts).voice
    rng = np.random.default_rng(1)
    clips = []
    for text in PHRASES:
        chunks = list(voice.synthesize(text))
        audio = resample(np.concatenate([c.audio_float_array for c in chunks]), chunks[0].sample_rate, 16000)
        clips.append((text, audio + rng.normal(0, 0.02, audio.size).astype(np.float32)))

    registry = CommandRegistry(cfg.commands, cfg.match_threshold)
    for compute_type in ("float16", "int8_float16"):
        before = vram_used_mb()
        stt = SpeechToText(dataclasses.replace(cfg.stt, device="cuda", compute_type=compute_type))
        stt.add_hotwords([p for c in registry.commands for p in c.phrases])
        print(f"== {compute_type}: +{vram_used_mb() - before} MB VRAM")
        total = 0.0
        for text, audio in clips:
            t = time.perf_counter()
            out = stt.transcribe(audio)
            total += time.perf_counter() - t
            print(f"  {text!r:55} -> {out!r}")
        print(f"  average {total / len(clips):.2f} s per phrase")
        del stt
        gc.collect()
        time.sleep(2)


if __name__ == "__main__":
    main()
