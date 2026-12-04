"""Benchmark faster-qwen3-tts (CUDA graphs) with the Jarvis butler voice.

    training/fqtts/Scripts/python.exe tools/fqtts_bench.py [0.6B|1.7B]
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from faster_qwen3_tts import FasterQwen3TTS

ROOT = Path(__file__).resolve().parents[1]
VOICE = ROOT / "models" / "voice-cache" / "butler"
OUT = ROOT / "training" / "voice-samples" / "fqtts"
PHRASES = [
    "Сегодня четверг, четвёртое декабря.",
    "Чем ещё могу помочь?",
    "Столица Франции — Париж, там живёт около двух миллионов человек.",
]


def main() -> None:
    size = sys.argv[1] if len(sys.argv) > 1 else "1.7B"
    OUT.mkdir(parents=True, exist_ok=True)
    meta = json.loads((VOICE / "voice.json").read_text(encoding="utf-8"))
    ref = dict(ref_audio=str(VOICE / meta["reference"]), ref_text=meta["reference_text"])

    t = time.perf_counter()
    model = FasterQwen3TTS.from_pretrained(f"Qwen/Qwen3-TTS-12Hz-{size}-Base")
    model.warmup(prefill_len=100)
    model.generate_voice_clone(text="Проверка.", language="Russian", **ref)
    print(f"{size}: load + warmup {time.perf_counter() - t:.1f} s, VRAM {torch.cuda.max_memory_allocated() / 2**30:.1f} GB")

    for i, text in enumerate(PHRASES):
        t = time.perf_counter()
        wavs, sr = model.generate_voice_clone(text=text, language="Russian", **ref)
        took = time.perf_counter() - t
        dur = len(wavs[0]) / sr
        sf.write(OUT / f"fq_{size}_{i}.wav", wavs[0], sr)

        t = time.perf_counter()
        first = None
        chunks = []
        for chunk, sr2, _ in model.generate_voice_clone_streaming(text=text, language="Russian", chunk_size=8, **ref):
            if first is None:
                first = time.perf_counter() - t
            chunks.append(np.asarray(chunk))
        stream_total = time.perf_counter() - t
        print(f"{text[:40]:40s} audio {dur:4.1f} s | full {took:4.2f} s | stream first sound {first:4.2f} s, total {stream_total:4.2f} s")
    print(f"peak VRAM {torch.cuda.max_memory_allocated() / 2**30:.1f} GB")


if __name__ == "__main__":
    main()
