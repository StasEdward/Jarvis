"""Clone the chosen Qwen3-TTS VoiceDesign voice with the Base models and compare speed.

VoiceDesign may give a slightly different timbre on every call, so the chosen
sample is used as a fixed reference for voice cloning instead.
    training/qwen-tts/Scripts/python.exe tools/qwen_clone_test.py
"""

from __future__ import annotations

import time
from pathlib import Path

import soundfile as sf
import torch
from qwen_tts import Qwen3TTSModel

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "training" / "voice-samples" / "qwen" / "clone"
REF_AUDIO = ROOT / "training" / "voice-samples" / "qwen" / "qwen_butler.wav"
REF_TEXT = (
    "Добрый день. Сейчас пятнадцать часов сорок минут. "
    "Открываю блокнот. Громкость тридцать процентов. Чем ещё могу помочь?"
)
PHRASES = [
    "Слушаю.",
    "Открываю калькулятор.",
    "Громкость семьдесят два процента.",
    "Сейчас девять часов пятнадцать минут.",
    "Эта программа сейчас не запущена.",
]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for size in ("0.6B", "1.7B"):
        model = Qwen3TTSModel.from_pretrained(
            f"Qwen/Qwen3-TTS-12Hz-{size}-Base", device_map="cuda:0", dtype=torch.bfloat16, attn_implementation="sdpa"
        )
        prompt = model.create_voice_clone_prompt(ref_audio=str(REF_AUDIO), ref_text=REF_TEXT)
        model.generate_voice_clone(text="Проверка.", language="Russian", voice_clone_prompt=prompt)  # warm-up
        total_audio = total_time = 0.0
        for i, text in enumerate(PHRASES):
            t = time.perf_counter()
            wavs, sr = model.generate_voice_clone(text=text, language="Russian", voice_clone_prompt=prompt)
            took = time.perf_counter() - t
            dur = len(wavs[0]) / sr
            total_audio += dur
            total_time += took
            print(f"{size} {text:40s} audio {dur:4.1f} s, generated in {took:4.2f} s")
            sf.write(OUT / f"clone_{size}_{i}.wav", wavs[0], sr)
        print(f"{size}: RTF {total_time / total_audio:.2f}, peak VRAM {torch.cuda.max_memory_allocated() / 2**30:.1f} GB")
        del model
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


if __name__ == "__main__":
    main()
