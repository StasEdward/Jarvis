"""Generate Jarvis voice candidates with Qwen3-TTS VoiceDesign and measure speed.

Qwen3-TTS needs torch with CUDA, so it runs in its own venv:
    training/qwen-tts/Scripts/python.exe tools/qwen_tts_samples.py
"""

from __future__ import annotations

import time
from pathlib import Path

import soundfile as sf
import torch
from qwen_tts import Qwen3TTSModel

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "training" / "voice-samples" / "qwen"
MODEL = "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign"

TEXT = (
    "Добрый день. Сейчас пятнадцать часов сорок минут. "
    "Открываю блокнот. Громкость тридцать процентов. Чем ещё могу помочь?"
)
SHORT = "Открываю блокнот."

# Voice descriptions; the model accepts natural-language instructions.
VOICES = {
    "butler": "A calm, low-pitched middle-aged male voice of a polite British-style butler speaking native Russian. "
              "Measured pace, warm, slightly ironic, very clear diction.",
    "assistant_male": "A confident, friendly male voice in his thirties, native Russian speaker, neutral accent, "
                      "natural intonation, medium pace, like a professional voice assistant.",
    "deep_male": "A deep, velvety baritone male voice, native Russian, calm and reassuring, unhurried.",
    "assistant_female": "A clear, pleasant young female voice, native Russian speaker, neutral accent, "
                        "friendly and calm, medium pace, like a professional voice assistant.",
    "warm_female": "A warm, soft, mature female voice, native Russian, gentle and composed.",
}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    model = Qwen3TTSModel.from_pretrained(MODEL, device_map="cuda:0", dtype=torch.bfloat16, attn_implementation="sdpa")
    print(f"loaded in {time.perf_counter() - t0:.1f} s, VRAM {torch.cuda.memory_allocated() / 2**30:.1f} GB")

    # Warm-up so the first timing is not inflated by CUDA initialisation.
    model.generate_voice_design(text=SHORT, language="Russian", instruct=VOICES["butler"])

    for name, instruct in VOICES.items():
        for label, text in (("long", TEXT), ("short", SHORT)):
            t = time.perf_counter()
            wavs, sr = model.generate_voice_design(text=text, language="Russian", instruct=instruct)
            took = time.perf_counter() - t
            dur = len(wavs[0]) / sr
            print(f"{name:17s} {label:5s} audio {dur:4.1f} s, generated in {took:4.2f} s (RTF {took / dur:.2f})")
            if label == "long":
                sf.write(OUT / f"qwen_{name}.wav", wavs[0], sr)
    print(f"peak VRAM {torch.cuda.max_memory_allocated() / 2**30:.1f} GB")


if __name__ == "__main__":
    main()
