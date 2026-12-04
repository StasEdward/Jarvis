"""Generate "movie AI butler" voice candidates with Qwen3-TTS VoiceDesign.

The voices are designed from text descriptions only (no reference recording of a
real person), so each candidate is a new synthetic voice.

    training/qwen-tts/Scripts/python.exe tools/jarvis_style_samples.py
"""

from __future__ import annotations

import time
from pathlib import Path

import soundfile as sf
import torch
from qwen_tts import Qwen3TTSModel

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "training" / "voice-samples" / "jarvis-style"
MODEL = "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign"

TEXT = (
    "Добрый день, сэр. Все системы работают в штатном режиме. "
    "Сейчас пятнадцать часов сорок минут. "
    "Позволю себе заметить, что вы не спали уже двадцать часов. Чем могу помочь?"
)

VOICES = {
    "ai_butler": "A refined artificial intelligence butler: a calm, mid-low male voice around forty-five, native Russian. "
                 "Crisp, precise diction, efficient pace, impeccably polite with dry, understated wit. "
                 "Clean studio sound, very smooth and even, slightly cool and detached.",
    "dry_baritone": "A velvety baritone male voice around fifty, native Russian. Unflappable, quietly ironic, "
                    "polished and courteous, measured pace, soft but clearly articulated consonants.",
    "crisp_tenor": "A light, crisp high-baritone male voice around forty, native Russian. Quick, efficient and articulate, "
                   "politely sarcastic, sounds like a highly capable digital assistant reporting to its owner.",
    "aristocrat": "An elegant, mature aristocratic male voice around sixty, native Russian. Unhurried, warm yet formal, "
                  "a hint of gentle mockery, perfect enunciation, like an old-school English butler.",
}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    model = Qwen3TTSModel.from_pretrained(MODEL, device_map="cuda:0", dtype=torch.bfloat16, attn_implementation="sdpa")
    model.generate_voice_design(text="Проверка.", language="Russian", instruct=VOICES["ai_butler"])  # warm-up
    for name, instruct in VOICES.items():
        for take in (1, 2):  # VoiceDesign varies between runs: two takes per description
            t = time.perf_counter()
            wavs, sr = model.generate_voice_design(text=TEXT, language="Russian", instruct=instruct)
            sf.write(OUT / f"{name}_{take}.wav", wavs[0], sr)
            print(f"{name}_{take}: {len(wavs[0]) / sr:4.1f} s audio in {time.perf_counter() - t:4.1f} s")


if __name__ == "__main__":
    main()
