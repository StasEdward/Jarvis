"""Generate the same phrase with every available offline Russian voice for a listening test.

Piper voices run in the Jarvis environment; Silero needs torch, so it runs in a
separate venv:  training/tts-eval/Scripts/python.exe tools/voice_samples.py silero [model_id ...]
Usage: uv run python tools/voice_samples.py piper
"""

from __future__ import annotations

import sys
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "training" / "voice-samples"
TEXT = (
    "Добрый день. Сейчас пятнадцать часов сорок минут. "
    "Открываю блокнот. Громкость тридцать процентов. Чем ещё могу помочь?"
)


def save(path: Path, audio: np.ndarray, rate: int) -> None:
    pcm = (np.clip(audio, -1, 1) * 32767).astype(np.int16)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm.tobytes())
    print(f"saved {path.name}")


def piper() -> None:
    from piper import PiperVoice

    for onnx in sorted((ROOT / "models" / "piper").glob("ru_RU-*.onnx")):
        voice = PiperVoice.load(onnx)
        chunks = list(voice.synthesize(TEXT))
        save(OUT / f"piper_{onnx.stem}.wav", np.concatenate([c.audio_float_array for c in chunks]), chunks[0].sample_rate)


def silero() -> None:
    import os
    import urllib.request

    import torch
    from omegaconf import OmegaConf

    os.chdir(OUT)
    yml = OUT / "latest_silero_models.yml"
    if not yml.exists():
        urllib.request.urlretrieve(
            "https://raw.githubusercontent.com/snakers4/silero-models/master/models.yml", yml
        )
    ru = OmegaConf.load(yml).tts_models.ru
    # The "ru" section also holds multi-language models (turkic, caucasian, cis).
    # Default: the newest Russian-only model plus the CIS model's Russian speakers.
    model_ids = sys.argv[2:] or ["v5_6_ru", "v5_cis_base"]
    for model_id in model_ids:
        url = ru[model_id].latest.package
        pkg = OUT / f"silero_{model_id}.pt"
        if not pkg.exists():
            urllib.request.urlretrieve(url, pkg)
        model = torch.package.PackageImporter(str(pkg)).load_pickle("tts_models", "model")
        model.to(torch.device("cpu"))
        speakers = [s for s in model.speakers if s != "random"]
        if "cis" in model_id:
            speakers = [s for s in speakers if s.startswith("ru_")]
        print(f"{model_id}: speakers {speakers}")
        for spk in speakers:
            audio = model.apply_tts(text=TEXT, speaker=spk, sample_rate=48000)
            save(OUT / f"silero_{model_id}_{spk}.wav", audio.numpy(), 48000)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    {"piper": piper, "silero": silero}[sys.argv[1]]()
