"""Offline text-to-speech using Piper."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from .audio import play
from .config import PROJECT_ROOT, TtsConfig

log = logging.getLogger(__name__)


class TextToSpeech:
    def __init__(self, cfg: TtsConfig):
        self.cfg = cfg
        self.voice = None
        if not cfg.enabled:
            return
        model_path = self._voices_dir() / f"{cfg.voice}.onnx"
        if not model_path.exists():
            log.warning(
                "Piper voice not found at %s. Run: uv run jarvis-download-voice", model_path
            )
            return
        from piper import PiperVoice

        self.voice = PiperVoice.load(model_path)
        log.info("TTS voice %s loaded", cfg.voice)

    def _voices_dir(self) -> Path:
        path = Path(self.cfg.voices_dir)
        return path if path.is_absolute() else PROJECT_ROOT / path

    def say(self, text: str) -> None:
        if not text:
            return
        print(f"Jarvis: {text}")
        if self.voice is None:
            return
        chunks = list(self.voice.synthesize(text))
        if not chunks:
            return
        audio = np.concatenate([c.audio_float_array for c in chunks])
        play(audio, chunks[0].sample_rate, self.cfg.output_device)


def download_voice() -> None:
    """Console entry point: download the configured Piper voice (needs internet once)."""
    import subprocess
    import sys

    from .config import load_config

    cfg = load_config().tts
    target = Path(cfg.voices_dir)
    target = target if target.is_absolute() else PROJECT_ROOT / target
    target.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [sys.executable, "-m", "piper.download_voices", "--download-dir", str(target), cfg.voice],
        check=True,
    )
    print(f"Voice saved to {target}")
