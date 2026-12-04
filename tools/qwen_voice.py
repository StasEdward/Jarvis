"""Shared Qwen3-TTS voice loader for the cache builder and the live TTS server.

Runs only in the separate Qwen3-TTS environment (training/qwen-tts), never inside
Jarvis itself. A voice folder (e.g. models/voice-cache/butler) holds:
  voice.json   model id, reference clip and its transcript
  reference.wav
  index.json   phrase -> wav file (written by build_voice_cache.py)
"""

from __future__ import annotations

import json
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_VOICE_DIR = ROOT / "models" / "voice-cache" / "butler"


class QwenVoice:
    """Qwen3-TTS voice clone.

    Uses faster-qwen3-tts (CUDA graphs, ~3x faster than real time on an RTX 5080)
    when it is installed (training/fqtts), otherwise the reference qwen-tts package
    (slower than real time, but supports batches for the cache builder).
    """

    def __init__(self, voice_dir: Path = DEFAULT_VOICE_DIR, model: str | None = None):
        """model overrides voice.json, e.g. Qwen/Qwen3-TTS-12Hz-0.6B-Base to save ~2 GB of VRAM."""
        self.voice_dir = voice_dir
        meta = json.loads((voice_dir / "voice.json").read_text(encoding="utf-8"))
        if model:
            meta["model"] = model
        self.model_id = meta["model"]
        self.ref = dict(ref_audio=str(voice_dir / meta["reference"]), ref_text=meta["reference_text"])
        try:
            from faster_qwen3_tts import FasterQwen3TTS
        except ImportError:
            FasterQwen3TTS = None
        if FasterQwen3TTS is not None:
            self.fast = True
            self.model = FasterQwen3TTS.from_pretrained(meta["model"])
            self.model.warmup(prefill_len=100)
            return
        import torch
        from qwen_tts import Qwen3TTSModel

        self.fast = False
        self.model = Qwen3TTSModel.from_pretrained(
            meta["model"], device_map="cuda:0", dtype=torch.bfloat16, attn_implementation="sdpa"
        )
        self.prompt = self.model.create_voice_clone_prompt(**self.ref)

    def stream(self, text: str, chunk_size: int = 8):
        """Yield (float audio chunk, sample rate) while generating; faster-qwen3-tts only.

        chunk_size 8 is about 0.67 s of audio per chunk.
        """
        if not self.fast:
            raise NotImplementedError("streaming needs faster-qwen3-tts")
        for chunk, rate, _timing in self.model.generate_voice_clone_streaming(
            text=text, language="Russian", chunk_size=chunk_size, **self.ref
        ):
            yield np.asarray(chunk, dtype=np.float32).reshape(-1), rate

    def synthesize(self, texts: list[str]) -> tuple[list[np.ndarray], int]:
        """Return float audio for each text."""
        if self.fast:
            out, rate = [], 24000
            for text in texts:
                wavs, rate = self.model.generate_voice_clone(text=text, language="Russian", **self.ref)
                out.append(np.asarray(wavs[0], dtype=np.float32))
            return out, rate
        # Batched generation is much faster per phrase with the reference package.
        wavs, sr = self.model.generate_voice_clone(
            text=texts, language=["Russian"] * len(texts), voice_clone_prompt=self.prompt
        )
        return [np.asarray(w, dtype=np.float32) for w in wavs], sr


def to_wav_bytes(audio: np.ndarray, rate: int) -> bytes:
    import io

    buf = io.BytesIO()
    write_wav(buf, audio, rate)
    return buf.getvalue()


def write_wav(target, audio: np.ndarray, rate: int) -> None:
    pcm = (np.clip(audio, -1, 1) * 32767).astype(np.int16)
    with wave.open(target if not isinstance(target, Path) else str(target), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm.tobytes())
