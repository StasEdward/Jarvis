"""Offline speech-to-text using faster-whisper."""

from __future__ import annotations

import logging
import os
import sys
import time
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)


def _add_cuda_dll_dirs() -> None:
    """On Windows, expose CUDA DLLs installed via the nvidia-* pip packages.

    The cuBLAS DLLs are loaded by full path up front: otherwise an older system CUDA
    toolkit (e.g. CUDA_PATH pointing at v12.0) can win the DLL search, and its cuBLAS
    has no int8 kernels for Blackwell GPUs (CUBLAS_STATUS_NOT_SUPPORTED).
    """
    if sys.platform != "win32":
        return
    try:
        import nvidia  # type: ignore[import-not-found]
    except ImportError:
        return
    import ctypes

    for base in nvidia.__path__:
        for bin_dir in Path(base).glob("*/bin"):
            os.add_dll_directory(str(bin_dir))
            os.environ["PATH"] = str(bin_dir) + os.pathsep + os.environ.get("PATH", "")
        for name in ("cublasLt64_12.dll", "cublas64_12.dll"):
            dll = Path(base) / "cublas" / "bin" / name
            if dll.exists():
                ctypes.WinDLL(str(dll))


# Must run before faster_whisper (ctranslate2) is imported.
_add_cuda_dll_dirs()

from faster_whisper import WhisperModel  # noqa: E402

from .config import SttConfig  # noqa: E402


class SpeechToText:
    def __init__(self, cfg: SttConfig):
        self.cfg = cfg
        self.hotwords = cfg.hotwords
        self.model = self._load()

    def add_hotwords(self, phrases: list[str]) -> None:
        """Bias recognition towards the given phrases (e.g. configured commands)."""
        words = dict.fromkeys((self.hotwords + " " + " ".join(phrases)).split())
        self.hotwords = " ".join(words)

    def _load(self) -> WhisperModel:
        attempts = []
        if self.cfg.device in ("auto", "cuda"):
            ct = "float16" if self.cfg.compute_type == "auto" else self.cfg.compute_type
            attempts.append(("cuda", ct))
            if ct != "float16":
                # int8 cuBLAS kernels can fail (CUBLAS_STATUS_NOT_SUPPORTED) while another
                # process is warming up on the GPU; float16 on CUDA beats falling back to CPU.
                attempts.append(("cuda", "float16"))
        if self.cfg.device in ("auto", "cpu"):
            # CPU has no float16 kernels: fall back to plain int8 for GPU-only types.
            ct = "int8" if self.cfg.compute_type in ("auto", "float16", "int8_float16") else self.cfg.compute_type
            attempts.append(("cpu", ct))
        last_error: Exception | None = None
        for device, compute_type in attempts:
            try:
                model = self._create(device, compute_type)
                # Run a tiny warm-up to surface missing CUDA libraries early.
                list(model.transcribe(np.zeros(16000, np.float32), language=self.cfg.language)[0])
                log.info("STT model %s loaded on %s (%s)", self.cfg.model, device, compute_type)
                return model
            except Exception as exc:  # noqa: BLE001 - try the next backend
                log.warning("Could not load STT on %s (%s): %s", device, compute_type, exc)
                last_error = exc
        raise RuntimeError(f"Failed to load STT model: {last_error}")

    def _create(self, device: str, compute_type: str) -> WhisperModel:
        # Use the cached model without touching the network; download only if missing.
        try:
            return WhisperModel(
                self.cfg.model, device=device, compute_type=compute_type, local_files_only=True
            )
        except Exception:  # noqa: BLE001 - not cached yet
            log.info("STT model not cached, downloading %s (one time)", self.cfg.model)
            return WhisperModel(self.cfg.model, device=device, compute_type=compute_type)

    def transcribe(self, audio: np.ndarray) -> str:
        if audio.size < 16000 * 0.3:
            return ""
        started = time.perf_counter()
        segments, _info = self.model.transcribe(
            audio,
            language=self.cfg.language,
            beam_size=self.cfg.beam_size,
            hotwords=self.hotwords or None,
            vad_filter=True,
            condition_on_previous_text=False,
        )
        text = " ".join(seg.text.strip() for seg in segments).strip()
        log.info("STT %.2fs: %r", time.perf_counter() - started, text)
        return text
