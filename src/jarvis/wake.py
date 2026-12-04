"""Wake word detection and end-of-speech detection (both fully offline)."""

from __future__ import annotations

import json
import logging
import os
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .config import PROJECT_ROOT, WakeConfig

log = logging.getLogger(__name__)

RELEASES_API = "https://api.github.com/repos/livekit/livekit-wakeword/releases/latest"


def resolve(path: str) -> Path:
    p = Path(path)
    return p if p.is_absolute() else PROJECT_ROOT / p


class WakeWordDetector:
    """Thin wrapper over livekit-wakeword's ONNX model."""

    def __init__(self, cfg: WakeConfig):
        import onnxruntime
        from livekit.wakeword import WakeWordModel

        self.cfg = cfg
        path = resolve(cfg.model)
        if not path.exists():
            raise FileNotFoundError(
                f"Wake word model not found: {path}. Run: uv run jarvis-download-wakeword"
            )
        # One thread: the model takes ~1 ms per 80 ms step. onnxruntime's default thread
        # pool (one spinning thread per core) burned ~4.5 cores of CPU while idle.
        opts = onnxruntime.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        self.model = WakeWordModel(models=[str(path)], sess_options=opts, sample_rate=16000)
        self.name = path.stem
        log.info("Wake word model %s loaded (threshold %.2f)", self.name, cfg.threshold)

    def process(self, block: np.ndarray) -> float:
        """Feed one 16 kHz float32 block; return the current score (0..1)."""
        scores = self.model.predict(block)
        return float(scores.get(self.name, 0.0))

    def reset(self) -> None:
        self.model.reset()


class StreamingVad:
    """Silero VAD (the model bundled with faster-whisper) with state kept across calls."""

    FRAME = 512
    CONTEXT = 64

    def __init__(self, threshold: float = 0.5):
        import onnxruntime
        from faster_whisper.utils import get_assets_path

        opts = onnxruntime.SessionOptions()
        opts.inter_op_num_threads = 1
        opts.intra_op_num_threads = 1
        opts.log_severity_level = 4
        self.session = onnxruntime.InferenceSession(
            os.path.join(get_assets_path(), "silero_vad_v6.onnx"),
            providers=["CPUExecutionProvider"],
            sess_options=opts,
        )
        self.threshold = threshold
        self.reset()

    def reset(self) -> None:
        self._h = np.zeros((1, 1, 128), np.float32)
        self._c = np.zeros((1, 1, 128), np.float32)
        self._context = np.zeros(self.CONTEXT, np.float32)
        self._pending = np.zeros(0, np.float32)

    def process(self, block: np.ndarray) -> list[bool]:
        """Feed audio; return a speech/non-speech flag for each complete 32 ms frame."""
        self._pending = np.concatenate([self._pending, block.astype(np.float32)])
        flags = []
        while self._pending.size >= self.FRAME:
            frame, self._pending = self._pending[: self.FRAME], self._pending[self.FRAME :]
            x = np.concatenate([self._context, frame])[None, :]
            prob, self._h, self._c = self.session.run(None, {"input": x, "h": self._h, "c": self._c})
            self._context = frame[-self.CONTEXT :]
            flags.append(float(np.ravel(prob)[0]) >= self.threshold)
        return flags


@dataclass
class Utterance:
    audio: np.ndarray
    had_speech: bool


class UtteranceCollector:
    """Collects audio after the wake word until the speaker stops talking."""

    def __init__(self, cfg: WakeConfig, max_seconds: float, vad: StreamingVad):
        self.cfg = cfg
        self.vad = vad
        self.max_samples = int(max_seconds * 16000)
        self.reset()

    def reset(self, timeout: float | None = None) -> None:
        """Start a new utterance; `timeout` overrides no_speech_timeout (seconds)."""
        self.vad.reset()
        self._timeout = timeout if timeout is not None else self.cfg.no_speech_timeout
        self._chunks: list[np.ndarray] = []
        self._samples = 0
        self._speech_ms = 0
        self._silence_ms = 0
        self._waited_ms = 0

    def feed(self, block: np.ndarray) -> Utterance | None:
        """Returns the finished utterance, or None while still listening."""
        self._chunks.append(block)
        self._samples += block.size
        for is_speech in self.vad.process(block):
            if is_speech:
                self._speech_ms += 32
                self._silence_ms = 0
            elif self._speech_ms:
                self._silence_ms += 32
            else:
                self._waited_ms += 32
        done = (
            (self._speech_ms >= 150 and self._silence_ms >= self.cfg.silence_ms)
            or (self._speech_ms == 0 and self._waited_ms >= self._timeout * 1000)
            or self._samples >= self.max_samples
        )
        if not done:
            return None
        return Utterance(np.concatenate(self._chunks), had_speech=self._speech_ms >= 150)


def download_wakeword() -> None:
    """Console entry point: download the pretrained English "hey jarvis" model.

    The custom Russian model (jarvis_ru.onnx) is stored in the repository.
    """
    from .config import load_config

    cfg = load_config().wake
    target = resolve(cfg.model).parent
    target.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(RELEASES_API, headers={"Accept": "application/vnd.github+json"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        release = json.load(resp)
    wanted = {"hey_jarvis.onnx"}
    found = False
    for asset in release.get("assets", []):
        if asset["name"] in wanted:
            dest = target / asset["name"]
            print(f"Downloading {asset['name']} ({asset['size'] // 1024} KB) ...")
            urllib.request.urlretrieve(asset["browser_download_url"], dest)
            found = True
    if not found:
        names = ", ".join(a["name"] for a in release.get("assets", []))
        raise SystemExit(f"{wanted} not found in release {release.get('tag_name')}. Assets: {names}")
    print(f"Saved to {target}")
