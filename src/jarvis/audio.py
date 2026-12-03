"""Microphone capture and audio playback."""

from __future__ import annotations

import logging
import threading

import numpy as np
import sounddevice as sd

from .config import AudioConfig

log = logging.getLogger(__name__)


# Lower is better. WDM-KS often fails with "Unanticipated host error" on USB arrays.
_HOSTAPI_RANK = {"Windows WASAPI": 0, "MME": 1, "Windows DirectSound": 2, "Windows WDM-KS": 9}


def find_devices(name_part: str, kind: str) -> list[int | None]:
    """Return matching device indices, best host API first.

    kind is "input" or "output". Returns [None] (system default) if name_part is
    empty or nothing matches.
    """
    if not name_part:
        return [None]
    key = "max_input_channels" if kind == "input" else "max_output_channels"
    hostapis = sd.query_hostapis()
    candidates = []
    for idx, dev in enumerate(sd.query_devices()):
        if dev[key] > 0 and name_part.lower() in dev["name"].lower():
            api_name = hostapis[dev["hostapi"]]["name"]
            candidates.append((_HOSTAPI_RANK.get(api_name, 5), idx))
    if not candidates:
        log.warning("No %s device matching %r, using system default", kind, name_part)
        return [None]
    return [idx for _rank, idx in sorted(candidates)]


def find_device(name_part: str, kind: str) -> int | None:
    return find_devices(name_part, kind)[0]


def list_devices() -> str:
    return str(sd.query_devices())


class Recorder:
    """Records audio between start() and stop() calls (push-to-talk)."""

    def __init__(self, cfg: AudioConfig):
        self.cfg = cfg
        self._candidates = find_devices(cfg.input_device, "input")
        self._frames: list[np.ndarray] = []
        self._lock = threading.Lock()
        self._stream: sd.InputStream | None = None
        self._rate = cfg.sample_rate
        self._select(self._candidates[0])

    def _select(self, device: int | None) -> None:
        self.device = device
        info = sd.query_devices(device, "input")
        self.channels = max(1, min(int(info["max_input_channels"]), self.cfg.channel + 1))
        self.native_rate = int(info["default_samplerate"])
        api = sd.query_hostapis(info["hostapi"])["name"]
        log.info(
            "Input device: %s [%s] (channels used: %d, picking channel %d)",
            info["name"], api, self.channels, self.cfg.channel,
        )

    def _callback(self, indata, frames, time_info, status):
        if status:
            log.debug("Input status: %s", status)
        with self._lock:
            self._frames.append(indata[:, self.cfg.channel % self.channels].copy())

    def start(self) -> None:
        """Open the microphone. Falls back to the next matching device on failure."""
        with self._lock:
            self._frames = []
        last_error: Exception | None = None
        for device in [self.device] + [d for d in self._candidates if d != self.device]:
            try:
                if device != self.device:
                    self._select(device)
                self._open()
                return
            except Exception as exc:  # noqa: BLE001 - try the next host API
                log.warning("Cannot open input device %s: %s", device, exc)
                last_error = exc
                self._stream = None
        raise RuntimeError(f"No working input device: {last_error}")

    def _open(self) -> None:
        rate = self.cfg.sample_rate
        try:
            sd.check_input_settings(self.device, channels=self.channels, samplerate=rate)
        except Exception:
            # Device does not support 16 kHz directly; record at native rate and resample.
            rate = self.native_rate
        self._rate = rate
        stream = sd.InputStream(
            device=self.device,
            channels=self.channels,
            samplerate=rate,
            dtype="float32",
            callback=self._callback,
        )
        try:
            stream.start()
        except Exception:
            stream.close()
            raise
        self._stream = stream

    def stop(self) -> np.ndarray:
        """Stop recording and return mono float32 audio at cfg.sample_rate."""
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None
        with self._lock:
            audio = np.concatenate(self._frames) if self._frames else np.zeros(0, np.float32)
        max_len = int(self.cfg.max_seconds * self._rate)
        audio = audio[:max_len]
        if self._rate != self.cfg.sample_rate and audio.size:
            audio = resample(audio, self._rate, self.cfg.sample_rate)
        return audio.astype(np.float32)


def resample(audio: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    """Simple linear resampling; good enough for speech recognition input."""
    duration = audio.size / src_rate
    dst_len = int(duration * dst_rate)
    src_x = np.linspace(0.0, duration, num=audio.size, endpoint=False)
    dst_x = np.linspace(0.0, duration, num=dst_len, endpoint=False)
    return np.interp(dst_x, src_x, audio).astype(np.float32)


def play(audio: np.ndarray, sample_rate: int, output_device: str = "") -> None:
    device = find_device(output_device, "output")
    sd.play(audio, sample_rate, device=device)
    sd.wait()
