"""Microphone capture and audio playback."""

from __future__ import annotations

import logging
import queue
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


BLOCK_SAMPLES = 1280  # 80 ms at 16 kHz: one wake word model step


class MicStream:
    """Continuous microphone stream delivering mono float32 blocks at cfg.sample_rate.

    Each item in `blocks` is BLOCK_SAMPLES long. Opens the best matching device and
    falls back to the next host API if it fails.
    """

    def __init__(self, cfg: AudioConfig):
        self.cfg = cfg
        self.blocks: queue.Queue[np.ndarray] = queue.Queue(maxsize=500)
        self._stream: sd.InputStream | None = None
        self._candidates = find_devices(cfg.input_device, "input")

    def _describe(self, device: int | None) -> tuple[int, int]:
        info = sd.query_devices(device, "input")
        channels = max(1, min(int(info["max_input_channels"]), self.cfg.channel + 1))
        api = sd.query_hostapis(info["hostapi"])["name"]
        log.info(
            "Input device: %s [%s] (channels used: %d, picking channel %d)",
            info["name"], api, channels, self.cfg.channel,
        )
        return channels, int(info["default_samplerate"])

    def start(self) -> None:
        last_error: Exception | None = None
        for device in self._candidates:
            try:
                self._open(device)
                return
            except Exception as exc:  # noqa: BLE001 - try the next host API
                log.warning("Cannot open input device %s: %s", device, exc)
                last_error = exc
        raise RuntimeError(f"No working input device: {last_error}")

    def _open(self, device: int | None) -> None:
        channels, native_rate = self._describe(device)
        target = self.cfg.sample_rate
        rate = target
        try:
            sd.check_input_settings(device, channels=channels, samplerate=target)
        except Exception:
            # Device does not support 16 kHz directly; record at native rate and resample.
            rate = native_rate
        ratio = rate / target
        int_ratio = int(ratio) if ratio == int(ratio) else 0
        blocksize = int(round(BLOCK_SAMPLES * ratio))
        channel = self.cfg.channel % channels

        def callback(indata, frames, time_info, status):
            if status:
                log.debug("Input status: %s", status)
            mono = indata[:, channel]
            if int_ratio > 1:
                # Average groups of samples: cheap low-pass + decimation (e.g. 48k -> 16k).
                block = mono[: frames - frames % int_ratio].reshape(-1, int_ratio).mean(axis=1)
            elif rate != target:
                block = resample(mono, rate, target)
            else:
                block = mono.copy()
            try:
                self.blocks.put_nowait(block.astype(np.float32))
            except queue.Full:
                pass  # Consumer is busy (e.g. transcribing); drop audio rather than block.

        stream = sd.InputStream(
            device=device,
            channels=channels,
            samplerate=rate,
            blocksize=blocksize,
            dtype="float32",
            callback=callback,
        )
        try:
            stream.start()
        except Exception:
            stream.close()
            raise
        self._stream = stream
        log.info("Microphone open at %d Hz (block %d samples)", rate, blocksize)

    def flush(self) -> None:
        """Drop buffered audio (e.g. after Jarvis finished speaking)."""
        while True:
            try:
                self.blocks.get_nowait()
            except queue.Empty:
                return

    def stop(self) -> None:
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None


def resample(audio: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    """Simple linear resampling; good enough for speech recognition input."""
    duration = audio.size / src_rate
    dst_len = int(duration * dst_rate)
    src_x = np.linspace(0.0, duration, num=audio.size, endpoint=False)
    dst_x = np.linspace(0.0, duration, num=dst_len, endpoint=False)
    return np.interp(dst_x, src_x, audio).astype(np.float32)


# Silence appended to every sound: Windows audio drivers drop the last buffer when a
# stream stops, which cut off the end of Jarvis's last word.
TAIL_SECONDS = 0.3


def play(audio: np.ndarray, sample_rate: int, output_device: str = "", wait: bool = True,
         stop: threading.Event | None = None, tail: bool = True) -> None:
    """Play a sound; with `stop`, playback ends early as soon as the event is set."""
    device = find_device(output_device, "output")
    if tail:
        audio = np.concatenate([audio.astype(np.float32), np.zeros(int(sample_rate * TAIL_SECONDS), np.float32)])
    sd.play(audio, sample_rate, device=device)
    if not wait:
        return
    if stop is None:
        sd.wait()
        return
    stream = sd.get_stream()
    while stream.active:
        if stop.wait(0.03):
            sd.stop()
            return


def beep(output_device: str = "", freq: float = 880.0, seconds: float = 0.12) -> None:
    """Short confirmation tone played after the wake word."""
    rate = 24000
    t = np.arange(int(rate * seconds)) / rate
    tone = 0.2 * np.sin(2 * np.pi * freq * t) * np.hanning(t.size)
    play(tone.astype(np.float32), rate, output_device, wait=True, tail=False)
