"""Text-to-speech: pre-rendered Qwen3-TTS phrases, a live Qwen3-TTS server, Piper fallback.

Order for every sentence:
  1. the voice cache (models/voice-cache/<voice>/index.json) - instant;
  2. the local Qwen3-TTS server (tools/qwen_tts_server.py) - same voice, streamed: first sound ~0.3 s;
  3. Piper - instant, different voice; used while the server is starting or down.
"""

from __future__ import annotations

import io
import json
import logging
import re
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import wave
from pathlib import Path

import numpy as np

from .audio import TAIL_SECONDS, find_device, play
from .config import PROJECT_ROOT, TtsConfig

log = logging.getLogger(__name__)

# Split after . ! ? followed by a space, keeping the punctuation with the sentence.
_SENTENCE_END = re.compile(r"(?<=[.!?…])\s+")


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENTENCE_END.split(text.strip()) if s.strip()]


def decode_wav(source) -> tuple[np.ndarray, int]:
    with wave.open(source, "rb") as w:
        rate = w.getframerate()
        pcm = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
    return pcm.astype(np.float32) / 32768.0, rate


def _resolve(path: str) -> Path:
    p = Path(path)
    return p if p.is_absolute() else PROJECT_ROOT / p


_job = None


def _kill_with_parent(proc: subprocess.Popen) -> None:
    """Put the server in a Windows job that is killed when Jarvis exits in any way
    (closed console window, crash, logoff), so it never keeps ~4 GB of VRAM for nothing."""
    global _job
    if sys.platform != "win32":
        return
    import ctypes
    from ctypes import wintypes

    class IO_COUNTERS(ctypes.Structure):
        _fields_ = [(n, ctypes.c_ulonglong) for n in (
            "ReadOperationCount", "WriteOperationCount", "OtherOperationCount",
            "ReadTransferCount", "WriteTransferCount", "OtherTransferCount")]

    class BASIC_LIMIT(ctypes.Structure):
        _fields_ = [("PerProcessUserTimeLimit", ctypes.c_longlong), ("PerJobUserTimeLimit", ctypes.c_longlong),
                    ("LimitFlags", wintypes.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
                    ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wintypes.DWORD),
                    ("Affinity", ctypes.c_size_t), ("PriorityClass", wintypes.DWORD),
                    ("SchedulingClass", wintypes.DWORD)]

    class EXTENDED_LIMIT(ctypes.Structure):
        _fields_ = [("BasicLimitInformation", BASIC_LIMIT), ("IoInfo", IO_COUNTERS),
                    ("ProcessMemoryLimit", ctypes.c_size_t), ("JobMemoryLimit", ctypes.c_size_t),
                    ("PeakProcessMemoryUsed", ctypes.c_size_t), ("PeakJobMemoryUsed", ctypes.c_size_t)]

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateJobObjectW.restype = wintypes.HANDLE
    handle = wintypes.HANDLE(int(proc._handle))  # type: ignore[attr-defined]  # Windows Popen handle
    try:
        if _job is None:
            job = kernel32.CreateJobObjectW(None, None)
            info = EXTENDED_LIMIT()
            info.BasicLimitInformation.LimitFlags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
            if not kernel32.SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info)):
                raise OSError(ctypes.get_last_error())
            _job = job
        if not kernel32.AssignProcessToJobObject(wintypes.HANDLE(_job), handle):
            raise OSError(ctypes.get_last_error())
    except OSError as exc:
        log.warning("Could not tie the TTS server to Jarvis (it may outlive a crash): %s", exc)
    finally:
        # The process was created suspended so the venv launcher's child joins the job too.
        ctypes.WinDLL("ntdll").NtResumeProcess(handle)


class TextToSpeech:
    def __init__(self, cfg: TtsConfig):
        self.cfg = cfg
        self.voice = None
        self.cache: dict[str, Path] = {}
        self._server_ready = False
        self._can_stream = True
        self._server_proc: subprocess.Popen | None = None
        # Timers speak from their own thread: one sentence stream at a time.
        self._say_lock = threading.Lock()
        self._interrupt = threading.Event()
        if not cfg.enabled:
            return
        self._load_cache()
        self._load_piper()
        if cfg.qwen_server:
            threading.Thread(target=self._start_server, daemon=True).start()

    # --- setup -----------------------------------------------------------------

    def _load_cache(self) -> None:
        if not self.cfg.cache:
            return
        voice_dir = _resolve(self.cfg.cache)
        index = voice_dir / "index.json"
        if not index.exists():
            log.warning("Voice cache not found at %s (build it with tools/build_voice_cache.py)", index)
            return
        entries = json.loads(index.read_text(encoding="utf-8"))
        self.cache = {text: voice_dir / name for text, name in entries.items()}
        log.info("Voice cache: %d phrases", len(self.cache))

    def _load_piper(self) -> None:
        model_path = _resolve(self.cfg.voices_dir) / f"{self.cfg.voice}.onnx"
        if not model_path.exists():
            log.warning("Piper voice not found at %s. Run: uv run jarvis-download-voice", model_path)
            return
        from piper import PiperVoice

        self.voice = PiperVoice.load(model_path)
        log.info("Piper fallback voice %s loaded", self.cfg.voice)

    def _server_alive(self) -> bool:
        try:
            with urllib.request.urlopen(f"{self.cfg.qwen_url}/health", timeout=1) as r:
                return r.status == 200
        except (urllib.error.URLError, OSError):
            return False

    def _start_server(self) -> None:
        """Start tools/qwen_tts_server.py in its own environment unless it already runs."""
        if not self._server_alive():
            python = _resolve(self.cfg.qwen_python)
            script = PROJECT_ROOT / "tools" / "qwen_tts_server.py"
            if not python.exists():
                log.warning("Qwen3-TTS environment not found at %s; using Piper for live phrases", python)
                return
            port = self.cfg.qwen_url.rstrip("/").rsplit(":", 1)[-1]
            args = [str(python), str(script), "--voice-dir", str(_resolve(self.cfg.cache)), "--port", port]
            if self.cfg.qwen_model:
                args += ["--model", self.cfg.qwen_model]
            log_file = open(PROJECT_ROOT / "qwen_tts_server.log", "ab")
            self._server_proc = subprocess.Popen(
                args,
                stdout=log_file,
                stderr=subprocess.STDOUT,
                # Suspended until it is in the kill-on-exit job (see _kill_with_parent).
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0) | (0x4 if sys.platform == "win32" else 0),
            )
            _kill_with_parent(self._server_proc)
            log.info("Starting Qwen3-TTS server (pid %d), Piper speaks until it is ready", self._server_proc.pid)
            deadline = time.monotonic() + 300
            while time.monotonic() < deadline and not self._server_alive():
                if self._server_proc.poll() is not None:
                    log.warning("Qwen3-TTS server exited; see qwen_tts_server.log")
                    return
                time.sleep(2)
        self._server_ready = self._server_alive()
        log.info("Qwen3-TTS server %s", "ready" if self._server_ready else "did not start in time")

    def close(self) -> None:
        if self._server_proc and self._server_proc.poll() is None:
            self._server_proc.terminate()

    # --- synthesis ---------------------------------------------------------------

    def _from_server(self, sentence: str) -> tuple[np.ndarray, int] | None:
        if not self._server_ready:
            return None
        req = urllib.request.Request(
            f"{self.cfg.qwen_url}/synthesize",
            data=json.dumps({"text": sentence}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return decode_wav(io.BytesIO(r.read()))
        except (urllib.error.URLError, OSError, wave.Error) as exc:
            log.warning("Qwen3-TTS server failed (%s); falling back to Piper", exc)
            self._server_ready = self._server_alive()
            return None

    def _from_piper(self, sentence: str) -> tuple[np.ndarray, int] | None:
        if self.voice is None:
            return None
        chunks = list(self.voice.synthesize(sentence))
        if not chunks:
            return None
        return np.concatenate([c.audio_float_array for c in chunks]), chunks[0].sample_rate

    def render(self, sentence: str) -> tuple[np.ndarray, int] | None:
        cached = self.cache.get(sentence)
        if cached is not None and cached.exists():
            return decode_wav(str(cached))
        return self._from_server(sentence) or self._from_piper(sentence)

    def _stream_from_server(self, sentence: str) -> bool:
        """Play the sentence while the server is still generating it. False if not possible."""
        if not (self._server_ready and self._can_stream):
            return False
        import sounddevice as sd

        req = urllib.request.Request(
            f"{self.cfg.qwen_url}/stream",
            data=json.dumps({"text": sentence}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                rate = int(r.headers.get("X-Sample-Rate", "24000"))
                device = find_device(self.cfg.output_device, "output")
                with sd.OutputStream(samplerate=rate, channels=1, dtype="float32", device=device, latency="high") as out:
                    leftover = b""
                    while True:
                        data = r.read(9600)  # 0.2 s of 24 kHz 16-bit audio
                        if not data or self._interrupt.is_set():
                            break
                        data = leftover + data
                        cut = len(data) - len(data) % 2
                        leftover = data[cut:]
                        pcm = np.frombuffer(data[:cut], dtype="<i2").astype(np.float32) / 32768.0
                        out.write(pcm.reshape(-1, 1))
                    if not self._interrupt.is_set():
                        out.write(np.zeros((int(rate * TAIL_SECONDS), 1), np.float32))  # see audio.TAIL_SECONDS
            return True
        except urllib.error.HTTPError as exc:
            if exc.code == 501:
                log.info("Qwen3-TTS server cannot stream; using whole sentences")
                self._can_stream = False
            else:
                log.warning("Qwen3-TTS stream failed (%s)", exc)
            return False
        except (urllib.error.URLError, OSError) as exc:
            log.warning("Qwen3-TTS stream failed (%s); falling back", exc)
            self._server_ready = self._server_alive()
            return False

    def interrupt(self) -> None:
        """Stop speaking as soon as possible (called from another thread)."""
        self._interrupt.set()

    def reset_interrupt(self) -> None:
        self._interrupt.clear()

    def say(self, text: str) -> None:
        if not text:
            return
        with self._say_lock:
            self._say(text)

    def _say(self, text: str) -> None:
        print(f"Jarvis: {text}")
        if not self.cfg.enabled:
            return
        for sentence in split_sentences(text):
            if self._interrupt.is_set():
                log.info("Speech interrupted")
                return
            cached = self.cache.get(sentence)
            if cached is not None and cached.exists():
                play(*decode_wav(str(cached)), self.cfg.output_device, stop=self._interrupt)
                continue
            if self._stream_from_server(sentence):
                continue
            result = self._from_server(sentence) or self._from_piper(sentence)
            if result is not None and not self._interrupt.is_set():
                play(result[0], result[1], self.cfg.output_device, stop=self._interrupt)


def download_voice() -> None:
    """Console entry point: download the configured Piper voice (needs internet once)."""
    import sys

    from .config import load_config

    cfg = load_config().tts
    target = _resolve(cfg.voices_dir)
    target.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [sys.executable, "-m", "piper.download_voices", "--download-dir", str(target), cfg.voice],
        check=True,
    )
    print(f"Voice saved to {target}")
