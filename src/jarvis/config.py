"""Configuration loading for Jarvis."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "config.yaml"


@dataclass
class AudioConfig:
    # Substring of the input device name; empty string means the system default.
    input_device: str = "reSpeaker"
    # Channel to use from a multi-channel device (XVF3800 6ch firmware: 1 = ASR beam).
    channel: int = 0
    sample_rate: int = 16000
    max_seconds: float = 15.0


@dataclass
class SttConfig:
    model: str = "large-v3-turbo"
    language: str = "ru"
    # "auto" tries CUDA first and falls back to CPU.
    device: str = "auto"
    compute_type: str = "auto"
    # Higher beam = more accurate, slightly slower (on GPU the difference is ~0.1 s).
    beam_size: int = 5
    # Extra words to bias recognition towards; command phrases are added automatically.
    hotwords: str = "Джарвис громкость погромче потише выключи звук пауза следующий трек который час"


@dataclass
class TtsConfig:
    enabled: bool = True
    voice: str = "ru_RU-irina-medium"
    voices_dir: str = "models/piper"
    output_device: str = ""
    # Pre-rendered Qwen3-TTS phrases (tools/build_voice_cache.py); empty = none.
    cache: str = "models/voice-cache/butler"
    # Speak other text in the same voice via tools/qwen_tts_server.py (~0.6-1.3 s per sentence).
    qwen_server: bool = True
    qwen_url: str = "http://127.0.0.1:5002"
    qwen_python: str = "training/fqtts/Scripts/python.exe"
    qwen_model: str = ""  # empty: the model from the voice cache's voice.json


@dataclass
class WakeConfig:
    enabled: bool = True
    # Shown in the console; must match what the model was trained on.
    phrase: str = "Джарвис"
    model: str = "models/wakeword/jarvis_ru.onnx"
    threshold: float = 0.6
    # End the command after this much silence once speech has started.
    silence_ms: int = 800
    # Give up if nothing is said this many seconds after the wake word.
    no_speech_timeout: float = 5.0
    # After an answer, keep listening this many seconds for a follow-up without the wake word (0 = off).
    follow_up_seconds: float = 4.0
    beep: bool = True


@dataclass
class LlmConfig:
    enabled: bool = True
    model: str = "qwen3.5:9b"
    url: str = "http://127.0.0.1:11434"
    # How long Ollama keeps the model in VRAM after the last request.
    keep_alive: str = "30m"
    temperature: float = 0.2
    # Forget the conversation after this many seconds of silence.
    memory_seconds: int = 120
    max_history: int = 12
    timeout: float = 60.0


@dataclass
class Config:
    hotkey: str = "f9"
    wake: WakeConfig = field(default_factory=WakeConfig)
    audio: AudioConfig = field(default_factory=AudioConfig)
    stt: SttConfig = field(default_factory=SttConfig)
    tts: TtsConfig = field(default_factory=TtsConfig)
    llm: LlmConfig = field(default_factory=LlmConfig)
    match_threshold: int = 75
    # Default city for weather requests (Open-Meteo, needs internet).
    weather_city: str = ""
    # App started by "включи музыку" when no player is open.
    music_app: str = ""
    # Keep the conversation journal this many days (notes are kept until forgotten).
    memory_days: int = 90
    # Ollama embedding model for search by meaning (runs on the CPU); empty = search by words only.
    memory_embed_model: str = "qwen3-embedding:0.6b"
    commands: list[dict[str, Any]] = field(default_factory=list)


def _build(cls: type, data: dict[str, Any] | None):
    data = data or {}
    known = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
    return cls(**known)


def load_config(path: Path | None = None) -> Config:
    path = path or DEFAULT_CONFIG
    with open(path, encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    return Config(
        hotkey=str(raw.get("hotkey", "f9")),
        wake=_build(WakeConfig, raw.get("wake")),
        audio=_build(AudioConfig, raw.get("audio")),
        stt=_build(SttConfig, raw.get("stt")),
        tts=_build(TtsConfig, raw.get("tts")),
        llm=_build(LlmConfig, raw.get("llm")),
        match_threshold=int(raw.get("match_threshold", 75)),
        weather_city=str(raw.get("weather_city") or ""),
        music_app=str(raw.get("music_app") or ""),
        memory_days=int(raw.get("memory_days", 90)),
        memory_embed_model=str(raw.get("memory_embed_model", "qwen3-embedding:0.6b") or ""),
        commands=list(raw.get("commands") or []),
    )
