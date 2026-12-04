"""Pre-generate every fixed Jarvis phrase with the Qwen3-TTS voice.

Qwen3-TTS is slower than real time on Windows, so fixed replies (command
replies, volume levels, every clock time) are rendered once and Jarvis plays
the files instantly. Re-running only renders phrases that are missing.

    training/qwen-tts/Scripts/python.exe tools/build_voice_cache.py
    (first run: --reference training/voice-samples/qwen/qwen_butler.wav)
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import shutil
import sys
import time
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from qwen_voice import DEFAULT_VOICE_DIR, ROOT, QwenVoice, write_wav  # noqa: E402

BUTLER_TEXT = (
    "Добрый день. Сейчас пятнадцать часов сорок минут. "
    "Открываю блокнот. Громкость тридцать процентов. Чем ещё могу помочь?"
)


def load_phrases_module():
    # Load src/jarvis/phrases.py directly: importing the jarvis package would pull in audio libraries.
    spec = importlib.util.spec_from_file_location("jarvis_phrases", ROOT / "src" / "jarvis" / "phrases.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def file_name(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:16] + ".wav"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--voice-dir", type=Path, default=DEFAULT_VOICE_DIR)
    parser.add_argument("--reference", type=Path, help="reference clip for a new voice")
    parser.add_argument("--reference-text", default=BUTLER_TEXT)
    parser.add_argument("--model", default="Qwen/Qwen3-TTS-12Hz-1.7B-Base")
    parser.add_argument("--batch", type=int, default=8)  # 16 spills past 16 GB VRAM with a 10 s reference: 4x slower
    parser.add_argument("--limit", type=int, default=0, help="render at most N phrases (for testing)")
    args = parser.parse_args()

    voice_dir: Path = args.voice_dir
    voice_dir.mkdir(parents=True, exist_ok=True)
    if args.reference:
        shutil.copy(args.reference, voice_dir / "reference.wav")
        meta = {"model": args.model, "reference": "reference.wav", "reference_text": args.reference_text}
        (voice_dir / "voice.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    config = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    replies = [c.get("reply", "") for c in config.get("commands") or []]
    phrases = load_phrases_module().cacheable_phrases(replies)

    index_path = voice_dir / "index.json"
    index = json.loads(index_path.read_text(encoding="utf-8")) if index_path.exists() else {}
    todo = [(shown, spoken) for shown, spoken in phrases.items()
            if shown not in index or not (voice_dir / index[shown]).exists()]
    if args.limit:
        todo = todo[: args.limit]
    print(f"{len(phrases)} phrases, {len(todo)} to render")
    if not todo:
        return

    voice = QwenVoice(voice_dir)
    start = time.perf_counter()
    for i in range(0, len(todo), args.batch):
        batch = todo[i: i + args.batch]
        wavs, rate = voice.synthesize([spoken for _, spoken in batch])
        for (shown, _), audio in zip(batch, wavs):
            name = file_name(shown)
            write_wav(voice_dir / name, audio, rate)
            index[shown] = name
        index_path.write_text(json.dumps(index, ensure_ascii=False, indent=0), encoding="utf-8")
        done = i + len(batch)
        rate_s = (time.perf_counter() - start) / done
        print(f"{done}/{len(todo)}  {rate_s:.2f} s per phrase, ~{rate_s * (len(todo) - done) / 60:.0f} min left", flush=True)


if __name__ == "__main__":
    main()
