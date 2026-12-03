"""Check the pre-rendered voice cache by transcribing every clip with Whisper.

Qwen3-TTS occasionally swallows or repeats words. This flags clips whose
transcript does not match the phrase so they can be deleted and re-rendered
(delete the line from index.json and run build_voice_cache.py again).

    uv run --no-sync python tools/check_voice_cache.py [--fix]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from rapidfuzz import fuzz

from jarvis.commands import normalize
from jarvis.config import load_config
import re

from jarvis.phrases import cacheable_phrases, number_words
from jarvis.stt import SpeechToText
from jarvis.tts import decode_wav, _resolve
from jarvis.audio import resample


def canonical(text: str) -> str:
    """Spell digits as words and ignore gender, so "0 часов 21 минута" equals "ноль часов двадцать одна минута"."""
    text = re.sub(r"\d+", lambda m: number_words(int(m.group())) if int(m.group()) <= 100 else m.group(), normalize(text))
    return re.sub(r"\bодна\b", "один", re.sub(r"\bдве\b", "два", text))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--threshold", type=int, default=80)
    parser.add_argument("--fix", action="store_true", help="drop bad clips from index.json so they are re-rendered")
    args = parser.parse_args()

    cfg = load_config()
    voice_dir = _resolve(cfg.tts.cache)
    index_path = voice_dir / "index.json"
    index = json.loads(index_path.read_text(encoding="utf-8"))
    spoken = cacheable_phrases([c.get("reply", "") for c in cfg.commands])
    stt = SpeechToText(cfg.stt)

    bad = []
    for i, (shown, name) in enumerate(index.items(), 1):
        audio, rate = decode_wav(str(voice_dir / name))
        heard = canonical(stt.transcribe(resample(audio, rate, 16000)))
        score = fuzz.ratio(heard, canonical(spoken.get(shown, shown)))
        if score < args.threshold:
            bad.append(shown)
            print(f"BAD {score:3.0f}  {shown!r}  heard {heard!r}")
        if i % 200 == 0:
            print(f"{i}/{len(index)} checked, {len(bad)} bad")
    print(f"done: {len(bad)} of {len(index)} clips look wrong")
    if args.fix and bad:
        for shown in bad:
            index.pop(shown, None)
        index_path.write_text(json.dumps(index, ensure_ascii=False, indent=0), encoding="utf-8")
        print("removed them from index.json; run build_voice_cache.py to re-render")


if __name__ == "__main__":
    main()
