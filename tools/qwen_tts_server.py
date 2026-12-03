"""Local HTTP server that speaks any text in the Qwen3-TTS voice.

Jarvis starts it automatically when tts.qwen_server is true. It listens on
127.0.0.1 only. POST /synthesize with {"text": "..."} returns a WAV file.

    training/qwen-tts/Scripts/python.exe tools/qwen_tts_server.py --port 5002
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from qwen_voice import DEFAULT_VOICE_DIR, QwenVoice, to_wav_bytes  # noqa: E402

log = logging.getLogger("qwen_tts_server")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--voice-dir", type=Path, default=DEFAULT_VOICE_DIR)
    parser.add_argument("--port", type=int, default=5002)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    voice = QwenVoice(args.voice_dir)
    voice.synthesize(["Проверка."])  # warm-up
    lock = threading.Lock()  # one generation at a time on the GPU

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            # Health check used by Jarvis to know when the voice is ready.
            self.send_response(200 if self.path == "/health" else 404)
            self.end_headers()

        def do_POST(self):
            if self.path != "/synthesize":
                self.send_response(404)
                self.end_headers()
                return
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            text = str(body.get("text", "")).strip()
            if not text:
                self.send_response(400)
                self.end_headers()
                return
            with lock:
                wavs, rate = voice.synthesize([text])
            data = to_wav_bytes(wavs[0], rate)
            self.send_response(200)
            self.send_header("Content-Type", "audio/wav")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, fmt, *a):
            log.info(fmt, *a)

    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    log.info("Qwen3-TTS voice server ready on http://127.0.0.1:%d", args.port)
    server.serve_forever()


if __name__ == "__main__":
    main()
