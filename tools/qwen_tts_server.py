"""Local HTTP server that speaks any text in the Qwen3-TTS voice.

Jarvis starts it automatically when tts.qwen_server is true. It listens on
127.0.0.1 only. POST /synthesize with {"text": "..."} returns a WAV file;
POST /stream returns raw 16-bit mono PCM chunks as they are generated (sample
rate in the X-Sample-Rate header), so playback can start after ~0.3 s.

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
import numpy as np  # noqa: E402

from qwen_voice import DEFAULT_VOICE_DIR, QwenVoice, to_wav_bytes  # noqa: E402


def to_pcm16(audio: np.ndarray) -> bytes:
    return (np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes()

log = logging.getLogger("qwen_tts_server")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--voice-dir", type=Path, default=DEFAULT_VOICE_DIR)
    parser.add_argument("--port", type=int, default=5002)
    parser.add_argument("--model", help="Qwen3-TTS Base model id; default: the one in voice.json")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    voice = QwenVoice(args.voice_dir, args.model)
    log.info("Model: %s", voice.model_id)
    voice.synthesize(["Проверка."])  # warm-up
    lock = threading.Lock()  # one generation at a time on the GPU

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            # Health check used by Jarvis to know when the voice is ready.
            self.send_response(200 if self.path == "/health" else 404)
            self.end_headers()

        def _text(self) -> str:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            return str(body.get("text", "")).strip()

        def do_POST(self):
            if self.path not in ("/synthesize", "/stream"):
                self.send_response(404)
                self.end_headers()
                return
            text = self._text()
            if not text:
                self.send_response(400)
                self.end_headers()
                return
            if self.path == "/stream":
                self._stream(text)
                return
            with lock:
                wavs, rate = voice.synthesize([text])
            data = to_wav_bytes(wavs[0], rate)
            self.send_response(200)
            self.send_header("Content-Type", "audio/wav")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _stream(self, text: str) -> None:
            if not voice.fast:
                self.send_response(501)  # the reference qwen-tts package cannot stream
                self.end_headers()
                return
            with lock:
                chunks = voice.stream(text)
                first, rate = next(chunks, (None, 24000))
                # No Content-Length: the body ends when the connection closes (HTTP/1.0).
                self.send_response(200)
                self.send_header("Content-Type", "audio/L16")
                self.send_header("X-Sample-Rate", str(rate))
                self.end_headers()
                try:
                    if first is not None:
                        self.wfile.write(to_pcm16(first))
                    for chunk, _ in chunks:
                        self.wfile.write(to_pcm16(chunk))
                        self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    log.info("client closed the stream early")

        def log_message(self, fmt, *a):
            log.info(fmt, *a)

    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    log.info("Qwen3-TTS voice server ready on http://127.0.0.1:%d", args.port)
    server.serve_forever()


if __name__ == "__main__":
    main()
