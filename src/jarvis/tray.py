"""System tray icon, single-instance lock and Windows autostart."""

from __future__ import annotations

import logging
import os
import sys
import threading
from pathlib import Path

from .config import PROJECT_ROOT

log = logging.getLogger(__name__)

LOG_FILE = PROJECT_ROOT / "jarvis.log"
_COLORS = {"idle": (40, 160, 255), "listening": (60, 200, 90), "busy": (255, 170, 0), "muted": (130, 130, 130)}
_TITLES = {"idle": "Jarvis: waiting for the wake word", "listening": "Jarvis: listening",
           "busy": "Jarvis: thinking / speaking", "muted": "Jarvis: microphone muted"}


def _image(color: tuple[int, int, int]):
    from PIL import Image, ImageDraw

    img = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    draw.ellipse((4, 4, 60, 60), fill=color + (255,))
    draw.ellipse((22, 22, 42, 42), fill=(255, 255, 255, 255))
    return img


class Tray:
    """Tray icon with Mute / Open log / Quit. All methods are safe to call from any thread."""

    def __init__(self):
        import pystray

        self.muted = threading.Event()
        self.quit = threading.Event()
        self._state = "idle"
        self._images = {name: _image(color) for name, color in _COLORS.items()}
        menu = pystray.Menu(
            pystray.MenuItem("Mute microphone", self._toggle_mute, checked=lambda _item: self.muted.is_set()),
            pystray.MenuItem("Open log", self._open_log),
            pystray.MenuItem("Quit Jarvis", self._quit),
        )
        self.icon = pystray.Icon("jarvis", self._images["idle"], _TITLES["idle"], menu)
        self.icon.run_detached()

    def set_state(self, state: str) -> None:
        """idle | listening | busy (muted is shown automatically)."""
        self._state = state
        shown = "muted" if self.muted.is_set() and state == "idle" else state
        self.icon.icon = self._images[shown]
        self.icon.title = _TITLES[shown]

    def _toggle_mute(self, _icon=None, _item=None) -> None:
        if self.muted.is_set():
            self.muted.clear()
        else:
            self.muted.set()
        log.info("Microphone %s from the tray", "muted" if self.muted.is_set() else "unmuted")
        self.set_state(self._state)

    def _open_log(self, _icon=None, _item=None) -> None:
        if LOG_FILE.exists():
            os.startfile(LOG_FILE)  # type: ignore[attr-defined]  # Windows only

    def _quit(self, _icon=None, _item=None) -> None:
        self.quit.set()

    def stop(self) -> None:
        self.icon.stop()


# --- single instance -------------------------------------------------------------

_mutex = None


def acquire_single_instance() -> bool:
    """False if another Jarvis is already running (two would fight over the microphone)."""
    global _mutex
    if sys.platform != "win32":
        return True
    import ctypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateMutexW.restype = ctypes.c_void_p
    _mutex = kernel32.CreateMutexW(None, False, "Local\\JarvisVoiceAssistant")
    return ctypes.get_last_error() != 183  # ERROR_ALREADY_EXISTS


# --- autostart -------------------------------------------------------------------


def _startup_script() -> Path:
    return Path(os.environ["APPDATA"]) / "Microsoft" / "Windows" / "Start Menu" / "Programs" / "Startup" / "Jarvis.vbs"


def install_autostart() -> Path:
    """Start Jarvis hidden, with the tray icon, when the user logs in to Windows."""
    exe = Path(sys.executable).with_name("jarvis.exe")
    if not exe.exists():
        raise SystemExit(f"{exe} not found; run `uv sync` first")
    script = _startup_script()
    # Window style 0 = hidden console; the tray icon is the only visible part.
    script.write_text(
        'Set sh = CreateObject("WScript.Shell")\r\n'
        f'sh.CurrentDirectory = "{PROJECT_ROOT}"\r\n'
        f'sh.Run """{exe}"" --tray", 0, False\r\n',
        encoding="utf-16",
        newline="",  # the text already has CRLF line ends
    )
    return script


def remove_autostart() -> bool:
    script = _startup_script()
    if script.exists():
        script.unlink()
        return True
    return False
