"""Window control through the Win32 API (ctypes only, no extra packages)."""

from __future__ import annotations

import ctypes
import logging
from ctypes import wintypes

log = logging.getLogger(__name__)

SW_MAXIMIZE, SW_MINIMIZE, SW_RESTORE = 3, 6, 9
WM_CLOSE = 0x0010


def _user32():
    return ctypes.WinDLL("user32", use_last_error=True)


def _title(hwnd: int) -> str:
    u = _user32()
    n = u.GetWindowTextLengthW(hwnd)
    buf = ctypes.create_unicode_buffer(n + 1)
    u.GetWindowTextW(hwnd, buf, n + 1)
    return buf.value


def _visible_windows() -> list[tuple[int, str]]:
    u = _user32()
    found: list[tuple[int, str]] = []

    @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    def callback(hwnd, _lparam):
        if u.IsWindowVisible(hwnd) and u.GetWindowTextLengthW(hwnd) > 0:
            title = _title(hwnd)
            if title != "Program Manager":  # the desktop itself
                found.append((hwnd, title))
        return True

    u.EnumWindows(callback, 0)
    return found


# Spoken (Russian) names -> text found in window titles or process names.
ALIASES = {
    "хром": "chrome", "гугл": "chrome", "браузер": "chrome", "эдж": "msedge", "фаерфокс": "firefox",
    "ютуб": "youtube", "телеграм": "telegram", "ватсап": "whatsapp", "вотсап": "whatsapp",
    "дискорд": "discord", "стим": "steam", "спотифай": "spotify", "проводник": "explorer",
    "блокнот": "notepad", "калькулятор": "calculator", "ворд": "winword", "эксель": "excel",
    "визуал студио": "devenv", "вс код": "code", "терминал": "terminal", "музыка": "музыка",
}


def _process_name(hwnd: int) -> str:
    pid = wintypes.DWORD()
    _user32().GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    handle = kernel32.OpenProcess(0x1000, False, pid.value)  # PROCESS_QUERY_LIMITED_INFORMATION
    if not handle:
        return ""
    try:
        buf = ctypes.create_unicode_buffer(260)
        size = wintypes.DWORD(260)
        if kernel32.QueryFullProcessImageNameW(handle, 0, buf, ctypes.byref(size)):
            return buf.value.rsplit("\\", 1)[-1].lower()
        return ""
    finally:
        kernel32.CloseHandle(handle)


def find_window(name: str) -> tuple[int, str] | None:
    """Best visible window whose title or process name contains the spoken name."""
    wanted = name.strip().lower()
    keys = {wanted, ALIASES.get(wanted, wanted)}
    for word in wanted.split():
        keys.add(ALIASES.get(word, word))
    for hwnd, title in _visible_windows():
        haystack = f"{title.lower()} {_process_name(hwnd)}"
        if any(k and k in haystack for k in keys):
            return hwnd, title
    return None


def _foreground() -> tuple[int, str] | None:
    hwnd = _user32().GetForegroundWindow()
    if not hwnd:
        return None
    title = _title(hwnd)
    # The desktop and taskbar have no useful title; do not act on them.
    return (hwnd, title) if title and title not in ("Program Manager",) else None


def _activate(hwnd: int) -> None:
    u = _user32()
    if u.IsIconic(hwnd):
        u.ShowWindow(hwnd, SW_RESTORE)
    # Windows only lets the foreground process change focus; a synthetic Alt press unlocks it.
    u.keybd_event(0x12, 0, 0, 0)
    u.SetForegroundWindow(hwnd)
    u.keybd_event(0x12, 0, 2, 0)


def window(action: str, name: str = "") -> str:
    """action: minimize | maximize | restore | close | switch | show_desktop."""
    from pynput.keyboard import Controller, Key

    if action == "show_desktop":
        kb = Controller()
        with kb.pressed(Key.cmd):
            kb.press("d")
            kb.release("d")
        return "Готово."
    if action == "switch":
        if not name:
            return "Не понял, на какое окно переключиться."
        match = find_window(name)
        if match is None:
            return f"Не нашёл окно «{name}»."
        _activate(match[0])
        log.info("Switched to window %r", match[1])
        return "Переключаю."
    target = _foreground()
    if target is None:
        return "Нет активного окна."
    hwnd, title = target
    u = _user32()
    log.info("Window %s: %r", action, title)
    if action == "minimize":
        u.ShowWindow(hwnd, SW_MINIMIZE)
    elif action == "maximize":
        u.ShowWindow(hwnd, SW_MAXIMIZE)
    elif action == "restore":
        u.ShowWindow(hwnd, SW_RESTORE)
    elif action == "close":
        # Same as clicking X: the application may ask to save work.
        u.PostMessageW(hwnd, WM_CLOSE, 0, 0)
    else:
        return "Не знаю такого действия с окном."
    return "Готово."
