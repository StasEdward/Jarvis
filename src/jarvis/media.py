"""Media control through Windows' system media sessions (the same controls as the volume flyout).

Unlike media keys this knows what is playing, and "play" never pauses by accident.
Falls back to media keys if the winrt packages are missing.
"""

from __future__ import annotations

import asyncio
import logging
import os
import subprocess
import time

log = logging.getLogger(__name__)

PLAYING = 4  # GlobalSystemMediaTransportControlsSessionPlaybackStatus.PLAYING


def _manager():
    from winrt.windows.media.control import GlobalSystemMediaTransportControlsSessionManager as Manager

    return Manager


async def _session():
    manager = await _manager().request_async()
    return manager.get_current_session()


def _run(coro):
    return asyncio.run(coro)


def _press(key_name: str) -> None:
    from pynput.keyboard import Controller, Key

    kb = Controller()
    key = getattr(Key, key_name)
    kb.press(key)
    kb.release(key)


def available() -> bool:
    try:
        _manager()
        return True
    except ImportError:
        return False


def is_playing() -> bool:
    async def go():
        s = await _session()
        return bool(s) and s.get_playback_info().playback_status == PLAYING

    return _run(go())


def control(action: str) -> str:
    """action: play | pause | play_pause | next | previous | now_playing."""
    if not available():
        keys = {"play": "media_play_pause", "pause": "media_play_pause", "play_pause": "media_play_pause",
                "next": "media_next", "previous": "media_previous"}
        if action not in keys:
            return "Не могу узнать, что играет."
        _press(keys[action])
        return "Готово."

    async def go():
        s = await _session()
        if s is None:
            return None
        if action == "now_playing":
            info = await s.try_get_media_properties_async()
            title = " — ".join(x for x in (info.artist, info.title) if x)
            return f"Сейчас играет: {title}." if title else "Не знаю, что играет."
        playing = s.get_playback_info().playback_status == PLAYING
        if action == "play" and playing:
            return "Музыка уже играет."
        if action == "pause" and not playing:
            return "Музыка уже на паузе."
        method = {"play": s.try_play_async, "pause": s.try_pause_async, "play_pause": s.try_toggle_play_pause_async,
                  "next": s.try_skip_next_async, "previous": s.try_skip_previous_async}[action]
        await method()
        return "Готово."

    result = _run(go())
    return result if result is not None else "Сейчас ничего не играет."


def play_music(app_path: str = "") -> str:
    """Resume the current player, or start the music app and press play when it is ready."""
    if available():
        if _run(_session()) is not None:
            return control("play")
    path = os.path.expandvars(app_path)
    if not path or not os.path.exists(path):
        return "Не знаю, какой программой включать музыку. Укажите music_app в настройках."
    subprocess.Popen([path], close_fds=True)
    log.info("Started %s", path)
    if not available():
        return "Открываю музыку."
    deadline = time.monotonic() + 20
    while time.monotonic() < deadline:
        time.sleep(1)
        if _run(_session()) is not None:
            time.sleep(1)  # let the app finish loading its queue
            control("play")
            return "Включаю музыку."
    return "Открыл музыку, но не смог запустить воспроизведение."
