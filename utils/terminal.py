"""Cross-platform terminal title and notification helpers."""

import ctypes
import sys
from typing import Any


def _safe_terminal_title(title: str) -> str:
    return "".join(character for character in title if ord(character) >= 0x20 and character != "\x7f")


def _safe_terminal_message(text: str) -> str:
    return "".join(
        " " if character in "\r\n\t" else character
        for character in text
        if character in "\r\n\t" or (ord(character) >= 0x20 and character != "\x7f")
    )


def _terminal_streams() -> list[Any]:
    streams: list[Any] = []
    for name in ("__stderr__", "stderr", "__stdout__", "stdout"):
        stream = getattr(sys, name, None)
        if stream is not None and all(stream is not previous for previous in streams):
            streams.append(stream)
    return streams


def _write_terminal_control(payload: str, *, require_tty: bool = False) -> bool:
    for stream in _terminal_streams():
        if require_tty:
            try:
                if not stream.isatty():
                    continue
            except Exception:
                continue
        try:
            stream.write(payload)
            stream.flush()
            return True
        except Exception:
            continue
    return False


def _write_ansi_terminal_title(title: str) -> None:
    payload = f"\x1b]0;{title}\x07\x1b]2;{title}\x07"
    _write_terminal_control(payload)


def write_terminal_notification(title: str, body: str = "") -> bool:
    """Notify the hosting terminal via OSC 9 / OSC 777 and a bell.

    Only interactive TTY streams are used so piped or headless output is never
    polluted with terminal control sequences.
    """
    safe_title = _safe_terminal_message(title)
    safe_body = _safe_terminal_message(body)
    payload = ""
    if safe_body:
        payload += f"\x1b]9;{safe_body}\x07"
    payload += f"\x1b]777;notify;{safe_title};{safe_body}\x07"
    payload += "\x07"
    return _write_terminal_control(payload, require_tty=True)


def set_terminal_title(title: str) -> None:
    """Set the title of the terminal hosting the current process."""
    try:
        safe_title = _safe_terminal_title(title)
        if sys.platform == "win32":
            try:
                ctypes.windll.kernel32.SetConsoleTitleW(safe_title)
                return
            except Exception:
                pass
        _write_ansi_terminal_title(safe_title)
    except Exception:
        return
