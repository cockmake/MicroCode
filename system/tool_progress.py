"""Cooperative tool output progress channel shared by TUI, simple and headless.

Tool handlers run in worker threads via ``asyncio.to_thread``; context variables
are copied into those threads, so setting a callback here lets long-running
tools push incremental output without importing any UI module.
"""

from __future__ import annotations

import contextlib
from collections.abc import Callable, Iterator
from contextvars import ContextVar

from rich.text import Text

ProgressCallback = Callable[[str], None]


class ToolProgressText(Text):
    """Live tool output tail for TUI; ``delta`` carries the newly arrived text."""

    __slots__ = ("delta",)

    def __init__(self, text: str = "", *, delta: str = "", **kwargs) -> None:
        super().__init__(text, **kwargs)
        self.delta = delta


_TOOL_PROGRESS_CALLBACK: ContextVar[ProgressCallback | None] = ContextVar(
    "makecode_tool_progress_callback",
    default=None,
)


@contextlib.contextmanager
def tool_progress_scope(callback: ProgressCallback) -> Iterator[None]:
    token = _TOOL_PROGRESS_CALLBACK.set(callback)
    try:
        yield
    finally:
        _TOOL_PROGRESS_CALLBACK.reset(token)


def emit_tool_progress(text: str) -> None:
    if not text:
        return
    callback = _TOOL_PROGRESS_CALLBACK.get()
    if callback is None:
        return
    with contextlib.suppress(Exception):
        callback(text)
