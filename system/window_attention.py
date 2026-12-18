import sys

from utils.terminal import write_terminal_notification


def request_window_attention() -> None:
    if sys.platform != "win32":
        write_terminal_notification("MakeCode", "需要你的操作")
        return

    from system.window_attention_win32 import request_window_attention_win32

    request_window_attention_win32()


def notify_turn_completed() -> None:
    if sys.platform == "win32":
        from system.window_attention_win32 import request_window_attention_win32

        request_window_attention_win32()
        return
    write_terminal_notification("MakeCode", "回合已完成")
