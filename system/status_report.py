"""Shared status snapshot for ``/status`` and the non-interactive CLI.

调用方负责收集运行时对象；本模块只做字段组装。保持轻量导入：不要在这里
引入 TUI、模型客户端或 MCP 管理器。
"""
from __future__ import annotations

from typing import Any


def count_session_turns(history: list) -> int:
    return sum(1 for message in history if message.get("role") == "user")


def model_payload(model: Any | None) -> dict[str, str] | None:
    if model is None:
        return None
    return {
        "model_id": str(getattr(model, "model_id", "")),
        "display_name": str(model.get_display_name()),
        "reasoning_effort": str(getattr(model, "reasoning_effort", "")),
    }


def build_status_report(
    history: list,
    *,
    model: Any | None,
    plan_mode: bool,
    workdir: str,
    memory_count: int,
    skills_count: int,
    mcp_status: dict[str, Any] | None = None,
    token_usage: tuple[dict[str, int], int] | None = None,
) -> dict[str, Any]:
    mcp = mcp_status or {}
    loaded_servers = mcp.get("loaded_servers") or []
    report: dict[str, Any] = {
        "mode": "Plan" if plan_mode else "Act",
        "model": model_payload(model),
        "workdir": workdir,
        "session_turns": count_session_turns(history),
        "memory_count": int(memory_count),
        "skills_count": int(skills_count),
        "mcp": {
            "loaded_servers": len(loaded_servers),
            "tool_count": int(mcp.get("tool_count", 0)),
        },
    }
    for key in ("config_servers", "enabled_config_servers", "disabled_servers"):
        value = mcp.get(key)
        if value is not None:
            report["mcp"][key] = list(value)
    if token_usage is not None:
        breakdown, threshold = token_usage
        total = sum(int(value) for value in breakdown.values())
        report["tokens"] = {
            "breakdown": {str(key): int(value) for key, value in breakdown.items()},
            "total": total,
            "threshold": int(threshold),
            "usage_percent": round(total / threshold * 100, 1) if threshold else 0.0,
        }
    return report
