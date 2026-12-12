"""Live status snapshot for the running headless process.

This function is called from the stdin reader thread when a ``control/status``
message arrives. It must not emit UI events, mutate conversation state, or wait
for the current agent turn to finish.
"""
from __future__ import annotations

from typing import Any

from system.models import get_current_model_config
from system.status_report import build_status_report
from utils import paths
from utils.mcp_manager import GLOBAL_MCP_MANAGER
from utils.memory import estimate_token_breakdown, get_context_token_limit
from utils.memory_catalog import read_memory_records
from utils.plan_mode import is_plan_mode
from utils.skills import SKILL_LOADER


def build_live_status(runtime: Any) -> dict[str, Any]:
    messages = runtime.messages_snapshot()
    try:
        memory_count = len(
            read_memory_records(paths.workspace_memory_db_file(create=False))
        )
    except Exception:
        memory_count = 0
    try:
        skills_count = len(SKILL_LOADER.skills)
    except Exception:
        skills_count = 0
    try:
        mcp_status = GLOBAL_MCP_MANAGER.get_status_info()
    except Exception:
        mcp_status = {}
    token_usage = None
    try:
        token_usage = (
            estimate_token_breakdown(
                messages,
                tools_definition=runtime.tool_definitions_snapshot(),
            ),
            get_context_token_limit(),
        )
    except Exception:
        token_usage = None
    report = build_status_report(
        messages,
        model=get_current_model_config(),
        plan_mode=runtime.plan_mode or is_plan_mode(),
        workdir=str(paths.workdir()),
        memory_count=memory_count,
        skills_count=skills_count,
        mcp_status=mcp_status,
        token_usage=token_usage,
    )
    report["session_id"] = runtime.store.active_id or ""
    report["title"] = runtime.store.active_title
    report["busy"] = runtime.is_turn_active()
    report["message_count"] = len(messages)
    return report
