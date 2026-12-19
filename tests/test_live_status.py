import asyncio
from types import SimpleNamespace

from system import live_status


class FakeStore:
    active_id = "conv_test"
    active_title = "demo"


class FakeRuntime:
    plan_mode = False
    store = FakeStore()

    def messages_snapshot(self):
        return [
            {"role": "user", "content": "hello"},
            {"role": "assistant", "content": "hi"},
            {"role": "user", "content": "again"},
        ]

    def tool_definitions_snapshot(self):
        return [{"name": "Read"}]

    def is_turn_active(self):
        return True


def test_build_live_status_uses_runtime_and_workspace_state(monkeypatch, tmp_path):
    model = SimpleNamespace(
        model_id="model-x",
        reasoning_effort="high",
        get_display_name=lambda: "api.example.com",
    )
    monkeypatch.setattr(live_status, "get_current_model_config", lambda: model)
    monkeypatch.setattr(live_status, "is_plan_mode", lambda: False)
    monkeypatch.setattr(live_status.paths, "workdir", lambda: tmp_path)
    monkeypatch.setattr(
        live_status,
        "read_memory_records",
        lambda path: [{"id": "1"}, {"id": "2"}],
    )
    monkeypatch.setattr(
        live_status,
        "SKILL_LOADER",
        SimpleNamespace(skills={"alpha": {}, "beta": {}}),
    )
    monkeypatch.setattr(
        live_status,
        "GLOBAL_MCP_MANAGER",
        SimpleNamespace(
            get_status_info=lambda: {
                "loaded_servers": ["demo"],
                "tool_count": 3,
                "config_servers": ["demo", "off"],
                "enabled_config_servers": ["demo"],
                "disabled_servers": ["off"],
            }
        ),
    )
    monkeypatch.setattr(live_status, "get_context_token_limit", lambda: 10_000)
    monkeypatch.setattr(
        live_status,
        "estimate_token_breakdown",
        lambda messages, tools_definition=None: {
            "user": 40,
            "assistant": 50,
            "tool": 10,
        },
    )

    status = live_status.build_live_status(FakeRuntime())

    assert status["session_id"] == "conv_test"
    assert status["title"] == "demo"
    assert status["busy"] is True
    assert status["message_count"] == 3
    assert status["mode"] == "Act"
    assert status["model"] == {
        "model_id": "model-x",
        "display_name": "api.example.com",
        "reasoning_effort": "high",
    }
    assert status["workdir"] == str(tmp_path)
    assert status["session_turns"] == 2
    assert status["memory_count"] == 2
    assert status["skills_count"] == 2
    assert status["mcp"]["loaded_servers"] == 1
    assert status["mcp"]["tool_count"] == 3
    assert status["mcp"]["disabled_servers"] == ["off"]
    assert status["tokens"]["total"] == 100
    assert status["tokens"]["threshold"] == 10_000
    assert status["tokens"]["usage_percent"] == 1.0


def test_build_live_status_exposes_responses_reasoning_length(monkeypatch, tmp_path):
    from system.models import ModelConfig
    from utils import memory as memory_module

    model = ModelConfig(
        base_url="https://example.com",
        api_key="key",
        model_id="model-x",
        message_format="openai_responses",
    )
    messages = [
        {"role": "user", "content": "hello"},
        {
            "role": "assistant",
            "content": "hi",
            "message_metadata": {
                "source_format": "openai_responses",
                "source_model": "model-x",
                "native_blocks": [{
                    "type": "reasoning",
                    "id": "rs_1",
                    "summary": [],
                    "content": [{"type": "reasoning_text", "text": "reasoning body"}],
                }],
            },
        },
    ]

    class Runtime(FakeRuntime):
        def messages_snapshot(self):
            return messages

    monkeypatch.setattr(live_status, "get_current_model_config", lambda: model)
    monkeypatch.setattr(memory_module, "get_current_model_config", lambda: model)
    monkeypatch.setattr(live_status, "is_plan_mode", lambda: False)
    monkeypatch.setattr(live_status.paths, "workdir", lambda: tmp_path)
    monkeypatch.setattr(live_status, "read_memory_records", lambda path: [])
    monkeypatch.setattr(
        live_status,
        "SKILL_LOADER",
        SimpleNamespace(skills={}, all_skills={}),
    )
    monkeypatch.setattr(
        live_status,
        "GLOBAL_MCP_MANAGER",
        SimpleNamespace(get_status_info=dict),
    )
    monkeypatch.setattr(live_status, "get_context_token_limit", lambda: 100_000)

    status = live_status.build_live_status(Runtime())

    assert status["tokens"]["breakdown"]["reasoning"] > 0


def test_restored_runtime_status_and_first_usage_share_tool_definitions(
    monkeypatch,
    tmp_path,
):
    import system.agent_runtime as runtime_module
    import utils.llm_client as llm_client_module
    import utils.memory as memory_module
    from system.agent_runtime import AgentRuntime
    from system.models import ModelConfig
    from system.tool_registry import ToolRegistry
    from utils.conversations import ConversationStore

    model = ModelConfig(
        base_url="https://example.com",
        api_key="key",
        model_id="model-x",
        message_format="openai_responses",
    )
    mcp_manager = SimpleNamespace(
        get_tools=list,
        get_registry_snapshot=lambda: ([], {}),
        get_status_info=lambda: {
            "loaded_servers": [],
            "tool_count": 0,
        },
    )
    monkeypatch.setattr(memory_module, "get_current_model_config", lambda: model)
    monkeypatch.setattr(llm_client_module, "get_current_model_config", lambda: model)
    monkeypatch.setattr(runtime_module, "get_current_model_config", lambda: model)
    monkeypatch.setattr(live_status, "get_current_model_config", lambda: model)
    monkeypatch.setattr(runtime_module, "get_memory_pre_recall", lambda: False)
    monkeypatch.setattr(runtime_module, "inject_project_instructions", lambda *args, **kwargs: None)
    monkeypatch.setattr(runtime_module, "is_plan_mode", lambda: False)
    monkeypatch.setattr(live_status, "is_plan_mode", lambda: False)
    monkeypatch.setattr(runtime_module, "GLOBAL_MCP_MANAGER", mcp_manager)
    monkeypatch.setattr(live_status, "GLOBAL_MCP_MANAGER", mcp_manager)
    monkeypatch.setattr(runtime_module.paths, "workdir", lambda: tmp_path)
    monkeypatch.setattr(live_status.paths, "workdir", lambda: tmp_path)
    monkeypatch.setattr(live_status, "read_memory_records", lambda path: [])
    monkeypatch.setattr(
        live_status,
        "SKILL_LOADER",
        SimpleNamespace(skills={}, all_skills={}),
    )
    monkeypatch.setattr(live_status, "get_context_token_limit", lambda: 100_000)
    monkeypatch.setattr(
        runtime_module.tasks_module,
        "activate_conversation",
        lambda *args, **kwargs: None,
    )
    monkeypatch.setattr(
        runtime_module.teams_module,
        "activate_conversation",
        lambda *args, **kwargs: None,
    )
    monkeypatch.setattr(
        runtime_module.SKILL_LOADER,
        "refresh_workspace",
        lambda *args, **kwargs: None,
    )

    captured = {}

    class FormattingClient:
        def format_tools(self, tools):
            return llm_client_module.format_tools_for_current_model(tools)

        def append_assistant_message(self, messages, raw_message):
            messages.append(raw_message)

        def format_tool_result(self, tool_id, tool_name, output):
            return {
                "role": "tool",
                "tool_call_id": tool_id,
                "name": tool_name,
                "content": output,
            }

        async def generate_stream(self, messages, tools):
            captured["definitions"] = list(tools)
            yield {
                "type": "done",
                "result": SimpleNamespace(
                    text="ok",
                    tool_calls=[],
                    assistant_message={"role": "assistant", "content": "ok"},
                    usage={"input_tokens": 10, "output_tokens": 2},
                ),
            }

    store = ConversationStore(tmp_path / "conversations")
    path = store.save_messages(
        [
            {"role": "system", "content": "system prompt"},
            {"role": "user", "content": "previous question"},
            {"role": "assistant", "content": "previous answer"},
        ]
    )
    snapshot = store.load(path)
    events = []
    runtime = AgentRuntime(
        store=ConversationStore(tmp_path / "conversations"),
        registry=ToolRegistry(include_ask_user=False),
        llm_client_factory=lambda **kwargs: FormattingClient(),
        event_handler=events.append,
    )
    runtime.restore(snapshot)

    expected_definitions = runtime.registry.definitions(mcp_tools=[], plan_mode=False)
    assert expected_definitions
    assert runtime.tool_definitions_snapshot() == expected_definitions
    expected_before = memory_module.estimate_token_breakdown(
        snapshot.messages,
        tools_definition=expected_definitions,
    )
    status_before = live_status.build_live_status(runtime)
    assert status_before["tokens"]["breakdown"] == expected_before
    assert status_before["tokens"]["total"] == sum(expected_before.values())
    assert status_before["tokens"]["total"] > memory_module.estimate_tokens(snapshot.messages)

    result = asyncio.run(runtime.run_turn("good"))

    assert captured["definitions"] == expected_definitions
    usage_events = [event for event in events if event["type"] == "usage"]
    assert len(usage_events) == 1
    assert result.usage["context_tokens"] == usage_events[0]["context"]["total"]
    assert usage_events[0]["context"]["total"] == memory_module.estimate_tokens(
        result.messages,
        tools_definition=expected_definitions,
    )
    status_after = live_status.build_live_status(runtime)
    assert status_after["tokens"]["total"] == usage_events[0]["context"]["total"]
