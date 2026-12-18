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
