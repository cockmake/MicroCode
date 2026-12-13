import asyncio
import json
import sys
from io import StringIO

import pytest

from system.agent_runtime import TurnResult
from system.headless_input import StreamJsonInputLoop, TextInputLoop
from system.output_sinks import StreamJsonWriter
from utils.skills import SkillInvocationError


class FakeRuntime:
    def __init__(self):
        self.queries = []
        self.skill_names = []
        self.notifications = []

    def enqueue_notification(self, notification):
        self.notifications.append(notification)

    async def run_turn(self, query, *, skill_name=None):
        self.queries.append(query)
        self.skill_names.append(skill_name)
        return TurnResult(text=query, session_id="conv_test", messages=[])


def _run_loop(monkeypatch, lines, *, replay=False, status_provider=None):
    monkeypatch.setattr(sys, "stdin", StringIO("\n".join(lines) + "\n"))
    stream = StringIO()
    writer = StreamJsonWriter(stream, session_id="conv_test")
    runtime = FakeRuntime()

    exit_code = asyncio.run(
        StreamJsonInputLoop(
            runtime,
            writer,
            replay_user_messages=replay,
            status_provider=status_provider,
        ).run()
    )

    payloads = [json.loads(line) for line in stream.getvalue().splitlines()]
    return exit_code, runtime, payloads


def test_stream_input_processes_multiple_user_messages(monkeypatch):
    exit_code, runtime, payloads = _run_loop(
        monkeypatch,
        [
            json.dumps({"type": "user", "message": {"role": "user", "content": "first"}}),
            json.dumps({"type": "user", "content": "second"}),
        ],
    )

    assert exit_code == 0
    assert runtime.queries == ["first", "second"]
    assert [payload["type"] for payload in payloads] == ["result", "result"]
    assert [payload["result"] for payload in payloads] == ["first", "second"]


def test_stream_input_replays_user_messages(monkeypatch):
    _, _, payloads = _run_loop(
        monkeypatch,
        [json.dumps({"type": "user", "message": {"role": "user", "content": "hello"}})],
        replay=True,
    )

    assert [payload["type"] for payload in payloads] == ["user", "result"]
    assert payloads[0]["message"]["content"] == "hello"


def test_parse_line_accepts_load_skill_field():
    assert StreamJsonInputLoop._parse_line(
        json.dumps({"type": "user", "content": "do it", "load_skill": " demo "})
    ) == ("user", {"role": "user", "content": "do it", "load_skill": "demo"})


def test_parse_line_accepts_nested_load_skill_field():
    assert StreamJsonInputLoop._parse_line(
        json.dumps(
            {
                "type": "user",
                "message": {
                    "role": "user",
                    "content": "do it",
                    "load_skill": "demo",
                },
            }
        )
    ) == ("user", {"role": "user", "content": "do it", "load_skill": "demo"})


@pytest.mark.parametrize("value", ["", "   ", 1, True, []])
def test_parse_line_rejects_invalid_load_skill(value):
    kind, message = StreamJsonInputLoop._parse_line(
        json.dumps({"type": "user", "content": "do it", "load_skill": value})
    )

    assert kind == "error"
    assert "load_skill" in message


def test_stream_input_passes_load_skill_to_runtime(monkeypatch):
    exit_code, runtime, payloads = _run_loop(
        monkeypatch,
        [
            json.dumps(
                {"type": "user", "content": "给出实现方案", "load_skill": "demo"}
            )
        ],
    )

    assert exit_code == 0
    assert runtime.queries == ["给出实现方案"]
    assert runtime.skill_names == ["demo"]
    assert payloads[0]["type"] == "result"
    assert payloads[0]["result"] == "给出实现方案"


def test_stream_input_allows_empty_content_with_load_skill(monkeypatch):
    exit_code, runtime, payloads = _run_loop(
        monkeypatch,
        [json.dumps({"type": "user", "content": "", "load_skill": "demo"})],
    )

    assert exit_code == 0
    assert runtime.queries == [""]
    assert runtime.skill_names == ["demo"]
    assert payloads[0]["type"] == "result"


def test_stream_input_falls_back_when_skill_cannot_load(monkeypatch):
    class MissingSkillRuntime(FakeRuntime):
        async def run_turn(self, query, *, skill_name=None):
            self.queries.append(query)
            self.skill_names.append(skill_name)
            if skill_name is not None:
                raise SkillInvocationError("Unknown or disabled skill 'missing'")
            return TurnResult(text=query, session_id="conv_test", messages=[])

    monkeypatch.setattr(
        sys,
        "stdin",
        StringIO(
            "\n".join(
                [
                    json.dumps(
                        {"type": "user", "content": "hi", "load_skill": "missing"}
                    ),
                    json.dumps({"type": "user", "content": "ok"}),
                ]
            )
            + "\n"
        ),
    )
    stream = StringIO()
    exit_code = asyncio.run(
        StreamJsonInputLoop(
            MissingSkillRuntime(),
            StreamJsonWriter(stream, session_id="conv_test"),
        ).run()
    )

    payloads = [json.loads(line) for line in stream.getvalue().splitlines()]
    assert exit_code == 0
    assert [payload["type"] for payload in payloads] == ["result", "result"]
    assert payloads[0]["result"] == (
        "The skill 'missing' was not loaded successfully.\n\nhi"
    )
    assert payloads[1]["result"] == "ok"


def test_stream_input_replays_load_skill_field(monkeypatch):
    _, runtime, payloads = _run_loop(
        monkeypatch,
        [json.dumps({"type": "user", "content": "do it", "load_skill": "demo"})],
        replay=True,
    )

    assert runtime.skill_names == ["demo"]
    assert [payload["type"] for payload in payloads] == ["user", "result"]
    assert payloads[0]["message"]["load_skill"] == "demo"


def test_stream_input_reports_invalid_json_and_continues(monkeypatch):
    _, runtime, payloads = _run_loop(
        monkeypatch,
        [
            "not-json",
            json.dumps({"type": "user", "content": "ok"}),
        ],
    )

    assert runtime.queries == ["ok"]
    assert payloads[0]["type"] == "error"
    assert payloads[1]["type"] == "result"


def test_stream_input_returns_nonzero_after_error(monkeypatch):
    class ErrorRuntime(FakeRuntime):
        async def run_turn(self, query):
            return TurnResult(
                text="",
                session_id="conv_test",
                messages=[],
                is_error=True,
                error="boom",
            )

    monkeypatch.setattr(
        sys,
        "stdin",
        StringIO(json.dumps({"type": "user", "content": "hi"}) + "\n"),
    )
    stream = StringIO()
    exit_code = asyncio.run(
        StreamJsonInputLoop(
            ErrorRuntime(),
            StreamJsonWriter(stream, session_id="conv_test"),
        ).run()
    )

    assert exit_code == 1
    assert json.loads(stream.getvalue())["subtype"] == "error"


def test_parse_line_accepts_interrupt_control():
    assert StreamJsonInputLoop._parse_line(
        json.dumps({"type": "control", "action": "interrupt"})
    ) == ("control", "interrupt")


def test_parse_line_accepts_notification_control():
    notification = {
        "id": "ntf_test",
        "version": 1,
        "count": 1,
        "decisions": 1,
        "items": [{"delivery_id": "dlv_1", "intent": "decision", "text": "go"}],
    }

    assert StreamJsonInputLoop._parse_line(
        json.dumps(
            {
                "type": "control",
                "action": "notification",
                "notification": notification,
            }
        )
    ) == ("notification", notification)


def test_parse_line_accepts_status_control():
    assert StreamJsonInputLoop._parse_line(
        json.dumps(
            {
                "type": "control",
                "action": "status",
                "request_id": "req-1",
            }
        )
    ) == ("status", "req-1")
    assert StreamJsonInputLoop._parse_line(
        json.dumps({"type": "control", "action": "status"})
    ) == ("status", None)


def test_status_control_returns_json_without_starting_turn(monkeypatch):
    exit_code, runtime, payloads = _run_loop(
        monkeypatch,
        [json.dumps({"type": "control", "action": "status", "request_id": "req-1"})],
        status_provider=lambda: {"busy": True, "session_turns": 2},
    )

    assert exit_code == 0
    assert runtime.queries == []
    assert payloads == [{
        "busy": True,
        "session_turns": 2,
        "type": "status",
        "session_id": "conv_test",
        "request_id": "req-1",
    }]


def test_status_control_is_handled_without_event_loop(monkeypatch):
    stream = StringIO()
    input_loop = StreamJsonInputLoop(
        FakeRuntime(),
        StreamJsonWriter(stream, session_id="conv_test"),
        status_provider=lambda: {"busy": False},
    )
    monkeypatch.setattr(
        sys,
        "stdin",
        StringIO(
            json.dumps(
                {"type": "control", "action": "status", "request_id": "req-2"}
            )
            + "\n"
        ),
    )

    input_loop._read_stdin()

    payload = json.loads(stream.getvalue())
    assert payload["type"] == "status"
    assert payload["request_id"] == "req-2"
    assert payload["session_id"] == "conv_test"


def test_status_control_without_provider_reports_error(monkeypatch):
    exit_code, runtime, payloads = _run_loop(
        monkeypatch,
        [json.dumps({"type": "control", "action": "status"})],
    )

    assert exit_code == 0
    assert runtime.queries == []
    assert payloads[0]["type"] == "error"
    assert "status" in payloads[0]["error"]


def test_parse_line_rejects_notification_without_object():
    kind, message = StreamJsonInputLoop._parse_line(
        json.dumps({"type": "control", "action": "notification"})
    )

    assert kind == "error"
    assert "notification" in message


class _RecordingLoop:
    def __init__(self):
        self.calls = []

    def call_soon_threadsafe(self, callback, *args):
        self.calls.append((callback, args))


def test_stdin_notification_is_enqueued_through_event_loop(monkeypatch):
    notification = {
        "id": "ntf_test",
        "version": 1,
        "count": 1,
        "decisions": 1,
        "items": [{"delivery_id": "dlv_1", "intent": "decision", "text": "go"}],
    }
    monkeypatch.setattr(
        sys,
        "stdin",
        StringIO(
            json.dumps(
                {
                    "type": "control",
                    "action": "notification",
                    "notification": notification,
                }
            )
            + "\n"
        ),
    )
    runtime = FakeRuntime()
    input_loop = StreamJsonInputLoop(runtime, None)
    recorder = _RecordingLoop()
    input_loop._loop = recorder

    input_loop._read_stdin()

    assert (runtime.enqueue_notification, (notification,)) in recorder.calls


def test_notification_does_not_start_a_new_turn(monkeypatch):
    notification = {
        "id": "ntf_test",
        "version": 1,
        "count": 1,
        "decisions": 1,
        "items": [{"delivery_id": "dlv_1", "intent": "decision", "text": "go"}],
    }

    exit_code, runtime, payloads = _run_loop(
        monkeypatch,
        [
            json.dumps({"type": "user", "content": "first"}),
            json.dumps(
                {
                    "type": "control",
                    "action": "notification",
                    "notification": notification,
                }
            ),
        ],
    )

    assert exit_code == 0
    assert runtime.queries == ["first"]
    assert runtime.notifications == [notification]
    assert [payload["type"] for payload in payloads] == ["result"]


def test_text_input_loop_runs_one_turn_per_line(monkeypatch):
    monkeypatch.setattr(sys, "stdin", StringIO("first\n\nsecond\n"))
    runtime = FakeRuntime()
    results = []

    exit_code = asyncio.run(
        TextInputLoop(runtime, lambda result: results.append(result.text) or 0).run()
    )

    assert exit_code == 0
    assert runtime.queries == ["first", "second"]
    assert results == ["first", "second"]


def test_text_input_loop_keeps_error_exit_code(monkeypatch):
    class ErrorRuntime(FakeRuntime):
        async def run_turn(self, query):
            return TurnResult(
                text="",
                session_id="conv_test",
                messages=[],
                is_error=True,
                error="boom",
            )

    monkeypatch.setattr(sys, "stdin", StringIO("hi\n"))
    exit_code = asyncio.run(TextInputLoop(ErrorRuntime(), lambda result: 1).run())

    assert exit_code == 1


def test_stream_input_without_writer_uses_result_callback(monkeypatch):
    monkeypatch.setattr(
        sys,
        "stdin",
        StringIO(
            "not-json\n"
            + json.dumps({"type": "user", "content": "ok"})
            + "\n"
        ),
    )
    runtime = FakeRuntime()
    results = []

    exit_code = asyncio.run(
        StreamJsonInputLoop(
            runtime,
            None,
            write_result=lambda result: results.append(result.text) or 0,
        ).run()
    )

    assert exit_code == 0
    assert runtime.queries == ["ok"]
    assert results == ["ok"]
