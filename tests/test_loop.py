import json
from pathlib import Path

import anthropic
import httpx2
import pytest
from anthropic.types import Message

from harness.client import FakeClient, fake_message, fake_status_error, text_block, tool_use_block
from harness.loop import run_agent
from harness.tools import JsonObject, Tool, ToolRegistry
from harness.trace import Trace


def make(tools: list[Tool], responses: list[Message | Exception]) -> tuple[FakeClient, ToolRegistry]:
    return FakeClient(responses), ToolRegistry(tools)


ECHO = Tool(
    "echo",
    "Echo",
    {
        "type": "object",
        "properties": {"s": {"type": "string"}},
        "required": ["s"],
        "additionalProperties": False,
    },
    lambda s: f"echo:{s}",
)
SUBMIT = Tool(
    "submit",
    "Done",
    {
        "type": "object",
        "properties": {"n": {"type": "integer"}},
        "required": ["n"],
        "additionalProperties": False,
    },
    lambda n: None,
    strict=True,
)


def submit_response(call_id: str = "t1", n: int = 1) -> Message:
    return fake_message([tool_use_block(call_id, "submit", {"n": n})], "tool_use")


def test_request_shape() -> None:
    fc, reg = make([ECHO, SUBMIT], [submit_response()])
    run_agent(fc, model="m", system="S", user="U", registry=reg, terminal_tool="submit")
    k = fc.calls[0]
    assert k["system"] == [
        {"type": "text", "text": "S", "cache_control": {"type": "ephemeral"}}
    ]
    assert k["tool_choice"] == {"type": "auto"}
    assert k["output_config"] == {"effort": "medium"}
    assert "thinking" not in k
    assert [t["name"] for t in k["tools"]] == ["echo", "submit"]
    assert k["model"] == "m" and k["max_tokens"] == 16000
    assert k["messages"] == [{"role": "user", "content": "U"}]


def test_tool_round_trip_then_submit() -> None:
    fc, reg = make(
        [ECHO, SUBMIT],
        [
            fake_message(
                [
                    tool_use_block("t1", "echo", {"s": "a"}),
                    tool_use_block("t2", "echo", {"s": "b"}),
                ],
                "tool_use",
            ),
            submit_response("t3", 2),
        ],
    )
    r = run_agent(fc, model="m", system="S", user="U", registry=reg, terminal_tool="submit")
    assert r.status == "submitted" and r.result == {"n": 2} and r.iterations == 2
    user_msg = fc.calls[1]["messages"][2]
    assert user_msg["role"] == "user"
    assert [b["tool_use_id"] for b in user_msg["content"]] == ["t1", "t2"]
    assert user_msg["content"][0]["content"] == "echo:a"
    assert user_msg["content"][0]["type"] == "tool_result"


def test_dict_result_is_json_encoded() -> None:
    data = Tool(
        "data",
        "Data",
        {"type": "object", "properties": {}, "additionalProperties": False},
        lambda: {"a": 1, "b": [1, 2]},
    )
    fc, reg = make(
        [data, SUBMIT],
        [fake_message([tool_use_block("t1", "data", {})], "tool_use"), submit_response("t2")],
    )
    run_agent(fc, model="m", system="S", user="U", registry=reg, terminal_tool="submit")
    block = fc.calls[1]["messages"][2]["content"][0]
    assert isinstance(block["content"], str)
    assert json.loads(block["content"]) == {"a": 1, "b": [1, 2]}
    assert not block.get("is_error")


def test_unknown_tool_is_error_result() -> None:
    fc, reg = make(
        [ECHO, SUBMIT],
        [fake_message([tool_use_block("t1", "nope", {})], "tool_use"), submit_response("t2")],
    )
    r = run_agent(fc, model="m", system="S", user="U", registry=reg, terminal_tool="submit")
    block = fc.calls[1]["messages"][2]["content"][0]
    assert block["is_error"] is True and "unknown tool" in block["content"]
    assert r.status == "submitted"


def test_tool_exception_is_error_result() -> None:
    def boom(s: str) -> str:
        raise ValueError("boom")

    bad = Tool("bad", "Bad", ECHO.input_schema, boom)
    fc, reg = make(
        [bad, SUBMIT],
        [
            fake_message([tool_use_block("t1", "bad", {"s": "x"})], "tool_use"),
            submit_response("t2"),
        ],
    )
    r = run_agent(fc, model="m", system="S", user="U", registry=reg, terminal_tool="submit")
    block = fc.calls[1]["messages"][2]["content"][0]
    assert block["is_error"] is True and "boom" in block["content"]
    assert r.status == "submitted"


def test_invalid_terminal_input_continues() -> None:
    fc, reg = make(
        [ECHO, SUBMIT],
        [
            fake_message([tool_use_block("t1", "submit", {"n": "x"})], "tool_use"),
            submit_response("t2", 1),
        ],
    )
    r = run_agent(fc, model="m", system="S", user="U", registry=reg, terminal_tool="submit")
    block = fc.calls[1]["messages"][2]["content"][0]
    assert block["tool_use_id"] == "t1" and block["is_error"] is True
    assert r.status == "submitted" and r.result == {"n": 1} and r.iterations == 2


def test_end_turn_without_submit() -> None:
    fc, reg = make([ECHO, SUBMIT], [fake_message([text_block("all done")], "end_turn")])
    r = run_agent(fc, model="m", system="S", user="U", registry=reg, terminal_tool="submit")
    assert r.status == "no_submit" and r.final_text == "all done"
    assert r.result is None and r.iterations == 1


def test_max_tokens_and_refusal_statuses() -> None:
    for stop_reason, status in [("max_tokens", "max_tokens"), ("refusal", "refusal")]:
        fc, reg = make([ECHO, SUBMIT], [fake_message([text_block("x")], stop_reason)])
        r = run_agent(fc, model="m", system="S", user="U", registry=reg, terminal_tool="submit")
        assert r.status == status and r.iterations == 1


def test_max_iterations() -> None:
    echo_turns = [
        fake_message([tool_use_block(f"t{i}", "echo", {"s": "a"})], "tool_use")
        for i in range(5)
    ]
    fc, reg = make([ECHO, SUBMIT], echo_turns)
    r = run_agent(
        fc, model="m", system="S", user="U", registry=reg, terminal_tool="submit",
        max_iterations=3,
    )
    assert r.status == "max_iterations" and r.iterations == 3
    assert len(fc.calls) == 3


def test_pause_turn_is_resent() -> None:
    paused = fake_message([text_block("working")], "pause_turn")
    fc, reg = make([ECHO, SUBMIT], [paused, submit_response()])
    r = run_agent(fc, model="m", system="S", user="U", registry=reg, terminal_tool="submit")
    assert r.status == "submitted" and r.iterations == 2
    msgs = fc.calls[1]["messages"]
    assert msgs[-1] == {"role": "assistant", "content": paused.content}
    assert len(msgs) == 2


def test_terminal_call_ends_turn_even_with_other_tools() -> None:
    calls: list[str] = []
    spy = Tool("spy", "Spy", ECHO.input_schema, lambda s: calls.append(s))
    fc, reg = make(
        [spy, SUBMIT],
        [
            fake_message(
                [tool_use_block("t1", "submit", {"n": 1}), tool_use_block("t2", "spy", {"s": "x"})],
                "tool_use",
            )
        ],
    )
    r = run_agent(fc, model="m", system="S", user="U", registry=reg, terminal_tool="submit")
    assert r.status == "submitted" and r.iterations == 1 and calls == []


def test_terminal_call_listed_after_other_tools_still_skips_them() -> None:
    calls: list[str] = []
    spy = Tool("spy", "Spy", ECHO.input_schema, lambda s: calls.append(s))
    fc, reg = make(
        [spy, SUBMIT],
        [
            fake_message(
                [tool_use_block("t1", "spy", {"s": "x"}), tool_use_block("t2", "submit", {"n": 1})],
                "tool_use",
            )
        ],
    )
    r = run_agent(fc, model="m", system="S", user="U", registry=reg, terminal_tool="submit")
    assert r.status == "submitted" and calls == []


def test_invalid_terminal_still_runs_other_tools() -> None:
    calls: list[str] = []
    spy = Tool("spy", "Spy", ECHO.input_schema, lambda s: calls.append(s))
    fc, reg = make(
        [spy, SUBMIT],
        [
            fake_message(
                [tool_use_block("t1", "submit", {"n": "x"}), tool_use_block("t2", "spy", {"s": "x"})],
                "tool_use",
            ),
            submit_response("t3"),
        ],
    )
    run_agent(fc, model="m", system="S", user="U", registry=reg, terminal_tool="submit")
    blocks = fc.calls[1]["messages"][2]["content"]
    assert [b["tool_use_id"] for b in blocks] == ["t1", "t2"]
    assert blocks[0]["is_error"] is True and calls == ["x"]


def test_trace_and_spend(tmp_path: Path) -> None:
    fc, reg = make(
        [ECHO, SUBMIT],
        [
            fake_message(
                [tool_use_block("t1", "echo", {"s": "a"})], "tool_use",
                input_tokens=100, output_tokens=7,
            ),
            fake_message(
                [tool_use_block("t2", "submit", {"n": 1})], "tool_use",
                input_tokens=250, output_tokens=9,
            ),
        ],
    )
    trace = Trace(tmp_path / "t.jsonl")
    r = run_agent(
        fc, model="m", system="S", user="U", registry=reg, terminal_tool="submit",
        trace=trace,
    )
    kinds = [json.loads(line)["kind"] for line in trace.path.read_text().splitlines()]
    assert {"request", "response", "tool_call", "tool_result", "usage"} <= set(kinds)
    assert r.spend.input_tokens == 350 and r.spend.output_tokens == 16


def test_api_error_ends_run_as_error_and_keeps_spend() -> None:
    fc, reg = make(
        [ECHO, SUBMIT],
        [
            fake_message(
                [tool_use_block("t1", "echo", {"s": "a"})], "tool_use",
                input_tokens=100, output_tokens=7,
            ),
            fake_status_error(anthropic.InternalServerError, 500),
        ],
    )
    r = run_agent(fc, model="m", system="S", user="U", registry=reg, terminal_tool="submit")
    assert r.status == "error" and r.result is None and r.iterations == 2
    assert "InternalServerError" in r.final_text and "simulated failure" in r.final_text
    assert r.spend.input_tokens == 100 and r.spend.output_tokens == 7


def test_connection_error_is_also_an_error_status() -> None:
    err = anthropic.APIConnectionError(request=httpx2.Request("POST", "https://api.example/v1"))
    fc, reg = make([ECHO, SUBMIT], [err])
    r = run_agent(fc, model="m", system="S", user="U", registry=reg, terminal_tool="submit")
    assert r.status == "error" and r.iterations == 1


@pytest.mark.parametrize(
    ("cls", "code"),
    [
        (anthropic.AuthenticationError, 401),
        (anthropic.PermissionDeniedError, 403),
        (anthropic.NotFoundError, 404),
    ],
)
def test_systemic_errors_propagate(cls: type[anthropic.APIStatusError], code: int) -> None:
    fc, reg = make([ECHO, SUBMIT], [fake_status_error(cls, code)])
    with pytest.raises(cls):
        run_agent(fc, model="m", system="S", user="U", registry=reg, terminal_tool="submit")


def _records(trace: Trace) -> list[dict[str, object]]:
    return [json.loads(line) for line in trace.path.read_text().splitlines()]


def test_max_tokens_with_tool_use_blocks_runs_no_tools() -> None:
    calls: list[str] = []
    spy = Tool("spy", "Spy", ECHO.input_schema, lambda s: calls.append(s))
    cut_off = fake_message(
        [tool_use_block("t1", "spy", {"s": "x"}), tool_use_block("t2", "submit", {"n": 1})],
        "max_tokens",
    )
    fc, reg = make([spy, SUBMIT], [cut_off])
    r = run_agent(fc, model="m", system="S", user="U", registry=reg, terminal_tool="submit")
    assert r.status == "max_tokens" and r.result is None
    assert calls == [] and len(fc.calls) == 1


def test_effort_and_max_tokens_pass_through() -> None:
    fc, reg = make([ECHO, SUBMIT], [submit_response()])
    run_agent(
        fc, model="m", system="S", user="U", registry=reg, terminal_tool="submit",
        effort="high", max_tokens=1234,
    )
    assert fc.calls[0]["output_config"] == {"effort": "high"}
    assert fc.calls[0]["max_tokens"] == 1234


def test_unregistered_terminal_tool_raises_before_any_call() -> None:
    fc, reg = make([ECHO], [submit_response()])
    with pytest.raises(ValueError, match="submit"):
        run_agent(fc, model="m", system="S", user="U", registry=reg, terminal_tool="submit")
    assert fc.calls == []


def test_finish_and_user_records(tmp_path: Path) -> None:
    fc, reg = make(
        [ECHO, SUBMIT],
        [
            fake_message(
                [tool_use_block("t1", "echo", {"s": "a"})], "tool_use",
                input_tokens=100, output_tokens=7,
            ),
            fake_message(
                [tool_use_block("t2", "submit", {"n": 1})], "tool_use",
                input_tokens=250, output_tokens=9,
            ),
        ],
    )
    trace = Trace(tmp_path / "t.jsonl")
    run_agent(fc, model="m", system="S", user="first message", registry=reg, terminal_tool="submit", trace=trace)
    records = _records(trace)
    users = [r for r in records if r["kind"] == "user"]
    assert len(users) == 1 and users[0]["content"] == "first message"
    assert records[0]["kind"] == "user"
    finish = records[-1]
    assert finish["kind"] == "finish"
    assert finish["status"] == "submitted" and finish["iterations"] == 2
    assert (finish["input_tokens"], finish["output_tokens"]) == (350, 16)
    assert (finish["cache_read_tokens"], finish["cache_write_tokens"]) == (0, 0)
    assert len([r for r in records if r["kind"] == "finish"]) == 1


def test_siblings_of_a_valid_terminal_call_are_never_logged(tmp_path: Path) -> None:
    spy = Tool("spy", "Spy", ECHO.input_schema, lambda s: None)
    fc, reg = make(
        [spy, SUBMIT],
        [
            fake_message(
                [tool_use_block("t1", "spy", {"s": "x"}), tool_use_block("t2", "submit", {"n": 1})],
                "tool_use",
            )
        ],
    )
    trace = Trace(tmp_path / "t.jsonl")
    run_agent(fc, model="m", system="S", user="U", registry=reg, terminal_tool="submit", trace=trace)
    logged = [r["id"] for r in _records(trace) if r["kind"] == "tool_call"]
    assert logged == ["t2"]


def test_tool_traceback_goes_to_the_trace_not_the_model(tmp_path: Path) -> None:
    def boom(s: str) -> str:
        raise ValueError("boom")

    bad = Tool("bad", "Bad", ECHO.input_schema, boom)
    fc, reg = make(
        [bad, SUBMIT],
        [fake_message([tool_use_block("t1", "bad", {"s": "x"})], "tool_use"), submit_response("t2")],
    )
    trace = Trace(tmp_path / "t.jsonl")
    run_agent(fc, model="m", system="S", user="U", registry=reg, terminal_tool="submit", trace=trace)
    block = fc.calls[1]["messages"][2]["content"][0]
    assert block["content"] == "ValueError: boom"
    result = next(r for r in _records(trace) if r["kind"] == "tool_result")
    assert "Traceback" in result["traceback"] and "boom" in result["traceback"]
    assert result["content"] == "ValueError: boom"


def test_result_is_a_copy_and_text_blocks_join_with_blank_lines() -> None:
    first = fake_message(
        [text_block("one"), text_block("two"), tool_use_block("t1", "echo", {"s": "a"})], "tool_use"
    )
    submit = submit_response("t2", 5)
    fc, reg = make([ECHO, SUBMIT], [first, submit])
    r = run_agent(fc, model="m", system="S", user="U", registry=reg, terminal_tool="submit")
    assert r.result == {"n": 5} and r.result is not submit.content[0].input
    ended = make([ECHO, SUBMIT], [fake_message([text_block("one"), text_block("two")], "end_turn")])
    r2 = run_agent(ended[0], model="m", system="S", user="U", registry=ended[1], terminal_tool="submit")
    assert r2.final_text == "one\n\ntwo"


def test_tool_params_are_computed_once_per_run() -> None:
    fc, reg = make(
        [ECHO, SUBMIT],
        [fake_message([tool_use_block("t1", "echo", {"s": "a"})], "tool_use"), submit_response("t2")],
    )
    n = {"calls": 0}
    original = reg.params

    def counting() -> list[JsonObject]:
        n["calls"] += 1
        return original()

    reg.params = counting  # type: ignore[method-assign]
    run_agent(fc, model="m", system="S", user="U", registry=reg, terminal_tool="submit")
    assert n["calls"] == 1
