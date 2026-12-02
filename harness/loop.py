import json
import traceback
from dataclasses import dataclass, field
from typing import Literal

import anthropic
from anthropic.types import Message, ToolUseBlock

from harness.client import FakeClient
from harness.cost import Spend
from harness.tools import JsonObject, Tool, ToolInputError, ToolRegistry
from harness.trace import Trace

Status = Literal["submitted", "no_submit", "max_tokens", "refusal", "max_iterations", "error"]

# Errors that every later call would repeat (bad key, no access, unknown model). They end the
# whole batch, not one run, so run_agent lets them propagate.
SYSTEMIC_ERRORS = (
    anthropic.AuthenticationError,
    anthropic.PermissionDeniedError,
    anthropic.NotFoundError,
)


@dataclass
class AgentResult:
    status: Status
    result: JsonObject | None
    final_text: str
    iterations: int
    spend: Spend
    messages: list[JsonObject] = field(default_factory=list)


def _text_of(response: Message) -> str:
    return "\n\n".join(b.text for b in response.content if b.type == "text")


def _input_of(call: ToolUseBlock) -> JsonObject:
    """A copy of the call's input; anything that is not an object becomes {} and fails validation."""
    return dict(call.input) if isinstance(call.input, dict) else {}


def _tool_result(tool_use_id: str, content: str, is_error: bool = False) -> JsonObject:
    block: JsonObject = {"type": "tool_result", "tool_use_id": tool_use_id, "content": content}
    if is_error:
        block["is_error"] = True
    return block


def _encode(value: object) -> str:
    return value if isinstance(value, str) else json.dumps(value, default=str)


def _execute(
    tool: Tool | None, name: str, tool_use_id: str, tool_input: JsonObject
) -> tuple[JsonObject, str | None]:
    """Run one tool call. Every failure becomes an error tool_result, never an exception.

    The second value is a full traceback for the trace file; the model never sees it.
    """
    if tool is None:
        return _tool_result(tool_use_id, f"unknown tool: {name}", is_error=True), None
    try:
        tool.validate(tool_input)
        return _tool_result(tool_use_id, _encode(tool.call(tool_input))), None
    except ToolInputError as e:
        return _tool_result(tool_use_id, f"invalid input: {e}", is_error=True), None
    except Exception as e:  # noqa: BLE001 - tool bodies are arbitrary; the model sees the error
        return (
            _tool_result(tool_use_id, f"{type(e).__name__}: {e}", is_error=True),
            traceback.format_exc(),
        )


def run_agent(
    client: anthropic.Anthropic | FakeClient,
    *,
    model: str,
    system: str,
    user: str,
    registry: ToolRegistry,
    terminal_tool: str,
    max_iterations: int = 20,
    effort: str = "medium",
    max_tokens: int = 16000,
    trace: Trace | None = None,
) -> AgentResult:
    terminal = registry.get(terminal_tool)
    if terminal is None:
        raise ValueError(f"terminal_tool {terminal_tool!r} is not registered")
    params = registry.params()
    tool_names = [p["name"] for p in params]
    messages: list[JsonObject] = [{"role": "user", "content": user}]
    spend = Spend()
    final_text = ""

    def log(kind: str, **fields: object) -> None:
        if trace is not None:
            trace.write(kind, **fields)

    def finish(status: Status, iterations: int, result: JsonObject | None = None) -> AgentResult:
        log(
            "finish",
            status=status,
            iterations=iterations,
            input_tokens=spend.input_tokens,
            output_tokens=spend.output_tokens,
            cache_read_tokens=spend.cache_read_tokens,
            cache_write_tokens=spend.cache_write_tokens,
        )
        return AgentResult(status, result, final_text, iterations, spend, messages)

    log("user", content=user)
    for iteration in range(1, max_iterations + 1):
        log(
            "request",
            model=model,
            message_count=len(messages),
            tools=tool_names,
        )
        try:
            response = client.messages.create(
                model=model,
                max_tokens=max_tokens,
                system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
                tools=params,
                tool_choice={"type": "auto"},
                messages=list(messages),
                output_config={"effort": effort},
            )
        except SYSTEMIC_ERRORS:
            raise
        except anthropic.APIError as e:
            # Spend from the earlier iterations was already paid; keep it on the result.
            final_text = f"{type(e).__name__}: {e}"
            log("error", error=final_text)
            return finish("error", iteration)
        spend.add(response.usage)
        final_text = _text_of(response)
        log("response", stop_reason=response.stop_reason, content=response.content)
        log("usage", usage=response.usage)

        # The whole content goes back as the assistant turn, thinking blocks included.
        messages.append({"role": "assistant", "content": response.content})

        if response.stop_reason == "refusal":
            return finish("refusal", iteration)
        if response.stop_reason == "max_tokens":
            return finish("max_tokens", iteration)
        if response.stop_reason == "pause_turn":
            continue

        calls = [b for b in response.content if b.type == "tool_use"]
        if not calls:
            return finish("no_submit", iteration)

        # A valid terminal call ends the run before any sibling tool executes, whatever the order.
        # Validation only decides that; calls are logged where they run, so a sibling that never
        # runs never appears as a tool_call.
        rejected: dict[str, JsonObject] = {}
        for call in calls:
            if call.name != terminal_tool:
                continue
            tool_input = _input_of(call)
            try:
                terminal.validate(tool_input)
            except ToolInputError as e:
                rejected[call.id] = _tool_result(call.id, f"invalid input: {e}", is_error=True)
            else:
                log("tool_call", id=call.id, name=call.name, input=tool_input)
                return finish("submitted", iteration, result=tool_input)

        results: list[JsonObject] = []
        for call in calls:
            tool_input = _input_of(call)
            log("tool_call", id=call.id, name=call.name, input=tool_input)
            detail: str | None = None
            result = rejected.get(call.id)
            if result is None:
                result, detail = _execute(registry.get(call.name), call.name, call.id, tool_input)
            fields: dict[str, object] = {}
            if detail is not None:
                fields["traceback"] = detail
            log(
                "tool_result",
                id=call.id,
                content=result["content"],
                is_error=bool(result.get("is_error")),
                **fields,
            )
            results.append(result)
        messages.append({"role": "user", "content": results})

    return finish("max_iterations", max_iterations)
