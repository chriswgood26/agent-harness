import os
from collections.abc import Sequence
from pathlib import Path

import anthropic
import httpx2
from anthropic.types import Message, TextBlock, ToolUseBlock, Usage

KEY_FILE = ".config/anthropic-api/agent-harness.key"


class MissingKeyError(Exception):
    """No Anthropic API key was found in the environment or the key file."""


def build_client() -> anthropic.Anthropic:
    key = (os.environ.get("ANTHROPIC_API_KEY") or "").strip()
    if not key:
        key_path = Path.home() / KEY_FILE
        if not key_path.is_file():
            raise MissingKeyError(
                f"No API key: set ANTHROPIC_API_KEY or create {key_path}. "
                "See the minting-anthropic-api-keys skill."
            )
        key = key_path.read_text().strip()
        if not key:
            raise MissingKeyError(f"No API key: {key_path} is empty. See the minting-anthropic-api-keys skill.")
    return anthropic.Anthropic(api_key=key)


class _FakeMessages:
    def __init__(self, owner: "FakeClient") -> None:
        self._owner = owner

    def create(self, **kwargs: object) -> Message:
        self._owner.calls.append(kwargs)
        if not self._owner._responses:
            raise AssertionError("FakeClient exhausted")
        response = self._owner._responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


class FakeClient:
    def __init__(self, responses: list[Message | Exception]) -> None:
        """Each response is returned in order; an Exception in the list is raised instead."""
        self._responses = list(responses)
        self.calls: list[dict[str, object]] = []
        self.messages = _FakeMessages(self)


def fake_status_error(
    cls: type[anthropic.APIStatusError], code: int, message: str = "simulated failure"
) -> anthropic.APIStatusError:
    """An SDK status error built the way the SDK builds its own, for FakeClient to raise."""
    response = httpx2.Response(code, request=httpx2.Request("POST", "https://api.example/v1/messages"))
    return cls(message, response=response, body=None)


def text_block(text: str) -> TextBlock:
    return TextBlock(type="text", text=text)


def tool_use_block(id: str, name: str, input: dict[str, object]) -> ToolUseBlock:
    return ToolUseBlock(type="tool_use", id=id, name=name, input=input)


def fake_message(
    content: Sequence[TextBlock | ToolUseBlock],
    stop_reason: str = "end_turn",
    input_tokens: int = 10,
    output_tokens: int = 5,
) -> Message:
    return Message(
        id="msg_fake",
        type="message",
        role="assistant",
        model="fake",
        content=list(content),
        stop_reason=stop_reason,
        stop_sequence=None,
        usage=Usage(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cache_read_input_tokens=0,
            cache_creation_input_tokens=0,
        ),
    )
