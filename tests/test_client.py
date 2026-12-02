from pathlib import Path

import pytest

from harness.client import (
    FakeClient,
    MissingKeyError,
    build_client,
    fake_message,
    text_block,
    tool_use_block,
)


def test_fake_client_returns_scripted_and_records_kwargs() -> None:
    fc = FakeClient([fake_message([text_block("a")])])
    m = fc.messages.create(model="x", messages=[])
    assert m.content[0].text == "a" and fc.calls[0]["model"] == "x"


def test_fake_client_exhausted() -> None:
    with pytest.raises(AssertionError):
        FakeClient([]).messages.create()


def test_fake_message_tool_use_and_usage() -> None:
    m = fake_message([tool_use_block("tu_1", "echo", {"s": "x"})], stop_reason="tool_use", input_tokens=7, output_tokens=3)
    assert m.stop_reason == "tool_use" and m.content[0].name == "echo"
    assert (m.usage.input_tokens, m.usage.output_tokens) == (7, 3)


def test_build_client_missing_key(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    with pytest.raises(MissingKeyError) as e:
        build_client()
    assert "agent-harness.key" in str(e.value)
    assert "minting-anthropic-api-keys" in str(e.value)


@pytest.mark.parametrize("content", ["", "   \n\t\n"])
def test_build_client_empty_key_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, content: str
) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    key_file = tmp_path / ".config" / "anthropic-api" / "agent-harness.key"
    key_file.parent.mkdir(parents=True)
    key_file.write_text(content)
    with pytest.raises(MissingKeyError, match="empty"):
        build_client()


def test_build_client_blank_env_key_falls_through_to_the_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "  ")
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    with pytest.raises(MissingKeyError, match="agent-harness.key"):
        build_client()
