import json
from datetime import datetime, timezone, tzinfo
from pathlib import Path

import pytest

from harness.client import text_block
from harness import trace as trace_module
from harness.trace import Trace


def test_write_appends_json_lines(tmp_path: Path) -> None:
    tr = Trace(tmp_path / "t.jsonl")
    tr.write("request", model="m")
    tr.write("usage", n=1)
    lines = [json.loads(line) for line in (tmp_path / "t.jsonl").read_text().splitlines()]
    assert [line["kind"] for line in lines] == ["request", "usage"]
    assert lines[0]["model"] == "m" and "ts" in lines[0]


def test_write_serializes_pydantic(tmp_path: Path) -> None:
    tr = Trace(tmp_path / "t.jsonl")
    tr.write("response", content=[text_block("hi")])
    last_line = (tmp_path / "t.jsonl").read_text().splitlines()[-1]
    assert json.loads(last_line)["content"][0]["text"] == "hi"


def test_new_creates_named_file_under_root(tmp_path: Path) -> None:
    tr = Trace.new("support", root=tmp_path / "traces")
    tr.write("start")
    assert tr.path.parent == tmp_path / "traces"
    assert tr.path.name.startswith("support-") and tr.path.suffix == ".jsonl"
    assert tr.path.exists()


def test_new_filename_is_utc_with_microseconds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[tzinfo | None] = []

    class FrozenDatetime(datetime):
        @classmethod
        def now(cls, tz: tzinfo | None = None) -> "FrozenDatetime":
            seen.append(tz)
            return cls(2026, 11, 8, 1, 2, 3, 456789, tzinfo=timezone.utc)

    monkeypatch.setattr(trace_module, "datetime", FrozenDatetime)
    tr = Trace.new("support", root=tmp_path)
    assert tr.path.name == "support-20261108-010203-456789.jsonl"
    assert seen == [timezone.utc]
    # Two runs a microsecond apart land in different files.
    later = FrozenDatetime(2026, 11, 8, 1, 2, 3, 456790, tzinfo=timezone.utc)
    monkeypatch.setattr(FrozenDatetime, "now", classmethod(lambda cls, tz=None: later))
    assert Trace.new("support", root=tmp_path).path != tr.path
