from pathlib import Path

import pytest

from harness.client import FakeClient, fake_message, tool_use_block
from harness.fs import MAX_CHARS, PathEscapeError, fs_tools, resolve_inside
from harness.loop import run_agent
from harness.tools import Tool, ToolRegistry


def _by_name(root: Path) -> dict[str, Tool]:
    return {t.name: t for t in fs_tools(root)}


def test_resolve_rejects_escape(tmp_path: Path) -> None:
    with pytest.raises(PathEscapeError):
        resolve_inside(tmp_path, "../x")


def test_resolve_rejects_symlink_escape(tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.md").write_text("secret")
    root = tmp_path / "root"
    root.mkdir()
    (root / "link").symlink_to(outside)
    with pytest.raises(PathEscapeError):
        resolve_inside(root, "link/secret.md")


def test_read_file_line_range(tmp_path: Path) -> None:
    (tmp_path / "f.txt").write_text("a\nb\nc\nd\ne\n")
    tools = _by_name(tmp_path)
    out = tools["read_file"].call({"path": "f.txt", "start_line": 2, "end_line": 3})
    assert out == "2: b\n3: c"


def test_read_file_truncates(tmp_path: Path) -> None:
    (tmp_path / "big.txt").write_text("x" * 250_000)
    out = _by_name(tmp_path)["read_file"].call({"path": "big.txt"})
    assert isinstance(out, str)
    assert len(out) <= 200_000 + len("\n[truncated]")
    assert out.endswith("[truncated]")


def test_grep_recursive_and_no_matches(tmp_path: Path) -> None:
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "n.md").write_text("one\nHello World\n")
    (tmp_path / "top.txt").write_text("nothing\n")
    (tmp_path / "skip.py").write_text("hello\n")
    grep = _by_name(tmp_path)["grep"]
    assert grep.call({"pattern": "hello"}) == "sub/n.md:2: Hello World"
    assert grep.call({"pattern": "zzzz"}) == "no matches"


def test_list_dir_marks_directories(tmp_path: Path) -> None:
    (tmp_path / "d").mkdir()
    (tmp_path / "a.md").write_text("x")
    out = _by_name(tmp_path)["list_dir"].call({})
    assert out == "a.md\nd/"


def test_tools_have_strict_false_and_schemas(tmp_path: Path) -> None:
    tools = fs_tools(tmp_path)
    assert {t.name for t in tools} == {"list_dir", "read_file", "grep"}
    for t in tools:
        assert t.strict is False
        assert t.input_schema["additionalProperties"] is False


def test_grep_output_is_capped_with_a_truncation_marker(tmp_path: Path) -> None:
    (tmp_path / "wide.txt").write_text(("needle " + "y" * 100 + "\n") * 5_000)
    out = _by_name(tmp_path)["grep"].call({"pattern": "needle"})
    assert isinstance(out, str)
    assert len(out) <= MAX_CHARS + len("\n[truncated]")
    assert out.endswith("\n[truncated]")


def test_grep_small_output_is_not_marked_truncated(tmp_path: Path) -> None:
    (tmp_path / "a.txt").write_text("needle\n")
    assert _by_name(tmp_path)["grep"].call({"pattern": "needle"}) == "a.txt:1: needle"


def test_grep_shows_a_symlink_by_its_own_name(tmp_path: Path) -> None:
    (tmp_path / "real.md").write_text("alpha\n")
    (tmp_path / "alias.md").symlink_to(tmp_path / "real.md")
    out = _by_name(tmp_path)["grep"].call({"pattern": "alpha"})
    assert sorted(str(out).splitlines()) == ["alias.md:1: alpha", "real.md:1: alpha"]
    # Named explicitly, the symlink still keeps its own name.
    assert _by_name(tmp_path)["grep"].call({"pattern": "alpha", "path": "alias.md"}) == "alias.md:1: alpha"


def test_grep_still_skips_symlinks_that_leave_the_root(tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.md").write_text("needle\n")
    root = tmp_path / "root"
    root.mkdir()
    (root / "leak.md").symlink_to(outside / "secret.md")
    grep = _by_name(root)["grep"]
    assert grep.call({"pattern": "needle"}) == "no matches"
    with pytest.raises(PathEscapeError):
        grep.call({"pattern": "needle", "path": "leak.md"})


def test_grep_searches_an_explicit_file_whatever_its_suffix(tmp_path: Path) -> None:
    (tmp_path / "notes.log").write_text("hello\n")
    (tmp_path / "script.py").write_text("hello\n")
    grep = _by_name(tmp_path)["grep"]
    assert grep.call({"pattern": "hello", "path": "notes.log"}) == "notes.log:1: hello"
    # Walking the directory still applies the suffix filter.
    assert grep.call({"pattern": "hello"}) == "no matches"


def test_grep_rejects_an_overlong_pattern(tmp_path: Path) -> None:
    (tmp_path / "a.txt").write_text("x\n")
    grep = _by_name(tmp_path)["grep"]
    out = grep.call({"pattern": "x" * 201})
    assert isinstance(out, str) and out.startswith("error:") and "200" in out
    assert grep.call({"pattern": "x" * 200}) == "no matches"


@pytest.mark.parametrize("name", ["read_file", "list_dir", "grep"])
@pytest.mark.parametrize("bad", ["..", "../x", "sub/../../x", "/etc/passwd"])
def test_tools_reject_escaping_paths(tmp_path: Path, name: str, bad: str) -> None:
    root = tmp_path / "root"
    (root / "sub").mkdir(parents=True)
    args = {"pattern": "x", "path": bad} if name == "grep" else {"path": bad}
    with pytest.raises(PathEscapeError, match="escapes the sandbox"):
        _by_name(root)[name].call(args)


def test_the_model_sees_the_escape_error_as_a_tool_result(tmp_path: Path) -> None:
    submit = Tool("submit", "Done", {"type": "object", "properties": {}}, lambda: None)
    fc = FakeClient(
        [
            fake_message([tool_use_block("t1", "read_file", {"path": "../x"})], "tool_use"),
            fake_message([tool_use_block("t2", "submit", {})], "tool_use"),
        ]
    )
    run_agent(
        fc, model="m", system="S", user="U",
        registry=ToolRegistry([*fs_tools(tmp_path), submit]), terminal_tool="submit",
    )
    block = fc.calls[1]["messages"][2]["content"][0]
    assert block["is_error"] is True and block["content"].startswith("PathEscapeError:")
