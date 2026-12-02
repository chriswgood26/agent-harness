from pathlib import Path

import pytest

from agents.scorecard import __main__ as cli
from agents.scorecard.__main__ import main
from agents.scorecard.agent import parse_monday, run_scorecard
from agents.scorecard.schema import render_row
from harness.client import FakeClient, fake_message, text_block, tool_use_block

ROW = {
    "week_of": "2026-11-02",
    "blocks_kept": 2,
    "applications": 12,
    "conversations_started": 7,
    "followups_sent": 7,
    "followups_due": 10,
    "mock_interviews": 0,
    "active_conversations": 2,
    "late_stage": 1,
    "floor_met": False,
    "notes": "",
}


def test_render_row() -> None:
    assert (
        render_row(ROW)
        == "| 2026-11-02 | 2 | 12 | 7 | 7 / 10 | 0 | 2 | 1 | No |"
    )


def test_run_scorecard_reads_then_submits(tmp_path: Path) -> None:
    (tmp_path / "pipeline.md").write_text("# Pipeline\n")
    (tmp_path / "log.md").write_text("# Log\n")
    fc = FakeClient(
        [
            fake_message([tool_use_block("t1", "read_file", {"path": "pipeline.md"})], "tool_use"),
            fake_message([tool_use_block("t2", "submit_scorecard", ROW)], "tool_use"),
        ]
    )
    r = run_scorecard(fc, week_of="2026-11-02", vault=tmp_path)
    assert r.status == "submitted" and r.result["applications"] == 12
    assert "submit exactly once" in fc.calls[0]["system"][0]["text"].lower()
    assert "2026-11-02" in fc.calls[0]["messages"][0]["content"]


def test_cli_without_key_exits_1(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    vault = _vault_dir(tmp_path)
    assert main(["--week", "2026-11-02", "--vault", str(vault)]) == 1
    assert "No API key" in capsys.readouterr().err


def _vault_dir(root: Path) -> Path:
    vault = root / "vault"
    vault.mkdir()
    (vault / "pipeline.md").write_text("# Pipeline\n")
    (vault / "log.md").write_text("# Log\n")
    return vault


def _install_client(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, fc: FakeClient) -> list[str]:
    built: list[str] = []

    def build() -> FakeClient:
        built.append("built")
        return fc

    monkeypatch.setattr(cli, "build_client", build)
    monkeypatch.chdir(tmp_path)  # traces/ lands under tmp_path
    return built


def test_parse_monday() -> None:
    assert parse_monday("2026-11-02").isoformat() == "2026-11-02"
    with pytest.raises(ValueError, match="not a Monday"):
        parse_monday("2026-11-03")
    with pytest.raises(ValueError, match="ISO date"):
        parse_monday("11/02/2026")


def test_cli_happy_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    vault = _vault_dir(tmp_path)
    fc = FakeClient([fake_message([tool_use_block("t1", "submit_scorecard", ROW)], "tool_use")])
    _install_client(monkeypatch, tmp_path, fc)
    assert main(["--week", "2026-11-02", "--vault", str(vault)]) == 0
    out = capsys.readouterr().out
    assert render_row(ROW) in out
    assert "cache-read" in out and "claude-opus-5-5" in out


def test_cli_not_submitted_exits_1(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    vault = _vault_dir(tmp_path)
    fc = FakeClient([fake_message([text_block("I give up")], "end_turn")])
    _install_client(monkeypatch, tmp_path, fc)
    assert main(["--week", "2026-11-02", "--vault", str(vault)]) == 1
    out = capsys.readouterr().out
    assert "status: no_submit" in out and "I give up" in out


def test_cli_rejects_non_monday_before_building_client(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    vault = _vault_dir(tmp_path)
    built = _install_client(monkeypatch, tmp_path, FakeClient([]))
    with pytest.raises(SystemExit) as exc:
        main(["--week", "2026-11-03", "--vault", str(vault)])
    assert exc.value.code == 2
    assert "not a Monday" in capsys.readouterr().err
    assert built == []


def test_cli_rejects_unpriced_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    vault = _vault_dir(tmp_path)
    built = _install_client(monkeypatch, tmp_path, FakeClient([]))
    with pytest.raises(SystemExit) as exc:
        main(["--week", "2026-11-02", "--vault", str(vault), "--model", "claude-nonexistent-1"])
    assert exc.value.code == 2
    assert "invalid choice" in capsys.readouterr().err
    assert built == []


def test_cli_missing_vault_file_exits_1_before_building_client(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    vault = _vault_dir(tmp_path)
    (vault / "log.md").unlink()
    built = _install_client(monkeypatch, tmp_path, FakeClient([]))
    assert main(["--week", "2026-11-02", "--vault", str(vault)]) == 1
    assert "log.md" in capsys.readouterr().err
    assert main(["--week", "2026-11-02", "--vault", str(tmp_path / "nope")]) == 1
    assert built == []
    assert not (tmp_path / "traces").exists()
