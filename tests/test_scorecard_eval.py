import json
import shutil
from pathlib import Path

import anthropic
import pytest

from agents.scorecard.schema import COUNT_FIELDS
from evals.scorecard import build_real_case, run
from evals.scorecard.strip import strip_log_scorecard, strip_scorecard_rows
from harness.client import fake_status_error
from harness.cost import Spend
from harness.loop import AgentResult

CASES_DIR = Path(__file__).resolve().parent.parent / "evals" / "scorecard" / "cases"

WITH_SECTION = """\
# Pipeline

## Scorecard

| Week of | Blocks kept /5 | Applications |
|---|---|---|
| 2026-11-02 | 2 (Mon and Fri) | 12 (a, b, c) |
| 2026-10-26 | 3 | 4 |

- **Active conversations:** rows with a reply in the last 14 days.
- **Late-stage:** round 2 or later.

## Conversion, monthly

| Month | Reply rate |
|---|---|
| 2026-11 | |
"""


def test_strip_removes_only_data_rows() -> None:
    out, removed = strip_scorecard_rows(WITH_SECTION)
    assert removed == 2
    assert "| Week of | Blocks kept /5 | Applications |" in out
    assert "|---|---|---|\n" in out
    assert "| 2026-11-02 | 2 (Mon and Fri)" not in out
    assert "| 2026-10-26 | 3 | 4 |" not in out
    assert "- **Active conversations:** rows with a reply in the last 14 days." in out
    assert "- **Late-stage:** round 2 or later." in out
    assert "| 2026-11 | |" in out
    synthetic = (CASES_DIR / "synthetic-a" / "pipeline.md").read_text()
    assert "## Conversion, monthly" in synthetic and "| 2026-02 |" in synthetic
    assert strip_scorecard_rows(synthetic) == (synthetic, 0)


def test_strip_without_section_unchanged() -> None:
    text = "# Pipeline\n\n## Active\n\n| Date | Company |\n|---|---|\n| 2026-11-02 | Acme |\n"
    out, removed = strip_scorecard_rows(text)
    assert removed == 0
    assert out == text


def test_score_fields() -> None:
    expected = {"week_of": "2026-03-02", **{f: 1 for f in COUNT_FIELDS[:-1]}, "floor_met": False}
    actual = {**expected, "applications": 2}
    scored = run.score(expected, actual)
    assert set(scored) == set(COUNT_FIELDS)
    assert scored["applications"] is False
    assert sum(scored.values()) == 8


def test_score_none_actual_is_all_false() -> None:
    expected = {f: 1 for f in COUNT_FIELDS[:-1]} | {"floor_met": True}
    scored = run.score(expected, None)
    assert set(scored) == set(COUNT_FIELDS)
    assert not any(scored.values())


@pytest.mark.parametrize("name", ["synthetic-a", "synthetic-b"])
def test_synthetic_cases_have_expected_keys(name: str) -> None:
    case = CASES_DIR / name
    for fname in ("pipeline.md", "log.md", "expected.json"):
        assert (case / fname).is_file(), fname
    expected = json.loads((case / "expected.json").read_text())
    assert "week_of" in expected
    for field in COUNT_FIELDS:
        assert field in expected, field
    _, removed = strip_scorecard_rows((case / "pipeline.md").read_text())
    assert removed == 0, "synthetic pipeline must not contain a scorecard row for the week"
    assert expected["week_of"] not in (case / "pipeline.md").read_text().split("## Scorecard")[1]


def test_run_main_without_key_exits_1(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    assert run.main(["--cases", str(CASES_DIR / "synthetic-a")]) == 1
    assert "No API key" in capsys.readouterr().err


LOG_TEXT = """\
## 2026-03-06: Scorecard filled, two applications

Friday morning block, 08:10 to about 09:30.

**Scorecard**

Row for the week of 2026-03-02 filled in [[pipeline]]: 3 blocks kept, 4 applications.

- Floor missed on applications.

**Follow-ups**

- Sent the status query to the shared inbox.
- Scorecard row updated: 2 blocks kept, 10 applications, 1 mock interview.
3. Friday: scorecard row for the week of 2026-03-02.
Scorecard applications count for the week is now 12.
"""


def test_strip_log_removes_block_up_to_next_bold_line() -> None:
    out, removed = strip_log_scorecard(LOG_TEXT)
    assert "**Scorecard**" not in out
    assert "Row for the week of 2026-03-02 filled in" not in out
    assert "- Floor missed on applications." not in out
    assert "**Follow-ups**" in out
    assert "- Sent the status query to the shared inbox." in out
    assert "Friday morning block, 08:10 to about 09:30." in out
    # block: heading line, blank, row line, blank, bullet, blank = 6; plus two line-rule lines
    assert removed == 8


def test_strip_log_removes_row_updated_line() -> None:
    out, _ = strip_log_scorecard(LOG_TEXT)
    assert "Scorecard row updated: 2 blocks kept" not in out
    assert "count for the week is now 12" not in out


def test_strip_log_keeps_dated_list_numbered_line_and_headings() -> None:
    out, _ = strip_log_scorecard(LOG_TEXT)
    assert "3. Friday: scorecard row for the week of 2026-03-02." in out
    assert "## 2026-03-06: Scorecard filled, two applications" in out
    heading = "## Scorecard week 2 notes\n"
    assert strip_log_scorecard(heading) == (heading, 0)


def test_strip_log_without_mentions_unchanged() -> None:
    text = "# Log\n\n## 2026-03-02: Applied\n\n- Applied to Acme, 1 role.\n"
    assert strip_log_scorecard(text) == (text, 0)


def test_run_main_rejects_unpriced_model(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        run.main(["--model", "claude-nonexistent-1"])
    assert exc.value.code == 2
    assert "invalid choice" in capsys.readouterr().err


def test_strip_header_without_separator_is_not_a_table() -> None:
    text = "## Scorecard\n\n| Week of | Blocks |\n| 2026-03-02 | 3 |\n"
    assert strip_scorecard_rows(text) == (text, 0)


def _write_case(root: Path, name: str, expected: dict[str, object] | None = None) -> Path:
    case = root / name
    case.mkdir(parents=True)
    src = CASES_DIR / "synthetic-a"
    shutil.copyfile(src / "pipeline.md", case / "pipeline.md")
    shutil.copyfile(src / "log.md", case / "log.md")
    payload = expected if expected is not None else json.loads((src / "expected.json").read_text())
    (case / "expected.json").write_text(json.dumps(payload))
    return case


def _no_key_needed(monkeypatch: pytest.MonkeyPatch, data_dir: Path) -> None:
    monkeypatch.setattr(run, "build_client", lambda: object())
    monkeypatch.setattr(run, "DATA_DIR", data_dir)


def test_run_agent_sandbox_excludes_expected_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    case = _write_case(tmp_path / "cases", "case-one")
    expected = json.loads((case / "expected.json").read_text())
    data_dir = tmp_path / "data"
    _no_key_needed(monkeypatch, data_dir)
    seen: list[list[str]] = []

    def stub(client: object, **kwargs: object) -> AgentResult:
        vault = kwargs["vault"]
        assert isinstance(vault, Path)
        seen.append(sorted(p.name for p in vault.iterdir()))
        return AgentResult("submitted", {**expected, "applications": 99}, "", 2, Spend())

    monkeypatch.setattr(run, "run_scorecard", stub)
    assert run.main(["--cases", str(case)]) == 0
    assert seen == [["log.md", "pipeline.md"]]
    lines = [json.loads(line) for line in next(data_dir.glob("results-*.jsonl")).read_text().splitlines()]
    assert len(lines) == 1
    line = lines[0]
    for key in ("case", "status", "score", "expected", "actual", "iterations", "dollars", "model", "effort"):
        assert key in line, key
    assert line["case"] == "case-one" and line["status"] == "submitted"
    assert line["score"]["applications"] is False and line["score"]["blocks_kept"] is True


def test_run_validates_all_cases_before_any_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    good = _write_case(tmp_path / "cases", "good")
    bad = _write_case(tmp_path / "cases", "bad", expected={"week_of": "2026-03-02"})
    _no_key_needed(monkeypatch, tmp_path / "data")
    calls: list[str] = []
    monkeypatch.setattr(run, "run_scorecard", lambda *a, **k: calls.append("called"))
    assert run.main(["--cases", str(good), str(bad)]) == 1
    assert calls == []
    assert "missing blocks_kept" in capsys.readouterr().err
    (good / "log.md").unlink()
    assert run.main(["--cases", str(good)]) == 1
    assert "missing log.md" in capsys.readouterr().err


def test_run_records_error_and_continues(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first = _write_case(tmp_path / "cases", "first")
    second = _write_case(tmp_path / "cases", "second")
    expected = json.loads((first / "expected.json").read_text())
    data_dir = tmp_path / "data"
    _no_key_needed(monkeypatch, data_dir)
    outcomes: list[AgentResult | Exception] = [RuntimeError("boom"), AgentResult("submitted", expected, "", 1, Spend())]

    def stub(client: object, **kwargs: object) -> AgentResult:
        outcome = outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    monkeypatch.setattr(run, "run_scorecard", stub)
    assert run.main(["--cases", str(first), str(second)]) == 0
    lines = [json.loads(line) for line in next(data_dir.glob("results-*.jsonl")).read_text().splitlines()]
    assert [x["status"] for x in lines] == ["error", "submitted"]
    assert "boom" in lines[0]["error"] and not any(lines[0]["score"].values())
    assert lines[0]["model"] == "claude-opus-5-5" and lines[0]["effort"] == "medium"
    assert all(lines[1]["score"].values())


EXPECTED_JSON = json.dumps(
    {"week_of": "2026-03-02", **{f: 1 for f in COUNT_FIELDS[:-1]}, "floor_met": False}
)


def _vault(root: Path, pipeline: str) -> Path:
    vault = root / "vault"
    vault.mkdir()
    (vault / "pipeline.md").write_text(pipeline)
    (vault / "log.md").write_text("# Log\n\n**Scorecard**\n\nRow: 3 blocks.\n\n**Other**\n\n- kept\n")
    return vault


def test_build_real_case_without_scorecard_section_warns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(build_real_case, "DATA_DIR", tmp_path / "out")
    vault = _vault(tmp_path, "# Pipeline\n\n## Active\n\n| Date |\n|---|\n| 2026-03-02 |\n")
    argv = ["--week", "2026-03-02", "--vault", str(vault), "--expected", EXPECTED_JSON]
    assert build_real_case.main(argv) == 0
    out = capsys.readouterr().out
    assert "rows removed: 0" in out
    assert "WARNING: no Scorecard section" in out
    assert "log lines removed: 4" in out
    assert "removed: Row: 3 blocks." in out
    assert "**Other**" in (tmp_path / "out" / "2026-03-02" / "log.md").read_text()


def test_build_real_case_rejects_bad_args_before_writing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    out_dir = tmp_path / "out"
    monkeypatch.setattr(build_real_case, "DATA_DIR", out_dir)
    vault = _vault(tmp_path, "# Pipeline\n")
    base = ["--vault", str(vault)]
    # Tuesday, not a Monday
    assert build_real_case.main(["--week", "2026-03-03", "--expected", EXPECTED_JSON, *base]) == 1
    # week_of does not match --week
    assert build_real_case.main(["--week", "2026-03-09", "--expected", EXPECTED_JSON, *base]) == 1
    # missing a count field
    partial = json.dumps({"week_of": "2026-03-02"})
    assert build_real_case.main(["--week", "2026-03-02", "--expected", partial, *base]) == 1
    # unreadable vault file
    missing = ["--vault", str(tmp_path / "nope")]
    assert build_real_case.main(["--week", "2026-03-02", "--expected", EXPECTED_JSON, *missing]) == 1
    assert "cannot read the vault" in capsys.readouterr().err
    assert not out_dir.exists()


def test_validate_case_rejects_non_monday_week(tmp_path: Path) -> None:
    case = _write_case(tmp_path / "cases", "tuesday")
    expected = json.loads((case / "expected.json").read_text())
    expected["week_of"] = "2026-03-03"
    (case / "expected.json").write_text(json.dumps(expected))
    problems = run.validate_case(case)
    assert any("not a Monday" in p for p in problems)


def test_run_returns_1_when_no_case_submitted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    case = _write_case(tmp_path / "cases", "only")
    _no_key_needed(monkeypatch, tmp_path / "data")
    spend = Spend(input_tokens=100, output_tokens=10)
    monkeypatch.setattr(
        run, "run_scorecard", lambda *a, **k: AgentResult("error", None, "InternalServerError: x", 1, spend)
    )
    assert run.main(["--cases", str(case)]) == 1
    out = capsys.readouterr().out
    assert "error: InternalServerError: x" in out
    assert "spend: 100 in, 10 out" in out


def test_run_systemic_error_stops_after_the_first_case(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    first = _write_case(tmp_path / "cases", "first")
    second = _write_case(tmp_path / "cases", "second")
    _no_key_needed(monkeypatch, tmp_path / "data")
    calls: list[str] = []

    def stub(client: object, **kwargs: object) -> AgentResult:
        calls.append("called")
        raise fake_status_error(anthropic.AuthenticationError, 401, "invalid x-api-key")

    monkeypatch.setattr(run, "run_scorecard", stub)
    assert run.main(["--cases", str(first), str(second)]) == 1
    assert calls == ["called"]
    captured = capsys.readouterr()
    assert "AuthenticationError" in captured.err and "spend: 0 in" in captured.out
