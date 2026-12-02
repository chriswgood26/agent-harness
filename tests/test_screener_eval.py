import json
import shutil
from pathlib import Path

import anthropic
import pytest
from anthropic.types import Message

from evals.screener import run as screener_run
from harness.client import FakeClient, fake_message, fake_status_error, tool_use_block
from harness.trace import Trace

FIXTURE_RUN = Path(__file__).resolve().parent / "fixtures" / "run"


def _row(pid: str, label: str) -> dict[str, object]:
    return {
        "id": pid,
        "label": label,
        "source": "s",
        "section": "x",
        "run_dir": str(FIXTURE_RUN),
        "posting": {"id": pid, "title": f"T{pid}", "company": f"C{pid}"},
    }


def test_sample_rows_none_returns_everything_unchanged() -> None:
    rows = [_row("a", "apply"), _row("b", "exclude")]
    assert screener_run.sample_rows(rows, None) == rows


def test_sample_rows_round_robins_labels_in_dataset_order() -> None:
    rows = (
        [_row(f"a{i}", "apply") for i in range(5)]
        + [_row("s0", "stretch"), _row("s1", "stretch")]
        + [_row("x0", "exclude")]
    )
    ids = [r["id"] for r in screener_run.sample_rows(rows, 5)]
    assert ids == ["a0", "s0", "x0", "a1", "s1"]
    assert [r["id"] for r in screener_run.sample_rows(rows, 2)] == ["a0", "s0"]
    # Exhaustion: asking for more than exist returns all of them.
    assert len(screener_run.sample_rows(rows, 99)) == len(rows)
    assert screener_run.sample_rows(rows, 0) == []


def test_no_key_exits_1_and_touches_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    data = tmp_path / "data"
    monkeypatch.setattr(screener_run, "DATA_DIR", data)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    assert screener_run.main(["--limit", "1"]) == 1
    err = capsys.readouterr().err
    assert "No API key" in err and "agent-harness.key" in err
    assert not data.exists()


def _setup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, rows: list[dict[str, object]], client: FakeClient
) -> tuple[Path, list[str]]:
    data = tmp_path / "data"
    data.mkdir()
    dataset = data / "dataset.jsonl"
    dataset.write_text("".join(json.dumps(r) + "\n" for r in rows))
    criteria = tmp_path / "criteria.md"
    criteria.write_text("c\n")
    vault = tmp_path / "vault"
    vault.mkdir()
    monkeypatch.setattr(screener_run, "DATA_DIR", data)
    monkeypatch.setattr(screener_run, "build_client", lambda: client)
    monkeypatch.setattr(
        Trace, "new", classmethod(lambda cls, agent: cls(tmp_path / "trace.jsonl"))
    )
    args = [
        "--dataset", str(dataset), "--vault", str(vault), "--criteria", str(criteria),
        "--model", "claude-haiku-5-5",
    ]  # fmt: skip
    return data, args


def _submit(label: str) -> Message:
    return fake_message(
        [tool_use_block("t", "submit_verdict", {"label": label, "reason": f"r-{label}", "flags": []})],
        "tool_use",
    )


def _report(out: str, name: str) -> str:
    """The text of one printed report: from its name to the next blank line."""
    start = out.index(name)
    return out[start : out.index("\n\n", start)]


def test_run_scores_over_the_same_ids_and_reports_no_verdicts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    rows = [
        _row("4400000001", "apply"),  # baseline apply, agent apply
        _row("4400000002", "stretch"),  # baseline exclude, agent apply
        _row("4400000003", "apply"),  # agent never submits: no verdict
        _row("4400000100", "exclude"),  # not in baseline labels: dropped from both reports
        _row("4400000005", "exclude"),  # baseline exclude, agent exclude
    ]
    # No --limit, so rows run in dataset order.
    client = FakeClient(
        [
            _submit("apply"),  # 4400000001
            _submit("apply"),  # 4400000002 (stretch)
            fake_message([], "end_turn"),  # 4400000003
            _submit("exclude"),  # 4400000100
            _submit("exclude"),  # 4400000005
        ]
    )
    data, args = _setup(tmp_path, monkeypatch, rows, client)
    assert screener_run.main(args) == 0
    out = capsys.readouterr().out
    assert "no verdict: 1 of 5" in out
    assert "no baseline label: 1" in out
    # All verdicts: 4400000001, 02, 100 and 05 give the agent 3 of 4.
    all_verdicts = _report(out, "agent vs labels (all verdicts)")
    assert "(n=4)" in all_verdicts and "accuracy 0.75" in all_verdicts
    # The head-to-head compares the ids both sides labeled: 4400000001, 02 and 05. Agent and
    # baseline both get 2 of 3; had the extra agent-only row (4400000100, correct) leaked into
    # either one, it would read 0.75.
    agent_shared = _report(out, "agent vs labels (ids with a baseline label)")
    baseline_shared = _report(out, "regex baseline vs labels (ids with a baseline label)")
    for report in (agent_shared, baseline_shared):
        assert "(n=3)" in report and "accuracy 0.67" in report and "0.75" not in report
    assert "vault: " in out and "(fixed)" in out
    assert "stretch -> apply" in out
    assert "spend:" in out

    results = [json.loads(line) for line in next(data.glob("results-*.jsonl")).read_text().splitlines()]
    assert len(results) == 5
    by_id = {r["id"]: r for r in results}
    assert by_id["4400000003"]["actual"] is None
    assert by_id["4400000003"]["status"] == "no_submit"
    assert by_id["4400000001"]["actual"] == "apply"
    assert by_id["4400000001"]["reason"] == "r-apply"
    for r in results:
        assert {"id", "expected", "actual", "reason", "flags", "status", "model", "effort"} <= set(r)
        assert r["model"] == "claude-haiku-5-5" and r["effort"] == "medium"


def test_a_crashing_row_is_recorded_as_error_and_the_run_continues(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    rows = [_row("4400000001", "apply"), _row("4400000005", "exclude")]
    client = FakeClient([_submit("exclude")])  # second call raises: FakeClient exhausted
    data, args = _setup(tmp_path, monkeypatch, rows, client)
    assert screener_run.main(args) == 0
    out = capsys.readouterr().out
    assert "no verdict: 1 of 2" in out
    results = [json.loads(line) for line in next(data.glob("results-*.jsonl")).read_text().splitlines()]
    statuses = {r["id"]: r["status"] for r in results}
    assert statuses == {"4400000001": "submitted", "4400000005": "error"}
    assert next(r for r in results if r["status"] == "error")["actual"] is None


def test_default_vault_uses_a_snapshot_per_run_date(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    seen: list[tuple[Path, str, Path]] = []

    def fake_snapshot(notes_repo: Path, run_date: str, out_root: Path) -> Path:
        seen.append((notes_repo, run_date, out_root))
        vault = out_root / f"vault-{run_date}"
        vault.mkdir(exist_ok=True)
        return vault

    rows = [_row("4400000001", "apply"), _row("4400000002", "exclude")]
    data, args = _setup(tmp_path, monkeypatch, rows, FakeClient([_submit("apply"), _submit("exclude")]))
    monkeypatch.setattr(screener_run, "build_snapshot", fake_snapshot)
    notes = tmp_path / "notes"
    args = [a for i, a in enumerate(args) if a != "--vault" and args[i - 1] != "--vault"]
    assert screener_run.main([*args, "--notes-repo", str(notes)]) == 0
    # Both rows share the fixture run dir "run", so one snapshot is built and cached.
    assert seen == [(notes, "run", data)]


@pytest.mark.parametrize(
    "bad",
    [
        {"id": "a", "label": "apply", "posting": "text", "run_dir": "/x/2026-10-30"},
        {"id": "a", "label": "apply", "posting": {}, "run_dir": 5},
        {"id": "a", "label": 3, "posting": {}, "run_dir": "/x/2026-10-30"},
        {"id": "a", "label": "maybe", "posting": {}, "run_dir": "/x/2026-10-30"},
        {"id": "a", "label": "apply", "run_dir": "/x/2026-10-30"},
    ],
)
def test_bad_dataset_row_exits_1_naming_the_line_before_any_call(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    bad: dict[str, object],
) -> None:
    client = FakeClient([])
    data, args = _setup(tmp_path, monkeypatch, [_row("4400000001", "apply"), bad], client)
    assert screener_run.main(args) == 1
    assert "dataset.jsonl:2" in capsys.readouterr().err
    assert client.calls == []
    assert list(data.glob("results-*.jsonl")) == []


def test_each_row_sees_the_vault_of_its_own_run_date(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    rows = []
    for date, pid in (("2026-10-30", "4400000001"), ("2026-11-02", "4400000002")):
        run_dir = tmp_path / "runs" / date
        shutil.copytree(FIXTURE_RUN, run_dir)
        row = _row(pid, "apply")
        row["run_dir"] = str(run_dir)
        row["posting"] = {"id": pid, "title": "Engineer", "company": "Northwind Health"}
        rows.append(row)

    def fake_snapshot(notes_repo: Path, run_date: str, out_root: Path) -> Path:
        vault = out_root / f"vault-{run_date}"
        vault.mkdir(exist_ok=True)
        (vault / "pipeline.md").write_text(f"| Northwind Health | applied | PIPELINE-{run_date} |\n")
        (vault / ".source").write_text(f"{'ab' * 20}\n{run_date} 12:38\n")
        return vault

    check = {"company": "Northwind Health"}
    client = FakeClient(
        [
            fake_message([tool_use_block("c1", "check_pipeline", check)], "tool_use"),
            _submit("apply"),
            fake_message([tool_use_block("c2", "check_pipeline", check)], "tool_use"),
            _submit("apply"),
        ]
    )
    data, args = _setup(tmp_path, monkeypatch, rows, client)
    monkeypatch.setattr(screener_run, "build_snapshot", fake_snapshot)
    args = [a for i, a in enumerate(args) if a != "--vault" and args[i - 1] != "--vault"]
    assert screener_run.main([*args, "--notes-repo", str(tmp_path / "notes")]) == 0
    out = capsys.readouterr().out

    def tool_result(call: int) -> str:
        return str(client.calls[call]["messages"][-1]["content"][0]["content"])

    assert "PIPELINE-2026-10-30" in tool_result(1)
    assert "PIPELINE-2026-11-02" not in tool_result(1)
    assert "PIPELINE-2026-11-02" in tool_result(3)
    assert "PIPELINE-2026-10-30" not in tool_result(3)
    # Provenance lines come before the first row runs.
    assert "vault-2026-10-30: abababab @ 2026-10-30 12:38" in out
    assert "vault-2026-11-02: abababab @ 2026-11-02 12:38" in out
    assert out.index("vault-2026-11-02:") < out.index("4400000001: ")


def test_api_error_row_keeps_its_spend_and_the_run_summarizes_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    rows = [_row("4400000001", "apply"), _row("4400000005", "exclude")]
    lookup = fake_message([tool_use_block("a", "check_pipeline", {"company": "x"})], "tool_use")
    client = FakeClient(
        [lookup, fake_status_error(anthropic.InternalServerError, 500, "overloaded"), _submit("exclude")]
    )
    data, args = _setup(tmp_path, monkeypatch, rows, client)
    assert screener_run.main(args) == 0
    out = capsys.readouterr().out
    results = [json.loads(line) for line in next(data.glob("results-*.jsonl")).read_text().splitlines()]
    first = next(r for r in results if r["id"] == "4400000001")
    assert first["status"] == "error" and "overloaded" in first["error"] and first["dollars"] > 0
    assert out.rstrip().splitlines()[-2].startswith("spend: 20 in, 10 out, 0 cache-read")


def test_systemic_error_stops_the_eval_after_the_first_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    rows = [_row("4400000001", "apply"), _row("4400000005", "exclude"), _row("4400000002", "stretch")]
    client = FakeClient([fake_status_error(anthropic.AuthenticationError, 401, "invalid x-api-key")] * 3)
    data, args = _setup(tmp_path, monkeypatch, rows, client)
    assert screener_run.main(args) == 1
    captured = capsys.readouterr()
    assert len(client.calls) == 1
    assert "AuthenticationError" in captured.err
    assert "spend: 0 in" in captured.out
    assert next(data.glob("results-*.jsonl")).read_text() == ""


def test_a_bad_screened_file_exits_1_naming_it_before_any_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    run_dir = tmp_path / "runs" / "2026-10-30"
    shutil.copytree(FIXTURE_RUN, run_dir)
    (run_dir / "li_screened.json").write_text("{broken")
    row = _row("4400000001", "apply")
    row["run_dir"] = str(run_dir)
    client = FakeClient([])
    data, args = _setup(tmp_path, monkeypatch, [row], client)
    assert screener_run.main(args) == 1
    assert "li_screened.json" in capsys.readouterr().err
    assert client.calls == []


def test_split_of_is_stable_and_two_sided() -> None:
    ids = [f"44000000{n:02d}" for n in range(40)]
    sides = [screener_run.split_of(i) for i in ids]
    assert sides == [screener_run.split_of(i) for i in ids]
    assert set(sides) == {"dev", "test"}
    # Pinned: a change to the hash moves rows between dev and test and voids every recorded number.
    assert screener_run.split_of("4400000001") == "dev"
    assert screener_run.split_of("4400000003") == "test"


def test_split_flag_runs_one_side_and_all_reports_both(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    rows = [
        _row("4400000001", "apply"),  # dev
        _row("4400000002", "stretch"),  # test
        _row("4400000005", "exclude"),  # dev
    ]
    client = FakeClient([_submit("apply"), _submit("exclude")])
    data, args = _setup(tmp_path, monkeypatch, rows, client)
    assert screener_run.main([*args, "--split", "dev"]) == 0
    out = capsys.readouterr().out
    assert "4400000002" not in out
    assert "dev: agent vs labels" not in out  # a one-sided run has nothing to break down
    results = [json.loads(line) for line in next(data.glob("results-*.jsonl")).read_text().splitlines()]
    assert [(r["id"], r["split"]) for r in results] == [("4400000001", "dev"), ("4400000005", "dev")]

    for path in data.glob("results-*.jsonl"):
        path.unlink()
    client = FakeClient([_submit("apply"), _submit("apply"), _submit("exclude")])
    monkeypatch.setattr(screener_run, "build_client", lambda: client)
    assert screener_run.main(args) == 0
    out = capsys.readouterr().out
    dev = _report(out, "dev: agent vs labels (all verdicts)")
    test = _report(out, "test: agent vs labels (all verdicts)")
    assert "(n=2)" in dev and "accuracy 1.00" in dev
    assert "(n=1)" in test and "accuracy 0.00" in test
    assert "[test]  stretch -> apply" in out
