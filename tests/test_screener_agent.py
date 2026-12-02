import json
from collections.abc import Callable
from pathlib import Path

import anthropic
import pytest

from agents.screener import __main__ as screener_cli
from agents.screener.agent import posting_text, run_screener, vault_tools
from agents.screener.schema import FLAGS, LABELS, SUBMIT_SCHEMA
from harness.client import FakeClient, fake_message, fake_status_error, tool_use_block
from harness.trace import Trace

VERDICT = {"label": "apply", "reason": "r", "flags": []}
FIXTURE_RUN = Path(__file__).resolve().parent / "fixtures" / "run"
POSTING = {
    "id": "4400000001",
    "title": "Senior Engineer",
    "company": "Northwind Health",
    "location": "Remote",
    "salary": "$150k",
    "description": "TypeScript and React",
    "easy_apply": True,
    "url": "https://example.com/jobs/view/4400000001",
}


def _vault(tmp_path: Path) -> Path:
    vault = tmp_path / "vault"
    (vault / "companies").mkdir(parents=True)
    (vault / "companies" / "Acme Corp.md").write_text("# Acme\nlooked at in October\n")
    (vault / "pipeline.md").write_text(
        "| Company | Status |\n| Acme Corp | applied |\n| acme corp (agency) | submitted |\n| Beta | none |\n"
    )
    return vault


def _tools(vault: Path) -> dict[str, Callable[..., object]]:
    return {t.name: t.fn for t in vault_tools(vault)}


def test_schema_is_strict_and_closed() -> None:
    assert SUBMIT_SCHEMA["additionalProperties"] is False
    assert sorted(SUBMIT_SCHEMA["required"]) == ["flags", "label", "reason"]
    assert SUBMIT_SCHEMA["properties"]["label"]["enum"] == list(LABELS)
    assert SUBMIT_SCHEMA["properties"]["flags"]["items"]["enum"] == list(FLAGS)


def test_vault_tools_lookup_and_pipeline(tmp_path: Path) -> None:
    tools = _tools(_vault(tmp_path))
    assert tools["lookup_company_note"]("acme corp") == "# Acme\nlooked at in October\n"
    assert tools["lookup_company_note"]("  ACME CORP  ") == "# Acme\nlooked at in October\n"
    assert tools["lookup_company_note"]("Nobody") == "no note"
    assert tools["lookup_company_note"]("") == "no note"
    # The input is never joined into a path.
    assert tools["lookup_company_note"]("../pipeline") == "no note"
    assert tools["lookup_company_note"]("../companies/Acme Corp") == "no note"
    assert tools["lookup_company_note"]("Acme Corp.md") == "no note"

    rows = tools["check_pipeline"]("ACME corp")
    assert rows == "| Acme Corp | applied |\n| acme corp (agency) | submitted |"
    assert tools["check_pipeline"]("Zeta") == "no rows"
    assert tools["check_pipeline"]("") == "no rows"
    assert tools["check_pipeline"]("   ") == "no rows"


def test_vault_tools_without_companies_dir_or_pipeline(tmp_path: Path) -> None:
    tools = _tools(tmp_path)
    assert tools["lookup_company_note"]("Acme") == "no note"
    assert tools["check_pipeline"]("Acme") == "no rows"


def test_posting_text_has_the_fields() -> None:
    text = posting_text(POSTING)
    for part in (
        "Senior Engineer",
        "Northwind Health",
        "Remote",
        "$150k",
        "TypeScript and React",
        "https://example.com/jobs/view/4400000001",
    ):
        assert part in text
    assert "Easy Apply: yes" in text
    sparse = posting_text({"id": "x", "title": "T", "company": "C", "apply_url": "https://a.example/apply"})
    assert "https://a.example/apply" in sparse
    assert "Easy Apply: no" in sparse


def test_run_screener_system_has_criteria_and_submits(tmp_path: Path) -> None:
    criteria = tmp_path / "criteria.md"
    criteria.write_text("CRITERIA-MARKER-7731 only senior roles\n")
    fc = FakeClient(
        [
            fake_message(
                [tool_use_block("t1", "check_pipeline", {"company": "Acme Corp"})], "tool_use"
            ),
            fake_message([tool_use_block("t2", "submit_verdict", VERDICT)], "tool_use"),
        ]
    )
    r = run_screener(fc, posting=POSTING, vault=_vault(tmp_path), criteria_path=criteria)
    assert r.status == "submitted"
    assert r.result == VERDICT
    system = fc.calls[0]["system"][0]["text"]
    assert system.startswith("CRITERIA-MARKER-7731")
    assert "submit_verdict" in system and "stretch" in system
    assert "Northwind Health" in json.dumps(fc.calls[0]["messages"][0]["content"])
    names = [t["name"] for t in fc.calls[0]["tools"]]
    assert names == ["lookup_company_note", "check_pipeline", "submit_verdict"]


def test_run_screener_reads_criteria_each_call(tmp_path: Path) -> None:
    criteria = tmp_path / "criteria.md"
    criteria.write_text("first\n")
    vault = _vault(tmp_path)
    fc = FakeClient([fake_message([tool_use_block("t", "submit_verdict", VERDICT)], "tool_use")])
    run_screener(fc, posting=POSTING, vault=vault, criteria_path=criteria)
    criteria.write_text("second\n")
    fc2 = FakeClient([fake_message([tool_use_block("t", "submit_verdict", VERDICT)], "tool_use")])
    run_screener(fc2, posting=POSTING, vault=vault, criteria_path=criteria)
    assert fc.calls[0]["system"][0]["text"].startswith("first")
    assert fc2.calls[0]["system"][0]["text"].startswith("second")


def test_invalid_verdict_is_rejected_by_schema(tmp_path: Path) -> None:
    criteria = tmp_path / "criteria.md"
    criteria.write_text("c\n")
    bad = {"label": "maybe", "reason": "r", "flags": []}
    fc = FakeClient(
        [
            fake_message([tool_use_block("t1", "submit_verdict", bad)], "tool_use"),
            fake_message([tool_use_block("t2", "submit_verdict", VERDICT)], "tool_use"),
        ]
    )
    r = run_screener(fc, posting=POSTING, vault=_vault(tmp_path), criteria_path=criteria)
    assert r.status == "submitted" and r.result == VERDICT


def _patch_client(monkeypatch: pytest.MonkeyPatch, client: FakeClient) -> None:
    monkeypatch.setattr(screener_cli, "build_client", lambda: client)


def test_cli_single_posting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    posting_path = tmp_path / "posting.json"
    posting_path.write_text(json.dumps(POSTING))
    criteria = tmp_path / "criteria.md"
    criteria.write_text("c\n")
    _patch_client(
        monkeypatch,
        FakeClient([fake_message([tool_use_block("t", "submit_verdict", VERDICT)], "tool_use")]),
    )
    monkeypatch.setattr(Trace, "new", classmethod(lambda cls, agent: cls(tmp_path / "t.jsonl")))
    code = screener_cli.main(
        [str(posting_path), "--vault", str(_vault(tmp_path)), "--criteria", str(criteria)]
    )
    out = capsys.readouterr().out
    assert code == 0
    assert "apply  4400000001  Northwind Health | Senior Engineer  r" in out


def test_cli_run_dir_exits_1_when_a_posting_has_no_verdict(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    criteria = tmp_path / "criteria.md"
    criteria.write_text("c\n")
    # Eleven postings in the fixture run dir (bi, indeed, li order): the second ends without a submit.
    submit = fake_message([tool_use_block("t", "submit_verdict", VERDICT)], "tool_use")
    silent = fake_message([], "end_turn")
    _patch_client(monkeypatch, FakeClient([submit, silent] + [submit] * 9))
    monkeypatch.setattr(Trace, "new", classmethod(lambda cls, agent: cls(tmp_path / "t.jsonl")))
    code = screener_cli.main(
        ["--run-dir", str(FIXTURE_RUN), "--vault", str(_vault(tmp_path)), "--criteria", str(criteria)]
    )
    out = capsys.readouterr().out
    assert code == 1
    assert "apply  bi9000001  Fabrikam Labs | Senior Full Stack Engineer  r" in out
    assert "no_submit  bi9000002" in out
    assert out.count("apply  ") == 10


def test_cli_missing_vault_exits_1_before_any_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    criteria = tmp_path / "criteria.md"
    criteria.write_text("c\n")
    client = FakeClient([])
    _patch_client(monkeypatch, client)
    code = screener_cli.main(
        ["--run-dir", str(FIXTURE_RUN), "--vault", str(tmp_path / "nope"), "--criteria", str(criteria)]
    )
    assert code == 1
    assert "vault not found" in capsys.readouterr().err
    assert client.calls == []


def test_cli_api_error_on_one_posting_does_not_stop_the_batch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    criteria = tmp_path / "criteria.md"
    criteria.write_text("c\n")
    submit = fake_message([tool_use_block("t", "submit_verdict", VERDICT)], "tool_use")

    # The second call fails; nine more rows follow it.
    flaky = FakeClient([submit, RuntimeError("overloaded")] + [submit] * 9)
    _patch_client(monkeypatch, flaky)
    monkeypatch.setattr(Trace, "new", classmethod(lambda cls, agent: cls(tmp_path / "t.jsonl")))
    code = screener_cli.main(
        ["--run-dir", str(FIXTURE_RUN), "--vault", str(_vault(tmp_path)), "--criteria", str(criteria)]
    )
    out = capsys.readouterr().out
    assert code == 1
    assert "error  bi9000002  Acme Corp | Security Engineer  RuntimeError: overloaded" in out
    assert out.count("apply  ") == 10
    assert out.rstrip().splitlines()[-1].startswith("spend: 100 in, 50 out")


def test_cli_requires_exactly_one_input(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        screener_cli.main([])
    with pytest.raises(SystemExit):
        screener_cli.main([str(tmp_path / "p.json"), "--run-dir", str(tmp_path)])


def test_cli_without_key_exits_1(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    assert screener_cli.main(["--run-dir", str(FIXTURE_RUN)]) == 1
    err = capsys.readouterr().err
    assert "No API key" in err and "agent-harness.key" in err


def test_cli_summarizes_run_spend_including_a_row_that_errored(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    criteria = tmp_path / "criteria.md"
    criteria.write_text("c\n")
    lookup = fake_message([tool_use_block("a", "check_pipeline", {"company": "Acme"})], "tool_use")
    submit = fake_message([tool_use_block("t", "submit_verdict", VERDICT)], "tool_use")
    overloaded = fake_status_error(anthropic.InternalServerError, 500, "overloaded")
    # Row one pays for one call (10 in), then the API fails; ten more rows pay 10 each.
    _patch_client(monkeypatch, FakeClient([lookup, overloaded] + [submit] * 10))
    monkeypatch.setattr(Trace, "new", classmethod(lambda cls, agent: cls(tmp_path / "t.jsonl")))
    code = screener_cli.main(
        ["--run-dir", str(FIXTURE_RUN), "--vault", str(_vault(tmp_path)), "--criteria", str(criteria)]
    )
    out = capsys.readouterr().out
    assert code == 1
    assert "error  bi9000001" in out and "overloaded" in out
    last = out.rstrip().splitlines()[-1]
    assert last.startswith("spend: 110 in, 55 out, 0 cache-read, 0 cache-write, $")


def test_cli_systemic_error_stops_the_batch_after_the_first_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    criteria = tmp_path / "criteria.md"
    criteria.write_text("c\n")
    bad_key = fake_status_error(anthropic.AuthenticationError, 401, "invalid x-api-key")
    client = FakeClient([bad_key] * 11)
    _patch_client(monkeypatch, client)
    monkeypatch.setattr(Trace, "new", classmethod(lambda cls, agent: cls(tmp_path / "t.jsonl")))
    code = screener_cli.main(
        ["--run-dir", str(FIXTURE_RUN), "--vault", str(_vault(tmp_path)), "--criteria", str(criteria)]
    )
    captured = capsys.readouterr()
    assert code == 1
    assert len(client.calls) == 1
    assert "AuthenticationError" in captured.err and "invalid x-api-key" in captured.err
    assert captured.out.rstrip().splitlines()[-1].startswith("spend: 0 in")
