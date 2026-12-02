import json
import shutil
from pathlib import Path

import pytest

from evals.screener import build_dataset
from evals.screener.baseline import BaselineError, baseline_labels
from evals.screener.labels import (
    excluded_company_entries,
    extract_labels,
    pipeline_applied_ids,
    section_label,
    unmapped_headings,
)

FIXTURES = Path(__file__).resolve().parent / "fixtures"
SHORTLIST = FIXTURES / "shortlist.md"
RUN_DIR = FIXTURES / "run"
PIPELINE = FIXTURES / "pipeline.md"

BANNED_DASH = chr(0x2014)


def test_section_label_mapping() -> None:
    assert section_label("## Tier 2: good fit") == "apply"
    assert section_label("## Tier 1: apply this week") == "apply"
    assert section_label("### Easy Apply, held back") == "stretch"
    assert section_label("## Stretch or flagged") == "stretch"
    assert section_label("## Excluded today") == "exclude"
    assert section_label("## Not covered") is None
    assert section_label("### External ATS fits") == "apply"


def test_extract_labels_ids_and_precedence() -> None:
    rows = extract_labels(SHORTLIST.read_text())
    by_id = {pid: (label, section) for pid, label, section in rows}

    assert len(by_id) == len(rows), "one entry per id"
    # In Tier 1 and in the excluded prose: apply wins.
    assert by_id["4400000001"][0] == "apply"
    assert "Tier 1" in by_id["4400000001"][1]
    assert by_id["bi9000001"][0] == "apply"
    assert by_id["in0123456789abcdef"][0] == "apply"
    assert by_id["4400000002"][0] == "stretch"
    assert by_id["4400000003"][0] == "apply"
    assert by_id["4400000004"][0] == "stretch"
    # Bare 10-digit ids count in exclude sections only.
    assert by_id["4400000005"][0] == "exclude"
    # A section with no label rule yields nothing.
    assert "4400000099" not in by_id


def test_bare_ids_ignored_outside_exclude_sections() -> None:
    text = "## Stretch or flagged\n\nTalentHop 4483695037 is bare.\n"
    assert extract_labels(text) == []


def test_unmapped_headings_counts_ids() -> None:
    counts = unmapped_headings(SHORTLIST.read_text())
    assert counts == {"Not covered": 1}


def test_excluded_company_entries_from_the_fixture() -> None:
    heading = "Excluded today, for the record"
    assert excluded_company_entries(SHORTLIST.read_text()) == [
        ("Acme Corp", heading),
        ("Beta Labs", heading),
    ]


def test_excluded_company_entries_strip_notes_and_and() -> None:
    text = (
        "## Excluded today\n\n"
        "Built In, by title: Zed Co (three postings, clearance), Ypsilon and Xi Group, "
        "and Quill Health (forward-deployed), Wide Inc ($87K to $135K).\n"
        "Built In, after reading: Garnet Labs (pay unlisted). Tessellate (PHP).\n"
        "Other prose line: Not A Company.\n"
        "## Tier 1: apply\n\nBuilt In, by title: Ignored Co.\n"
    )
    assert excluded_company_entries(text) == [
        ("Zed Co", "Excluded today"),
        ("Ypsilon and Xi Group", "Excluded today"),
        ("Quill Health", "Excluded today"),
        ("Wide Inc", "Excluded today"),
        ("Garnet Labs", "Excluded today"),
        ("Tessellate", "Excluded today"),
    ]


def test_excluded_company_entries_keep_dots_inside_names() -> None:
    text = (
        "## Excluded today\n\n"
        "Built In, by title: Recovery.com (remote), Zoom.ai, Plain Co. Next Co.\n"
        "Built In, after reading: Foo.io\n"
    )
    assert [name for name, _ in excluded_company_entries(text)] == [
        "Recovery.com",
        "Zoom.ai",
        "Plain Co",
        "Next Co",
        "Foo.io",
    ]


def test_excluded_company_entries_read_bulleted_lines() -> None:
    text = (
        "## Excluded today\n\n"
        "- Built In, by title: Dash Co, Dash Two.\n"
        "* Built In, after reading: Star Co (clearance).\n"
        "  - Built In, by title: Indented Co.\n"
        "- Not Built In: Nobody Co.\n"
    )
    assert [name for name, _ in excluded_company_entries(text)] == [
        "Dash Co",
        "Dash Two",
        "Star Co",
        "Indented Co",
    ]


def test_pipeline_applied_ids() -> None:
    ids = pipeline_applied_ids(PIPELINE.read_text())
    # Applied rows in the Active table only; the Closed table and non-applied rows are ignored.
    assert ids == ["4400000100", "in0123456789abcdef", "4409999999"]


def read_rows(path: Path) -> list[dict[str, object]]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_build_dataset_joins_and_reports(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = tmp_path / "out" / "dataset.jsonl"
    code = build_dataset.main(
        [
            "--pair", str(RUN_DIR), str(SHORTLIST),
            "--pipeline", str(PIPELINE),
            "--out", str(out),
        ]
    )
    assert code == 0
    rows = read_rows(out)
    by_id = {str(r["id"]): r for r in rows}

    assert sorted(by_id) == sorted(
        [
            "4400000001", "4400000002", "4400000003", "4400000005", "4400000100",
            "bi9000001", "bi9000002", "bi9000003", "in0123456789abcdef",
        ]
    )
    assert len(rows) == len(by_id)
    # The unlabeled posting is absent.
    assert "4400000099" not in by_id
    assert "bi9000004" not in by_id
    # The labeled id with no posting is absent (it is reported instead).
    assert "4400000004" not in by_id

    for row in rows:
        assert set(row) == {"id", "label", "source", "section", "run_dir", "posting"}
        assert row["run_dir"] == str(RUN_DIR.resolve())
        posting = row["posting"]
        assert isinstance(posting, dict) and str(posting["id"]) == row["id"]

    assert by_id["4400000001"]["label"] == "apply"
    assert by_id["4400000001"]["source"] == "shortlist.md"
    assert by_id["4400000002"]["label"] == "stretch"
    assert by_id["4400000005"]["label"] == "exclude"
    # Acme joined by company name, Beta case-insensitively.
    assert by_id["bi9000002"]["label"] == "exclude"
    assert by_id["bi9000003"]["label"] == "exclude"
    assert "Excluded" in str(by_id["bi9000002"]["section"])
    # The pipeline adds apply for an id the shortlist never labeled; it never overrides a shortlist label.
    assert by_id["4400000100"]["label"] == "apply"
    assert by_id["4400000100"]["source"] == "pipeline"
    assert by_id["in0123456789abcdef"]["source"] == "shortlist.md"

    printed = capsys.readouterr().out
    assert "company-name matches: 2" in printed
    assert "unjoined: 1" in printed
    assert "Easy Apply, held back: 1" in printed
    assert "joined: 6" in printed
    assert "Not covered" in printed
    assert "rows written: 9" in printed
    assert "apply: 5" in printed and "stretch: 1" in printed and "exclude: 3" in printed
    assert "pipeline-sourced rows: 1" in printed
    assert "pipeline ids without a posting: 1" in printed
    assert BANNED_DASH not in printed


def test_build_dataset_skips_new_seen_and_screened_files(tmp_path: Path) -> None:
    run = tmp_path / "run"
    shutil.copytree(RUN_DIR, run)
    extra = [{"id": "4400000004", "title": "FROM NEW FILE", "company": "Proseware"}]
    (run / "li_new_jobs.json").write_text(json.dumps(extra))
    (run / "li_seen_jobs.json").write_text(json.dumps(extra))
    (run / "li_screened_jobs.json").write_text(json.dumps(extra))
    nested = run / "wide"
    nested.mkdir()
    (nested / "li_jobs.json").write_text(json.dumps([{"id": "4400000004", "title": "NESTED", "company": "Proseware"}]))
    out = tmp_path / "dataset.jsonl"

    code = build_dataset.main(
        ["--pair", str(run), str(SHORTLIST), "--pipeline", str(PIPELINE), "--out", str(out)]
    )
    assert code == 0
    by_id = {str(r["id"]): r for r in read_rows(out)}
    # Only the nested (recursive) jobs file contributed 4400000004.
    assert by_id["4400000004"]["posting"] == {"id": "4400000004", "title": "NESTED", "company": "Proseware"}
    assert by_id["4400000004"]["label"] == "stretch"


def test_build_dataset_earliest_run_dir_wins(tmp_path: Path) -> None:
    early = tmp_path / "2026-01-01"
    late = tmp_path / "2026-01-05"
    shutil.copytree(RUN_DIR, early)
    shutil.copytree(RUN_DIR, late)
    for run, tag in ((early, "early"), (late, "late")):
        data = json.loads((run / "li_jobs.json").read_text())
        data[0]["title"] = tag
        (run / "li_jobs.json").write_text(json.dumps(data))
    out = tmp_path / "dataset.jsonl"

    code = build_dataset.main(
        [
            "--pair", str(late), str(SHORTLIST),
            "--pair", str(early), str(SHORTLIST),
            "--pipeline", str(PIPELINE),
            "--out", str(out),
        ]
    )
    assert code == 0
    by_id = {str(r["id"]): r for r in read_rows(out)}
    assert by_id["4400000001"]["run_dir"] == str(early.resolve())
    posting = by_id["4400000001"]["posting"]
    assert isinstance(posting, dict) and posting["title"] == "early"


def test_build_dataset_missing_input_returns_error(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = tmp_path / "dataset.jsonl"
    code = build_dataset.main(
        ["--pair", str(tmp_path / "nope"), str(SHORTLIST), "--pipeline", str(PIPELINE), "--out", str(out)]
    )
    assert code == 1
    assert not out.exists()
    assert "nope" in capsys.readouterr().err


def test_baseline_labels(tmp_path: Path) -> None:
    (tmp_path / "li_screened.json").write_text(
        json.dumps(
            [
                {"id": "4400000001", "reasons": []},
                {"id": "4400000002", "reasons": ["title:staff"]},
            ]
        )
    )
    (tmp_path / "li_new_screened.json").write_text(json.dumps([{"id": "4400000077", "reasons": []}]))
    nested = tmp_path / "wide"
    nested.mkdir()
    (nested / "bi_screened.json").write_text(json.dumps([{"id": "bi9000001", "reasons": []}]))

    assert baseline_labels(tmp_path) == {
        "4400000001": "apply",
        "4400000002": "exclude",
        "bi9000001": "apply",
    }


def test_baseline_labels_on_fixture_run() -> None:
    assert baseline_labels(RUN_DIR) == {
        "4400000001": "apply",
        "4400000002": "exclude",
        "4400000005": "exclude",
    }


def test_baseline_labels_names_the_bad_file(tmp_path: Path) -> None:
    (tmp_path / "li_screened.json").write_text("[]")
    (tmp_path / "bi_screened.json").write_text("{not json")
    with pytest.raises(BaselineError, match="bi_screened.json"):
        baseline_labels(tmp_path)


def test_build_dataset_default_out_does_not_depend_on_the_cwd() -> None:
    from evals.screener import run as screener_run

    out = Path(build_dataset.DEFAULT_OUT)
    assert out.is_absolute()
    assert out == screener_run.DATA_DIR / "dataset.jsonl"


def test_pipeline_apply_overrides_shortlist_stretch_and_exclude(tmp_path: Path) -> None:
    # In the shortlist fixture 4400000002 is stretch and 4400000005 is exclude.
    pipeline = tmp_path / "pipeline.md"
    pipeline.write_text(
        "## Active\n\n"
        "| Company | Location / posting ID | Status |\n"
        "|---|---|---|\n"
        "| **Tailspin Toys** | Remote (US); posting 4400000002 | applied |\n"
        "| **Wingtip** | Remote (US); posting 4400000005 | applied |\n"
    )
    out = tmp_path / "dataset.jsonl"
    code = build_dataset.main(
        ["--pair", str(RUN_DIR), str(SHORTLIST), "--pipeline", str(pipeline), "--out", str(out)]
    )
    assert code == 0
    by_id = {str(r["id"]): r for r in read_rows(out)}
    for pid in ("4400000002", "4400000005"):
        assert by_id[pid]["label"] == "apply" and by_id[pid]["source"] == "pipeline"
