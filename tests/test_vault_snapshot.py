import os
import subprocess
from pathlib import Path
from typing import NamedTuple

import pytest

from evals.screener.vault_snapshot import (
    MARKER,
    SnapshotError,
    build_snapshot,
    describe_snapshot,
    snapshot_commit,
)

BEFORE = "2026-10-28T12:00:00 +0000"
AFTER = "2026-11-01T12:00:00 +0000"


def _git(repo: Path, *args: str, when: str = BEFORE) -> str:
    env = {
        **os.environ,
        "GIT_AUTHOR_NAME": "t",
        "GIT_AUTHOR_EMAIL": "t@example.com",
        "GIT_COMMITTER_NAME": "t",
        "GIT_COMMITTER_EMAIL": "t@example.com",
        "GIT_AUTHOR_DATE": when,
        "GIT_COMMITTER_DATE": when,
    }
    done = subprocess.run(
        ["git", "-C", str(repo), *args], env=env, check=True, capture_output=True, text=True
    )
    return done.stdout.strip()


def _write(repo: Path, rel: str, text: str) -> None:
    path = repo / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def _commit(repo: Path, message: str, when: str) -> str:
    _git(repo, "add", "-A", when=when)
    _git(repo, "commit", "-m", message, when=when)
    return _git(repo, "rev-parse", "HEAD", when=when)


class Notes(NamedTuple):
    path: Path
    early_sha: str


@pytest.fixture
def notes(tmp_path: Path) -> Notes:
    repo = tmp_path / "notes"
    repo.mkdir()
    _git(repo, "init", "-q")
    _write(repo, "job-search/pipeline.md", "| Acme | applied |\n")
    _write(repo, "job-search/companies/Acme.md", "old acme note\n")
    _write(repo, "job-search/companies/nested/Deep.md", "nested\n")
    _write(repo, "elsewhere/other.md", "not job search\n")
    early_sha = _commit(repo, "early", BEFORE)
    _write(repo, "job-search/pipeline.md", "| Acme | applied |\n| Beta | applied |\n")
    _write(repo, "job-search/companies/Beta.md", "late beta note\n")
    _commit(repo, "late", AFTER)
    return Notes(repo, early_sha)


@pytest.fixture
def notes_repo(notes: Notes) -> Path:
    return notes.path


def test_snapshot_commit_is_last_commit_before_run_date(notes: Notes) -> None:
    assert snapshot_commit(notes.path, "2026-10-30") == notes.early_sha


def test_same_day_commit_after_midnight_is_not_selected(notes: Notes) -> None:
    # No UTC offset on purpose: git reads `--before` in local time, so the dates must be local too.
    _write(notes.path, "job-search/pipeline.md", "| Acme | applied |\n| Same | applied |\n")
    _commit(notes.path, "same day", "2026-10-30T00:30:00")
    assert snapshot_commit(notes.path, "2026-10-30") == notes.early_sha
    # The last minute of the day before is still in.
    _write(notes.path, "job-search/pipeline.md", "| Acme | applied |\n| Eve | applied |\n")
    eve = _commit(notes.path, "eve", "2026-10-29T23:30:00")
    assert snapshot_commit(notes.path, "2026-10-30") == eve


def test_build_snapshot_exports_the_earlier_commit(notes_repo: Path, tmp_path: Path) -> None:
    out = build_snapshot(notes_repo, "2026-10-30", tmp_path / "out")
    assert out == tmp_path / "out" / "vault-2026-10-30"
    assert (out / "pipeline.md").read_text() == "| Acme | applied |\n"
    assert (out / "companies" / "Acme.md").read_text() == "old acme note\n"
    assert not (out / "companies" / "Beta.md").exists()
    assert not (out / "companies" / "nested").exists()
    assert sorted(p.name for p in out.iterdir()) == [MARKER, "companies", "pipeline.md"]


def test_snapshot_records_and_describes_its_source(notes: Notes, tmp_path: Path) -> None:
    out = build_snapshot(notes.path, "2026-10-30", tmp_path / "out")
    assert (out / MARKER).read_text().splitlines()[0] == notes.early_sha
    assert describe_snapshot(out) == f"{notes.early_sha[:8]} @ 2026-10-28 12:00"
    assert describe_snapshot(tmp_path) == "unknown source"


def test_build_snapshot_without_companies_dir_gives_empty_one(tmp_path: Path) -> None:
    repo = tmp_path / "notes"
    repo.mkdir()
    _git(repo, "init", "-q")
    _write(repo, "job-search/pipeline.md", "only pipeline\n")
    _commit(repo, "early", BEFORE)
    out = build_snapshot(repo, "2026-10-30", tmp_path / "out")
    assert (out / "pipeline.md").read_text() == "only pipeline\n"
    assert (out / "companies").is_dir()
    assert list((out / "companies").iterdir()) == []


def test_build_snapshot_reuses_existing_dir(notes_repo: Path, tmp_path: Path) -> None:
    out = build_snapshot(notes_repo, "2026-10-30", tmp_path / "out")
    (out / "pipeline.md").write_text("edited\n")
    again = build_snapshot(notes_repo, "2026-10-30", tmp_path / "out")
    assert again == out
    assert (again / "pipeline.md").read_text() == "edited\n"


def test_reuse_is_rebuilt_when_the_source_commit_changed(notes: Notes, tmp_path: Path) -> None:
    out = build_snapshot(notes.path, "2026-10-30", tmp_path / "out")
    assert (out / "pipeline.md").read_text() == "| Acme | applied |\n"
    # A new commit lands between the old snapshot commit and the run date.
    _write(notes.path, "job-search/pipeline.md", "| Acme | applied |\n| Mid | applied |\n")
    mid = _commit(notes.path, "mid", "2026-10-29T12:00:00 +0000")
    again = build_snapshot(notes.path, "2026-10-30", tmp_path / "out")
    assert again == out
    assert (again / "pipeline.md").read_text() == "| Acme | applied |\n| Mid | applied |\n"
    assert (again / MARKER).read_text().splitlines()[0] == mid
    assert not any(p.name.endswith(".tmp") for p in (tmp_path / "out").iterdir())


def test_reuse_is_rebuilt_when_the_marker_is_missing(notes: Notes, tmp_path: Path) -> None:
    out = build_snapshot(notes.path, "2026-10-30", tmp_path / "out")
    (out / MARKER).unlink()
    (out / "pipeline.md").write_text("tampered\n")
    again = build_snapshot(notes.path, "2026-10-30", tmp_path / "out")
    assert (again / "pipeline.md").read_text() == "| Acme | applied |\n"
    assert (again / MARKER).is_file()


def test_build_snapshot_never_writes_to_the_notes_repo(notes_repo: Path, tmp_path: Path) -> None:
    head = _git(notes_repo, "rev-parse", "HEAD")
    build_snapshot(notes_repo, "2026-10-30", tmp_path / "out")
    assert _git(notes_repo, "rev-parse", "HEAD") == head
    assert _git(notes_repo, "status", "--porcelain") == ""


def test_no_commit_before_run_date_raises(notes_repo: Path, tmp_path: Path) -> None:
    with pytest.raises(SnapshotError):
        build_snapshot(notes_repo, "2020-01-01", tmp_path / "out")
    assert not (tmp_path / "out" / "vault-2020-01-01").exists()


def test_run_date_must_be_a_plain_date(notes_repo: Path, tmp_path: Path) -> None:
    for bad in ("../x", "--all", "2026-10", "latest"):
        with pytest.raises(ValueError):
            build_snapshot(notes_repo, bad, tmp_path / "out")
