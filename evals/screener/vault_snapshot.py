"""A point-in-time copy of the job-search vault, so an eval row only sees what existed at its sweep.

Read-only against the notes repo: `git log`, `git ls-tree`, and `git show` only.
"""

import os
import re
import shutil
import subprocess
from pathlib import Path

PIPELINE = "job-search/pipeline.md"
COMPANIES = "job-search/companies/"
MARKER = ".source"
_RUN_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


class SnapshotError(Exception):
    """The notes repo has nothing to snapshot for the requested date, or git failed."""


def _git(notes_repo: Path, *args: str) -> bytes:
    done = subprocess.run(
        ["git", "-C", str(notes_repo), *args], capture_output=True, check=False
    )
    if done.returncode != 0:
        raise SnapshotError(
            f"git {args[0]} failed in {notes_repo}: {done.stderr.decode(errors='replace').strip()}"
        )
    return done.stdout


def _check_date(run_date: str) -> None:
    if not _RUN_DATE.match(run_date):
        raise ValueError(f"run date must look like YYYY-MM-DD, got {run_date!r}")


def snapshot_commit(notes_repo: Path, run_date: str) -> str:
    """The last commit before `<run_date>T00:00` that touched job-search; '' when there is none."""
    _check_date(run_date)
    out = _git(
        notes_repo, "log", "-1", "--format=%H", f"--before={run_date}T00:00", "--", "job-search"
    )
    return out.decode().strip()


def commit_date(notes_repo: Path, sha: str) -> str:
    """The commit's date as 'YYYY-MM-DD HH:MM', in the committer's own timezone."""
    return _git(notes_repo, "log", "-1", "--format=%ci", sha).decode().strip()[:16]


def _marker_sha(snapshot: Path) -> str:
    """The source SHA recorded in a snapshot dir; '' when the marker is missing."""
    try:
        return (snapshot / MARKER).read_text().splitlines()[0].strip()
    except (OSError, IndexError):
        return ""


def describe_snapshot(snapshot: Path) -> str:
    """'<sha first 8> @ <commit date>' from the snapshot's marker, or 'unknown source'."""
    try:
        sha, date = (snapshot / MARKER).read_text().splitlines()[:2]
    except (OSError, ValueError):
        return "unknown source"
    return f"{sha.strip()[:8]} @ {date.strip()}"


def _export(notes_repo: Path, sha: str, dest: Path) -> None:
    listing = _git(notes_repo, "ls-tree", "-r", "-z", "--name-only", sha, "--", "job-search")
    paths = [p.decode() for p in listing.split(b"\0") if p]
    (dest / "companies").mkdir(parents=True)
    if PIPELINE in paths:
        (dest / "pipeline.md").write_bytes(_git(notes_repo, "show", f"{sha}:{PIPELINE}"))
    for path in paths:
        name = path.removeprefix(COMPANIES)
        if path.startswith(COMPANIES) and name.endswith(".md") and "/" not in name:
            (dest / "companies" / name).write_bytes(_git(notes_repo, "show", f"{sha}:{path}"))


def build_snapshot(notes_repo: Path, run_date: str, out_root: Path) -> Path:
    """Export pipeline.md and companies/*.md as of the run date into out_root/vault-<run_date>.

    The source SHA and its commit date go in a marker file. An existing snapshot dir is reused
    only when its marker names the SHA that resolves now for this repo and date; otherwise it is
    rebuilt. The export goes to a temporary sibling and is renamed into place, so an interrupted
    build is never mistaken for a finished one.
    """
    _check_date(run_date)
    sha = snapshot_commit(notes_repo, run_date)
    if not sha:
        raise SnapshotError(f"no commit before {run_date} touches job-search in {notes_repo}")
    final = out_root / f"vault-{run_date}"
    if final.is_dir() and _marker_sha(final) == sha:
        return final
    out_root.mkdir(parents=True, exist_ok=True)
    scratch = out_root / f".vault-{run_date}.tmp"
    shutil.rmtree(scratch, ignore_errors=True)
    scratch.mkdir()
    try:
        _export(notes_repo, sha, scratch)
        (scratch / MARKER).write_text(f"{sha}\n{commit_date(notes_repo, sha)}\n")
        shutil.rmtree(final, ignore_errors=True)
        os.replace(scratch, final)
    except BaseException:
        shutil.rmtree(scratch, ignore_errors=True)
        raise
    return final
