"""Build the labeled screener eval set from past sweeps.

Joins the owner's shortlist sections (and applied pipeline rows) to the
harvested postings, one row per posting id. No API calls.
"""

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

from evals.screener.labels import (
    _RANK,
    LABELS,
    excluded_company_entries,
    extract_labels,
    pipeline_applied_ids,
    unmapped_headings,
)

Posting = dict[str, object]

# Anchored on this file like the run modules' DATA_DIR, so the cwd never decides where it lands.
DEFAULT_OUT = str(Path(__file__).resolve().parent.parent / "data" / "screener" / "dataset.jsonl")
DEFAULT_PIPELINE = "~/notes/job-search/pipeline.md"
SKIP_NAME_PARTS = ("screened", "seen", "new_")
_BUILT_IN_ID = re.compile(r"^bi\d+$")


def load_postings(run_dir: Path) -> dict[str, Posting]:
    """Every record of every `*_jobs.json` under run_dir, keyed by id. The first record per id wins."""
    postings: dict[str, Posting] = {}
    for path in sorted(run_dir.rglob("*_jobs.json")):
        if any(part in path.name for part in SKIP_NAME_PARTS):
            continue
        records = json.loads(path.read_text())
        if not isinstance(records, list):
            continue
        for rec in records:
            if isinstance(rec, dict) and "id" in rec:
                postings.setdefault(str(rec["id"]), rec)
    return postings


def _built_in_ids_by_company(postings: dict[str, Posting], company: str) -> list[str]:
    wanted = company.strip().lower()
    return [
        pid
        for pid, rec in postings.items()
        if _BUILT_IN_ID.match(pid) and str(rec.get("company", "")).strip().lower() == wanted
    ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m evals.screener.build_dataset")
    parser.add_argument(
        "--pair",
        nargs=2,
        action="append",
        required=True,
        metavar=("RUN_DIR", "SHORTLIST"),
        help="a sweep run dir and the shortlist note written for it; repeatable",
    )
    parser.add_argument("--pipeline", default=DEFAULT_PIPELINE)
    parser.add_argument("--out", default=DEFAULT_OUT)
    args = parser.parse_args(argv)

    pairs = [(Path(r).expanduser(), Path(s).expanduser()) for r, s in args.pair]
    pipeline_path = Path(args.pipeline).expanduser()
    out_path = Path(args.out).expanduser()

    # Validate and read everything before the first write.
    for run_dir, shortlist in pairs:
        if not run_dir.is_dir():
            print(f"run dir not found: {run_dir}", file=sys.stderr)
            return 1
        if not shortlist.is_file():
            print(f"shortlist not found: {shortlist}", file=sys.stderr)
            return 1
    if not pipeline_path.is_file():
        print(f"pipeline not found: {pipeline_path}", file=sys.stderr)
        return 1

    run_dirs = sorted({run_dir.resolve() for run_dir, _ in pairs}, key=lambda p: p.name)
    try:
        postings_by_run = {run_dir: load_postings(run_dir) for run_dir in run_dirs}
    except json.JSONDecodeError as e:
        print(f"unreadable postings file: {e}", file=sys.stderr)
        return 1

    # Earliest run (by directory name) that holds each id.
    index: dict[str, tuple[Path, Posting]] = {}
    for run_dir in run_dirs:
        for pid, rec in postings_by_run[run_dir].items():
            index.setdefault(pid, (run_dir, rec))

    # Candidate labels, in discovery order. Lower rank wins; the first seen wins a tie.
    winners: dict[str, tuple[str, str, str]] = {}

    def offer(pid: str, label: str, source: str, section: str) -> None:
        current = winners.get(pid)
        if current is None or _RANK[label] < _RANK[current[0]]:
            winners[pid] = (label, source, section)

    for run_dir, shortlist in pairs:
        text = shortlist.read_text()
        run_postings = postings_by_run[run_dir.resolve()]
        found = extract_labels(text)
        for pid, label, section in found:
            offer(pid, label, shortlist.name, section)

        company_matches = 0
        unmatched_names = 0
        for name, section in excluded_company_entries(text):
            matched = _built_in_ids_by_company(run_postings, name)
            if not matched:
                unmatched_names += 1
            for pid in matched:
                company_matches += 1
                offer(pid, "exclude", shortlist.name, section)

        by_label = Counter(label for _, label, _ in found)
        unjoined = Counter(section for pid, _, section in found if pid not in index)
        print(f"pair: {shortlist.name} with {run_dir.resolve()}")
        print(f"  labels found: {len(found)} (" + ", ".join(f"{k} {by_label[k]}" for k in LABELS) + ")")
        print(f"  joined: {len(found) - sum(unjoined.values())}")
        print(f"  unjoined: {sum(unjoined.values())}")
        for section, n in sorted(unjoined.items()):
            print(f"    {section}: {n}")
        print(f"  company-name matches: {company_matches} (excluded names with no Built In posting: {unmatched_names})")
        for heading, n in unmapped_headings(text).items():
            print(f"  unmapped heading with ids: {heading} ({n})")

    pipeline_ids = list(dict.fromkeys(pipeline_applied_ids(pipeline_path.read_text())))
    pipeline_missing = [pid for pid in pipeline_ids if pid not in index]
    for pid in pipeline_ids:
        if pid in index:
            offer(pid, "apply", "pipeline", "Active, Status applied")

    rows: list[dict[str, object]] = []
    for pid, (label, source, section) in winners.items():
        joined = index.get(pid)
        if joined is None:
            continue
        run_dir, posting = joined
        rows.append(
            {
                "id": pid,
                "label": label,
                "source": source,
                "section": section,
                "run_dir": str(run_dir),
                "posting": posting,
            }
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("".join(json.dumps(row) + "\n" for row in rows))

    counts = Counter(str(row["label"]) for row in rows)
    print("totals")
    print(f"  rows written: {len(rows)}")
    for label in LABELS:
        print(f"  {label}: {counts[label]}")
    print(f"  pipeline-sourced rows: {sum(1 for row in rows if row['source'] == 'pipeline')}")
    print(f"  pipeline ids without a posting: {len(pipeline_missing)}")
    print(f"wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
