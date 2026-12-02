import argparse
import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import cast

from agents.screener.agent import DEFAULT_CRITERIA, run_screener, screener_trace
from evals.screener.baseline import BaselineError, baseline_labels
from evals.screener.labels import LABELS
from evals.screener.metrics import format_report
from evals.screener.vault_snapshot import SnapshotError, build_snapshot, describe_snapshot
from harness.client import MissingKeyError, build_client
from harness.cost import PRICES, Spend
from harness.loop import SYSTEMIC_ERRORS

Row = dict[str, object]

_EVALS_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = _EVALS_DIR / "data" / "screener"
STRING_KEYS = ("id", "label", "run_dir")
SPLITS = ("dev", "test")


def split_of(posting_id: str) -> str:
    """dev or test, fixed by a hash of the id, so a row never changes side when the dataset grows.

    Prompt and harness changes are judged on dev. Test is read only to report a number.
    """
    return SPLITS[hashlib.sha256(posting_id.encode()).digest()[0] % 2]


def sample_rows(rows: list[Row], limit: int | None) -> list[Row]:
    """Up to `limit` rows, taken round-robin over LABELS in dataset order. None returns all rows."""
    if limit is None:
        return rows
    queues = {label: [r for r in rows if r["label"] == label] for label in LABELS}
    picked: list[Row] = []
    depth = 0
    while len(picked) < limit and any(depth < len(q) for q in queues.values()):
        for label in LABELS:
            if depth < len(queues[label]) and len(picked) < limit:
                picked.append(queues[label][depth])
        depth += 1
    return picked


def load_dataset(path: Path) -> list[Row]:
    """Parse the JSONL dataset; a bad row raises ValueError naming its line."""
    rows: list[Row] = []
    for n, line in enumerate(path.read_text().splitlines(), start=1):
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row, dict):
            raise ValueError(f"{path}:{n} is not a JSON object")
        for key in STRING_KEYS:
            if not isinstance(row.get(key), str):
                raise ValueError(f"{path}:{n} needs a string {key}")
        if not isinstance(row.get("posting"), dict):
            raise ValueError(f"{path}:{n} needs a posting object")
        if row["label"] not in LABELS:
            raise ValueError(f"{path}:{n} has unknown label {row['label']!r}")
        rows.append(row)
    return rows


def _run_date(row: Row) -> str:
    return Path(str(row["run_dir"])).name


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m evals.screener.run")
    parser.add_argument("--dataset", default=str(DATA_DIR / "dataset.jsonl"))
    parser.add_argument("--limit", type=int, help="stratified over labels, not a head slice")
    parser.add_argument("--split", default="all", choices=["all", *SPLITS], help="run one side of the fixed dev/test split")
    parser.add_argument("--model", default="claude-opus-5-5", choices=sorted(PRICES))
    parser.add_argument("--effort", default="medium", choices=["low", "medium", "high", "max"])
    parser.add_argument("--vault", help="one vault for every row (default: a snapshot per run date)")
    parser.add_argument("--notes-repo", default="~/notes", help="git repo the snapshots come from")
    parser.add_argument("--criteria", default=DEFAULT_CRITERIA)
    args = parser.parse_args(argv)
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be at least 1")

    # Nothing is built, sampled, or written before the client exists.
    try:
        client = build_client()
    except MissingKeyError as e:
        print(e, file=sys.stderr)
        return 1

    dataset_path = Path(args.dataset).expanduser()
    criteria = Path(args.criteria).expanduser()
    for label, path in (("dataset", dataset_path), ("criteria file", criteria)):
        if not path.is_file():
            print(f"{label} not found: {path}", file=sys.stderr)
            return 1
    fixed_vault = Path(args.vault).expanduser() if args.vault else None
    if fixed_vault is not None and not fixed_vault.is_dir():
        print(f"vault not found: {fixed_vault}", file=sys.stderr)
        return 1

    # Everything that can fail cheaply runs before the first paid call.
    try:
        loaded = load_dataset(dataset_path)
        if args.split != "all":
            loaded = [r for r in loaded if split_of(str(r["id"])) == args.split]
        rows = sample_rows(loaded, args.limit)
        baselines = {
            run_dir: baseline_labels(Path(run_dir))
            for run_dir in dict.fromkeys(str(r["run_dir"]) for r in rows)
        }
        vaults: dict[str, Path] = {}
        if fixed_vault is None:
            notes_repo = Path(args.notes_repo).expanduser()
            for run_date in dict.fromkeys(_run_date(r) for r in rows):
                vaults[run_date] = build_snapshot(notes_repo, run_date, DATA_DIR)
                print(f"vault-{run_date}: {describe_snapshot(vaults[run_date])}")
        else:
            print(f"vault: {fixed_vault} (fixed)")
    except (OSError, ValueError, BaselineError, SnapshotError) as e:  # JSONDecodeError is a ValueError
        print(f"cannot prepare the run: {e}", file=sys.stderr)
        return 1
    if not rows:
        print("no rows to run", file=sys.stderr)
        return 1

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    results_path = DATA_DIR / f"results-{datetime.now().strftime('%Y%m%d-%H%M%S')}.jsonl"
    results: list[Row] = []
    spend = Spend()
    try:
        with results_path.open("w") as out:
            for row in rows:
                line: Row = {
                    "id": row["id"],
                    "expected": row["label"],
                    "split": split_of(str(row["id"])),
                    "model": args.model,
                    "effort": args.effort,
                }
                try:
                    result = run_screener(
                        client,
                        posting=cast(dict[str, object], row["posting"]),
                        vault=fixed_vault if fixed_vault is not None else vaults[_run_date(row)],
                        criteria_path=criteria,
                        model=args.model,
                        effort=args.effort,
                        trace=screener_trace(str(row["id"])),
                    )
                    spend.merge(result.spend)
                    verdict = result.result if result.status == "submitted" else None
                    line.update(
                        status=result.status,
                        actual=verdict["label"] if verdict else None,
                        reason=verdict["reason"] if verdict else None,
                        flags=verdict["flags"] if verdict else None,
                        iterations=result.iterations,
                        dollars=result.spend.dollars(args.model),
                    )
                    if result.status == "error":
                        line["error"] = result.final_text
                except SYSTEMIC_ERRORS:
                    raise
                except Exception as e:  # one bad row must not lose the rest of the run
                    line.update(
                        status="error",
                        error=f"{type(e).__name__}: {e}",
                        actual=None,
                        reason=None,
                        flags=None,
                        iterations=0,
                        dollars=0.0,
                    )
                results.append(line)
                out.write(json.dumps(line) + "\n")
                out.flush()
                print(f"{line['id']}: {line['status']}, expected {line['expected']}, got {line['actual']}")
                if "error" in line:
                    print(f"  error: {line['error']}")
    except SYSTEMIC_ERRORS as e:
        print(f"stopped: {type(e).__name__}: {e}", file=sys.stderr)
        print(f"spend: {spend.summary(args.model)}")
        print(f"results: {results_path}")
        return 1

    postings = {str(r["id"]): r for r in rows}
    verdicts = [r for r in results if r["actual"] is not None]
    print(f"no verdict: {len(results) - len(verdicts)} of {len(results)}")

    baseline_for = {str(r["id"]): baselines[str(r["run_dir"])].get(str(r["id"])) for r in rows}
    compared = [r for r in verdicts if baseline_for[str(r["id"])] is not None]
    print(f"no baseline label: {len(verdicts) - len(compared)}")
    # The head-to-head uses the ids both sides labeled; the agent's own number uses every verdict.
    print()
    print(format_report("agent vs labels (all verdicts)", [(str(r["expected"]), str(r["actual"])) for r in verdicts]))
    print()
    print(
        format_report(
            "agent vs labels (ids with a baseline label)",
            [(str(r["expected"]), str(r["actual"])) for r in compared],
        )
    )
    print()
    print(
        format_report(
            "regex baseline vs labels (ids with a baseline label)",
            [(str(r["expected"]), str(baseline_for[str(r["id"])])) for r in compared],
        )
    )

    if args.split == "all":
        # One run, both sides: the same reports again, each over one side of the split.
        for side in SPLITS:
            side_verdicts = [r for r in verdicts if r["split"] == side]
            side_compared = [r for r in compared if r["split"] == side]
            print()
            print(format_report(f"{side}: agent vs labels (all verdicts)", [(str(r["expected"]), str(r["actual"])) for r in side_verdicts]))
            print()
            print(
                format_report(
                    f"{side}: regex baseline vs labels (ids with a baseline label)",
                    [(str(r["expected"]), str(baseline_for[str(r["id"])])) for r in side_compared],
                )
            )

    print()
    print("disagreements (agent vs dataset label):")
    for r in verdicts:
        if r["expected"] != r["actual"]:
            posting = cast(dict[str, object], postings[str(r["id"])]["posting"])
            print(
                f"{r['id']}  [{r['split']}]  {r['expected']} -> {r['actual']}  "
                f"{posting.get('company', '')} | {posting.get('title', '')}  {r['reason']}"
            )

    print()
    print(f"spend: {spend.summary(args.model)}")
    print(f"results: {results_path}")
    return 0 if verdicts else 1


if __name__ == "__main__":
    raise SystemExit(main())
