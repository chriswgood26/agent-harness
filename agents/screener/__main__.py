import argparse
import json
import sys
from pathlib import Path

from agents.screener.agent import DEFAULT_CRITERIA, run_screener, screener_trace
from evals.screener.build_dataset import load_postings
from harness.client import MissingKeyError, build_client
from harness.cost import PRICES, Spend
from harness.loop import SYSTEMIC_ERRORS


def _load_input(posting: str | None, run_dir: str | None) -> dict[str, dict[str, object]]:
    if run_dir is not None:
        postings = load_postings(Path(run_dir).expanduser())
        if not postings:
            raise ValueError(f"no postings found under {run_dir}")
        return {pid: dict(rec) for pid, rec in postings.items()}
    assert posting is not None
    path = Path(posting).expanduser()
    record = json.loads(path.read_text())
    if not isinstance(record, dict):
        raise ValueError(f"{path} must hold one posting object")
    return {str(record.get("id", path.stem)): record}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m agents.screener")
    parser.add_argument("posting", nargs="?", help="a JSON file holding one posting object")
    parser.add_argument("--run-dir", help="a sweep run folder; screens every posting in it")
    parser.add_argument("--vault", default="~/notes/job-search")
    parser.add_argument("--criteria", default=DEFAULT_CRITERIA)
    parser.add_argument("--model", default="claude-opus-5-5", choices=sorted(PRICES))
    parser.add_argument("--effort", default="medium", choices=["low", "medium", "high", "max"])
    args = parser.parse_args(argv)
    if (args.posting is None) == (args.run_dir is None):
        parser.error("give exactly one of a posting file or --run-dir")

    try:
        client = build_client()
    except MissingKeyError as e:
        print(e, file=sys.stderr)
        return 1

    try:
        postings = _load_input(args.posting, args.run_dir)
    except (OSError, ValueError) as e:  # json.JSONDecodeError is a ValueError
        print(f"cannot load postings: {e}", file=sys.stderr)
        return 1

    criteria = Path(args.criteria).expanduser()
    if not criteria.is_file():
        print(f"criteria file not found: {criteria}", file=sys.stderr)
        return 1
    vault = Path(args.vault).expanduser()
    if not vault.is_dir():
        print(f"vault not found: {vault}", file=sys.stderr)
        return 1

    spend = Spend()
    all_submitted = True
    try:
        for pid, posting in postings.items():
            who = f"{pid}  {posting.get('company', '')} | {posting.get('title', '')}"
            try:
                result = run_screener(
                    client,
                    posting=posting,
                    vault=vault,
                    criteria_path=criteria,
                    model=args.model,
                    effort=args.effort,
                    trace=screener_trace(pid),
                )
            except SYSTEMIC_ERRORS:
                raise
            except Exception as e:  # one API error must not lose the rest of the batch
                all_submitted = False
                print(f"error  {who}  {type(e).__name__}: {e}")
                continue
            spend.merge(result.spend)
            if result.status == "submitted" and result.result is not None:
                print(f"{result.result['label']}  {who}  {result.result['reason']}")
            else:
                all_submitted = False
                detail = f"  {result.final_text}" if result.status == "error" else ""
                print(f"{result.status}  {who}{detail}")
    except SYSTEMIC_ERRORS as e:
        print(f"stopped: {type(e).__name__}: {e}", file=sys.stderr)
        print(f"spend: {spend.summary(args.model)}")
        return 1
    print(f"spend: {spend.summary(args.model)}")
    return 0 if all_submitted else 1


if __name__ == "__main__":
    raise SystemExit(main())
