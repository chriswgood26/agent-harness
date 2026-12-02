import argparse
import json
import sys
from pathlib import Path

from agents.scorecard.agent import parse_monday, run_scorecard
from agents.scorecard.schema import render_row
from harness.client import MissingKeyError, build_client
from harness.cost import PRICES
from harness.trace import Trace


def _monday(value: str) -> str:
    try:
        parse_monday(value)
    except ValueError as e:
        raise argparse.ArgumentTypeError(str(e)) from None
    return value


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m agents.scorecard")
    parser.add_argument("--week", required=True, type=_monday, help="Monday of the week, YYYY-MM-DD")
    parser.add_argument("--vault", default="~/notes/job-search")
    parser.add_argument("--model", default="claude-opus-5-5", choices=sorted(PRICES))
    parser.add_argument("--effort", default="medium", choices=["low", "medium", "high", "max"])
    args = parser.parse_args(argv)

    vault = Path(args.vault).expanduser()
    missing = [name for name in ("pipeline.md", "log.md") if not (vault / name).is_file()]
    if not vault.is_dir() or missing:
        detail = "is not a directory" if not vault.is_dir() else f"is missing {', '.join(missing)}"
        print(f"--vault {vault} {detail}", file=sys.stderr)
        return 1

    try:
        client = build_client()
    except MissingKeyError as e:
        print(e, file=sys.stderr)
        return 1

    trace = Trace.new("scorecard")
    print(f"trace: {trace.path}")
    result = run_scorecard(
        client,
        week_of=args.week,
        vault=vault,
        model=args.model,
        effort=args.effort,
        trace=trace,
    )
    if result.status != "submitted" or result.result is None:
        print(f"status: {result.status}")
        print(result.final_text)
        print(result.spend.summary(args.model))
        return 1
    print(json.dumps(result.result, indent=2))
    print(render_row(result.result))
    print(result.spend.summary(args.model))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
