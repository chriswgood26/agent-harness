import argparse
import json
import sys
from pathlib import Path

from agents.scorecard.agent import parse_monday
from agents.scorecard.schema import COUNT_FIELDS
from evals.scorecard.run import DATA_DIR
from evals.scorecard.strip import redact_log_lines, strip_log_scorecard, strip_scorecard_rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m evals.scorecard.build_real_case")
    parser.add_argument("--week", required=True, help="Monday of the week, YYYY-MM-DD")
    parser.add_argument("--vault", default="~/notes/job-search")
    parser.add_argument("--expected", required=True, help="the answer row as a JSON string")
    args = parser.parse_args(argv)

    # Validate and read everything before the first write.
    try:
        parse_monday(args.week)
    except ValueError as e:
        print(f"--week: {e}", file=sys.stderr)
        return 1
    try:
        expected = json.loads(args.expected)
    except json.JSONDecodeError as e:
        print(f"--expected is not valid JSON: {e}", file=sys.stderr)
        return 1
    if not isinstance(expected, dict) or expected.get("week_of") != args.week:
        print(f"--expected must be an object whose week_of is {args.week}", file=sys.stderr)
        return 1
    missing = [name for name in COUNT_FIELDS if name not in expected]
    if missing:
        print(f"--expected is missing: {', '.join(missing)}", file=sys.stderr)
        return 1

    vault = Path(args.vault).expanduser()
    try:
        pipeline_text = (vault / "pipeline.md").read_text()
        log_text = (vault / "log.md").read_text()
    except OSError as e:
        print(f"cannot read the vault {vault}: {e.strerror or e} ({e.filename})", file=sys.stderr)
        return 1

    stripped, removed = strip_scorecard_rows(pipeline_text)
    redacted_log, log_removed = strip_log_scorecard(log_text)

    out_dir = DATA_DIR / args.week
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "pipeline.md").write_text(stripped)
    (out_dir / "log.md").write_text(redacted_log)
    (out_dir / "expected.json").write_text(json.dumps(expected, indent=2) + "\n")

    print(f"rows removed: {removed}")
    print(f"log lines removed: {log_removed}")
    for line in redact_log_lines(log_text)[1]:
        print(f"removed: {line.rstrip()}")
    if removed == 0:
        print("WARNING: no Scorecard section (or no data rows) found; the answer may leak")
    print(f"wrote {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
