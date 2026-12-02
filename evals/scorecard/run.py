import argparse
import json
import shutil
import sys
import tempfile
from collections.abc import Mapping
from datetime import datetime
from pathlib import Path

import anthropic

from agents.scorecard.agent import parse_monday, run_scorecard
from agents.scorecard.schema import COUNT_FIELDS
from harness.client import FakeClient, MissingKeyError, build_client
from harness.cost import PRICES, Spend
from harness.loop import SYSTEMIC_ERRORS, AgentResult
from harness.trace import Trace

_EVALS_DIR = Path(__file__).resolve().parent.parent
SYNTHETIC_DIR = _EVALS_DIR / "scorecard" / "cases"
DATA_DIR = _EVALS_DIR / "data" / "scorecard"


def _same(expected: object, actual: object) -> bool:
    # bool is an int subclass, so 0 == False; require the types to agree.
    return type(expected) is type(actual) and expected == actual


def score(expected: Mapping[str, object], actual: Mapping[str, object] | None) -> dict[str, bool]:
    """Per-field correctness over COUNT_FIELDS. A missing submission scores all False."""
    if actual is None:
        return {name: False for name in COUNT_FIELDS}
    return {
        name: name in expected and name in actual and _same(expected[name], actual[name])
        for name in COUNT_FIELDS
    }


def discover_cases() -> list[Path]:
    found: list[Path] = []
    for root in (SYNTHETIC_DIR, DATA_DIR):
        if root.is_dir():
            found.extend(sorted(p for p in root.iterdir() if p.is_dir()))
    return found


CASE_FILES = ("pipeline.md", "log.md", "expected.json")
VAULT_FILES = ("pipeline.md", "log.md")


def validate_case(case_dir: Path) -> list[str]:
    """Problems that would make a case unrunnable or unscorable; empty when the case is fine."""
    problems = [f"{case_dir}: missing {name}" for name in CASE_FILES if not (case_dir / name).is_file()]
    if problems:
        return problems
    try:
        expected = json.loads((case_dir / "expected.json").read_text())
    except json.JSONDecodeError as e:
        return [f"{case_dir}: expected.json is not valid JSON ({e})"]
    if not isinstance(expected, dict):
        return [f"{case_dir}: expected.json must be a JSON object"]
    problems = [
        f"{case_dir}: expected.json missing {key}"
        for key in ("week_of", *COUNT_FIELDS)
        if key not in expected
    ]
    if "week_of" in expected:
        try:
            parse_monday(str(expected["week_of"]))
        except ValueError as e:
            problems.append(f"{case_dir}: expected.json week_of: {e}")
    return problems


def _run_case(
    client: anthropic.Anthropic | FakeClient, case_dir: Path, expected: Mapping[str, object], model: str, effort: str
) -> AgentResult:
    # The agent only ever sees pipeline.md and log.md: expected.json must stay out of its sandbox.
    with tempfile.TemporaryDirectory() as tmp:
        vault = Path(tmp)
        for name in VAULT_FILES:
            shutil.copyfile(case_dir / name, vault / name)
        return run_scorecard(
            client,
            week_of=str(expected["week_of"]),
            vault=vault,
            model=model,
            effort=effort,
            trace=Trace.new(f"scorecard-{case_dir.name}"),
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m evals.scorecard.run")
    parser.add_argument("--cases", nargs="+", type=Path, help="case directories (default: all)")
    parser.add_argument("--model", default="claude-opus-5-5", choices=sorted(PRICES))
    parser.add_argument("--effort", default="medium", choices=["low", "medium", "high", "max"])
    args = parser.parse_args(argv)

    try:
        client = build_client()
    except MissingKeyError as e:
        print(e, file=sys.stderr)
        return 1

    cases: list[Path] = args.cases if args.cases else discover_cases()
    if not cases:
        print("no cases found", file=sys.stderr)
        return 1
    problems = [p for case_dir in cases for p in validate_case(case_dir)]
    if problems:
        for problem in problems:
            print(problem, file=sys.stderr)
        return 1

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    results_path = DATA_DIR / f"results-{datetime.now().strftime('%Y%m%d-%H%M%S')}.jsonl"
    correct_total = 0
    submitted = 0
    spend = Spend()
    try:
        with results_path.open("w") as out:
            for case_dir in cases:
                expected = json.loads((case_dir / "expected.json").read_text())
                line: dict[str, object] = {
                    "case": case_dir.name,
                    "model": args.model,
                    "effort": args.effort,
                    "expected": expected,
                }
                try:
                    result = _run_case(client, case_dir, expected, args.model, args.effort)
                    spend.merge(result.spend)
                    scored = score(expected, result.result)
                    line.update(
                        status=result.status,
                        score=scored,
                        actual=result.result,
                        iterations=result.iterations,
                        dollars=result.spend.dollars(args.model),
                    )
                    if result.status == "error":
                        line["error"] = result.final_text
                    if result.status == "submitted":
                        submitted += 1
                except SYSTEMIC_ERRORS:
                    raise
                except Exception as e:  # one bad case must not lose the rest of the run
                    scored = score(expected, None)
                    line.update(
                        status="error",
                        error=f"{type(e).__name__}: {e}",
                        score=scored,
                        actual=None,
                        iterations=0,
                        dollars=0.0,
                    )
                n_correct = sum(scored.values())
                wrong = [name for name, ok in scored.items() if not ok]
                correct_total += n_correct
                print(
                    f"{case_dir.name}: {line['status']}, {n_correct}/{len(COUNT_FIELDS)} correct, "
                    f"wrong: {', '.join(wrong) if wrong else 'none'}"
                )
                if "error" in line:
                    print(f"  error: {line['error']}")
                out.write(json.dumps(line) + "\n")
                out.flush()
    except SYSTEMIC_ERRORS as e:
        print(f"stopped: {type(e).__name__}: {e}", file=sys.stderr)
        print(f"spend: {spend.summary(args.model)}")
        print(f"results: {results_path}")
        return 1

    possible = len(COUNT_FIELDS) * len(cases)
    print(f"total: {correct_total}/{possible} ({correct_total / possible:.0%})")
    print(f"spend: {spend.summary(args.model)}")
    print(f"results: {results_path}")
    return 0 if submitted else 1


if __name__ == "__main__":
    raise SystemExit(main())
