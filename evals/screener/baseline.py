"""The existing regex screen's verdicts, as the baseline the LLM screener must beat."""

import json
from pathlib import Path


class BaselineError(ValueError):
    """A `*_screened.json` file could not be read as JSON."""


def baseline_labels(run_dir: Path) -> dict[str, str]:
    """`apply` when a posting has no screen reasons, else `exclude`.

    Reads every `*_screened.json` under run_dir (recursively, in path order),
    skipping files with `new_` in the name. The first verdict seen for an id wins.
    A file that is not valid JSON raises BaselineError naming it.
    """
    labels: dict[str, str] = {}
    for path in sorted(run_dir.rglob("*_screened.json")):
        if "new_" in path.name:
            continue
        try:
            records = json.loads(path.read_text())
        except (json.JSONDecodeError, UnicodeDecodeError) as e:
            raise BaselineError(f"{path} is not valid JSON: {e}") from e
        if not isinstance(records, list):
            continue
        for rec in records:
            if not isinstance(rec, dict) or "id" not in rec:
                continue
            reasons = rec.get("reasons")
            if not isinstance(reasons, list):
                continue
            labels.setdefault(str(rec["id"]), "apply" if not reasons else "exclude")
    return labels
