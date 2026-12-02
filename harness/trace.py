import json
from datetime import datetime, timezone
from pathlib import Path

from pydantic import BaseModel


def _default(value: object) -> object:
    if isinstance(value, BaseModel):
        return value.model_dump()
    raise TypeError(f"not JSON serializable: {type(value).__name__}")


class Trace:
    def __init__(self, path: Path) -> None:
        self.path = path

    def write(self, kind: str, **fields: object) -> None:
        record = {"ts": datetime.now(timezone.utc).isoformat(), "kind": kind, **fields}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a") as f:
            f.write(json.dumps(record, default=_default) + "\n")

    @classmethod
    def new(cls, agent: str, root: Path = Path("traces")) -> "Trace":
        # UTC with microseconds: two runs in the same second must not share a file.
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%f")
        return cls(root / f"{agent}-{stamp}.jsonl")
