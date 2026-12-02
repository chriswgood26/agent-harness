"""Turn the owner's shortlist notes and pipeline into screener labels.

Posting ids use the same form as the `id` field in the harvested `*_jobs.json`
files: LinkedIn is the bare digits, Built In is `bi{digits}`, Indeed is `in{jk}`.
"""

import re
from collections.abc import Iterator

LABELS = ("apply", "stretch", "exclude")
_RANK = {label: i for i, label in enumerate(LABELS)}

_HEADING = re.compile(r"^#{1,6}\s+(.*?)\s*$")
_LINKEDIN = re.compile(r"linkedin\.com/jobs/view/(\d+)")
_BUILTIN = re.compile(r"builtin\.com/job/[^/\s)]+/(\d+)")
_INDEED = re.compile(r"jk=([0-9a-f]{16})")
_BARE_LINKEDIN = re.compile(r"(?<![0-9A-Za-z])\d{10}(?![0-9A-Za-z])")
_PIPELINE_LINKEDIN = re.compile(r"posting (\d{10})")
_PIPELINE_INDEED = re.compile(r"jk ([0-9a-f]{16})")
_PAREN = re.compile(r"\([^()]*\)")
_BULLET = re.compile(r"^[-*]\s+")
_NAME_SPLIT = re.compile(r",|\.(?=\s|$)")


def section_label(heading: str) -> str | None:
    h = heading.lower()
    if "tier 1" in h or "tier 2" in h or "fits" in h:
        return "apply"
    if "stretch" in h or "held back" in h:
        return "stretch"
    if "excluded" in h:
        return "exclude"
    return None


def _line_ids(line: str) -> list[str]:
    ids = list(_LINKEDIN.findall(line))
    ids += [f"bi{m}" for m in _BUILTIN.findall(line)]
    ids += [f"in{m}" for m in _INDEED.findall(line)]
    return ids


def _sections(text: str) -> Iterator[tuple[str, str | None, str]]:
    """Yield (heading, label, line) for every non-heading line. Text before the first heading has heading ''."""
    heading = ""
    for line in text.splitlines():
        m = _HEADING.match(line)
        if m:
            heading = m.group(1)
            continue
        yield heading, section_label(heading), line


def extract_labels(shortlist_text: str) -> list[tuple[str, str, str]]:
    """Return (posting_id, label, section) once per id. Precedence apply > stretch > exclude."""
    best: dict[str, tuple[str, str]] = {}
    for heading, label, line in _sections(shortlist_text):
        if label is None:
            continue
        ids = _line_ids(line)
        if label == "exclude":
            ids += _BARE_LINKEDIN.findall(line)
        for pid in ids:
            current = best.get(pid)
            if current is None or _RANK[label] < _RANK[current[0]]:
                best[pid] = (label, heading)
    return [(pid, label, heading) for pid, (label, heading) in best.items()]


def unmapped_headings(shortlist_text: str) -> dict[str, int]:
    """Headings that map to no label, with the count of id mentions under each (zero counts omitted)."""
    counts: dict[str, int] = {}
    for heading, label, line in _sections(shortlist_text):
        if label is not None:
            continue
        n = len(set(_line_ids(line)) | set(_BARE_LINKEDIN.findall(line)))
        if n:
            counts[heading] = counts.get(heading, 0) + n
    return counts


def excluded_company_entries(shortlist_text: str) -> list[tuple[str, str]]:
    """(company name, section heading) from `Built In ...` lines inside exclude sections.

    A line may start with a list bullet. Names split on commas and on a period that ends a
    sentence, so a dot inside a name (`Recovery.com`) survives.
    """
    entries: list[tuple[str, str]] = []
    for heading, label, line in _sections(shortlist_text):
        if label != "exclude":
            continue
        stripped = _BULLET.sub("", line.strip())
        if not stripped.startswith("Built In"):
            continue
        body = stripped.split(":", 1)[1] if ":" in stripped else stripped
        while _PAREN.search(body):
            body = _PAREN.sub("", body)
        for part in _NAME_SPLIT.split(body):
            name = re.sub(r"^and\s+", "", part.strip())
            if name:
                entries.append((name, heading))
    return entries


def _table_cells(line: str) -> list[str]:
    return [c.strip() for c in line.strip().strip("|").split("|")]


def pipeline_applied_ids(pipeline_text: str) -> list[str]:
    """Posting ids from Active-table rows whose Status is `applied`, in row order."""
    ids: list[str] = []
    in_active = False
    status_col: int | None = None
    for line in pipeline_text.splitlines():
        if line.startswith("## "):
            in_active = line[3:].strip().lower() == "active"
            status_col = None
            continue
        if not in_active or not line.lstrip().startswith("|"):
            continue
        cells = _table_cells(line)
        if status_col is None:
            lowered = [c.lower() for c in cells]
            if "status" in lowered:
                status_col = lowered.index("status")
            continue
        if set(line.replace("|", "").strip()) <= set("-: "):
            continue
        if status_col >= len(cells) or cells[status_col].lower() != "applied":
            continue
        ids += _PIPELINE_LINKEDIN.findall(line)
        ids += [f"in{m}" for m in _PIPELINE_INDEED.findall(line)]
    return ids
