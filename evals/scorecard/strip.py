import re

SCORECARD_HEADING = "## Scorecard"
_HEADING = re.compile(r"^#{1,6} ")
_SEPARATOR = re.compile(r"^\|[\s:|-]+\|?$")


def strip_scorecard_rows(text: str) -> tuple[str, int]:
    """Remove every data row from the table under the Scorecard heading.

    The header row and the separator row stay. A data row is a line starting with "| 2"
    that directly follows the header and separator (or an earlier data row). Returns the
    new text and the number of rows removed; text is returned unchanged when there is no
    Scorecard section or no table in it.
    """
    lines = text.splitlines(keepends=True)
    kept: list[str] = []
    removed = 0
    in_section = False
    # 0 = before table, 1 = saw header row, 2 = saw separator (data rows may follow), 3 = done
    table_state = 0
    for line in lines:
        bare = line.rstrip("\r\n")
        if _HEADING.match(bare):
            in_section = bare.rstrip() == SCORECARD_HEADING
            table_state = 0
            kept.append(line)
            continue
        if in_section and table_state < 3:
            if table_state == 0 and bare.startswith("|"):
                table_state = 1
            elif table_state == 1:
                table_state = 2 if _SEPARATOR.match(bare) else 3
            elif table_state == 2:
                if bare.startswith("| 2"):
                    removed += 1
                    continue
                table_state = 3
        kept.append(line)
    if removed == 0:
        return text, 0
    return "".join(kept), removed


_LIST_NUMBER = re.compile(r"^\s*\d+\.\s+")
_ISO_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")


def _states_counts(line: str) -> bool:
    """A scorecard mention that still carries a digit once list numbers and dates are removed."""
    if "scorecard" not in line.lower() or line.startswith("#"):
        return False
    residue = _ISO_DATE.sub("", _LIST_NUMBER.sub("", line, count=1))
    return any(ch.isdigit() for ch in residue)


def redact_log_lines(text: str) -> tuple[list[str], list[str]]:
    """Split a log into (kept lines, removed lines) under the strip_log_scorecard rules."""
    kept: list[str] = []
    dropped: list[str] = []
    in_block = False
    for line in text.splitlines(keepends=True):
        bare = line.rstrip("\r\n")
        if in_block:
            if bare.startswith("**") or bare.startswith("#"):
                in_block = False
            else:
                dropped.append(line)
                continue
        if bare.strip() == "**Scorecard**":
            in_block = True
            dropped.append(line)
        elif _states_counts(bare):
            dropped.append(line)
        else:
            kept.append(line)
    return kept, dropped


def strip_log_scorecard(text: str) -> tuple[str, int]:
    """Redact the places a log states the week's scorecard counts.

    A line that is exactly "**Scorecard**" starts a block, removed through the line before the
    next one starting with "**" or "#". Any other non-heading line that mentions scorecard and
    still contains a digit (after dropping a leading list number and ISO dates) is removed.
    Headings are never removed. Returns the new text and the number of lines removed.
    """
    kept, dropped = redact_log_lines(text)
    if not dropped:
        return text, 0
    return "".join(kept), len(dropped)
