from datetime import date, timedelta
from pathlib import Path

import anthropic

from agents.scorecard.schema import SUBMIT_SCHEMA
from harness.client import FakeClient
from harness.fs import fs_tools
from harness.loop import AgentResult, run_agent
from harness.tools import Tool, ToolRegistry
from harness.trace import Trace

SYSTEM_PROMPT = """\
You compute one row of a weekly job-search scorecard. You have read-only tools \
(read_file, list_dir, grep) rooted at the job-search vault. The two files that matter are \
pipeline.md and log.md. Read both before you count anything, and use grep to check specifics. \
You cannot write files and must not try to. Your only output is one call to the \
submit_scorecard tool.

The week runs Monday to Friday. The user message gives the Monday and the Friday. Count only \
what falls inside those dates.

Definitions, copied from the work plan. Apply them exactly.
- Application or submission: a resume went to a specific role or client, sent by Chris or by an \
agency, and dated that week in the pipeline Active table. An agency submission counts once per \
client, no matter how many agencies or roles are involved.
- Conversation started: a personal message sent to a named person who can hire, refer, or \
submit. A sent message counts. A reply is not required.
- Follow-ups due: every pipeline row whose next-action date fell inside the week. Follow-ups \
sent: those due rows whose action was actually taken, according to the log or the row itself. \
sent can never exceed due.
- Mock interview: a session that the log records as a mock interview.
- Kept block: a weekday (Monday to Friday) that has a log entry for that date, written as a \
morning block. A date with no entry, or an entry that is not a morning block, is not kept.
- Active conversations: pipeline rows with a reply from the other side in the last 14 days \
(counted back from the Friday of the scorecard week).
- Late-stage: a full-time process at round 2 or later, or a contract where terms are under \
discussion.
- Floor: 10 applications, 5 conversations started, all due follow-ups sent, and 1 mock \
interview. floor_met is true only when all four hold. If any one fails, it is false.

Put the evidence for each count in notes: for every field, name the rows or log dates you \
counted, and say so plainly when a count rests on a judgment call or on missing data. Do not \
guess. If the files do not support a number, count what they do support and explain the gap in \
notes.

When you are done, submit exactly once: call submit_scorecard a single time with the final row. \
Set week_of to the Monday date you were given. Do not call it again, and do not call it before \
you have read both files.
"""


def parse_monday(value: str) -> date:
    """Parse an ISO YYYY-MM-DD date that must fall on a Monday."""
    try:
        parsed = date.fromisoformat(value)
    except ValueError:
        raise ValueError(f"week must be an ISO date (YYYY-MM-DD), got {value!r}") from None
    if parsed.weekday() != 0:
        raise ValueError(f"week {value} is a {parsed.strftime('%A')}, not a Monday")
    return parsed


def _submit(**_row: object) -> None:
    return None


def run_scorecard(
    client: anthropic.Anthropic | FakeClient,
    *,
    week_of: str,
    vault: Path,
    model: str = "claude-opus-5-5",
    effort: str = "medium",
    trace: Trace | None = None,
) -> AgentResult:
    friday = (date.fromisoformat(week_of) + timedelta(days=4)).isoformat()
    submit_tool = Tool(
        name="submit_scorecard",
        description=(
            "Submit the final scorecard row for the week. Call this exactly once, after you "
            "have read pipeline.md and log.md and finished counting."
        ),
        input_schema=SUBMIT_SCHEMA,
        fn=_submit,
        strict=True,
    )
    return run_agent(
        client,
        model=model,
        system=SYSTEM_PROMPT,
        user=f"Compute the scorecard row for the week of {week_of} (Monday) through {friday}.",
        registry=ToolRegistry(fs_tools(vault) + [submit_tool]),
        terminal_tool="submit_scorecard",
        effort=effort,
        trace=trace,
    )
