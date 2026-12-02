from collections.abc import Mapping

COUNT_FIELDS: tuple[str, ...] = (
    "blocks_kept",
    "applications",
    "conversations_started",
    "followups_sent",
    "followups_due",
    "mock_interviews",
    "active_conversations",
    "late_stage",
    "floor_met",
)

_INT_FIELDS = COUNT_FIELDS[:-1]

SUBMIT_SCHEMA: dict[str, object] = {
    "type": "object",
    "properties": {
        "week_of": {"type": "string"},
        **{name: {"type": "integer"} for name in _INT_FIELDS},
        "floor_met": {"type": "boolean"},
        "notes": {"type": "string"},
    },
    "required": ["week_of", *COUNT_FIELDS, "notes"],
    "additionalProperties": False,
}


def render_row(row: Mapping[str, object]) -> str:
    return (
        f"| {row['week_of']} | {row['blocks_kept']} | {row['applications']} "
        f"| {row['conversations_started']} | {row['followups_sent']} / {row['followups_due']} "
        f"| {row['mock_interviews']} | {row['active_conversations']} | {row['late_stage']} "
        f"| {'Yes' if row['floor_met'] else 'No'} |"
    )
