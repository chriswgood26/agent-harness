LABELS: tuple[str, ...] = ("apply", "stretch", "exclude")

FLAGS: tuple[str, ...] = (
    "customer_facing",
    "non_compete",
    "clearance",
    "location",
    "salary",
    "stack_gap",
    "years_bar",
    "duplicate_risk",
)

SUBMIT_SCHEMA: dict[str, object] = {
    "type": "object",
    "properties": {
        "label": {"type": "string", "enum": list(LABELS)},
        "reason": {"type": "string"},
        "flags": {"type": "array", "items": {"type": "string", "enum": list(FLAGS)}},
    },
    "required": ["label", "reason", "flags"],
    "additionalProperties": False,
}
