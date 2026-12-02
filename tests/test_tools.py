import pytest

from harness.tools import Tool, ToolInputError, ToolRegistry

t = Tool(
    "echo",
    "Echo",
    {
        "type": "object",
        "properties": {"s": {"type": "string"}},
        "required": ["s"],
        "additionalProperties": False,
    },
    lambda s: s,
    strict=True,
)


def test_to_param_marks_strict() -> None:
    assert t.to_param()["strict"] is True and t.to_param()["name"] == "echo"


def test_to_param_omits_strict_by_default() -> None:
    plain = Tool("p", "P", {"type": "object"}, lambda: None)
    assert "strict" not in plain.to_param()


def test_validate_rejects_missing_required() -> None:
    with pytest.raises(ToolInputError):
        t.validate({})


def test_call_passes_input_as_kwargs() -> None:
    assert t.call({"s": "hi"}) == "hi"


def test_registry_get_unknown_is_none() -> None:
    assert ToolRegistry([t]).get("nope") is None


def test_registry_params_and_get() -> None:
    reg = ToolRegistry([t])
    assert reg.get("echo") is t
    assert [p["name"] for p in reg.params()] == ["echo"]
