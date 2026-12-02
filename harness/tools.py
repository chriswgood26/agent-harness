from collections.abc import Callable
from dataclasses import dataclass

import jsonschema

JsonObject = dict[str, object]


class ToolInputError(Exception):
    """Raised when a tool call's input does not match the tool's schema."""


@dataclass
class Tool:
    name: str
    description: str
    input_schema: JsonObject
    fn: Callable[..., object]
    strict: bool = False

    def to_param(self) -> JsonObject:
        param: JsonObject = {
            "name": self.name,
            "description": self.description,
            "input_schema": self.input_schema,
        }
        if self.strict:
            param["strict"] = True
        return param

    def validate(self, input: JsonObject) -> None:
        try:
            jsonschema.validate(input, self.input_schema)
        except jsonschema.ValidationError as e:
            raise ToolInputError(e.message) from e

    def call(self, input: JsonObject) -> object:
        return self.fn(**input)


class ToolRegistry:
    def __init__(self, tools: list[Tool]) -> None:
        self._tools = {t.name: t for t in tools}

    def params(self) -> list[JsonObject]:
        return [t.to_param() for t in self._tools.values()]

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)
