from dataclasses import dataclass


@dataclass(frozen=True)
class Price:
    """Dollars per million tokens."""

    input: float
    output: float
    cache_read: float
    cache_write: float


# Cache-write is 1.25x input by convention. This is an estimate, not a quoted price.
PRICES: dict[str, Price] = {
    "claude-opus-5-5": Price(4.00, 20.00, 0.20, 5.00),
    "claude-sonnet-5-5": Price(2.00, 10.00, 0.20, 2.50),
    "claude-haiku-5-5": Price(0.10, 0.50, 0.01, 0.125),
    "claude-fable-5-1": Price(10.00, 50.00, 0.25, 12.50),
}


def _count(usage: object, attr: str) -> int:
    value = getattr(usage, attr, None)
    return value if isinstance(value, int) else 0


@dataclass
class Spend:
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0

    def add(self, usage: object) -> None:
        self.input_tokens += _count(usage, "input_tokens")
        self.output_tokens += _count(usage, "output_tokens")
        self.cache_read_tokens += _count(usage, "cache_read_input_tokens")
        self.cache_write_tokens += _count(usage, "cache_creation_input_tokens")

    def merge(self, other: "Spend") -> None:
        self.input_tokens += other.input_tokens
        self.output_tokens += other.output_tokens
        self.cache_read_tokens += other.cache_read_tokens
        self.cache_write_tokens += other.cache_write_tokens

    def dollars(self, model: str) -> float:
        p = PRICES[model]
        return (
            self.input_tokens * p.input
            + self.output_tokens * p.output
            + self.cache_read_tokens * p.cache_read
            + self.cache_write_tokens * p.cache_write
        ) / 1_000_000

    def summary(self, model: str) -> str:
        return (
            f"{self.input_tokens} in, {self.output_tokens} out, "
            f"{self.cache_read_tokens} cache-read, {self.cache_write_tokens} cache-write, "
            f"${self.dollars(model):.4f} ({model})"
        )
