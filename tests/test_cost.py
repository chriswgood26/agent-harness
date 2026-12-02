from types import SimpleNamespace

import pytest

from harness.cost import Spend


def test_opus_dollars() -> None:
    s = Spend(input_tokens=1_000_000, output_tokens=100_000, cache_read_tokens=0, cache_write_tokens=0)
    assert s.dollars("claude-opus-5-5") == pytest.approx(4.00 + 2.00)


def test_add_reads_usage_attributes_with_none_cache() -> None:
    s = Spend()
    s.add(SimpleNamespace(input_tokens=3, output_tokens=4, cache_read_input_tokens=None, cache_creation_input_tokens=2))
    assert (s.input_tokens, s.output_tokens, s.cache_read_tokens, s.cache_write_tokens) == (3, 4, 0, 2)


def test_add_missing_attributes_count_zero() -> None:
    s = Spend()
    s.add(SimpleNamespace(input_tokens=1, output_tokens=2))
    assert (s.cache_read_tokens, s.cache_write_tokens) == (0, 0)


def test_unknown_model_raises_key_error() -> None:
    with pytest.raises(KeyError):
        Spend().dollars("no-such-model")


def test_summary_is_one_line() -> None:
    line = Spend(input_tokens=10, output_tokens=5).summary("claude-haiku-5-5")
    assert "\n" not in line and "10" in line


def test_merge_adds_every_counter() -> None:
    total = Spend(input_tokens=1, output_tokens=2, cache_read_tokens=3, cache_write_tokens=4)
    total.merge(Spend(input_tokens=10, output_tokens=20, cache_read_tokens=30, cache_write_tokens=40))
    assert total == Spend(11, 22, 33, 44)
