"""Confusion matrix, accuracy, and precision/recall over (expected, actual) label pairs."""

from evals.screener.labels import LABELS

Pairs = list[tuple[str, str]]


def confusion(pairs: Pairs) -> dict[str, dict[str, int]]:
    """expected -> actual -> count, over every label in LABELS."""
    matrix = {e: {a: 0 for a in LABELS} for e in LABELS}
    for expected, actual in pairs:
        matrix[expected][actual] += 1
    return matrix


def accuracy(pairs: Pairs) -> float:
    if not pairs:
        return 0.0
    return sum(1 for expected, actual in pairs if expected == actual) / len(pairs)


def precision_recall(pairs: Pairs, positive: str = "apply") -> tuple[float, float]:
    """(precision, recall) for one label; 0.0 for whichever is undefined."""
    true_pos = sum(1 for e, a in pairs if e == positive and a == positive)
    predicted = sum(1 for _, a in pairs if a == positive)
    actual_pos = sum(1 for e, _ in pairs if e == positive)
    precision = true_pos / predicted if predicted else 0.0
    recall = true_pos / actual_pos if actual_pos else 0.0
    return precision, recall


def format_report(name: str, pairs: Pairs) -> str:
    matrix = confusion(pairs)
    width = max(len(label) for label in LABELS) + 2
    header = "expected \\ actual".ljust(width + 8) + "".join(label.rjust(width) for label in LABELS)
    lines = [f"{name} (n={len(pairs)})", header]
    for expected in LABELS:
        counts = "".join(str(matrix[expected][actual]).rjust(width) for actual in LABELS)
        lines.append(expected.ljust(width + 8) + counts)
    precision, recall = precision_recall(pairs)
    lines.append(
        f"accuracy {accuracy(pairs):.2f}, apply precision {precision:.2f}, apply recall {recall:.2f}"
    )
    return "\n".join(lines)
