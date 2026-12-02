from evals.screener.labels import LABELS as DATASET_LABELS
from evals.screener.metrics import accuracy, confusion, format_report, precision_recall
from agents.screener.schema import LABELS as SCHEMA_LABELS

PAIRS = [("apply", "apply"), ("apply", "exclude"), ("exclude", "exclude"), ("stretch", "apply")]


def test_label_sets_agree() -> None:
    assert SCHEMA_LABELS == DATASET_LABELS


def test_confusion_and_accuracy() -> None:
    assert accuracy(PAIRS) == 0.5
    matrix = confusion(PAIRS)
    assert matrix["apply"]["exclude"] == 1
    assert matrix["apply"]["apply"] == 1
    assert matrix["stretch"]["apply"] == 1
    assert matrix["exclude"]["stretch"] == 0
    assert set(matrix) == set(DATASET_LABELS)


def test_precision_recall_apply() -> None:
    assert precision_recall(PAIRS) == (0.5, 0.5)
    assert precision_recall([]) == (0.0, 0.0)
    assert accuracy([]) == 0.0
    assert precision_recall([("exclude", "exclude")]) == (0.0, 0.0)


def test_format_report_has_name_and_numbers() -> None:
    report = format_report("agent", PAIRS)
    assert report.splitlines()[0].startswith("agent")
    assert "accuracy 0.50" in report
    assert "precision 0.50" in report
    assert "recall 0.50" in report
    assert "n=4" in report
