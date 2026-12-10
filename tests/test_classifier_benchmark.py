import pytest

from packages.rf_core.classifier_benchmark import evaluate_predictions


def test_confusion_counts_use_declared_class_order_and_grouped_windows():
    classes = ["QPSK", "BPSK", "16QAM"]
    rows = [
        {"label": name, "group": name, "snr": snr}
        for snr in (-12, 18)
        for name in classes
    ]
    overall, low, high = evaluate_predictions(
        rows, ["BPSK", "BPSK", "QPSK", "QPSK", "BPSK", "16QAM"], classes, [-12, 18]
    )

    assert overall["windows"] == 6
    assert overall["source_groups"] == 3
    assert overall["confusion_matrix"] == [[1, 1, 0], [0, 2, 0], [1, 0, 1]]
    assert low["recall_by_class"] == {"QPSK": 0.0, "BPSK": 1.0, "16QAM": 0.0}
    assert low["accuracy"] == pytest.approx(1 / 3)
    assert high["confusion_matrix"] == [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
    assert high["macro_f1"] == 1.0
