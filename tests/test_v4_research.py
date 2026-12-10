import numpy as np

from scripts.evaluate_v4_prototypes import amplitude_feature, fit_prototypes
from scripts.evaluate_v4_replay import cap_cut, intervals
from scripts.run_v4_window_pilot import create_phase


def test_observed_fpr_cap_preserves_ties():
    scores = np.array([0, 0, 1, 1, 2, 2, 2, 3, 3, 3])
    assert (scores > cap_cut(scores, .10)).mean() == 0
    assert (scores > cap_cut(scores, .30)).mean() == .30


def test_bootstrap_uses_paired_source_differences():
    rows = [{"group": i // 2, "label": "64QAM"} for i in range(8)]
    flags = np.array([True, False] * 4)
    result = intervals(rows, flags, np.ones(8, dtype=bool), flags)
    assert result == {"fpr": None, "recall": [0.0, 0.0], "64qam_recall": [0.0, 0.0]}


def test_sparse_prototype_support_falls_back():
    features = np.array([[0.], [.1], [1.], [1.1]])
    fallback = np.array([[.55]])
    centres, support = fit_prototypes(features, np.zeros(4), np.array([0, 0, 1, 1]), fallback, minimum=2)
    assert np.array_equal(centres, fallback)
    assert support[0]["fallback"]


def test_proxy_unknowns_and_source_groups_are_separated():
    iq, rows = create_phase(1, {"calibration": 2, "test": 2}, ("8PSK", "16PSK"))
    calibration = [r for r in rows if r["split"] == "calibration"]
    test = [r for r in rows if r["split"] == "test"]
    assert {r["label"] for r in calibration} == {"BPSK", "QPSK", "16QAM"}
    assert {r["label"] for r in test} == {"BPSK", "QPSK", "16QAM", "8PSK", "16PSK"}
    assert not {r["group"] for r in calibration} & {r["group"] for r in test}
    assert iq.shape[-1] == 256
    np.testing.assert_allclose(amplitude_feature(iq), amplitude_feature(iq*4))
