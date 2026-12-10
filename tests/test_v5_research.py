from pathlib import Path

import numpy as np
import pytest
import torch

from packages.rf_core.open_set import feature_scores, fit_feature_scores
from scripts.evaluate_v5_external import sample_cuts, validate_ranges
from scripts.evaluate_v5_qam import capture_set, constellation, simulate
from scripts.v5_common import Mahalanobis, paired_interval, read_json


def configuration():
    return read_json(Path(__file__).resolve().parents[1]/"configs"/"v5-development.json")


def test_256qam_has_correct_grid_and_average_power():
    z = constellation("256QAM")
    assert len(set(z)) == 256
    assert len(set(z.real)) == len(set(z.imag)) == 16
    assert np.isclose(z.mean(), 0)
    assert np.isclose(np.square(abs(z)).mean(), 1)
    np.testing.assert_allclose(np.diff(np.unique(z.real)), 2/np.sqrt(170))


def test_captures_preserve_labels_and_use_disjoint_partitions():
    plan = configuration()
    plan.update({"train_sources_per_known": 2, "calibration_sources_per_known": 2,
                 "evaluation_sources_per_class": 2, "snrs": [0, 6]})
    seed = plan["development_seed"]
    x, y, test_groups, snrs = capture_set(plan, seed, "development", "clean")
    rotated, y2, groups2, snrs2 = capture_set(plan, seed, "development", "phase")
    _, _, train_groups, _ = capture_set(plan, seed, "train", "combined")
    _, cy, cal_groups, _ = capture_set(plan, seed, "calibration", "combined")
    np.testing.assert_array_equal(y, y2)
    np.testing.assert_array_equal(test_groups, groups2)
    np.testing.assert_array_equal(snrs, snrs2)
    np.testing.assert_allclose(np.square(x).sum(axis=2), np.square(rotated).sum(axis=2), atol=2e-7)
    assert set(cy) == set(plan["known"])
    assert not (set(test_groups)&set(train_groups) or set(test_groups)&set(cal_groups) or set(train_groups)&set(cal_groups))
    assert x.shape[1:] == (3, 2, 128)
    one = {**plan, "window_count": 1}
    np.testing.assert_array_equal(simulate("256QAM", seed, 3, 3, 0, 0, "clean", plan)[:1],
                                  simulate("256QAM", seed, 3, 3, 0, 0, "clean", one))


def test_whitened_score_matches_historical_scoring():
    rng = np.random.default_rng(5)
    embedding = rng.normal(size=(24, 8))
    state = fit_feature_scores(embedding, np.repeat(np.arange(3), 8), 3, .1)
    expected = feature_scores(torch.from_numpy(embedding), state)["mahalanobis"].numpy()
    np.testing.assert_allclose(Mahalanobis(state)(embedding), expected)


def test_whole_group_sampling_is_reproducible_and_respects_historical_boundaries():
    validate_ranges((544, 704), (832, 992))
    with pytest.raises(ValueError, match="overlap"):
        validate_ranges((512, 544), (832, 992))
    with pytest.raises(ValueError, match="complete archive groups"):
        validate_ranges((545, 704), (832, 992))
    scores = np.arange(8)
    groups = np.repeat(list("abcd"), 2)
    labels = np.repeat(["BPSK", "QPSK"], 4)
    snrs = np.zeros(8, dtype=int)
    cuts = sample_cuts(scores, groups, labels, snrs, [1,2], 10, .1)
    assert cuts == sample_cuts(scores, groups, labels, snrs, [1,2], 10, .1)
    assert len(cuts[1]) == 10 and set(cuts[1]) == {5, 7}
    assert cuts[2] == [7]


def test_paired_bootstrap_counts_capture_as_resampling_unit():
    groups = np.repeat(list("abcd"), 4)
    labels = np.repeat(["16QAM", "256QAM"], 8)
    delta = np.repeat([0, 0, 1, 1], 4)
    assert paired_interval(labels, groups, labels=="256QAM", delta, 40) == [1., 1.]
