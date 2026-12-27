import json
import sys

import numpy as np
import pytest

from packages.rf_core.model_pair import level_ranks, pair_scores
from scripts import run_v8_pair


def test_ranks_compare_only_with_known_windows_at_the_same_noise_level():
    calibration, levels = np.array([1., 2, 3, 4, 10, 20]), np.array([0, 0, 0, 0, 1, 1])
    ranks = level_ranks(calibration, levels, np.array([2.5, 2.5, 99]), np.array([0, 1, 1]))
    np.testing.assert_allclose(ranks, [.5, 0, 1])
    with pytest.raises(ValueError, match="noise level"):
        level_ranks(calibration, levels, np.array([1.]), np.array([2]))


def test_pair_flags_what_either_model_finds_unusual():
    rng = np.random.default_rng(2)
    first, second = rng.uniform(size=500), rng.uniform(size=500)
    fitted, scored = pair_scores([first, second*100], np.zeros(500), [np.array([2., .1, .1]), np.array([10., 200, 10])],
                                 np.zeros(3), (0, 12))
    np.testing.assert_allclose(scored[:2], 1)
    assert scored[2] < .2
    assert np.mean(fitted > np.quantile(fitted, .9)) == pytest.approx(.1, abs=.01)


def test_interval_resamples_sources_not_windows():
    groups = np.repeat([f"g{i}" for i in range(20)], 6)
    change = np.repeat(np.r_[np.ones(10), np.zeros(10)], 6)
    result = run_v8_pair.interval(groups, np.repeat("a", 120), change)
    assert result["change"] == .5
    assert result["ci95"][1]-result["ci95"][0] > .3


def test_pair_plan_runs_end_to_end_and_locks_plan(tmp_path, monkeypatch):
    plan = json.loads(open("configs/v8-pair-confirmation.json").read())
    plan["training"].update(epochs=1, online_sources=5)
    plan["dataset"].update(training_sources=3, calibration_sources=36, test_sources=3, length=128)
    plan["seeds"] = [{"dataset_seed": 9, "training_seed": 1}]
    path, output = tmp_path/"plan.json", tmp_path/"out"
    path.write_text(json.dumps(plan))
    monkeypatch.setattr(sys, "argv", ["run_v8_pair", str(path), str(output), "--workers", "2"])
    run_v8_pair.main()
    result = json.loads((output/"results.json").read_text())
    assert set(result["results"]) == {"current", "symbol", "pair"}
    assert result["confirmed"] == all(result["checks"].values())
    saved = [json.loads(line) for line in (output/"seed-9"/"symbol"/"predictions.jsonl").read_text().splitlines()]
    flagged = sum(row["rejected_per_level"]["softmax"] for row in saved)
    overall = result["results"]["symbol"]["all"]
    assert flagged == overall["true_positive"] + overall["false_positive"]

    plan["criteria"]["false_alarm_rate_at_most"] = .5
    path.write_text(json.dumps(plan))
    with pytest.raises(ValueError, match="changed after locking"):
        run_v8_pair.main()
