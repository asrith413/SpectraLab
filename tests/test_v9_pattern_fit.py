import json
from pathlib import Path

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from packages.rf_core import pattern_fit
from packages.rf_core.core import normalize
from packages.rf_core.research_data import phase_windows
from scripts import run_v9_confirmation


def clean(channel, labels, sources=24):
    iq, _, rows = phase_windows(515, {"test": sources}, 512, [channel], labels=labels)
    keep = [i for i, row in enumerate(rows) if row["snr"] == 18]
    return normalize(iq[keep])[0], np.array([rows[i]["label"] for i in keep])


def test_known_types_fit_their_own_pattern():
    windows, labels = clean("awgn", ("BPSK", "QPSK", "16QAM"))
    scores = pattern_fit.pattern_misfits(windows)
    for column, label in enumerate(pattern_fit.ORDERS):
        assert np.median(scores[labels == label, column]) < .03
    # A sparse pattern cannot absorb a denser signal.
    assert np.median(scores[labels == "16QAM", 1]) > .1
    assert np.median(scores[labels == "QPSK", 0]) > .1


@pytest.mark.parametrize("known,unknown,column", [("BPSK", "4PAM", 0), ("16QAM", "64QAM", 2)])
def test_unknown_types_misfit_the_pattern_they_resemble(known, unknown, column):
    windows, labels = clean("awgn", (known, unknown))
    assert roc_auc_score(labels == unknown, pattern_fit.pattern_misfits(windows)[:, column]) > .95


@pytest.mark.parametrize("label", ["BPSK", "QPSK", "16QAM"])
def test_echo_correction_restores_known_patterns(label):
    windows, _ = clean("rayleigh", (label,))
    filtered = pattern_fit.matched(windows)
    before = pattern_fit.misfit(pattern_fit.plain_symbols(filtered), label)
    after = pattern_fit.misfit(pattern_fit.corrected_symbols(filtered), label)
    assert np.median(after) < .75*np.median(before)


def test_misfit_ignores_scale_and_phase_and_rejects_short_windows():
    windows, _ = clean("rician", ("16QAM", "BPSK"), 4)
    turned = np.stack((-windows[:, 1], windows[:, 0]), 1)*3
    np.testing.assert_allclose(pattern_fit.pattern_misfits(turned), pattern_fit.pattern_misfits(windows), atol=1e-6)
    with pytest.raises(ValueError, match="256 samples"):
        pattern_fit.pattern_misfits(windows[:, :, :128])


def test_echo_strength_tracks_the_channel_and_not_the_signal_type():
    medians = {}
    for channel in ("awgn", "rayleigh"):
        windows, labels = clean(channel, ("BPSK", "16QAM", "64QAM"), 40)
        strength = pattern_fit.echo_strength(windows)
        medians[channel] = [np.median(strength[labels == label]) for label in ("BPSK", "16QAM", "64QAM")]
    assert max(medians["awgn"]) < min(medians["rayleigh"])
    assert max(medians["awgn"]) - min(medians["awgn"]) < .15


def test_detector_adapts_to_echoes_and_holds_the_false_alarm_target():
    rng = np.random.default_rng(3)

    def signals(count, shift):
        echoes = rng.uniform(0, 3, count)
        return (np.floor(echoes) + shift + rng.normal(0, .1, count), rng.choice([0., 12.], count), echoes,
                rng.integers(0, 3, count))

    known = signals(3000, 0)
    rows = [{"snr": snr, "group": str(index)} for index, snr in enumerate(known[1])]
    detector = pattern_fit.PatternDetector(*known, rows, .1)
    assert detector.flag(*signals(3000, 0))[1].mean() == pytest.approx(.1, abs=.03)
    # The shift is far smaller than the spread between echo strengths.
    assert detector.flag(*signals(3000, .5))[1].mean() > .9


def test_detector_falls_back_when_a_type_is_rare_and_refuses_missing_levels():
    count = 200
    misfits, types = np.linspace(0, 1, count), np.zeros(count, dtype=int)
    rows = [{"snr": (0, 12)[index % 2], "group": str(index)} for index in range(count)]
    estimates = np.array([row["snr"] for row in rows], dtype=float)
    detector = pattern_fit.PatternDetector(misfits, estimates, np.zeros(count), types, rows, .1)
    ranks, _ = detector.flag(np.array([2., -1.]), np.array([0., 12.]), np.zeros(2), np.array([2, 2]))
    np.testing.assert_allclose(ranks, [1, 0])
    with pytest.raises(ValueError, match="too few"):
        pattern_fit.PatternDetector(misfits, estimates, np.zeros(count), types, rows, .1, minimum=500)


def test_confirmation_scores_and_judges_a_small_plan(monkeypatch):
    class FakeModel:
        def __init__(self, run):
            pass

        def score(self, windows, name):
            fits = pattern_fit.pattern_misfits(windows)
            probabilities = np.exp(-20*fits)
            return fits.min(1), probabilities/probabilities.sum(1, keepdims=True)

    monkeypatch.setattr(run_v9_confirmation, "SavedModel", FakeModel)
    plan = json.loads(Path("configs/v9-pattern-confirmation.json").read_text())
    plan["signals"].update(calibration_sources=45, test_sources=6)
    plan["seeds"] = [{"signal_seed": 4, "model_run": "a"}]
    result = run_v9_confirmation.evaluate(plan, [run_v9_confirmation.score_seed(plan, Path("."), plan["seeds"][0])])
    assert result["confirmed"] == all(result["checks"].values())
    assert set(result["changes"]) == {"related", "unrelated", "false_alarms", "64QAM", "4PAM", "8PSK", "16PSK"}
    difference = result["results"]["pattern"]["all"]["caught"]["8PSK"] - result["results"]["v8_pair"]["all"]["caught"]["8PSK"]
    assert result["changes"]["8PSK"]["change"] == pytest.approx(difference)
