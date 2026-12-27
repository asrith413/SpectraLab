import json

import numpy as np
import pytest
import torch

from packages.rf_core import research_data, research_fit
from packages.rf_core.core import sha, symbol_map, write_json
from packages.rf_core.offline_research import ResearchProfile, run
from packages.rf_core.research_data import (CLASSES, EXPOSURE_LABELS, HOLDOUT, constellation, make_dataset,
                                           online_windows)

from .test_v3_research import TinyModel
from .test_v8_online_training import SPEC


@pytest.mark.parametrize("label,size", [("8PAM", 8), ("32QAM", 32), ("8PSK", 8), ("16PSK", 16)])
def test_exposure_constellations_are_distinct_zero_mean_and_unit_energy(label, size):
    points = constellation(label)
    assert len(points) == len(np.unique(np.round(points, 9))) == size
    assert np.mean(np.abs(points)**2) == pytest.approx(1)
    assert abs(points.mean()) < 1e-12


def test_core_constellations_are_unchanged_and_exposure_excludes_evaluated_types():
    for label in (*CLASSES, *HOLDOUT.split("+")):
        np.testing.assert_array_equal(constellation(label), symbol_map(label))
        assert label not in EXPOSURE_LABELS


def test_adding_exposure_leaves_known_training_windows_unchanged():
    plain, _, rows = online_windows(SPEC, 1, 1, 3)
    mixed, _, mixed_rows = online_windows(SPEC, 1, 1, 3, (*CLASSES, "8PAM"))
    np.testing.assert_array_equal(plain, mixed[:len(plain)])
    assert rows == mixed_rows[:len(rows)]
    assert {row["label"] for row in mixed_rows[len(rows):]} == {"8PAM"}


def test_exposure_term_is_uniform_cross_entropy_and_other_terms_ignore_outliers():
    model, cfg = TinyModel(), ResearchProfile(snr_weight=.2, exposure_weight=.7)
    x = torch.randn(6, 2, 8, generator=torch.Generator().manual_seed(1))
    y, snr = torch.tensor([0, 1, 0, 1, -1, -1]), torch.zeros(6)
    total, terms, decisions = research_fit.objective(model, (x, y, snr, x), cfg, True)
    known, known_terms, _ = research_fit.objective(model, (x[:4], y[:4], snr[:4], x[:4]), cfg, True)
    expected = torch.nn.functional.cross_entropy(model(x[4:])["logits"], torch.full((2, 2), .5))
    torch.testing.assert_close(terms["exposure"], expected)
    torch.testing.assert_close(terms["classification"], known_terms["classification"])
    torch.testing.assert_close(terms["snr"], known_terms["snr"])
    torch.testing.assert_close(total, known + .7*expected)
    assert len(decisions) == 6

    only, _, _ = research_fit.objective(model, (x[4:], y[4:], snr[4:], x[4:]), cfg, True)
    torch.testing.assert_close(only, .7*expected)


def test_exposure_trains_end_to_end_and_rejects_unsafe_profiles(tmp_path, monkeypatch):
    monkeypatch.setattr(research_data, "revision", lambda: "test")
    profile = tmp_path/"profile.json"
    write_json(profile, {"epochs": 1, "snr_weight": 0, "online_sources": 4, "exposure_labels": ["8PAM", "8PSK"]})
    make_dataset(tmp_path/"data", SPEC, {"tiny": sha(profile)}, "plan")
    cfg = ResearchProfile.model_validate_json(profile.read_text())
    run(tmp_path/"data", tmp_path/"out", HOLDOUT, cfg, profile_sha=sha(profile))
    row, = json.loads((tmp_path/"out"/"history.json").read_text())
    assert (row["training_windows"], row["exposure_windows"]) == (4*3*6, 4*2*6)
    assert row["exposure"] >= np.log(3) - 1e-6
    manifest = json.loads((tmp_path/"out"/"manifest.json").read_text())
    assert manifest["profile"]["exposure_labels"] == ["8PAM", "8PSK"]

    for change, message in (({"online_sources": 0}, "online training"),
                            ({"exposure_labels": ("8PAM", "8PAM")}, "distinct")):
        with pytest.raises(ValueError, match=message):
            run(tmp_path/"data", tmp_path/"bad", HOLDOUT, cfg.model_copy(update=change), profile_sha=sha(profile))
    with pytest.raises(ValueError):
        ResearchProfile(exposure_labels=["64QAM"])
