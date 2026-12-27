import json

import numpy as np
import pytest
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from packages.rf_core import research_data
from packages.rf_core.core import normalize, sha, write_json
from packages.rf_core.hybrid import FEATURE_WIDTHS, radio_features, symbol_strengths
from packages.rf_core.offline_research import ResearchProfile, run
from packages.rf_core.research_data import HOLDOUT, make_dataset, phase_windows
from packages.rf_core.research_models import build_research_model
from packages.rf_core.spectranet import phase_rotate

from .test_v8_online_training import SPEC


def test_symbol_strengths_separate_qam_orders_and_ignore_scale_and_phase():
    iq, _, rows = phase_windows(41, {"test": 40}, 512, ["awgn"], labels=("16QAM", "64QAM"))
    keep = [i for i, row in enumerate(rows) if row["snr"] == 18]
    windows = torch.from_numpy(normalize(iq[keep])[0])
    dense = np.array([rows[i]["label"] == "64QAM" for i in keep])
    features = symbol_strengths(windows)
    assert features.shape == (len(keep), FEATURE_WIDTHS["symbol"])
    # Fit on even sources, score odd ones: the measurements together carry the difference.
    fold = np.arange(len(keep)) % 2 == 0
    model = make_pipeline(StandardScaler(), LogisticRegression(C=.1)).fit(features.numpy()[fold], dense[fold])
    assert roc_auc_score(dense[~fold], model.decision_function(features.numpy()[~fold])) > .9
    torch.testing.assert_close(symbol_strengths(phase_rotate(windows)*3), features, atol=2e-3, rtol=2e-3)


@pytest.mark.parametrize("length", [128, 256, 512, 1024])
@pytest.mark.parametrize("mode", ["symbol", "hybrid_symbol"])
@pytest.mark.parametrize("architecture", ["spectranet", "spectranet_v3"])
def test_symbol_modes_have_finite_features_and_gradients(length, mode, architecture):
    iq = torch.randn(4, 2, length, generator=torch.Generator().manual_seed(1)).requires_grad_()
    assert radio_features(iq, mode).shape == (4, FEATURE_WIDTHS[mode])
    model = build_research_model(3, {"architecture": architecture, "latent": 64, "feature_mode": mode})
    model.fit_scaler(iq.detach())
    logits = model(iq)["logits"]
    logits.square().mean().backward()
    assert torch.isfinite(logits).all() and torch.isfinite(iq.grad).all()
    assert model.fusion[0].weight.grad[:, -FEATURE_WIDTHS["symbol"]:].abs().sum() > 0


def test_symbol_profile_runs_and_refuses_data_with_unknown_pulse_shape(tmp_path, monkeypatch):
    monkeypatch.setattr(research_data, "revision", lambda: "test")
    values = {"epochs": 1, "snr_weight": 0, "online_sources": 4, "feature_mode": "symbol"}
    profile = tmp_path/"profile.json"
    write_json(profile, values)
    make_dataset(tmp_path/"data", SPEC, {"tiny": sha(profile)}, "plan")
    run(tmp_path/"data", tmp_path/"out", HOLDOUT, ResearchProfile(**values), profile_sha=sha(profile))
    assert json.loads((tmp_path/"out"/"manifest.json").read_text())["profile"]["feature_mode"] == "symbol"

    manifest = tmp_path/"data"/"dataset-manifest.json"
    external = json.loads(manifest.read_text())
    del external["plan_sha256"]
    write_json(manifest, external)
    with pytest.raises(ValueError, match="pulse shape"):
        run(tmp_path/"data", tmp_path/"external", HOLDOUT, ResearchProfile(epochs=1, snr_weight=0, feature_mode="symbol"))
