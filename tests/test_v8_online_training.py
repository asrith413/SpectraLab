import json
from pathlib import Path

import numpy as np
import pytest
import torch

from packages.rf_core import research_data, research_fit
from packages.rf_core.core import sha, write_json
from packages.rf_core.offline_research import ResearchProfile, run
from packages.rf_core.research_data import CLASSES, HOLDOUT, make_dataset, online_windows

from .test_v3_research import TinyModel, data

SPEC = {"id": "tiny", "dataset_seed": 9, "training_sources": 3, "length": 128,
        "development_channels": ["awgn", "rayleigh", "rician"], "test_channels": ["awgn"]}


def test_online_sources_repeat_per_epoch_and_never_reuse_stored_sources(tmp_path):
    iq, reference, rows = online_windows(SPEC, 1, 1, 3)
    again, _, _ = online_windows(SPEC, 1, 1, 3)
    np.testing.assert_array_equal(iq, again)
    assert iq.shape == reference.shape == (3*3*6, 2, 128)
    assert {row["label"] for row in rows} == set(CLASSES)

    seen = {window.tobytes() for window in reference}
    others = [online_windows(SPEC, 1, 2, 3)[1], online_windows(SPEC, 2, 1, 3)[1]]
    research_data.make_phase(9, {"train": 3, "validation": 3, "calibration": 3, "test": 3}, 128,
                             SPEC["development_channels"], tmp_path/"stored")
    with np.load(tmp_path/"stored.npz") as stored:
        others.append(stored["reference_iq"])
    for other in others:
        assert not seen & {window.tobytes() for window in other}


def test_resumed_online_run_matches_uninterrupted_run(tmp_path, monkeypatch):
    cfg = ResearchProfile(epochs=3, batch_size=4, snr_weight=0)
    indices = {"train": list(range(8)), "validation": list(range(8, 12))}
    device = torch.device("cpu")
    requested = []

    def epoch_data(epoch):
        requested.append(epoch)
        x = torch.randn(10, 2, 8, generator=torch.Generator().manual_seed(epoch))
        return torch.utils.data.TensorDataset(x, torch.arange(10) % 2, torch.zeros(10), x)

    torch.manual_seed(7)
    expected = TinyModel()
    history = research_fit.fit(expected, data(), indices, cfg, device, epoch_data=epoch_data)
    assert requested == [1, 2, 3]
    assert [row["training_windows"] for row in history] == [10, 10, 10]

    save, checkpoint = research_fit.save_recovery, tmp_path/"epoch.pt"

    def interrupt(path, payload):
        save(path, payload)
        raise InterruptedError

    monkeypatch.setattr(research_fit, "save_recovery", interrupt)
    torch.manual_seed(7)
    with pytest.raises(InterruptedError):
        research_fit.fit(TinyModel(), data(), indices, cfg, device, recovery=checkpoint, identity="same",
                         epoch_data=epoch_data)
    monkeypatch.setattr(research_fit, "save_recovery", save)
    resumed = TinyModel()
    research_fit.fit(resumed, data(), indices, cfg, device, recovery=checkpoint, identity="same", resume=True,
                     epoch_data=epoch_data)
    for actual, reference in zip(resumed.state_dict().values(), expected.state_dict().values(), strict=True):
        torch.testing.assert_close(actual, reference, rtol=0, atol=0)


def test_online_profile_trains_end_to_end_and_records_its_data(tmp_path, monkeypatch):
    monkeypatch.setattr(research_data, "revision", lambda: "test")
    profile = tmp_path/"profile.json"
    write_json(profile, {"epochs": 2, "snr_weight": 0, "online_sources": 5})
    make_dataset(tmp_path/"data", SPEC, {"tiny": sha(profile)}, "plan")
    cfg = ResearchProfile.model_validate_json(profile.read_text())
    run(tmp_path/"data", tmp_path/"out", HOLDOUT, cfg, profile_sha=sha(profile))
    history = json.loads((tmp_path/"out"/"history.json").read_text())
    assert [row["training_windows"] for row in history] == [5*3*6]*2
    assert json.loads((tmp_path/"out"/"manifest.json").read_text())["profile"]["online_sources"] == 5

    manifest = tmp_path/"data"/"dataset-manifest.json"
    external = json.loads(manifest.read_text())
    del external["plan_sha256"]
    write_json(manifest, external)
    with pytest.raises(ValueError, match="synthetic generator"):
        run(tmp_path/"data", tmp_path/"external", HOLDOUT, cfg)


def test_scaled_plan_profiles_are_valid():
    plan = json.loads(Path("configs/v8-scaled-matrix.json").read_text())
    for group in plan["datasets"]:
        for name in group["variants"]:
            cfg = ResearchProfile.model_validate({**plan["training"], **plan["variants"][name]})
            assert bool(cfg.online_sources) == (name != "spectranet-small-data")
