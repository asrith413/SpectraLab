import json

import numpy as np
import pytest
import torch

from packages.rf_core.core import Config, detector_files, infer, train_run
from packages.rf_core.models import BottleneckReconstructor, reconstruction_loss
from packages.rf_core.open_set import energy, feature_scores, fit_feature_scores


@pytest.mark.parametrize("width", [16, 32, 64, 128])
def test_bottleneck_has_fewer_scalars_than_the_input(width):
    torch.set_num_threads(2)
    model = BottleneckReconstructor(width, residual=True)
    iq = torch.randn(3, 2, 128)
    encoded = model.encoder(iq)
    assert encoded.shape == (3, width)
    decoded = model.decoder(encoded)
    assert decoded.shape == iq.shape
    reconstruction_loss(decoded, iq, 0.2).backward()
    assert torch.isfinite(model.encoder[-1].weight.grad).all()


def test_energy_and_feature_distance_handle_large_logits_and_singular_covariance():
    logits = torch.tensor([[1000.0, 1001.0], [-1000.0, -999.0]])
    scores = energy(logits, 0.5)
    assert torch.isfinite(scores).all()
    assert scores[1] - scores[0] == pytest.approx(2000.0)

    embeddings = torch.tensor([[0.0, 0.0], [0.0, 0.0], [1.0, 1.0], [1.0, 1.0]])
    state = fit_feature_scores(embeddings.numpy(), np.array([0, 0, 1, 1]), 2, 0.1)
    distances = feature_scores(torch.tensor([[1.0, 1.0], [2.0, 2.0]]), state)
    assert distances["prototype"].tolist() == [0, 2]
    assert distances["mahalanobis"][0] == 0
    assert torch.isfinite(distances["mahalanobis"]).all()
    assert distances["mahalanobis"][1] > 0


def test_v2_run_and_reloaded_detectors_agree(tmp_path):
    path = tmp_path / "experiment"
    cfg = Config(
        epochs=2, sources=80, snrs=[-6, 6, 18], classifier="residual_cnn",
        reconstruction="bottleneck", bottleneck=16, denoising_frequency_weight=0.1,
        open_set_scores=["energy", "mahalanobis", "prototype"],
    )
    manifest = train_run(path, cfg)
    assert manifest["architectures"]["latent_scalars"] == 16
    assert set(manifest["files"]) >= {"embedding.json", "training.json"}
    scores = json.loads((path / "scores.json").read_text())
    rows = json.loads((path / "samples.json").read_text())
    index = next(i for i, row in enumerate(rows) if row["split"] == "test")
    with np.load(path / "dataset.npz", allow_pickle=False) as artifact:
        iq = artifact["iq"][index]
    for bundle in ["ae-global", "cnn-global", "energy-global", "mahalanobis-estimated", "prototype-oracle"]:
        saved = next(row for row in scores if row["id"] == rows[index]["id"] and row["bundle"] == bundle)
        prediction = infer(path, bundle, iq, rows[index]["snr"])
        assert prediction["score"] == pytest.approx(saved["score"], rel=2e-5, abs=1e-6)
        assert prediction["threshold"] == pytest.approx(saved["threshold"])
        assert (prediction["decision"] == "suspected_unknown") == saved["flagged"]
    assert "embedding.json" in detector_files("mahalanobis-global")
    with (path / "embedding.json").open("a") as stream:
        stream.write(" ")
    with pytest.raises(ValueError, match="checksum"):
        infer(path, "mahalanobis-global", iq)
