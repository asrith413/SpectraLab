import numpy as np
import pytest
import torch
from torch import nn

from packages.rf_core.hybrid import HybridSpectraNet, radio_features
from packages.rf_core.offline_research import ResearchProfile
from packages.rf_core.research_data import channel, waveform
from packages.rf_core import research_fit


class TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Linear(16, 4)
        self.logits = nn.Linear(4, 2)

    def forward(self, x, reconstruct=False):
        embedding = self.net(x.flatten(1))
        return {"embedding": embedding, "logits": self.logits(embedding), "snr": embedding[:, 0]}


def data():
    generator = torch.Generator().manual_seed(31)
    x = torch.randn(12, 2, 8, generator=generator)
    return torch.utils.data.TensorDataset(x, torch.arange(12)%2, torch.full((12,), float("nan")), x)


def test_zero_weight_ignores_invalid_snr():
    cfg = ResearchProfile(snr_weight=0)
    loss, terms, _ = research_fit.objective(TinyModel(), data().tensors, cfg, True)
    assert bool(torch.isfinite(loss))
    assert terms["snr"].item() == 0


def test_resume_preserves_optimizer_schedule_rng_and_predictions(tmp_path, monkeypatch):
    torch.set_num_threads(2)
    cfg = ResearchProfile(epochs=3, batch_size=4, snr_weight=0, contrastive_weight=.1, schedule="cosine")
    indices = {"train": list(range(8)), "validation": list(range(8,12))}
    device = torch.device("cpu")
    torch.manual_seed(7)
    expected = TinyModel()
    original = research_fit.fit(expected, data(), indices, cfg, device)

    original_save = research_fit.save_recovery
    checkpoint = tmp_path/"epoch.pt"

    def interrupt(path, payload):
        original_save(path, payload)
        raise InterruptedError

    monkeypatch.setattr(research_fit, "save_recovery", interrupt)
    torch.manual_seed(7)
    with pytest.raises(InterruptedError):
        research_fit.fit(TinyModel(), data(), indices, cfg, device, recovery=checkpoint, identity="matching")
    monkeypatch.setattr(research_fit, "save_recovery", original_save)
    recovered = TinyModel()
    with pytest.raises(ValueError, match="does not match"):
        research_fit.fit(recovered, data(), indices, cfg, device, recovery=checkpoint, identity="other", resume=True)
    resumed = research_fit.fit(recovered, data(), indices, cfg, device, recovery=checkpoint, identity="matching", resume=True)
    for actual, reference in zip(recovered.state_dict().values(), expected.state_dict().values()):
        torch.testing.assert_close(actual, reference, rtol=0, atol=0)
    for before, after in zip(original, resumed):
        assert {k:v for k,v in before.items() if k!="epoch_seconds"} == {k:v for k,v in after.items() if k!="epoch_seconds"}


@pytest.mark.parametrize("length", [128, 256, 512, 1024])
def test_hybrid_shapes_and_finite_gradients(length):
    torch.set_num_threads(2)
    iq = torch.randn(3, 2, length)
    model = HybridSpectraNet(3, 32, "hybrid", temporal_decoder=True)
    model.fit_scaler(iq)
    assert radio_features(iq, "hybrid").shape == (3, 23)
    result = model(iq, reconstruct=True)
    assert result["logits"].shape == (3, 3)
    assert result["reconstruction"].shape == iq.shape
    result["reconstruction"].square().mean().backward()
    assert torch.isfinite(model.waveform[0].weight.grad).all()


@pytest.mark.parametrize("condition", ["awgn", "rayleigh", "rician"])
def test_channel_deterministic_and_supported(condition):
    a = waveform("64QAM", 256, np.random.default_rng(3))
    b = channel(a, np.random.default_rng(4), condition)
    assert len(a) == len(b) == 256
    assert np.isfinite(b).all() and np.mean(np.abs(b)**2) > 0
    np.testing.assert_array_equal(b, channel(a, np.random.default_rng(4), condition))


def test_parameter_matched_cnn_keeps_all_residual_weights():
    from packages.rf_core.research_models import build_research_model

    with torch.random.fork_rng():
        torch.manual_seed(153)
        plain = build_research_model(3, {"architecture": "matched_cnn", "latent": 64})
        torch.manual_seed(153)
        residual = build_research_model(3, {"architecture": "residual_cnn", "latent": 64})
        plain_weights = list(plain.parameters())
        residual_weights = list(residual.parameters())
        assert len(plain_weights) == len(residual_weights)
        assert all(torch.equal(first, second) for first, second in zip(plain_weights, residual_weights, strict=True))
        iq = torch.randn(4, 2, 128)
        assert not torch.equal(plain(iq)["logits"], residual(iq)["logits"])


def test_spectranet_v3_learns_local_temporal_statistic_weights():
    from packages.rf_core.research_models import build_research_model

    model = build_research_model(3, {"architecture": "spectranet_v3", "latent": 64, "feature_mode": "hybrid"})
    x = torch.randn(4, 2, 128)
    model.fit_scaler(x)
    logits = model(x)["logits"]
    logits.square().mean().backward()
    assert logits.shape == (4, 3) and torch.isfinite(logits).all()
    assert model.local_projection[0].weight.grad.abs().sum() > 0
    assert model.local_mix.weight.grad.abs().sum() > 0
