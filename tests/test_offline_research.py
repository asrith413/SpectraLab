import numpy as np
import pytest
import torch

from packages.rf_core.explain import integrated_gradients
from packages.rf_core.offline_research import indices_by_partition
from packages.rf_core.spectranet import SpectraNet, phase_rotate, supervised_contrastive


@pytest.mark.parametrize("length", [128, 256])
def test_spectranet_heads_and_contrastive_loss(length):
    torch.set_num_threads(2)
    model = SpectraNet(3, latent=32)
    x = torch.randn(3, 2, length)
    result = model(x, reconstruct=True)
    assert result["logits"].shape == (3, 3)
    assert result["embedding"].shape == (3, 32)
    assert result["snr"].shape == (3,)
    assert result["reconstruction"].shape == x.shape
    rotated = phase_rotate(x)
    assert torch.allclose(x.square().sum(1), rotated.square().sum(1), atol=2e-6)
    labels = torch.arange(3).repeat(2)
    loss = supervised_contrastive(torch.cat((result["embedding"], model(rotated)["embedding"])), labels)
    loss.backward()
    assert torch.isfinite(model.projection[0].weight.grad).all()


def test_integrated_gradients_recovers_linear_contributions():
    iq = torch.tensor([[1., 2.], [3., 4.]])
    weights = torch.tensor([[4., -2.], [1., -1.]])
    attribution, difference = integrated_gradients(lambda x: (x*weights).sum((1, 2)), iq)
    np.testing.assert_allclose(attribution.numpy(), (iq*weights).numpy())
    assert float(attribution.sum()) == pytest.approx(difference)


def test_unseen_label_or_cross_split_group_is_rejected():
    one = {"group": "shared", "split": "train", "label": "BPSK"}
    with pytest.raises(ValueError, match="cross"):
        indices_by_partition([one, {**one, "split": "validation"}], ["BPSK", "QPSK"])
    with pytest.raises(ValueError, match="known classes"):
        indices_by_partition([{**one, "label": "QAM64"}], ["BPSK", "QPSK"])
