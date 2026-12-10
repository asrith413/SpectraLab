"""Comparable open-set classifier architectures for the offline trainer."""

import torch
from torch import nn

from .core import Predictor
from .hybrid import HybridSpectraNet
from .models import ResidualBlock, ResidualPredictor
from .spectranet import SpectraNet


class HistoricalClassifier(nn.Module):
    def __init__(self, architecture, classes):
        super().__init__()
        self.predictor = Predictor(classes) if architecture == "original_cnn" else ResidualPredictor(classes)
        if architecture == "matched_cnn":
            for index, layer in enumerate(self.predictor.features):
                if isinstance(layer, ResidualBlock):
                    self.predictor.features[index] = nn.Sequential(layer.layers, nn.ReLU())

    def forward(self, iq, reconstruct=False):
        if reconstruct:
            raise ValueError("Historical classifiers do not have a reconstruction head.")
        embedding = self.predictor.features(iq)
        return {"embedding": embedding, "logits": self.predictor.head(embedding)}


class SpectraNetV3(HybridSpectraNet):
    """Add ordered local temporal statistics to the global hybrid embedding."""

    def __init__(self, classes, latent, mode, temporal_decoder=False):
        super().__init__(classes, latent, mode, temporal_decoder)
        self.local_projection = nn.Sequential(nn.Linear(256, latent), nn.LayerNorm(latent), nn.GELU())
        self.local_mix = nn.Linear(latent * 2, latent)

    def pool(self, features):
        global_embedding = super().pool(features)
        halves = features.reshape(features.shape[0], features.shape[1], 2, -1)
        statistics = torch.cat((halves.mean(-1).flatten(1), halves.std(-1, correction=0).flatten(1)), dim=1)
        local_embedding = self.local_projection(statistics)
        gate = self.local_mix(torch.cat((global_embedding, local_embedding), dim=1)).sigmoid()
        return global_embedding + gate * (local_embedding - global_embedding)


def build_research_model(classes, profile):
    architecture = profile.get("architecture", "spectranet")
    mode = profile.get("feature_mode", "raw")
    latent = profile["latent"]
    temporal = profile.get("temporal_decoder", False)
    if architecture in ("original_cnn", "matched_cnn", "residual_cnn"):
        return HistoricalClassifier(architecture, classes)
    if architecture == "spectranet_v3":
        return SpectraNetV3(classes, latent, mode, temporal)
    if architecture == "spectranet":
        if mode == "raw" and not temporal:
            return SpectraNet(classes, latent)
        return HybridSpectraNet(classes, latent, mode, temporal)
    raise ValueError(f"Unsupported research architecture {architecture}.")
