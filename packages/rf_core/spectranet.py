"""Experimental multi-task RF representation model for offline research."""

import math

import torch
from torch import nn

from .models import ResidualBlock


class SpectraNet(nn.Module):
    def __init__(self, classes, latent=64):
        super().__init__()
        self.stems = nn.ModuleList(
            nn.Conv1d(2, 16, size, stride=2, padding=size//2) for size in (3, 5, 7)
        )
        self.encoder = nn.Sequential(
            nn.BatchNorm1d(48), nn.ReLU(), ResidualBlock(48),
            nn.Conv1d(48, 64, 5, stride=2, padding=2), nn.BatchNorm1d(64),
            nn.ReLU(), ResidualBlock(64),
        )
        self.channel = nn.Sequential(nn.AdaptiveAvgPool1d(1), nn.Conv1d(64, 16, 1),
                                     nn.ReLU(), nn.Conv1d(16, 64, 1), nn.Sigmoid())
        self.temporal = nn.Sequential(nn.Conv1d(2, 1, 7, padding=3), nn.Sigmoid())
        self.projection = nn.Sequential(nn.Linear(128, latent), nn.LayerNorm(latent), nn.GELU())
        self.classifier = nn.Linear(latent, classes)
        self.snr = nn.Linear(latent, 1)
        self.decoder = nn.Sequential(nn.Linear(latent, 32 * 16), nn.ReLU(), nn.Unflatten(1, (32, 16)),
                                     nn.Conv1d(32, 16, 5, padding=2), nn.ReLU(), nn.Conv1d(16, 2, 3, padding=1))

    def encode(self, iq):
        features = self.encoder(torch.cat([stem(iq) for stem in self.stems], dim=1))
        features = features * self.channel(features)
        features = features * self.temporal(torch.cat((features.mean(1, keepdim=True),
                                                       features.amax(1, keepdim=True)), dim=1))
        return features

    def pool(self, features):
        return self.projection(torch.cat((features.mean(-1), features.std(-1, correction=0)), dim=1))

    def heads(self, embedding, length, reconstruct):
        result = {"embedding": embedding, "logits": self.classifier(embedding),
                  "snr": self.snr(embedding).squeeze(1)}
        if reconstruct:
            result["reconstruction"] = nn.functional.interpolate(
                self.decoder(embedding), size=length, mode="linear", align_corners=False
            )
        return result

    def forward(self, iq, reconstruct=False):
        return self.heads(self.pool(self.encode(iq)), iq.shape[-1], reconstruct)


def phase_rotate(iq):
    angle = 2 * math.pi * torch.rand(len(iq), 1, device=iq.device)
    cosine, sine = angle.cos(), angle.sin()
    return torch.stack((iq[:, 0]*cosine - iq[:, 1]*sine,
                        iq[:, 0]*sine + iq[:, 1]*cosine), dim=1)


def supervised_contrastive(embeddings, labels, temperature=0.1):
    vectors = nn.functional.normalize(embeddings.float(), dim=1)
    similarity = vectors @ vectors.T / temperature
    self_mask = torch.eye(len(labels), dtype=torch.bool, device=embeddings.device)
    positives = (labels[:, None] == labels) & ~self_mask
    # The caller pairs every window with a label-preserving augmentation.
    denominator = torch.logsumexp(similarity.masked_fill(self_mask, -torch.inf), dim=1)
    numerator = (similarity * positives).sum(dim=1) / positives.sum(dim=1)
    return (denominator - numerator).mean()
