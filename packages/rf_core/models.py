"""Trainable alternatives to the historical SpectraLab models."""

import torch
from torch import nn


class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv1d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm1d(channels),
            nn.ReLU(),
            nn.Conv1d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm1d(channels),
        )

    def forward(self, x):
        return torch.relu(x + self.layers(x))


class ResidualPredictor(nn.Module):
    def __init__(self, outputs):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(2, 16, 7, stride=2, padding=3, bias=False),
            nn.BatchNorm1d(16),
            nn.ReLU(),
            ResidualBlock(16),
            nn.Conv1d(16, 32, 5, stride=2, padding=2, bias=False),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            ResidualBlock(32),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
        )
        self.head = nn.Linear(32, outputs)

    def forward(self, x):
        return self.head(self.features(x))


class MLPPredictor(nn.Module):
    def __init__(self, outputs, widths, dropout):
        super().__init__()
        layers = [nn.Flatten()]
        size = 256
        for width in widths:
            layers.extend((nn.Linear(size, width), nn.ReLU(), nn.Dropout(dropout)))
            size = width
        self.features = nn.Sequential(*layers)
        self.head = nn.Linear(size, outputs)

    def forward(self, x):
        return self.head(self.features(x))


class BottleneckReconstructor(nn.Module):
    """Compress a 2×128 window to a rank-two tensor of latent scalars."""

    def __init__(self, latent, residual=False):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv1d(2, 16, 7, stride=2, padding=3), nn.ReLU(),
            nn.Conv1d(16, 32, 5, stride=2, padding=2), nn.ReLU(),
            ResidualBlock(32) if residual else nn.Identity(),
            nn.Conv1d(32, 32, 3, stride=2, padding=1), nn.ReLU(),
            nn.Flatten(), nn.Linear(32 * 16, latent),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent, 32 * 16), nn.ReLU(), nn.Unflatten(1, (32, 16)),
            ResidualBlock(32) if residual else nn.Identity(),
            nn.Upsample(scale_factor=2, mode="nearest"), nn.Conv1d(32, 32, 3, padding=1), nn.ReLU(),
            nn.Upsample(scale_factor=2, mode="nearest"), nn.Conv1d(32, 16, 5, padding=2), nn.ReLU(),
            nn.Upsample(scale_factor=2, mode="nearest"), nn.Conv1d(16, 2, 7, padding=3),
        )

    def forward(self, x):
        return self.decoder(self.encoder(x))


def reconstruction_loss(prediction, target, frequency_weight):
    loss = nn.functional.mse_loss(prediction, target)
    if not frequency_weight:
        return loss
    # Compare spectra of the complex baseband waveform in unitary normalization.
    predicted_iq = torch.complex(prediction[:, 0], prediction[:, 1])
    target_iq = torch.complex(target[:, 0], target[:, 1])
    difference = (torch.fft.fft(predicted_iq, norm="ortho").abs()
                  - torch.fft.fft(target_iq, norm="ortho").abs())
    return loss + frequency_weight * difference.square().mean()
