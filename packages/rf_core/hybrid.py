"""Optional RF descriptors and spectral summaries for the V3 comparator."""

import torch
from torch import nn

from .spectranet import SpectraNet


def radio_features(iq, mode):
    # Keep cumulative moments and FFT in float32 under AMP.
    with torch.autocast(iq.device.type, enabled=False):
        samples = torch.complex(iq[:, 0].float(), iq[:, 1].float())
        descriptors = []
        if mode in ("physical", "hybrid"):
            centered = samples - samples.mean(1, keepdim=True)
            magnitude = centered.abs()
            second = centered.square().mean(1)
            power = magnitude.square().mean(1)
            c40 = centered.pow(4).mean(1) - 3*second.square()
            c42 = magnitude.pow(4).mean(1) - second.abs().square() - 2*power.square()
            phase_step = centered[:, 1:] * centered[:, :-1].conj()
            phase_step = phase_step / phase_step.abs().clamp_min(1e-6)
            descriptors.append(torch.stack((magnitude.mean(1), magnitude.std(1, correction=0),
                                            c40.abs(), c42, phase_step.real.mean(1), phase_step.imag.mean(1),
                                            magnitude.amax(1)), dim=1))
        if mode in ("frequency", "hybrid"):
            taper = torch.hann_window(iq.shape[-1], device=iq.device)
            power = torch.fft.fftshift(torch.fft.fft(samples*taper, norm="ortho"), dim=1).abs().square()
            bands = nn.functional.adaptive_avg_pool1d(power[:, None, :], 16).squeeze(1)
            descriptors.append(torch.log1p(bands))
        return torch.cat(descriptors, dim=1)


class HybridSpectraNet(SpectraNet):
    def __init__(self, classes, latent, mode, temporal_decoder=False):
        super().__init__(classes, latent)
        self.mode = mode
        width = {"raw": 0, "physical": 7, "frequency": 16, "hybrid": 23}[mode]
        self.register_buffer("feature_mean", torch.zeros(width))
        self.register_buffer("feature_scale", torch.ones(width))
        self.fusion = nn.Sequential(nn.Linear(latent+width, latent), nn.LayerNorm(latent), nn.GELU()) if width else None
        self.waveform = nn.Sequential(nn.Conv1d(64, 8, 1), nn.GELU(), nn.Conv1d(8, 2, 3, padding=1)) if temporal_decoder else None

    @torch.no_grad()
    def fit_scaler(self, training):
        if self.fusion is not None:
            descriptors = radio_features(training, self.mode)
            self.feature_mean.copy_(descriptors.mean(0))
            self.feature_scale.copy_(descriptors.std(0, correction=0).clamp_min(1e-5))

    def forward(self, iq, reconstruct=False):
        sequence = self.encode(iq)
        embedding = self.pool(sequence)
        if self.fusion is not None:
            descriptors = (radio_features(iq, self.mode) - self.feature_mean)/self.feature_scale
            embedding = self.fusion(torch.cat((embedding, descriptors), dim=1))
        result = self.heads(embedding, iq.shape[-1], reconstruct and self.waveform is None)
        if reconstruct and self.waveform is not None:
            result["reconstruction"] = nn.functional.interpolate(
                self.waveform(sequence), size=iq.shape[-1], mode="linear", align_corners=False)
        return result
