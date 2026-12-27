"""Optional RF descriptors and spectral summaries for the V3 comparator."""

import torch
from torch import nn

from .core import rrc
from .spectranet import SpectraNet

SAMPLES_PER_SYMBOL = 4
MATCHED_FILTER = torch.from_numpy(rrc()).float()
FEATURE_WIDTHS = {"raw": 0, "physical": 7, "frequency": 16, "hybrid": 23, "symbol": 19, "hybrid_symbol": 42}


def symbol_strengths(iq):
    """Summarise symbol amplitudes after matched filtering and blind symbol timing.

    Amplitudes do not depend on carrier phase, and the window's own power sets the
    scale. This needs the simulator's pulse shape and 4 samples per symbol.
    """
    taps = MATCHED_FILTER.to(iq.device).expand(2, 1, -1)
    filtered = nn.functional.conv1d(iq, taps, padding=taps.shape[-1]//2, groups=2)
    edge = taps.shape[-1]//2
    power = filtered.square().sum(1)[:, edge:-edge]
    symbols = power.shape[1]//SAMPLES_PER_SYMBOL
    power = power[:, :symbols*SAMPLES_PER_SYMBOL].reshape(len(iq), symbols, SAMPLES_PER_SYMBOL)
    # Average power peaks at the sampling offset that lines up with the symbols.
    timing = power.mean(1).argmax(1)[:, None, None].expand(-1, symbols, 1)
    power = power.gather(2, timing).squeeze(2)
    power = power/power.mean(1, keepdim=True).clamp_min(1e-12)
    levels = torch.linspace(0, 1, 17, device=iq.device)
    return torch.cat((torch.quantile(power.clamp_min(1e-12).sqrt(), levels, dim=1).T,
                      power.square().mean(1, keepdim=True), power.pow(3).mean(1, keepdim=True)), dim=1)


def radio_features(iq, mode):
    # Keep cumulative moments and FFT in float32 under AMP.
    with torch.autocast(iq.device.type, enabled=False):
        samples = torch.complex(iq[:, 0].float(), iq[:, 1].float())
        descriptors = []
        if mode in ("physical", "hybrid", "hybrid_symbol"):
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
        if mode in ("frequency", "hybrid", "hybrid_symbol"):
            taper = torch.hann_window(iq.shape[-1], device=iq.device)
            power = torch.fft.fftshift(torch.fft.fft(samples*taper, norm="ortho"), dim=1).abs().square()
            bands = nn.functional.adaptive_avg_pool1d(power[:, None, :], 16).squeeze(1)
            descriptors.append(torch.log1p(bands))
        if mode in ("symbol", "hybrid_symbol"):
            descriptors.append(symbol_strengths(iq.float()))
        return torch.cat(descriptors, dim=1)


class HybridSpectraNet(SpectraNet):
    def __init__(self, classes, latent, mode, temporal_decoder=False):
        super().__init__(classes, latent)
        self.mode = mode
        width = FEATURE_WIDTHS[mode]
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
