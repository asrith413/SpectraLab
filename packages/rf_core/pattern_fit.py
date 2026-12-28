"""Score how badly a signal fits the symbol pattern of the known type it was assigned.

The score uses known patterns only. It needs the simulator's pulse shape, 4 samples
per symbol and a small carrier offset, and enough symbols to fit a filter (512 samples).
"""

import numpy as np
from scipy.signal import fftconvolve

from . import noise_cutoff
from .core import rrc, symbol_map

SAMPLES_PER_SYMBOL = 4
EDGE = 20             # Samples at each end that the matched filter cannot fill.
FILTER_SYMBOLS = 3    # Echo-correction filter length.
COMPONENTS = 4        # Signal directions kept before correction.
MAX_OFFSET = .02      # Largest carrier offset searched, in cycles per symbol.
ORDERS = {"BPSK": 2, "QPSK": 4, "16QAM": 4}
SCALES = np.linspace(.7, 1.05, 8)


def matched(iq):
    samples = iq[:, 0].astype(np.float64) + 1j*iq[:, 1]
    return fftconvolve(samples, rrc()[None], mode="same", axes=1)[:, EDGE:-EDGE]


def unit_power(symbols):
    return symbols/np.sqrt((np.abs(symbols)**2).mean(1, keepdims=True))


def plain_symbols(filtered):
    """Take one sample per symbol at the offset with the most average power."""
    usable = filtered.shape[1]//SAMPLES_PER_SYMBOL*SAMPLES_PER_SYMBOL
    phases = filtered[:, :usable].reshape(len(filtered), -1, SAMPLES_PER_SYMBOL)
    timing = (np.abs(phases)**2).mean(1).argmax(1)
    return unit_power(np.take_along_axis(phases, timing[:, None, None], 2)[:, :, 0])


def carrier_offset(samples, order, limit):
    """Strongest spectral line of samples**order, as cycles per sample and its phase."""
    size = 8*samples.shape[1]
    spectrum = np.fft.fft(samples**order, size, axis=1)
    offsets = np.fft.fftfreq(size)/order
    spectrum[:, np.abs(offsets) > limit] = 0
    peak = np.abs(spectrum).argmax(1)
    return offsets[peak][:, None], np.angle(spectrum[np.arange(len(samples)), peak])[:, None]


def corrected_symbols(filtered, iterations=10):
    """Undo echoes with the short filter whose output looks least like noise.

    Symbols are more regular than noise or overlapping echoes, so the filter that
    minimises kurtosis recovers them without knowing the channel or signal type.
    Carrier drift is removed first and restored after: with drift, two overlapping
    BPSK echoes in quadrature look like one regular signal.
    """
    drift, _ = carrier_offset(filtered, 2, MAX_OFFSET/SAMPLES_PER_SYMBOL)
    filtered = filtered*np.exp(-2j*np.pi*drift*np.arange(filtered.shape[1]))
    half = filtered[:, ::2]
    taps = 2*FILTER_SYMBOLS
    count = (half.shape[1]-taps)//2 + 1
    delayed = np.stack([half[:, i:i+2*count-1:2] for i in range(taps)], 1)
    values, vectors = np.linalg.eigh(delayed @ delayed.conj().transpose(0, 2, 1)/count)
    values, vectors = values[:, -COMPONENTS:], vectors[:, :, -COMPONENTS:]
    white = vectors.conj().transpose(0, 2, 1) @ delayed/np.sqrt(np.maximum(values, 1e-9))[:, :, None]
    pseudo = white @ white.transpose(0, 2, 1)/count  # Nonzero for one-dimensional types such as BPSK.
    best, output = np.full(len(filtered), np.inf), np.empty((len(filtered), count), complex)
    for start in range(COMPONENTS):
        weights = np.zeros((len(filtered), COMPONENTS, 1), complex)
        weights[:, start] = 1
        for _ in range(iterations):
            symbols = weights.conj().transpose(0, 2, 1) @ white
            square = (symbols.conj()**2).mean(2, keepdims=True)
            weights = ((white*np.abs(symbols)**2) @ symbols.conj().transpose(0, 2, 1)/count
                       - 2*weights - square*(pseudo @ weights.conj()))
            weights /= np.linalg.norm(weights, axis=1, keepdims=True)
        symbols = unit_power((weights.conj().transpose(0, 2, 1) @ white)[:, 0])
        kurtosis = (np.abs(symbols)**4).mean(1) - 2 - np.abs((symbols**2).mean(1))**2
        better = kurtosis < best
        best[better], output[better] = kurtosis[better], symbols[better]
    return output*np.exp(2j*np.pi*drift*SAMPLES_PER_SYMBOL*np.arange(count))


def misfit(symbols, label):
    """Smallest share of received power left after fitting one known pattern."""
    points, order = symbol_map(label), ORDERS[label]
    offset, angle = carrier_offset(symbols, order, MAX_OFFSET)
    phase = (angle - np.angle((points**order).mean()))/order
    aligned = symbols*np.exp(-1j*(2*np.pi*offset*np.arange(symbols.shape[1]) + phase))
    return np.min([(np.abs(aligned[:, :, None]-scale*points)**2).min(2).mean(1) for scale in SCALES], axis=0)


def pattern_misfits(iq, labels=tuple(ORDERS), batch=256):
    """Misfit to each known type, keeping the better of plain and echo-corrected symbols."""
    if iq.shape[2] < 256:
        raise ValueError("Pattern fitting needs at least 256 samples per window.")
    parts = []
    for start in range(0, len(iq), batch):
        filtered = matched(iq[start:start+batch])
        versions = plain_symbols(filtered), corrected_symbols(filtered)
        parts.append(np.stack([np.minimum(*(misfit(version, label) for version in versions)) for label in labels], 1))
    return np.concatenate(parts)


def echo_strength(iq):
    """Unevenness of the in-band spectrum once the pulse shape and noise are divided out.

    Echoes boost some frequencies and weaken others. All modulations here share one
    pulse shape, so the measure does not depend on the signal type.
    """
    size = iq.shape[2]
    frequency = np.fft.fftfreq(size)
    samples = iq[:, 0].astype(np.float64) + 1j*iq[:, 1]
    power = np.abs(np.fft.fft(samples*np.hanning(size), axis=1))**2
    pulse = np.abs(np.fft.fft(rrc(), size))**2
    noise = power[:, np.abs(frequency) >= .2].mean(1)
    edges = np.linspace(-.13, .13, 9)
    masks = [(frequency >= low) & (frequency < high) for low, high in zip(edges, edges[1:])]
    bands = np.stack([(power[:, mask].mean(1)-noise)/pulse[mask].mean() for mask in masks], 1)
    floor = .02*np.abs(bands).mean(1, keepdims=True)
    return np.log(np.maximum(bands, np.maximum(floor, 1e-12))).std(1)


class PatternDetector:
    """Flag windows that fit their assigned type worse than comparable known windows.

    Comparable means the same estimated noise level, echo strength and assigned type.
    A group with too few calibration windows falls back to a coarser one.
    """

    def __init__(self, misfits, estimates, echoes, types, rows, fpr, minimum=40):
        self.snrs = sorted({row["snr"] for row in rows})
        self.edges = [(low+high)/2 for low, high in zip(self.snrs, self.snrs[1:])]
        levels = np.digitize(estimates, self.edges)
        self.echo_edges = {level: np.quantile(echoes[levels == level], (1/3, 2/3)) for level in np.unique(levels)}
        keys = self.groups(estimates, echoes, types)
        self.references = [{key: np.sort(misfits[column == key]) for key in np.unique(column)
                            if (column == key).sum() >= minimum} for column in keys]
        ranks = self.ranks(misfits, estimates, echoes, types)
        self.policy = noise_cutoff.fit_policies({"pattern": ranks}, estimates, rows, fpr)["pattern"]

    def groups(self, estimates, echoes, types):
        levels = np.digitize(estimates, self.edges)
        strength = np.zeros(len(levels), dtype=int)
        for level in np.unique(levels):
            if level not in self.echo_edges:
                raise ValueError("Every noise level needs known calibration windows.")
            selected = levels == level
            strength[selected] = np.digitize(echoes[selected], self.echo_edges[level])
        return levels*9 + strength*3 + types, levels*3 + strength, levels

    def ranks(self, misfits, estimates, echoes, types):
        ranks = np.full(len(misfits), np.nan)
        for column, references in zip(self.groups(estimates, echoes, types), self.references, strict=True):
            for key, reference in references.items():
                selected = (column == key) & np.isnan(ranks)
                ranks[selected] = np.searchsorted(reference, misfits[selected], side="right")/len(reference)
        if np.isnan(ranks).any():
            raise ValueError("A noise level has too few known calibration windows.")
        return ranks

    def flag(self, misfits, estimates, echoes, types):
        ranks = self.ranks(misfits, estimates, echoes, types)
        return ranks, ranks > noise_cutoff.cutoffs(self.policy, estimates)
