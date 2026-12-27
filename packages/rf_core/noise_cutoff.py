"""Rejection cutoffs per estimated noise level, fitted on known calibration windows only."""

from types import SimpleNamespace

import numpy as np

from .core import calibrate, metrics, operating_point

# The simulator uses 4 samples per symbol and 0.35 rolloff, so signal energy ends
# at 0.169 cycles/sample. The margin covers frequency offset and taper width.
SIGNAL_EDGE = .2


def estimate_snr(iq, low, high):
    """Estimate SNR in dB from out-of-band power, limited to the calibrated range.

    This needs white noise and the simulator's bandwidth. It uses no label, model
    or reference signal, so it treats known and unknown modulations alike.
    """
    samples = iq[:, 0].astype(np.float64) + 1j*iq[:, 1]
    spectrum = np.abs(np.fft.fft(samples*np.hanning(samples.shape[1]), axis=1))**2
    outside = np.abs(np.fft.fftfreq(samples.shape[1])) >= SIGNAL_EDGE
    noise = np.maximum(spectrum[:, outside].mean(1), np.finfo(float).tiny)
    signal = (spectrum[:, ~outside].mean(1)-noise) * (~outside).mean()
    return np.clip(10*np.log10(np.maximum(signal/noise, 1e-12)), low, high)


def fit_policies(scores, estimates, rows, fpr):
    """Fit one cutoff per noise level for each score, using calibration windows."""
    levels = sorted({row["snr"] for row in rows})
    groups = [row["group"] for row in rows]
    return {name: calibrate(values, estimates, SimpleNamespace(snrs=levels, fpr=fpr), "estimated", groups)
            for name, values in scores.items()}


def cutoffs(policy, estimates):
    return np.array([operating_point(policy, value)[0] for value in estimates])


def evaluate(policies, scores, estimates, rows, unknown, labels, predicted):
    """Compare per-level cutoffs with the single cutoff on the same scores."""
    nominal = np.array([row["snr"] for row in rows])
    channels = np.array([row["channel"] for row in rows])
    everything = np.ones(len(rows), dtype=bool)
    scopes = {"overall": {"all": everything},
              "snr": {str(level): nominal == level for level in sorted(set(nominal))},
              "channel": {name: channels == name for name in sorted(set(channels))},
              "holdout": {name: (labels == name) | ~unknown for name in sorted(set(labels[unknown]))}}
    report, rejected = {}, {}
    for name, values in scores.items():
        rejected[name] = values > cutoffs(policies[name], estimates)
        decisions = {"single": values > policies[name]["global_threshold"], "per_level": rejected[name]}
        report[name] = {kind: {scope: {key: metrics(values[mask], decision[mask], unknown[mask], labels[mask],
                                                     predicted[mask]) for key, mask in masks.items()}
                               for scope, masks in scopes.items()} for kind, decision in decisions.items()}
    error = np.abs(estimates-nominal)
    return {"metrics": report, "estimate_mae_db": {
        "known": float(error[~unknown].mean()), "unknown": float(error[unknown].mean())}}, rejected
