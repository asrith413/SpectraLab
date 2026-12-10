"""Source-separated V3 synthetic I/Q corpora and pre-training provenance."""

import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.signal import upfirdn

from .core import SYMBOL_COUNTS, add_noise, rrc, sha, symbol_map, write_json
from .study import SCIENCE_FILES, digest, revision

RESEARCH_FILES = (*SCIENCE_FILES, "packages/rf_core/offline_research.py", "packages/rf_core/research_fit.py",
                  "packages/rf_core/research_data.py", "packages/rf_core/spectranet.py",
                  "packages/rf_core/hybrid.py", "packages/rf_core/research_models.py",
                  "scripts/run_v3_research.py")
CLASSES = ("BPSK", "QPSK", "16QAM")
HOLDOUT = "64QAM+4PAM"
SNRS = (-12, -6, 0, 6, 12, 18)


def waveform(label, length, rng):
    symbols = symbol_map(label)[rng.integers(0, SYMBOL_COUNTS[label], length//4+32)]
    start = 56 + int(rng.integers(0, 4))
    return upfirdn(rrc(), symbols, up=4)[start:start+length]


def channel(wave, rng, condition):
    t = np.arange(len(wave))
    rotated = wave * rng.uniform(.8, 1.2) * np.exp(1j*(rng.uniform(-np.pi, np.pi)+2*np.pi*rng.uniform(-.003, .003)*t))
    if condition == "awgn":
        return rotated
    if condition not in ("rayleigh", "rician"):
        raise ValueError(f"Unknown channel {condition}.")
    # A short multipath channel with a common Doppler phase ramp and a small IQ gain mismatch.
    delay = np.array([0, 2, 5])
    taps = (rng.normal(size=3)+1j*rng.normal(size=3))*np.sqrt(np.array([.7,.2,.1])/2)
    if condition == "rician":
        taps = taps / np.sqrt(5)
        taps[0] += np.sqrt(4/5)
    out = np.convolve(rotated, np.bincount(delay, weights=taps.real)+1j*np.bincount(delay,weights=taps.imag))[:len(wave)]
    out *= np.exp(2j*np.pi*rng.uniform(-.001, .001)*t)
    mismatch = rng.uniform(-.07, .07)
    return out.real*(1+mismatch)+1j*out.imag*(1-mismatch)


def make_phase(seed, split_counts, length, channels, target, *, group_offset=0):
    observed, clean, rows = [], [], []
    for split, count in split_counts.items():
        labels = CLASSES if split != "test" else (*CLASSES, *HOLDOUT.split("+"))
        for label in labels:
            domain = int.from_bytes(hashlib.sha256(f"{split}/{label}".encode()).digest()[:4], "little")
            for group in range(group_offset, group_offset+count):
                rng = np.random.default_rng(np.random.SeedSequence([seed, domain, group]))
                condition = channels[group % len(channels)]
                reference = channel(waveform(label, length, rng), rng, condition)
                iq = np.stack((reference.real, reference.imag)).astype(np.float32)
                key = f"v3-{seed}-{split}-{label}-{group}"
                for snr in SNRS:
                    sample, realized = add_noise(iq, snr, int(rng.integers(0, 2**31)))
                    observed.append(sample)
                    clean.append(iq)
                    rows.append({"id": f"{key}:{snr}", "group": key, "label": label, "split": split,
                                 "channel": condition, "snr": snr, "realized": float(realized)})
    np.savez(target.with_suffix(".npz"), iq=np.stack(observed), reference_iq=np.stack(clean))
    write_json(target.with_suffix(".json"), rows)


def make_dataset(root, spec, approved, plan_sha):
    if root.exists():
        saved = json.loads((root/"dataset-manifest.json").read_text())
        if (saved["plan_sha256"] != plan_sha or saved["spec"] != spec
                or saved["code"] != digest(Path("."), RESEARCH_FILES)
                or saved["profiles"] != approved):
            raise ValueError("Dataset configuration or source changed. Choose a fresh output root.")
        return
    root.mkdir(parents=True)
    make_phase(spec["dataset_seed"], {"train":spec["training_sources"],"validation":20,"calibration":32},
               spec["length"], spec["development_channels"], root/"development")
    make_phase(spec["dataset_seed"], {"test":32}, spec["length"], spec["test_channels"], root/"test")
    files = ("development.npz", "development.json", "test.npz", "test.json")
    write_json(root/"dataset-manifest.json", {"source": "SpectraLab V3 synthetic generator",
        "license": "Original simulation by the SpectraLab project",
        "grouping": "Independent waveform per phase, label and source seed before noise variants",
        "known": list(CLASSES), "holdout": HOLDOUT, "files": digest(root, files),
        "plan_sha256": plan_sha, "code": digest(Path("."), RESEARCH_FILES), "profiles": approved,
        "spec": spec, "revision": revision()})
