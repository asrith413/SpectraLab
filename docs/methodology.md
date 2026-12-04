# Data and methodology

The primary experiment generates BPSK, QPSK, 8PSK, and 16QAM with 4 samples per symbol at 200 kS/s. It uses a unit-energy root-raised-cosine filter with 0.35 rolloff and 10-symbol span. The source generator adds a bounded carrier phase offset, frequency offset, and gain. The central 128 complex samples form a window, with a randomized sample alignment. Every noise variant of one source remains in its assigned split.

Complex AWGN uses half the total target noise power in each channel. Nominal target SNR is the independent variable for primary evaluation. The manifest also stores the realized finite-window SNR and received power. The application reports estimated SNR separately. Public playground windows use independent sources and a reproducible browser PRNG; slider changes preserve the source and variates and vary the noise scale.

The input norm is the RMS of complex magnitudes. Both sides of each training pair use the scale from the received input. AE training reconstructs the normalized noisy observation. DAE training reconstructs the aligned reference. Both use the normalized received-to-reconstruction MSE at inference. A separate CNN estimates nominal SNR. The classifier is exposed only when the calibrated detector accepts the signal.

Known calibration is independent of training and validation. The upper empirical quantile uses the higher observation. Estimated-SNR bins are fit using a frozen estimator and the same support rule at inference. Bins fall back to the global known threshold when the estimate is missing, outside support, or has too few calibration samples. Framework reports use nominal SNR for all per-SNR test panels.

Every final window has equal weight. Where available, intervals are 95% percentile intervals from 200 source-group bootstrap resamples. Per-class subsets contain one detection label, so their binary AUROC and AP are unavailable with an explicit reason. Average precision follows the scikit-learn definition. Raw-score AUROC depends only on ranking within the same evaluation and therefore stays fixed across calibration thresholds. Unknown modulation is a statistical hypothesis. The single synthetic fold cannot establish performance on over-the-air captures.

## Numeric interchange

Choose NPY or NPZ. Accepted dimensions are `[N, 2, 128]` in `iq` and optional aligned `reference_iq`. One-dimensional integer `class_ids` can be mapped through the JSON manifest. Bounds are 10,000 windows and 32 MiB compressed and decompressed. Supply a UTF-8 JSON object alongside the array files when metadata is available.

```json
{
  "sample_rate": 200000,
  "snr_origin": "nominal simulation target",
  "classes": {"0": "QPSK"},
  "samples": [
    {"id": "window-0", "label": "QPSK", "group": "capture-0", "split": "train", "snr": 6, "realized": 5.8}
  ]
}
```

List exactly one sample entry per window. A compatible training import must have aligned references, verified grouping across train, validation, calibration, and test, and full nominal class/SNR coverage for the selected protocol. A dataset without reliable group IDs remains available for inspection. If splitting long recordings upstream, retain a stable capture ID and assign captures before cropping.

## Historical RadioML conversion

For a locally trusted RadioML 2016.10A pickle, run the offline helper after verifying the file provenance.

```sh
uv run python scripts/convert_radioml.py ./RML2016.10a_dict.pkl ./radioml-inspection.npz --trust-local-pickle --per-cell 25
```

Import the resulting NPZ and companion JSON. The historical benchmark's SNR labels are nominal. Its unrelated captures lack dependable aligned references or source groups and are intended for inspection in this application.
