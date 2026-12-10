"""Reproducible baseband data, detectors, and evaluation shared by all entry points."""
import hashlib
import json
import math
import platform
import subprocess
from pathlib import Path
from typing import Literal

import numpy as np
import scipy
import torch
from pydantic import BaseModel, Field, model_validator
from scipy.signal import upfirdn
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from torch import nn

from .models import BottleneckReconstructor, MLPPredictor, ResidualPredictor, reconstruction_loss
from .open_set import energy, feature_scores, fit_feature_scores

CLASSES = ("BPSK", "QPSK", "8PSK", "16QAM", "4PAM", "16PSK", "64QAM")
SNRS = (-12, -6, 0, 6, 12, 18)
PARTITIONS = ("train", "validation", "calibration", "test")
MODES = ("global", "oracle", "estimated")
RATE = 200_000
VERSION = "input-rms-v1"
SCORE = "normalized-input-reconstruction-mse-v1"
CONFIDENCE_SCORE = "one-minus-max-known-softmax-v1"
METHODS = ("ae", "dae", "cnn")
QUANTILE = "higher"
SCORE_DEFINITIONS = {
    "ae": SCORE, "dae": SCORE, "cnn": CONFIDENCE_SCORE,
    "energy": "negative-temperature-logsumexp-v1",
    "mahalanobis": "minimum-squared-regularized-mahalanobis-v1",
    "prototype": "minimum-squared-euclidean-prototype-v1",
}
FEATURE_METHODS = ("mahalanobis", "prototype")
SCORE_DESCRIPTIONS = {
    "energy": "Negative temperature-scaled log-sum-exp of known-class logits",
    "mahalanobis": "Squared distance to the nearest known-class centroid with regularized covariance",
    "prototype": "Squared Euclidean embedding distance to the nearest known-class centroid",
}


def detector_files(bundle):
    try:
        method, mode = bundle.split("-")
    except ValueError as exc:
        raise ValueError("Detector bundle is unavailable.") from exc
    if method not in SCORE_DEFINITIONS or mode not in MODES:
        raise ValueError("Detector bundle is unavailable.")
    weights = (method.upper()+".pt",) if method in ("ae", "dae") else ()
    statistics = ("embedding.json",) if method in FEATURE_METHODS else ()
    return ("manifest.json", "calibration.json", "classifier.pt", "snr.pt", *weights, *statistics)


class ModelOptions(BaseModel):
    classifier: Literal["cnn", "residual_cnn", "mlp"] = "cnn"
    reconstruction: Literal["historical", "bottleneck", "residual_bottleneck"] = "historical"
    bottleneck: Literal[16, 32, 64, 128] = 32
    denoising_frequency_weight: float = Field(0, ge=0, le=1)
    mlp_widths: list[int] = Field(default_factory=lambda: [128, 64], min_length=1, max_length=4)
    mlp_dropout: float = Field(0.1, ge=0, le=0.5)
    open_set_scores: list[Literal["energy", "mahalanobis", "prototype"]] = Field(default_factory=list, max_length=3)
    energy_temperature: float = Field(1, ge=0.05, le=20)
    covariance_shrinkage: float = Field(0.1, gt=0, le=1)

    @model_validator(mode="after")
    def validate_models(self):
        if any(width < 8 or width > 256 for width in self.mlp_widths):
            raise ValueError("MLP layer widths must be within 8 to 256.")
        if len(set(self.open_set_scores)) != len(self.open_set_scores):
            raise ValueError("Open-set scores must be unique.")
        return self

    @property
    def methods(self):
        return (*METHODS, *self.open_set_scores)


class Config(ModelOptions):
    seed: int = Field(42, ge=0, le=2**31 - 1)
    epochs: int = Field(10, ge=2, le=40)
    sources: int = Field(160, ge=80, le=600)
    fpr: float = Field(.10, ge=.02, le=.25)
    known: list[str] = ["BPSK", "QPSK", "16QAM"]
    unknown: list[str] = ["8PSK"]
    dataset_id: str = "generate"
    latent: int = Field(32, ge=8, le=64)
    snrs: list[int] = list(SNRS)

    @model_validator(mode="after")
    def protocol(self):
        classes = self.known + self.unknown
        if not self.known or not self.unknown or len(set(classes)) != len(classes):
            raise ValueError("Choose distinct known and held-out classes.")
        if not set(classes) <= set(CLASSES):
            raise ValueError("Choose one of the supported pilot classes.")
        if len(self.snrs) < 3 or self.snrs != sorted(set(self.snrs)) or not set(self.snrs) <= set(SNRS):
            raise ValueError("Choose at least three unique, ascending pilot SNR levels.")
        return self


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, data):
    Path(path).write_text(json.dumps(data, allow_nan=False, separators=(",", ":")), encoding="utf-8")


def rrc(sps=4, span=10, rolloff=.35):
    t = np.arange(-span * sps // 2, span * sps // 2 + 1) / sps
    h = np.zeros_like(t, dtype=float)
    at_zero = t == 0
    at_corner = np.isclose(np.abs(t), 1 / (4 * rolloff))
    regular = ~(at_zero | at_corner)
    x = t[regular]
    h[regular] = (np.sin(np.pi * x * (1-rolloff)) + 4*rolloff*x*np.cos(np.pi*x*(1+rolloff))) / (np.pi*x*(1-(4*rolloff*x)**2))
    h[at_zero] = 1-rolloff+4*rolloff/np.pi
    corner = np.pi/(4*rolloff)
    h[at_corner] = rolloff/np.sqrt(2) * ((1+2/np.pi)*np.sin(corner)+(1-2/np.pi)*np.cos(corner))
    return h / np.linalg.norm(h)


SYMBOL_COUNTS = {"BPSK":2, "QPSK":4, "8PSK":8, "16PSK":16, "4PAM":4, "16QAM":16, "64QAM":64}


def symbol_map(label):
    m = SYMBOL_COUNTS[label]
    indices = np.arange(m)
    if label.endswith("QAM"):
        side = math.isqrt(m)
        grid = np.arange(-(side-1), side, 2)
        return (grid[indices // side] + 1j * grid[indices % side]) / np.sqrt(2*(m-1)/3)
    if label == "4PAM":
        return (np.array([-3, -1, 1, 3], dtype=complex) / np.sqrt(5))
    return np.exp(1j*(2*np.pi*indices/m + (np.pi/4 if m == 4 else 0)))


def reference(label, rng):
    symbols = rng.integers(0, SYMBOL_COUNTS[label], 60)
    modulation = symbol_map(label)[symbols]
    start = 56 + int(rng.integers(0, 4))
    waveform = upfirdn(rrc(), modulation, up=4)[start:start+128]
    phase, offset = rng.uniform(-np.pi, np.pi), rng.uniform(-.003, .003)
    waveform *= rng.uniform(.8, 1.2) * np.exp(1j * (phase + 2*np.pi*offset*np.arange(128)))
    return np.stack([waveform.real, waveform.imag]).astype(np.float32)


def add_noise(ref, target, seed):
    rng = np.random.default_rng(seed)
    power = float(np.mean(np.sum(ref.astype(np.float64)**2, axis=0)))
    noise = rng.standard_normal(ref.shape) * np.sqrt(power / (2 * 10**(target/10)))
    observed = (ref + noise).astype(np.float32)
    actual_noise = float(np.mean(np.sum((observed.astype(np.float64)-ref)**2, axis=0)))
    return observed, 10*np.log10(power/actual_noise)


def generate(cfg):
    rng = np.random.default_rng(cfg.seed)
    begin, v_end, c_end = (int(cfg.sources*x) for x in (.50, .625, .8125))
    iq, refs, rows = [], [], []
    for label in cfg.known + cfg.unknown:
        order = rng.permutation(cfg.sources)
        for i, rank in enumerate(order):
            split = ("train" if rank < begin else "validation" if rank < v_end
                     else "calibration" if rank < c_end else "test")
            if label in cfg.unknown:
                if rank < c_end:
                    continue
                split = "test"
            group = f"{label}-{i:04}"
            ref = reference(label, rng)
            for snr in cfg.snrs:
                seed = int(rng.integers(0, 2**31 - 1))
                observed, measured = add_noise(ref, snr, seed)
                rows.append(dict(id=f"{group}:{snr}", group=group, label=label, split=split,
                                 snr=snr, realized=float(measured), noise_seed=seed,
                                 received_power=float(np.mean(np.sum(observed**2, axis=0)))))
                iq.append(observed)
                refs.append(ref)
    validate_split(rows, cfg)
    return np.stack(iq), np.stack(refs), rows


def validate_split(rows, cfg, partitions=PARTITIONS):
    groups = {}
    identifiers = set()
    for row in rows:
        if row["id"] in identifiers:
            raise ValueError("Sample identifiers must be unique.")
        identifiers.add(row["id"])
        group = row.get("group")
        if row["split"] not in partitions:
            raise ValueError("Unexpected partition in this dataset phase.")
        if not group or groups.setdefault(group, row["split"]) != row["split"]:
            raise ValueError("Source groups are missing or overlap partitions.")
        if row["label"] in cfg.unknown and row["split"] != "test":
            raise ValueError("Final unknown classes must be excluded from development.")
    for split in partitions:
        expected = set(cfg.known + (cfg.unknown if split == "test" else []))
        for snr in cfg.snrs:
            available = {r["label"] for r in rows if r["split"] == split and r["snr"] == snr}
            if not expected <= available:
                raise ValueError(f"Missing class coverage at {snr} dB in {split}.")


def normalize(iq, ref=None):
    scale = np.sqrt(np.mean(np.sum(iq.astype(np.float64)**2, axis=1), axis=-1))[:, None, None]
    if not np.isfinite(scale).all() or (scale < 1e-7).any():
        raise ValueError("Every window must have finite, nonzero I/Q power.")
    received = (iq / scale).astype(np.float32)
    return received, (ref / scale).astype(np.float32) if ref is not None else None


class Reconstructor(nn.Module):
    def __init__(self, latent=32):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv1d(2, 32, 7, 2, 3), nn.ReLU(),
            nn.Conv1d(32, 64, 5, 2, 2), nn.ReLU(),
            nn.Conv1d(64, 128, 3, 2, 1), nn.ReLU(),
            nn.Conv1d(128, latent, 3, 1, 1), nn.ReLU(),
            nn.Upsample(scale_factor=2, mode="nearest"), nn.Conv1d(latent, 64, 3, 1, 1), nn.ReLU(),
            nn.Upsample(scale_factor=2, mode="nearest"), nn.Conv1d(64, 32, 5, 1, 2), nn.ReLU(),
            nn.Upsample(scale_factor=2, mode="nearest"), nn.Conv1d(32, 2, 7, 1, 3),
        )

    def forward(self, x):
        return self.layers(x)


class Predictor(nn.Module):
    def __init__(self, outputs):
        super().__init__()
        self.features = nn.Sequential(nn.Conv1d(2, 16, 7, 2, 3), nn.ReLU(),
                                      nn.Conv1d(16, 32, 5, 2, 2), nn.ReLU(),
                                      nn.AdaptiveAvgPool1d(1), nn.Flatten())
        self.head = nn.Linear(32, outputs)

    def forward(self, x):
        return self.head(self.features(x))


def build_classifier(cfg):
    if cfg.classifier == "residual_cnn":
        return ResidualPredictor(len(cfg.known))
    if cfg.classifier == "mlp":
        return MLPPredictor(len(cfg.known), cfg.mlp_widths, cfg.mlp_dropout)
    return Predictor(len(cfg.known))


def build_reconstructor(cfg):
    if cfg.reconstruction == "historical":
        return Reconstructor(cfg.latent)
    return BottleneckReconstructor(cfg.bottleneck, cfg.reconstruction == "residual_bottleneck")


def fit(model, x, y, train, validation, cfg, name, emit, cancelled, loss):
    rng = np.random.default_rng(cfg.seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002)
    best, snapshot = float("inf"), None
    for epoch in range(1, cfg.epochs+1):
        model.train()
        for batch in np.array_split(rng.permutation(train), math.ceil(len(train)/96)):
            if cancelled():
                raise InterruptedError("Cancelled at a training step.")
            optimizer.zero_grad()
            step = loss(model(x[batch]), y[batch])
            step.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            val = float(loss(model(x[validation]), y[validation]))
        if not math.isfinite(val):
            raise ValueError("Training produced a non-finite validation loss.")
        if val < best:
            best, snapshot = val, {k: v.detach().clone() for k, v in model.state_dict().items()}
        emit(name, epoch, cfg.epochs, val)
    model.load_state_dict(snapshot)
    return model.eval()


def threshold(scores, fpr):
    return float(np.quantile(scores, 1-fpr, method=QUANTILE))


def calibrate(scores, snrs, cfg, mode, source_groups=None):
    edges = [(a+b)/2 for a,b in zip(cfg.snrs,cfg.snrs[1:])]
    cells = np.digitize(snrs, edges)
    in_range = np.isfinite(snrs) & (snrs >= cfg.snrs[0]) & (snrs <= cfg.snrs[-1])
    global_cut = threshold(scores, cfg.fpr)
    min_count = max(12, math.ceil(1/cfg.fpr))
    groups = np.asarray(source_groups) if source_groups is not None else None
    bins = []
    for i, nominal in enumerate(cfg.snrs):
        mask = (cells == i) & in_range
        chosen = scores[mask]
        group_count = len(set(groups[mask])) if groups is not None else None
        fallback = len(chosen) < min_count or (group_count is not None and group_count < min_count)
        bins.append(dict(snr=nominal, count=len(chosen), source_groups=group_count,
                         threshold=global_cut if fallback else threshold(chosen, cfg.fpr), fallback=fallback))
    return dict(mode=mode, target=cfg.fpr, global_threshold=global_cut, count=len(scores),
                source_groups=len(set(groups)) if groups is not None else None, quantile=QUANTILE,
                operator=">", snr_origin={"global":"unused","oracle":"provided nominal","estimated":"frozen estimate"}[mode],
                bin_membership="left inclusive at interior edges",
                edges=edges, bins=bins, min_count=min_count, min_source_groups=min_count,
                estimate_range=[cfg.snrs[0], cfg.snrs[-1]])


def operating_point(policy, snr):
    if policy["mode"] == "global":
        return policy["global_threshold"], None, "global"
    if snr is None or not math.isfinite(snr):
        return policy["global_threshold"], None, "missing-snr-global-fallback"
    if not policy["estimate_range"][0] <= snr <= policy["estimate_range"][1]:
        return policy["global_threshold"], None, "out-of-range-global-fallback"
    cell = policy["bins"][int(np.digitize(snr, policy["edges"]))]
    return cell["threshold"], cell["snr"], "sparse-bin-global-fallback" if cell["fallback"] else "conditional"


def ratio(num, denominator):
    return float(num/denominator) if denominator else None


def metrics(scores, decisions, labels, classes, predicted):
    p, n = int(labels.sum()), int((~labels).sum())
    tp, fp = int((labels & decisions).sum()), int((~labels & decisions).sum())
    accepted_known = (~labels & ~decisions)
    return dict(count=p+n, unknown=p, known=n, true_positive=tp, false_positive=fp,
                prevalence=ratio(p,p+n), recall=ratio(tp,p), fpr=ratio(fp,n),
                precision=ratio(tp,tp+fp), f1=ratio(2*tp,p+tp+fp),
                auroc=float(roc_auc_score(labels, scores)) if p and n else None,
                average_precision=float(average_precision_score(labels, scores)) if p and n else None,
                ranking_reason=None if p and n else "Both known and unknown labels are required.",
                precision_reason=None if tp+fp else "No samples were flagged as unknown.",
                known_accuracy=ratio((classes[~labels] == predicted[~labels]).sum(), n),
                accepted_known_accuracy=ratio((classes[accepted_known] == predicted[accepted_known]).sum(), accepted_known.sum()),
                undefined_reasons={
                    **({"recall":"The subset contains no held-out windows."} if not p else {}),
                    **({"fpr":"The subset contains no known windows.", "known_accuracy":"The subset contains no known windows."} if not n else {}),
                    **({"accepted_known_accuracy":"The subset contains no accepted known windows."} if not accepted_known.any() else {}),
                    **({"auroc":"Both detection labels are required.", "average_precision":"Both detection labels are required."} if not p or not n else {}),
                    **({"precision":"The detector rejected no windows."} if not tp+fp else {}),
                    **({"f1":"The subset contains no held-out windows or rejections."} if not p+tp+fp else {})})


def rejection_metrics(scores, unknown, correct_known):
    if not unknown.any() or unknown.all():
        return {"fpr_at_95_tpr": None, "oscr": None}
    fpr, tpr, _ = roc_curve(unknown, scores)
    ordered = np.argsort(scores, kind="stable")
    cutoff = np.r_[np.flatnonzero(np.diff(scores[ordered])), len(ordered)-1]
    accepted_unknown = np.cumsum(unknown[ordered])[cutoff] / unknown.sum()
    accepted_correct = np.cumsum(correct_known[ordered])[cutoff] / (~unknown).sum()
    return {"fpr_at_95_tpr": float(fpr[tpr >= .95].min()),
            "oscr": float(np.trapezoid(np.r_[0, accepted_correct], np.r_[0, accepted_unknown]))}


def reconstruction_quality(observed, clean, reconstruction):
    error = np.mean((clean - reconstruction)**2, axis=(1, 2))
    received_error = np.mean((clean - observed)**2, axis=(1, 2))
    valid = (error > 0) & (received_error > 0)
    out = reconstruction.reshape(len(clean), -1)
    target = clean.reshape(len(clean), -1)
    out = out - out.mean(axis=1, keepdims=True)
    target = target - target.mean(axis=1, keepdims=True)
    denominator = np.linalg.norm(out, axis=1) * np.linalg.norm(target, axis=1)
    correlation = np.sum(out * target, axis=1)[denominator > 0] / denominator[denominator > 0]
    return {
        "reference_mse": float(error.mean()),
        "reference_rmse": float(np.sqrt(error.mean())),
        "waveform_correlation": float(correlation.mean()) if correlation.size else None,
        "mean_output_snr_gain_db": float(np.mean(10*np.log10(received_error[valid]/error[valid]))) if valid.any() else None,
        "defined_snr_windows": int(valid.sum()),
    }


def grouped_intervals(rows, decisions, mask, unknown, seed):
    rng = np.random.default_rng(seed)
    result = {}
    for key, label in (("recall", True), ("fpr", False)):
        groups = {}
        for i in np.flatnonzero(mask & (unknown == label)):
            groups.setdefault(rows[i]["group"], []).append(bool(decisions[i]))
        if len(groups) < 2:
            result[key] = None
            continue
        totals = np.array([(sum(flags), len(flags)) for flags in groups.values()])
        draws = rng.integers(0, len(totals), size=(200, len(totals)))
        sampled = totals[draws].sum(axis=1)
        result[key] = np.quantile(sampled[:,0]/sampled[:,1], [.025,.975]).tolist()
    return result


def export_layers(model):
    layers = model.layers if isinstance(model, Reconstructor) else list(model.features) + [model.head]
    out = []
    for layer in layers:
        if isinstance(layer, nn.Conv1d):
            out.append(dict(op="conv", output=layer.out_channels, input=layer.in_channels,
                            kernel=layer.kernel_size[0], stride=layer.stride[0], padding=layer.padding[0],
                            weights=layer.weight.detach().flatten().tolist(), bias=layer.bias.detach().tolist()))
        elif isinstance(layer, nn.ReLU):
            out.append(dict(op="relu"))
        elif isinstance(layer, nn.Upsample):
            out.append(dict(op="up"))
        elif isinstance(layer, nn.AdaptiveAvgPool1d):
            out.append(dict(op="mean"))
        elif isinstance(layer, nn.Linear):
            out.append(dict(op="linear", output=layer.out_features, input=layer.in_features,
                            weights=layer.weight.detach().flatten().tolist(), bias=layer.bias.detach().tolist()))
    return out


def score_models(x, models, classifier, estimator, clean=None, *, cfg=None, feature_state=None):
    scores, references = {}, {}
    with torch.no_grad():
        estimated = estimator(x).numpy()[:,0]*18
        logits = classifier(x)
        predicted = logits.argmax(1).numpy()
        scores["cnn"] = (1 - logits.softmax(1).amax(1)).numpy()
        if cfg is not None and "energy" in cfg.open_set_scores:
            scores["energy"] = energy(logits, cfg.energy_temperature).numpy()
        if feature_state is not None:
            distances = feature_scores(classifier.features(x), feature_state)
            scores.update({name: distances[name].numpy() for name in cfg.open_set_scores if name in distances})
        for method, model in models.items():
            reconstruction = model(x)
            scores[method] = ((x-reconstruction)**2).mean((1,2)).numpy()
            if clean is not None:
                references[method] = ((clean-reconstruction)**2).mean((1,2)).numpy()
    return scores, references, estimated, predicted


def selection(data, mask):
    iq, references, rows = data
    indices = np.flatnonzero(mask)
    return iq[indices], references[indices] if references is not None else None, [rows[i] for i in indices]


def filtered_data(data, cfg, partitions):
    if data[1] is None:
        raise ValueError("The DAE protocol requires aligned references.")
    allowed = set(cfg.known+cfg.unknown)
    subset = selection(data, [r["label"] in allowed and r["snr"] in cfg.snrs for r in data[2]])
    validate_split(subset[2], cfg, partitions)
    return subset


def bundle_results(cfg, rows, raw, references, estimates, predictions, calibration):
    labels = np.array([r["label"] for r in rows])
    unknown = np.isin(labels, cfg.unknown)
    snrs = np.array([r["snr"] for r in rows])
    predicted = np.array(cfg.known)[predictions]
    output, samples = {}, []
    all_windows = np.ones(len(rows), dtype=bool)
    for key, policy in calibration.items():
        method, mode = key.split("-")
        scores = raw[method]
        denoise = references.get(method)
        snr_input = estimates if mode == "estimated" else snrs
        operating = [operating_point(policy,float(value)) for value in snr_input]
        cuts = np.array([point[0] for point in operating])
        decisions = scores > cuts

        def summary(mask, interval=False):
            scored = metrics(scores[mask], decisions[mask], unknown[mask], labels[mask], predicted[mask])
            if cfg.open_set_scores:
                scoped_unknown = unknown[mask]
                scored.update(rejection_metrics(scores[mask], scoped_unknown,
                                                ~scoped_unknown & (labels[mask] == predicted[mask])))
            scored["reference_mse"] = float(denoise[mask].mean()) if denoise is not None else None
            scored["source_groups"] = len({rows[i]["group"] for i in np.flatnonzero(mask)})
            if denoise is None:
                scored["undefined_reasons"]["reference_mse"] = "The confidence model returns class logits."
            if interval:
                scored["ci95"] = grouped_intervals(rows, decisions, mask, unknown, cfg.seed)
            return scored

        output[key] = dict(model=method.upper(), mode=mode, score_definition=SCORE_DEFINITIONS[method],
                           pooled=summary(all_windows, True),
                           per_snr=[dict(snr=snr, **summary(snrs == snr, True)) for snr in cfg.snrs],
                           per_class=[dict(label=label, **summary(labels == label, True)) for label in cfg.known+cfg.unknown])
        for i,row in enumerate(rows):
            samples.append(dict(bundle=key, id=row["id"], group=row["group"], label=row["label"], snr=int(snrs[i]),
                                measured=row.get("realized"), estimated=float(estimates[i]), threshold=float(cuts[i]),
                                threshold_origin=operating[i][2], score=float(scores[i]), unknown=bool(unknown[i]),
                                flagged=bool(decisions[i]), classifier=predicted[i].item() if not decisions[i] else None,
                                classifier_prediction=predicted[i].item(),
                                reference_mse=float(denoise[i]) if denoise is not None else None))
    return output, samples


def train_run(path, cfg, emit=lambda *args: None, cancelled=lambda: False, dataset=None, portable=False,
              sampling=None, *, frozen_test=None, study_details=None):
    if portable and (cfg.classifier != "cnn" or cfg.reconstruction != "historical" or cfg.open_set_scores):
        raise ValueError("Browser export currently supports the historical architectures and scores.")
    path = Path(path)
    path.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    torch.manual_seed(cfg.seed)
    torch.use_deterministic_algorithms(True)
    emit("Preparing dataset", 0, 0, None)
    if frozen_test is not None:
        dev = filtered_data(dataset, cfg, PARTITIONS[:-1])
        load_test = lambda: filtered_data(frozen_test(), cfg, ("test",))
    else:
        all_data = generate(cfg) if dataset is None else filtered_data(dataset, cfg, PARTITIONS)
        mask = np.array([r["split"] == "test" for r in all_data[2]])
        dev = selection(all_data, ~mask)
        load_test = lambda: selection(all_data, mask)
    iq, refs, rows = dev
    normalized, clean = normalize(iq, refs)
    x, target = torch.from_numpy(normalized), torch.from_numpy(clean)
    train, val, cal = [np.flatnonzero([r["split"] == name for r in rows]) for name in PARTITIONS[:-1]]
    snrs = np.array([r["snr"] for r in rows])
    y_labels = torch.tensor([cfg.known.index(r["label"]) for r in rows])
    mse = nn.MSELoss()
    models = {}
    history = []

    def record(stage, epoch, epochs, validation_loss):
        history.append(dict(stage=stage, epoch=epoch, epochs=epochs, validation_loss=validation_loss))
        emit(stage, epoch, epochs, validation_loss)

    for method, objective in (("ae", x), ("dae", target)):
        torch.manual_seed(cfg.seed)
        loss = mse
        if method == "dae" and cfg.denoising_frequency_weight:
            loss = lambda prediction, target: reconstruction_loss(prediction, target, cfg.denoising_frequency_weight)
        models[method] = fit(build_reconstructor(cfg), x, objective, train, val, cfg,
                             "Training "+method.upper(), record, cancelled, loss)
        torch.save(models[method].state_dict(), path/(method.upper()+".pt"))
    snr_model = fit(Predictor(1), x, torch.tensor(snrs[:,None]/18, dtype=torch.float32),
                    train, val, cfg, "Training SNR estimator", record, cancelled, mse)
    classifier = fit(build_classifier(cfg), x, y_labels, train, val, cfg,
                     "Training classifier", record, cancelled, nn.CrossEntropyLoss())
    with torch.inference_mode():
        for phase, indices in (("train", train), ("validation", val)):
            accuracy = float((classifier(x[indices]).argmax(dim=1) == y_labels[indices]).float().mean())
            history.append(dict(stage="Classifier checkpoint", phase=phase, accuracy=accuracy))
    write_json(path/"training.json", history)
    feature_state = None
    if set(cfg.open_set_scores).intersection(FEATURE_METHODS):
        with torch.inference_mode():
            feature_state = fit_feature_scores(classifier.features(x[train]).numpy(),
                                                y_labels[train].numpy(), len(cfg.known), cfg.covariance_shrinkage)
        write_json(path/"embedding.json", feature_state)
    torch.save(snr_model.state_dict(), path/"snr.pt")
    torch.save(classifier.state_dict(), path/"classifier.pt")

    emit("Calibrating on independent known sources", 0, 0, None)
    training_cut_scores, _, estimated, _ = score_models(x[cal], models, classifier, snr_model, cfg=cfg, feature_state=feature_state)
    groups = [rows[i]["group"] for i in cal]
    calibration = {f"{method}-{mode}":calibrate(training_cut_scores[method],
                          estimated if mode == "estimated" else snrs[cal], cfg, mode, groups)
                   for method in cfg.methods for mode in MODES}
    write_json(path/"calibration.json", calibration)
    if cancelled():
        raise InterruptedError("Cancelled before evaluation.")
    emit("Opening frozen test partition", 0, 0, None)
    iq_test, refs_test, rows_test = load_test()
    validate_split(rows+rows_test, cfg)
    xt, ct = normalize(iq_test, refs_test)
    scored = score_models(torch.from_numpy(xt), models, classifier, snr_model, torch.from_numpy(ct),
                          cfg=cfg, feature_state=feature_state)
    evaluation, samples = bundle_results(cfg, rows_test, *scored, calibration)
    if cfg.reconstruction != "historical" or cfg.open_set_scores:
        with torch.inference_mode():
            write_json(path/"signal-quality.json", {
                "reconstruction": {name: reconstruction_quality(xt, ct, model(torch.from_numpy(xt)).numpy())
                                   for name, model in models.items()},
                "snr_nominal_mae_db": float(np.mean(np.abs(scored[2] - [row["snr"] for row in rows_test]))),
                "snr_nominal_rmse_db": float(np.sqrt(np.mean(
                    (scored[2] - [row["snr"] for row in rows_test])**2))),
            })
    write_json(path/"scores.json", samples)
    write_json(path/"evaluation.json", evaluation)
    np.savez(path/"dataset.npz", iq=np.concatenate((iq, iq_test)), reference_iq=np.concatenate((refs, refs_test)))
    rows = rows+rows_test
    write_json(path/"samples.json", rows)
    fingerprint = hashlib.sha256((sha(path/"dataset.npz")+sha(path/"samples.json")).encode()).hexdigest()
    ids = {name:[r["id"] for r in rows if r["split"] == name] for name in PARTITIONS}
    write_json(path/"splits.json", ids)
    if portable:
        write_json(path/"weights.json", dict(ae=export_layers(models["ae"]), dae=export_layers(models["dae"]),
                                             snr=export_layers(snr_model), classifier=export_layers(classifier)))
    try:
        revision = subprocess.check_output(["git","rev-parse","HEAD"], stderr=subprocess.DEVNULL, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        revision = "uncommitted"
    manifest = dict(id=study_details["run_id"] if study_details else path.name,
                    protocol=study_details["protocol_id"] if study_details else "grouped-psk-qam-v1",
                    fingerprint=fingerprint, config=cfg.model_dump(), shape=[len(rows),2,128], dtype="float32",
                    counts={name:len(subset) for name,subset in ids.items()},
                    sample_rate=RATE if dataset is None else sampling[0] if sampling else None,
                    snr_origin="nominal simulation target" if dataset is None else sampling[1] if sampling else "provided manifest",
                    input=VERSION, score=SCORE, score_definitions={key:SCORE_DEFINITIONS[key] for key in cfg.methods},
                    architectures=dict(classifier=cfg.classifier, reconstruction=cfg.reconstruction,
                                       latent_scalars=16*cfg.latent if cfg.reconstruction == "historical" else cfg.bottleneck,
                                       classifier_parameters=sum(param.numel() for param in classifier.parameters())),
                    publication="confirmatory" if study_details else "evaluated",
                    weighting="one vote per received window", study=study_details,
                    versions=dict(python=platform.python_version(), torch=torch.__version__,
                                  numpy=np.__version__, scipy=scipy.__version__),
                    hardware=platform.machine()+" CPU", revision=study_details["frozen_revision"] if study_details else revision,
                    files={f.name:sha(f) for f in sorted(path.iterdir()) if f.is_file()})
    write_json(path/"manifest.json", manifest)
    return manifest


def infer(path, bundle, iq, snr=None):
    path = Path(path)
    manifest = json.loads((path/"manifest.json").read_text())
    cfg = Config(**manifest["config"])
    required_files = detector_files(bundle)
    method = bundle.split("-")[0]
    policies = json.loads((path/"calibration.json").read_text())
    if bundle not in policies:
        raise ValueError("Detector bundle is unavailable.")
    classifier, estimator = build_classifier(cfg), Predictor(1)
    model = build_reconstructor(cfg) if method in ("ae", "dae") else None
    state = None
    try:
        for file in required_files[1:]:
            if sha(path/file) != manifest["files"][file]:
                raise ValueError("Detector checksum verification failed.")
        modules = [(classifier,"classifier.pt"), (estimator,"snr.pt")]
        if model is not None:
            modules.append((model, method.upper()+".pt"))
        for module,file in modules:
            module.load_state_dict(torch.load(path/file, weights_only=True, map_location="cpu"))
            module.eval()
        if method in FEATURE_METHODS:
            state = json.loads((path/"embedding.json").read_text())
    except (OSError, KeyError, RuntimeError) as exc:
        raise ValueError("Detector bundle is incomplete or incompatible.") from exc
    x = torch.from_numpy(normalize(np.asarray(iq,dtype=np.float32)[None])[0])
    torch.set_num_threads(2)
    with torch.no_grad():
        logits = classifier(x)
        y = model(x) if model is not None else None
        if y is not None:
            raw = float(((x-y)**2).mean())
        elif method == "energy":
            raw = float(energy(logits, cfg.energy_temperature)[0])
        elif state is not None:
            raw = float(feature_scores(classifier.features(x), state)[method][0])
        else:
            raw = float(1-logits.softmax(1).amax())
        estimate = float(estimator(x)[0,0]*18)
        label = cfg.known[int(logits.argmax(1)[0])]
    policy = policies[bundle]
    value = estimate if policy["mode"] == "estimated" else snr if policy["mode"] == "oracle" else None
    cut, nominal, origin = operating_point(policy,value)
    return dict(score=raw, threshold=cut, threshold_origin=origin, snr=value, estimated_snr=estimate,
                snr_source={"oracle":"nominal provided","estimated":"frozen estimator","global":"not used"}[policy["mode"]],
                snr_bin=nominal, decision="suspected_unknown" if raw>cut else "accepted_known",
                classifier=label if raw<=cut else None, observed=x[0].tolist(), reconstruction=y[0].tolist() if y is not None else None,
                bundle=bundle,input_version=VERSION,**({"score_definition": SCORE_DESCRIPTIONS[method]} if method in SCORE_DESCRIPTIONS else {}),
                score_version=SCORE_DEFINITIONS[method],fingerprint=manifest["fingerprint"])
