"""Metrics and verified checkpoint loading for the V5 score-only protocol."""
import json
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score

from packages.rf_core.core import metrics, normalize, rejection_metrics, sha
from packages.rf_core.research_models import build_research_model
from packages.rf_core.study import digest


def read_json(path):
    return json.loads(Path(path).read_text())


def load_checkpoint(path):
    manifest = read_json(path/"manifest.json")
    if digest(path, manifest["files"]) != manifest["files"]:
        raise ValueError(f"Cannot use unverified checkpoint {path}")
    config = read_json(path/"calibration.json")
    model = build_research_model(len(manifest["known"]), manifest["profile"])
    model.load_state_dict(torch.load(path/"spectranet.pt", map_location="cpu", weights_only=True))
    return model.eval(), manifest, config


def encode(model, iq):
    x, _ = normalize(iq)
    with torch.inference_mode():
        outputs = [model(batch) for batch in torch.from_numpy(x).split(256)]
    return x, *(torch.cat([b[key] for b in outputs]).numpy() for key in ("embedding", "logits"))


class Mahalanobis:
    def __init__(self, state):
        cholesky = np.asarray(state["cholesky"])
        self.whitening = np.linalg.solve(cholesky, np.eye(len(cholesky))).T
        self.centres = np.asarray(state["centroids"]) @ self.whitening

    def __call__(self, features):
        whitened = features @ self.whitening
        return np.square(whitened[:, None] - self.centres[None]).sum(axis=2).min(axis=1)


def measures(labels, groups, predicted, scores, flags, known):
    unknown = ~np.isin(labels, known)
    result = metrics(scores, flags, unknown, labels, predicted)
    result.update(rejection_metrics(scores, unknown, ~unknown & (labels == predicted)))
    result["macro_f1"] = (float(f1_score(labels[~unknown], predicted[~unknown], labels=known,
                                        average="macro", zero_division=0)) if (~unknown).any() else None)
    result["groups"] = len(np.unique(groups))
    result["known_groups"] = len(np.unique(groups[~unknown]))
    result["unknown_groups"] = len(np.unique(groups[unknown]))
    result["per_label"] = {str(k): float(flags[labels == k].mean()) for k in np.unique(labels)}
    result["absorption"] = {
        str(label): {
            "accepted": {str(k): int(((labels == label) & (~flags) & (predicted == k)).sum()) for k in known},
            "rejected": {str(k): int(((labels == label) & flags & (predicted == k)).sum()) for k in known},
        } for label in np.unique(labels[unknown])}
    return result


def paired_interval(labels, groups, selected, delta, draws):
    """Hold class weights fixed and resample whole sources within each label."""
    rng = np.random.default_rng(50529)
    numerator = np.zeros(draws)
    denominator = np.zeros(draws)
    for label in np.unique(labels[selected]):
        keep = selected & (labels == label)
        _, idx = np.unique(groups[keep], return_inverse=True)
        counts = np.bincount(idx)
        if len(counts) < 2:
            return None
        sums = np.bincount(idx, weights=delta[keep])
        chosen = rng.integers(len(counts), size=(draws, len(counts)))
        numerator += sums[chosen].sum(axis=1)
        denominator += counts[chosen].sum(axis=1)
    return np.quantile(numerator/denominator, [.025, .975]).tolist() if denominator.all() else None


def checkpoint_provenance(path, manifest):
    return {"run": path.name, "checkpoint_sha256": manifest["files"]["spectranet.pt"],
            "calibration_sha256": manifest["files"]["calibration.json"],
            "manifest_sha256": sha(path/"manifest.json"), "training_device": manifest["device"],
            "seed": manifest["profile"]["seed"], "epochs": manifest["epochs_completed"],
            "execution_revision": manifest["provenance"]["frozen_revision"], "scoring_device": "cpu"}


def median_latency(work, iq):
    for row in iq[:5]:
        work(row)
    timings = []
    for row in iq:
        start = time.perf_counter_ns()
        work(row)
        timings.append((time.perf_counter_ns()-start)/1e6)
    return float(np.median(timings))
