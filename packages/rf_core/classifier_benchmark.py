"""Compare known-class modulation classifiers on frozen SpectraLab inputs."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import confusion_matrix, f1_score
from torch import nn

from .core import PARTITIONS, Predictor, fit, normalize, sha, validate_split, write_json
from .study import SCIENCE_FILES, Protocol, digest, load_phase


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
        self.layers = nn.Sequential(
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
            nn.Linear(32, outputs),
        )

    def forward(self, x):
        return self.layers(x)


def evaluate_predictions(rows, predictions, classes, snrs):
    """Return pooled and per-SNR metrics in declared class order."""
    true = np.array([row["label"] for row in rows])
    predicted = np.asarray(predictions)
    if predicted.shape != true.shape or not set(predicted) <= set(classes):
        raise ValueError("Each known-class test window needs one valid prediction.")
    if not set(true) <= set(classes):
        raise ValueError("Known-class confusion matrices require known labels.")
    groups = np.array([row["group"] for row in rows])
    observed_snrs = np.array([row["snr"] for row in rows])
    results = []
    for snr in [None, *snrs]:
        mask = np.ones(len(rows), dtype=bool) if snr is None else observed_snrs == snr
        actual, decision = true[mask], predicted[mask]
        if set(actual) != set(classes):
            raise ValueError(f"Incomplete known-class coverage for SNR scope {snr}.")
        matrix = confusion_matrix(actual, decision, labels=classes)
        results.append({
            "snr_db": snr,
            "windows": int(mask.sum()),
            "source_groups": int(np.unique(groups[mask]).size),
            "accuracy": float(np.mean(actual == decision)),
            "macro_f1": float(f1_score(actual, decision, labels=classes, average="macro")),
            "recall_by_class": dict(zip(classes, (matrix.diagonal() / matrix.sum(axis=1)).tolist())),
            "confusion_matrix": matrix.tolist(),
        })
    return results


def run_benchmark(study_path):
    manifest_path = study_path / "freeze.json"
    manifest = json.loads(manifest_path.read_text())
    protocol_path = study_path / "protocol.json"
    if sha(protocol_path) != manifest["protocol_sha"] or digest(Path("."), SCIENCE_FILES) != manifest["code"]:
        raise ValueError("Code, dependencies or protocol differ from the frozen inputs.")
    protocol = Protocol.model_validate_json(protocol_path.read_text())
    holdout = protocol.holdouts[0]
    iq, _, rows = load_phase(study_path, "development", manifest["files"])
    validate_split(rows, protocol.config(protocol.training_seeds[0], holdout), PARTITIONS[:-1])
    x = torch.from_numpy(normalize(iq)[0])
    y = torch.tensor([protocol.known.index(row["label"]) for row in rows])
    train = np.flatnonzero([row["split"] == "train" for row in rows])
    validation = np.flatnonzero([row["split"] == "validation" for row in rows])

    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    models = []
    for seed in protocol.training_seeds:
        cfg = protocol.config(seed, holdout)
        for name, architecture in (("cnn", Predictor), ("residual_cnn", ResidualPredictor)):
            torch.manual_seed(seed)
            model = architecture(len(protocol.known))
            fit(model, x, y, train, validation, cfg, name,
                lambda *_: None, lambda: False, nn.CrossEntropyLoss())
            models.append((seed, name, model))
            print(f"{name} seed {seed} trained", flush=True)

    # The known windows are identical across the stored holdout files. Use them once.
    iq_test, _, test_rows = load_phase(study_path, "test-" + holdout, manifest["files"])
    validate_split(rows + test_rows, protocol.config(protocol.training_seeds[0], holdout))
    known = np.array([row["label"] in protocol.known for row in test_rows])
    known_rows = [row for row, keep in zip(test_rows, known) if keep]
    x_test = torch.from_numpy(normalize(iq_test[known])[0])

    runs = []
    with torch.inference_mode():
        for seed, name, model in models:
            predictions = [protocol.known[i] for i in model(x_test).argmax(dim=1).tolist()]
            runs.append({
                "model": name,
                "seed": seed,
                "parameters": sum(param.numel() for param in model.parameters()),
                "scopes": evaluate_predictions(known_rows, predictions, protocol.known, protocol.snrs),
            })
    return {
        "protocol_id": protocol.protocol_id,
        "dataset_seed": protocol.dataset_seed,
        "freeze_sha256": sha(manifest_path),
        "benchmark_sha256": sha(Path(__file__)),
        "source_revision": manifest["revision"],
        "classes": protocol.known,
        "epochs": protocol.epochs,
        "training_windows": len(train),
        "validation_windows": len(validation),
        "runs": runs,
    }


def write_results(output, results):
    output.mkdir(parents=True, exist_ok=False)
    with (output / "confusion.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("model", "seed", "snr_db", "actual", "predicted", "count"))
        for run in results["runs"]:
            for scope in run["scopes"]:
                snr = "all" if scope["snr_db"] is None else scope["snr_db"]
                for actual, counts in zip(results["classes"], scope["confusion_matrix"]):
                    for predicted, count in zip(results["classes"], counts):
                        writer.writerow((run["model"], run["seed"], snr, actual, predicted, count))
    write_json(output / "metrics.json", results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path, help="Folder prepared by the study freeze command")
    parser.add_argument("output", type=Path, help="New directory for metrics.json and confusion.csv")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output directory.")
    write_results(args.output, run_benchmark(args.study))


if __name__ == "__main__":
    main()
