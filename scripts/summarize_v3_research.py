"""Publish aggregate V3 results and matched-test source bootstrap intervals."""

import argparse
import csv
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from packages.rf_core.core import write_json
from packages.rf_core.study import digest, paired_interval

PRIMARY = "mahalanobis"
COMPARISONS = {
    "independent-a": ("contrast", "hybrid", "hybrid-contrast"),
    "independent-b": ("contrast", "hybrid", "hybrid-contrast"),
    "replication-c": ("contrast", "hybrid", "denoising", "temporal"),
    "replication-d": ("contrast", "hybrid"),
    "replication-e": ("contrast", "hybrid"),
    "radioml": ("hybrid",),
}


def read(path):
    return json.loads(path.read_text())


def summarize(roots, output):
    output.mkdir(parents=True, exist_ok=True)
    by_trial = {}
    summary_rows, comparisons, strata = [], [], {}
    for root in roots:
        for path in sorted(root.glob("*/manifest.json")):
            trial = path.parent.name
            if trial in by_trial:
                raise ValueError(f"Repeated trial {trial}.")
            manifest = read(path)
            if digest(path.parent, manifest["files"]) != manifest["files"]:
                raise ValueError(f"Trial output checksums differ for {trial}.")
            scores = read(path.with_name("metrics.json"))
            diagnostics = read(path.with_name("diagnostics.json"))
            predictions = [json.loads(line) for line in path.with_name("predictions.jsonl").read_text().splitlines()]
            by_trial[trial] = (manifest, predictions)
            strata[trial] = {**diagnostics, "score_details": scores}
            for name, metric in scores.items():
                summary_rows.append({
                    "trial": trial, "score": name,
                    "known_accuracy": metric["known_accuracy"],
                    "known_macro_f1": diagnostics["known_classification"]["macro avg"]["f1-score"],
                    "known_ece": diagnostics["known_ece"], "known_fpr": metric["fpr"],
                    "unknown_auroc": metric["auroc"], "unknown_average_precision": metric["average_precision"],
                    "unknown_recall": metric["recall"], "64qam_recall": diagnostics["scopes"]["holdout"]["64QAM"][name]["recall"],
                    "4pam_recall": diagnostics["scopes"]["holdout"]["4PAM"][name]["recall"],
                    "fpr_at_95_tpr": metric["fpr_at_95_tpr"], "oscr": metric["oscr"],
                    "parameters": manifest["parameters"], "epochs": manifest["epochs_completed"],
                    "device": manifest["device"], "training_seconds": manifest["training_seconds"],
                    "test_sha256": manifest["input_files"]["test.npz"],
                })
    pairs = [(f"{group}-{name}", f"{group}-raw") for group, variants in COMPARISONS.items() for name in variants]
    pairs.extend((trial, trial.removesuffix("hybrid")+"raw") for trial in sorted(by_trial)
                 if re.fullmatch(r"replication-[c-e]-s\d+-hybrid", trial))
    primary_pairs = (("matched-cnn", "original-cnn"), ("residual-cnn", "matched-cnn"),
                     ("spectranet", "residual-cnn"), ("hybrid", "spectranet"), ("spectranet-v3", "hybrid"),
                     ("residual-contrast", "residual-cnn"), ("hybrid-contrast", "hybrid"),
                     ("v3-contrast", "spectranet-v3"))
    pairs.extend((f"primary-{dataset}-{first}", f"primary-{dataset}-{second}")
                 for dataset in "abc" for first, second in primary_pairs)
    pairs.extend([("more-sources-a-raw", "independent-a-raw"), ("diverse-channels-a-raw", "independent-a-raw"),
                  ("replication-c-temporal", "replication-c-denoising")])
    for candidate, control in pairs:
        if candidate not in by_trial or control not in by_trial:
            continue
        first, second = by_trial[candidate], by_trial[control]
        if any(first[0]["input_files"][f"test.{ext}"] != second[0]["input_files"][f"test.{ext}"] for ext in ("npz", "json")):
            raise ValueError("Paired comparisons require matching test data and metadata hashes.")
        known = first[0]["known"]
        for scope in ("all", "64QAM", "4PAM"):
            def rows(predictions):
                return [{"id": row["id"], "group": row["group"], "unknown": row["label"] not in known,
                         "flagged": row["rejected"][PRIMARY]} for row in predictions
                        if scope == "all" or row["label"] == scope or row["label"] in known]

            match = paired_interval(rows(first[1]), rows(second[1]), np.random.default_rng(311), 5000)
            comparisons.append({"candidate": candidate, "control": control, "holdout": scope,
                                "score": PRIMARY, **match})
    if not summary_rows:
        raise ValueError("No valid V3 manifests found.")
    with (output/"metrics.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary_rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(summary_rows)
    write_json(output/"paired-comparisons.json", comparisons)
    write_json(output/"stratified-metrics.json", strata)

    main = [row for row in summary_rows if row["score"] == PRIMARY]
    cells = {}
    for row in main:
        match = re.fullmatch(r"(replication-[c-e])(?:-s(\d+))?-(raw|hybrid)", row["trial"])
        if match:
            dataset, seed, variant = match.groups()
            cells[(dataset, int(seed or 109), variant)] = row
    datasets = ("replication-c", "replication-d", "replication-e")
    seeds = (109, 113, 127, 131, 137)
    if all((d, s, v) in cells for d in datasets for s in seeds for v in ("raw", "hybrid")):
        rng = np.random.default_rng(311)
        datasets_draw = rng.integers(0, len(datasets), (5000, len(datasets), 1))
        seeds_draw = rng.integers(0, len(seeds), (5000, 1, len(seeds)))
        means = {}
        for metric in ("known_accuracy", "known_macro_f1", "known_ece", "known_fpr", "unknown_auroc",
                       "unknown_recall", "64qam_recall", "4pam_recall", "oscr"):
            matrix = {v: np.array([[cells[d, s, v][metric] for s in seeds] for d in datasets]) for v in ("raw", "hybrid")}
            differences = matrix["hybrid"]-matrix["raw"]
            means[metric] = {v: float(m.mean()) for v, m in matrix.items()}
            means[metric].update(delta=float(differences.mean()),
                                 descriptive_interval=np.quantile(differences[datasets_draw, seeds_draw].mean(axis=(1, 2)),
                                                                  [.025, .975]).tolist())
        write_json(output/"replication-summary.json", {"datasets": datasets, "training_seeds": seeds, "metrics": means})

    main = [row for row in main if not re.search(r"-s\d+-", row["trial"])]
    names = [row["trial"] for row in main]
    y = np.arange(len(names))
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(10.2, max(4, .31*len(names)+1.2)), layout="constrained")
    for axis, f, title, color in ((axes[0], "64qam_recall", "64QAM unknown recall", "#146279"),
                                   (axes[1], "known_fpr", "Known false-positive rate", "#995016")):
        axis.barh(y, [row[f] for row in main], color=color, height=.63)
        axis.set(xlim=(0, max(.20, max(row[f] for row in main)*1.04)), xlabel="Fraction of windows", title=title)
        axis.set_yticks(y, names, fontsize=8)
        axis.set_axisbelow(True)
        axis.grid(axis="x", alpha=.24)
    axes[0].invert_yaxis()
    axes[1].axvline(.1, color="#24282A", linestyle="--", linewidth=1)
    fig.suptitle("SpectraLab V3 · Mahalanobis score · exploratory trials", fontsize=13)
    fig.savefig(output/"v3-operating-point.png", dpi=240)
    fig.savefig(output/"v3-operating-point.pdf")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", type=Path, nargs="+")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    summarize(args.roots, args.output)
