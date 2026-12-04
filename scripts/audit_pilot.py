"""Reproduce a frozen SpectraLab pilot evaluation without retraining."""
import argparse
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score

from packages.rf_core.core import Predictor, Reconstructor


def read(path, name):
    return json.loads((path / f"{name}.json").read_text())


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def compare(actual, expected, label, atol=1e-8):
    if isinstance(actual, (int, float, np.number)) and isinstance(expected, (int, float)):
        if not np.isclose(actual, expected, rtol=0, atol=atol):
            raise ValueError(f"{label} differs: {actual} versus {expected}")
    elif actual != expected:
        raise ValueError(f"{label} differs: {actual} versus {expected}")


def ratio(numerator, denominator):
    return float(numerator / denominator) if denominator else None


def score_metrics(scores, flags, unknown, labels, predicted):
    n, p = int((~unknown).sum()), int(unknown.sum())
    fp, tp = int((flags & ~unknown).sum()), int((flags & unknown).sum())
    accepted_known = ~flags & ~unknown
    return {
        "count": n + p,
        "known": n,
        "unknown": p,
        "true_positive": tp,
        "false_positive": fp,
        "prevalence": ratio(p, n + p),
        "recall": ratio(tp, p),
        "fpr": ratio(fp, n),
        "precision": ratio(tp, tp + fp),
        "f1": ratio(2 * tp, p + tp + fp),
        "auroc": float(roc_auc_score(unknown, scores)) if p and n else None,
        "average_precision": float(average_precision_score(unknown, scores)) if p and n else None,
        "ranking_reason": None if p and n else "Both known and unknown labels are required.",
        "precision_reason": None if tp + fp else "No samples were flagged as unknown.",
        "known_accuracy": ratio((labels[~unknown] == predicted[~unknown]).sum(), n),
        "accepted_known_accuracy": ratio(
            (labels[accepted_known] == predicted[accepted_known]).sum(), int(accepted_known.sum())
        ),
    }


def bootstrap(rows, indices, flags, unknown, seed):
    """Replay the original 200 group-level resamples in source order."""
    rng = np.random.default_rng(seed)
    intervals = {}
    for metric, subset in (("recall", unknown), ("fpr", ~unknown)):
        group_totals = {}
        for i in np.flatnonzero(subset):
            group = rows[indices[i]]["group"]
            counts = group_totals.setdefault(group, [0, 0])
            counts[0] += int(flags[i])
            counts[1] += 1
        if len(group_totals) < 2:
            intervals[metric] = None
            continue
        totals = np.array(list(group_totals.values()))
        draws = rng.integers(0, len(totals), size=(200, len(totals)))
        sums = totals[draws].sum(axis=1)
        intervals[metric] = np.quantile(sums[:, 0] / sums[:, 1], [.025, .975]).tolist()
    return intervals


def validate_data(path, manifest, rows, splits):
    hashes = {name: digest(path / name) for name in manifest["files"]}
    compare(hashes, manifest["files"], "artifact SHA-256 digests")
    fingerprint = hashlib.sha256((hashes["dataset.npz"] + hashes["samples.json"]).encode()).hexdigest()
    compare(fingerprint, manifest["fingerprint"], "dataset fingerprint")

    indices = {r["id"]: i for i, r in enumerate(rows)}
    compare(len(indices), len(rows), "unique sample IDs")
    compare({name: len(ids) for name, ids in splits.items()}, manifest["counts"], "partition sizes")
    groups = defaultdict(list)
    for partition, ids in splits.items():
        compare(ids, [r["id"] for r in rows if r["split"] == partition], f"{partition} manifest")
    for i, row in enumerate(rows):
        groups[row["group"]].append(i)

    with np.load(path / "dataset.npz", allow_pickle=False) as dataset:
        observed, reference = dataset["iq"], dataset["reference_iq"]
    compare(list(observed.shape), manifest["shape"], "observation tensor shape")
    compare(list(reference.shape), manifest["shape"], "reference tensor shape")
    for array in (observed, reference):
        compare(str(array.dtype), manifest["dtype"], "dataset dtype")
        compare(bool(np.isfinite(array).all()), True, "finite tensor")
    fingerprints = set()
    source_counts = Counter()
    cfg = manifest["config"]
    for group, positions in groups.items():
        representative = rows[positions[0]]
        compare(len({rows[i]["split"] for i in positions}), 1, f"{group} partition count")
        compare(len({rows[i]["label"] for i in positions}), 1, f"{group} class count")
        compare(sorted(rows[i]["snr"] for i in positions), cfg["snrs"], f"{group} SNR grid")
        if representative["label"] in cfg["unknown"]:
            compare(representative["split"], "test", f"{group} final unknown partition")
        exemplar = reference[positions[0]]
        compare(bool(np.all(reference[positions] == exemplar)), True, f"{group} reference alignment")
        fingerprints.add(hashlib.sha256(exemplar.tobytes()).hexdigest())
        source_counts[representative["split"]] += 1
    compare(len(fingerprints), len(groups), "unique source reference waveforms")

    signal_power = np.mean(np.sum(reference.astype(np.float64) ** 2, axis=1), axis=-1)
    noise_power = np.mean(np.sum((observed.astype(np.float64) - reference) ** 2, axis=1), axis=-1)
    realized = 10 * np.log10(signal_power / noise_power)
    compare(float(np.max(np.abs(realized - [r["realized"] for r in rows]))), 0.0, "saved realized SNR", 1e-10)

    scale = np.sqrt(np.mean(np.sum(observed.astype(np.float64) ** 2, axis=1), axis=-1))[:, None, None]
    return indices, source_counts, (observed / scale).astype(np.float32), (reference / scale).astype(np.float32)


def replay_checkpoints(path, cfg, received, clean):
    x = torch.from_numpy(received)
    torch.set_num_threads(2)

    def evaluate(model, filename):
        model.load_state_dict(torch.load(path / filename, weights_only=True, map_location="cpu"))
        model.eval()
        with torch.no_grad():
            return model(x).numpy()

    classifier = evaluate(Predictor(len(cfg["known"])), "classifier.pt")
    snr = evaluate(Predictor(1), "snr.pt")[:, 0] * 18
    reconstruction = {
        key: evaluate(Reconstructor(cfg["latent"]), f"{key.upper()}.pt")
        for key in ("ae", "dae")
    }
    residual = {key: ((received - values) ** 2).mean((1, 2)) for key, values in reconstruction.items()}
    reference_error = {key: ((clean - values) ** 2).mean((1, 2)) for key, values in reconstruction.items()}
    predicted = np.array(cfg["known"])[classifier.argmax(1)]
    return reconstruction, residual, reference_error, predicted, snr


def verify_policy(policy, residual, snr, calibration, test, finite_only, rows):
    baseline = np.quantile(residual[calibration], 1 - policy["target"], method="higher")
    compare(baseline, policy["global_threshold"], "global threshold", atol=2e-7)
    compare(len(calibration), policy["count"], "known calibration windows")
    lower, upper = policy["estimate_range"]
    bounds = np.array(policy["edges"])
    nominal_cal = snr[calibration]
    categories = np.searchsorted(bounds, nominal_cal, side="right")
    in_range = (lower <= nominal_cal) & (nominal_cal <= upper)
    bin_support = []
    for i, row in enumerate(policy["bins"]):
        mask = (categories == i) & (in_range if finite_only else True)
        chosen = residual[calibration][mask]
        groups = {rows[j]["group"] for j in calibration[mask]}
        bin_support.append({"snr": row["snr"], "windows": len(chosen), "groups": len(groups)})
        compare(len(chosen), row["count"], f"bin {row['snr']} windows")
        fallback = len(chosen) < policy["min_count"]
        compare(fallback, row["fallback"], f"bin {row['snr']} fallback")
        cut = baseline if fallback else np.quantile(chosen, 1 - policy["target"], method="higher")
        compare(cut, row["threshold"], f"bin {row['snr']} cut", atol=2e-7)
    cuts, origins = [], []
    for value in snr[test]:
        if policy["mode"] == "global":
            cuts.append(policy["global_threshold"])
            origins.append("global")
        elif not math.isfinite(value):
            cuts.append(policy["global_threshold"])
            origins.append("missing-snr-global-fallback")
        elif not lower <= value <= upper:
            cuts.append(policy["global_threshold"])
            origins.append("out-of-range-global-fallback")
        else:
            cell = policy["bins"][np.searchsorted(bounds, value, side="right")]
            cuts.append(cell["threshold"])
            origins.append("sparse-bin-global-fallback" if cell["fallback"] else "conditional")
    support = {"windows": len(calibration), "groups": len({rows[j]["group"] for j in calibration}),
               "outside_range_windows": int((~in_range).sum()), "bins": bin_support}
    return np.array(cuts), origins, support


def verify_evaluation(path, cfg, rows, indices, splits, residual, reference_error, classifier, estimated, finite_only):
    evaluation, policies = read(path, "evaluation"), read(path, "calibration")
    by_condition = defaultdict(list)
    for row in read(path, "scores"):
        by_condition[row["bundle"]].append(row)
    test = np.array([indices[id_] for id_ in splits["test"]])
    cal = np.array([indices[id_] for id_ in splits["calibration"]])
    labels = np.array([r["label"] for r in rows])
    compare(bool(np.isin(labels[cal], cfg["known"]).all()), True, "known-only calibration")
    nominal = np.array([r["snr"] for r in rows])
    unknown = np.isin(labels[test], cfg["unknown"])
    aggregate = {}
    max_errors = {"residual": 0.0, "estimated_snr": 0.0}
    for key, saved in by_condition.items():
        model, mode = key.split("-", 1)
        compare([r["id"] for r in saved], splits["test"], f"{key} score coverage")
        compare([r["unknown"] for r in saved], unknown.tolist(), f"{key} unknown labels")
        compare([r["snr"] for r in saved], nominal[test].tolist(), f"{key} nominal SNR labels")
        saved_scores = np.array([r["score"] for r in saved])
        cuts, origins, support = verify_policy(
            policies[key], residual[model], estimated if mode == "estimated" else nominal,
            cal, test, finite_only, rows,
        )
        flags = saved_scores > cuts
        compare(cuts.tolist(), [r["threshold"] for r in saved], f"{key} stored thresholds")
        compare(origins, [r["threshold_origin"] for r in saved], f"{key} threshold origins")
        compare(flags.tolist(), [r["flagged"] for r in saved], f"{key} threshold decisions")
        compare([None if flag else value for flag, value in zip(flags, classifier[test])],
                [r["classifier"] for r in saved], f"{key} displayed class")
        error = float(np.max(np.abs(saved_scores - residual[model][test])))
        estimate_error = float(np.max(np.abs(estimated[test] - [r["estimated"] for r in saved])))
        compare(error, 0.0, f"{key} checkpoint scores", 2e-7)
        compare(estimate_error, 0.0, f"{key} SNR estimates", 2e-6)
        max_errors["residual"] = max(max_errors["residual"], error)
        max_errors["estimated_snr"] = max(max_errors["estimated_snr"], estimate_error)

        def check_subset(mask, expected):
            actual = score_metrics(saved_scores[mask], flags[mask], unknown[mask],
                                   labels[test][mask], classifier[test][mask])
            actual["reference_mse"] = float(reference_error[model][test][mask].mean())
            for metric, value in actual.items():
                compare(value, expected[metric], f"{key} {metric}", 2e-7)
            if "ci95" in expected:
                interval = bootstrap(rows, test[mask], flags[mask], unknown[mask], cfg["seed"])
                compare(interval, expected["ci95"], f"{key} grouped 95% intervals")
                actual["ci95"] = interval
            return actual

        expected = evaluation[key]
        pooled = check_subset(np.ones(len(test), dtype=bool), expected["pooled"])
        by_snr = {str(r["snr"]): check_subset(nominal[test] == r["snr"], r) for r in expected["per_snr"]}
        by_modulation = {r["label"]: check_subset(labels[test] == r["label"], r) for r in expected["per_class"]}
        aggregate[key] = {
            "pooled": pooled, "by_snr": by_snr, "by_modulation": by_modulation,
            "threshold_sources": dict(Counter(origins)), "known_calibration_support": support,
            "score_vs_nominal_snr_spearman": float(spearmanr(saved_scores, nominal[test]).statistic),
        }
    return aggregate, by_condition, max_errors


def distribution_plot(path, by_condition, rows_by_id, cfg):
    palette = {"BPSK": "#1769c2", "QPSK": "#7856b8", "16QAM": "#00877c", "8PSK": "#ad6400"}
    classes, levels = cfg["known"] + cfg["unknown"], cfg["snrs"]
    figure, axes = plt.subplots(2, 1, figsize=(11.4, 7.4), sharex=True, sharey=True)
    for axis, model in zip(axes, ("ae", "dae")):
        records = by_condition[f"{model}-global"]
        for i, label in enumerate(classes):
            values = [[r["score"] for r in records if r["snr"] == snr and rows_by_id[r["id"]]["label"] == label]
                      for snr in levels]
            positions = np.arange(len(levels)) + (i - (len(classes) - 1) / 2) * .16
            color = palette.get(label, "#586879")
            axis.boxplot(values, positions=positions, widths=.13, showfliers=False, patch_artist=True,
                         medianprops={"color": color, "linewidth": 1.6},
                         boxprops={"facecolor": color + "28", "edgecolor": color},
                         whiskerprops={"color": color}, capprops={"color": color})
            axis.plot([], [], color=color, linewidth=6, alpha=.7,
                      label=f"{label} ({'held out' if label in cfg['unknown'] else 'known'})")
        axis.axhline(records[0]["threshold"], linestyle="--", linewidth=.9, color="#475569", label="Global cut")
        axis.set_title(f"{model.upper()} residual", loc="left", fontweight="bold")
        axis.set_ylabel("Normalized MSE")
        axis.grid(axis="y", alpha=.24)
    axes[0].legend(loc="upper right", ncols=3, frameon=False, fontsize=9.5)
    axes[-1].set_xticks(range(len(levels)), levels)
    axes[-1].set_xlabel("Nominal SNR (dB)")
    figure.suptitle("Historical pilot: residual distributions by SNR and modulation",
                    x=.08, ha="left", fontsize=14, fontweight="bold")
    figure.tight_layout(pad=1.7)
    figure.savefig(path, dpi=140)
    plt.close(figure)


def errors_plot(path, by_condition, rows, indices, received, reference, reconstruction, residual, reference_error):
    figure, axes = plt.subplots(2, 2, figsize=(11.4, 6.4), sharex=True)
    representatives = {}
    for row_i, model in enumerate(("ae", "dae")):
        records = by_condition[f"{model}-global"]
        for col_j, (kind, level, positive, flagged) in enumerate(
            (("False positive", -12, False, True), ("False negative", 18, True, False))
        ):
            pool = sorted((r for r in records if r["snr"] == level and r["unknown"] == positive and r["flagged"] == flagged),
                          key=lambda r: abs(r["score"] - r["threshold"]))
            entry = pool[len(pool) // 2]
            index = indices[entry["id"]]
            axis = axes[row_i, col_j]
            axis.plot(received[index, 0], color="#7890a8", alpha=.7, label="Received")
            axis.plot(reference[index, 0], color="#00877c", linewidth=1.5, label="Aligned reference")
            axis.plot(reconstruction[model][index, 0], color="#7856b8", linewidth=1.2, label="Reconstruction")
            axis.set_title(f"{model.upper()} · {kind} · {entry['id']}", loc="left", fontsize=11, fontweight="bold")
            axis.set_ylabel("I, normalized amplitude")
            axis.grid(axis="y", alpha=.18)
            axis.text(.99, .96, f"Residual {residual[model][index]:.3f}  |  cut {entry['threshold']:.3f}",
                      transform=axis.transAxes, ha="right", va="top", fontsize=9, color="#34465b")
            representatives[f"{model} {kind.lower()}"] = {
                "id": entry["id"], "realized_snr": rows[index]["realized"],
                "score": entry["score"], "threshold": entry["threshold"],
                "reference_mse": float(reference_error[model][index]), "error_count": len(pool),
            }
    axes[0, 0].legend(loc="lower right", ncols=3, fontsize=8, frameon=False)
    for axis in axes[-1]:
        axis.set_xlabel("Sample index")
    figure.suptitle("Global threshold: representative false flags and misses",
                    x=.08, ha="left", fontsize=14, fontweight="bold")
    figure.tight_layout(pad=1.5)
    figure.savefig(path, dpi=140)
    plt.close(figure)
    return representatives


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("pilot", type=Path, help="Directory containing the trusted historical pilot bundle")
    cli.add_argument("--output", type=Path, required=True, help="Separate directory for the diagnostics")
    cli.add_argument("--legacy-unbounded-calibration", action="store_true",
                     help="Replay original a6fafea estimated-SNR calibration membership")
    args = cli.parse_args()
    path = args.pilot
    if args.output.resolve().is_relative_to(path.resolve()):
        cli.error("Save diagnostics outside the immutable input bundle.")
    manifest, rows, splits = [read(path, name) for name in ("manifest", "samples", "splits")]
    cfg = manifest["config"]
    indices, source_counts, x, clean = validate_data(path, manifest, rows, splits)
    reconstruction, residual, reference_error, classifier, estimated = replay_checkpoints(path, cfg, x, clean)
    aggregate, conditions, max_errors = verify_evaluation(path, cfg, rows, indices, splits, residual, reference_error,
                                                        classifier, estimated, not args.legacy_unbounded_calibration)
    args.output.mkdir(parents=True, exist_ok=True)
    distribution_plot(args.output / "pilot-score-distributions.png", conditions, {r["id"]: r for r in rows}, cfg)
    cases = errors_plot(args.output / "pilot-reconstruction-errors.png", conditions, rows, indices, x, clean,
                        reconstruction, residual, reference_error)
    summary = {
        "revision": manifest["revision"], "fingerprint": manifest["fingerprint"],
        "checked_files": len(manifest["files"]), "windows": manifest["counts"], "source_groups": dict(source_counts),
        "max_checkpoint_absolute_errors": max_errors, "condition_metrics": aggregate, "representative_errors": cases,
    }
    target = args.output / "audit-metrics.json"
    target.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(f"Verified {len(manifest['files'])} artifact digests and {len(aggregate)} conditions. See {target}.")


if __name__ == "__main__":
    main()
