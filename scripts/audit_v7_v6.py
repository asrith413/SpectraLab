"""Audit V6 predictions and diagnose channel shifts from its saved development fit."""
import argparse
from pathlib import Path

import numpy as np
from sklearn.metrics import confusion_matrix

from packages.rf_core.core import normalize, sha, threshold, write_json
from scripts.evaluate_v5_qam import basic_features, result_for
from scripts.evaluate_v6_calibration import array_sha, captures
from scripts.v5_common import Mahalanobis, read_json

GROUPS = {"amplitude": slice(0, 5), "differential_phase": slice(5, 9)}
FEATURE_ORDER = ["amp_q10", "amp_q25", "amp_q50", "amp_q75", "amp_q90",
                 "diff_re", "diff_im", "diff_square_re", "diff_square_im"]


def feature_values(iq):
    if iq.ndim != 3 or iq.shape[1:] != (2, 128):
        raise ValueError("Expected a batch of 128-sample channel-first I/Q windows.")
    return basic_features(normalize(iq)[0])


def classifier_parameters(fit):
    return (np.asarray(fit["classifier_classes"]), np.asarray(fit["classifier_coef"]),
            np.asarray(fit["classifier_intercept"]))


def inspect_distances(raw, fit, labels, known):
    normalized = (raw-np.asarray(fit["mean"]))/np.asarray(fit["scale"])
    state = fit["score_state"]
    centroids, lower = np.asarray(state["centroids"]), np.asarray(state["cholesky"])
    whitening = np.linalg.solve(lower, np.eye(len(lower))).T
    precision = whitening @ whitening.T
    delta = normalized[:, None] - centroids[None]
    contribution = delta * (delta @ precision)
    distances = contribution.sum(axis=-1)
    winner = np.argmin(distances, axis=1)
    cls, coef, intercept = classifier_parameters(fit)
    pred = cls[(normalized @ coef.T + intercept).argmax(axis=1)]
    rows = np.flatnonzero(np.isin(labels, known))
    true = np.array([known.index(label) for label in labels[rows]])
    true_components = contribution[rows, true]
    winner_components = contribution[rows, winner[rows]]
    score = distances[np.arange(len(distances)), winner]
    np.testing.assert_allclose(score, Mahalanobis(state)(normalized), atol=1e-10)
    return score, pred, distances, true_components, winner_components, normalized


def verify_predictions(root, name, expected, cutoffs, known):
    path = root/f"{name}.npz"
    with np.load(path, allow_pickle=False) as scores:
        actual = {}
        for key, cutoff in cutoffs.items():
            row, _ = result_for(scores["labels"], scores["groups"], scores[f"{key}_pred"],
                                scores[f"{key}_scores"], cutoff, known, scores["snrs"])
            if {**row, "by_snr": {str(k): v for k, v in row["by_snr"].items()}} != expected[key]:
                raise AssertionError(f"Archived prediction replay differs for {name}, {key}")
            actual[key] = row["overall"]
    return {"file_sha256": sha(path), "metrics": actual}


def audit(plan_file, history):
    v7 = read_json(plan_file)
    v6, signal = map(read_json, (v7["channel_plan"], v7["signal_plan"]))
    v6_screen = read_json(history/"screen.json")
    v6_confirm = read_json(history/"confirmation.json")
    seed = v6["screen_seeds"][0]
    record = next(r for r in v6_screen["results"] if r["seed"] == seed)
    known = signal["known"]
    condition_data, arrays = {}, {}
    archived = {}
    for key, record_ref in (("synthetic_confirmation", v6_confirm["synthetic"][0]["conditions"]["combined"]),
                            ("external_confirmation", v6_confirm["external"])):
        name = ("confirmation-"+str(v6_confirm["synthetic"][0]["seed"])+"-combined"
                if key == "synthetic_confirmation" else "confirmation-radioml")
        expected = {k: record_ref[k] for k in ("parent", "candidate")}
        archived[key] = verify_predictions(history, name, expected,
                                           {k: v["threshold"] for k, v in expected.items()}, known)
    calibration, cy, _, _ = captures(v6, signal, seed, "calibration", "combined")
    cutoff = record["conditions"]["combined"]["locked_global"]["candidate"]["threshold"]
    cal_scores, *_ = inspect_distances(feature_values(calibration[:, 0]), record["fitted"], cy, known)
    np.testing.assert_allclose(threshold(cal_scores, .10), cutoff, atol=1e-10)
    for condition in v7["score_profiles"]:
        raw, labels, groups, snrs = captures(v6, signal, seed, "screen", condition)
        evidence = record["conditions"][condition]["score_file"]
        if array_sha(raw) != evidence["iq_sha256"] or sha(history/evidence["path"]) != evidence["score_file_sha256"]:
            raise ValueError(f"V6 evidence mismatch in {condition}.")
        scores, pred, distances, true, nearest, standardized = inspect_distances(
            feature_values(raw[:, 0]), record["fitted"], labels, known)
        with np.load(history/evidence["path"], allow_pickle=False) as saved:
            np.testing.assert_allclose(scores, saved["candidate_scores"], atol=1e-10)
            np.testing.assert_array_equal(pred, saved["candidate_pred"])
            np.testing.assert_array_equal(groups, saved["groups"])
        results, flags = result_for(labels, groups, pred, scores, cutoff, known, snrs)
        mask_known = np.isin(labels, known)
        qam = labels == "256QAM"
        condition_data[condition] = {
            "iq_sha256": array_sha(raw), "results": results,
            "known_confusion": confusion_matrix(labels[mask_known], pred[mask_known], labels=known).tolist(),
            "known_rejected_confusion": confusion_matrix(labels[mask_known & flags], pred[mask_known & flags],
                                                          labels=known).tolist(),
            "score_quantiles": {label: np.quantile(scores[labels == label], [.1,.5,.9]).tolist()
                                for label in np.unique(labels)},
            "nearest_centroid_counts_256qam": np.bincount(distances[qam].argmin(1), minlength=len(known)).tolist(),
        }
        arrays[condition] = (true, nearest, standardized[mask_known], scores[mask_known], groups, labels)
    nominal = arrays["combined"]
    for condition, (true, nearest, z, score, groups, labels) in arrays.items():
        np.testing.assert_array_equal(groups, nominal[4])
        np.testing.assert_array_equal(labels, nominal[5])
        known_labels = labels[np.isin(labels, known)]
        condition_data[condition]["paired_shift_vs_combined"] = {
            label: {"mean_nearest_score_shift": float((score-nominal[3])[known_labels == label].mean()),
                    "mean_true_class_components": {name: float((true-nominal[0])[known_labels == label, sl].sum(1).mean())
                                                   for name, sl in GROUPS.items()},
                    "mean_nearest_components": {name: float((nearest-nominal[1])[known_labels == label, sl].sum(1).mean())
                                                for name, sl in GROUPS.items()},
                    "mean_abs_standardized_feature_shift": np.abs(z-nominal[2])[known_labels == label].mean(0).tolist()}
            for label in known}
    clean = condition_data["clean"]["paired_shift_vs_combined"]
    contribution = {name: float(np.mean([r["mean_true_class_components"][name] for r in clean.values()]))
                    for name in GROUPS}
    return {"protocol_sha256": sha(plan_file), "screen_seed": seed, "class_order": known,
            "feature_order": FEATURE_ORDER, "cutoff": cutoff, "archive_replay": archived,
            "calibration_verified": True, "conditions": condition_data,
            "clean_true_class_contribution": contribution, "drop_group": max(contribution, key=contribution.get)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("history", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    write_json(args.output, audit(args.plan, args.history))


if __name__ == "__main__":
    main()
