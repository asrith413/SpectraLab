"""Evaluate the pattern detector against the V8 pair on predeclared new signals."""

import argparse
import json
import subprocess
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np

from packages.rf_core import noise_cutoff
from packages.rf_core.core import metrics, normalize, sha, write_json
from packages.rf_core.model_pair import SavedModel, pair_scores
from packages.rf_core.pattern_fit import ORDERS, PatternDetector, echo_strength, pattern_misfits
from packages.rf_core.research_data import CLASSES, SNRS, phase_windows
from packages.rf_core.study import digest, revision
from scripts.run_v8_pair import LOCKED_FILES as V8_FILES
from scripts.run_v8_pair import interval

LOCKED_FILES = (*V8_FILES, "packages/rf_core/pattern_fit.py", "scripts/run_v9_confirmation.py")


def draw(seed, split, sources, signals, labels, offset=0):
    iq, _, rows = phase_windows(seed, {split: sources}, signals["length"], signals["channels"],
                                labels=labels, group_offset=offset)
    return normalize(iq)[0], rows


def score_seed(plan, models, entry, offset=0):
    signals = plan["signals"]
    unknown = (*signals["related_unknown"], *signals["unrelated_unknown"])
    known, known_rows = draw(entry["signal_seed"], "calibration", signals["calibration_sources"], signals, CLASSES)
    test, rows = draw(entry["signal_seed"], "test", signals["test_sources"], signals, (*CLASSES, *unknown), offset)
    pair = [SavedModel(models/entry["model_run"]/name) for name in ("current", "symbol")]
    known_scores, known_types = zip(*(model.score(known, "softmax") for model in pair))
    scores, types = zip(*(model.score(test, "softmax") for model in pair))
    known_types, types = sum(known_types).argmax(1), sum(types).argmax(1)
    known_estimates, estimates = (noise_cutoff.estimate_snr(windows, SNRS[0], SNRS[-1]) for windows in (known, test))

    fitted, combined = pair_scores(known_scores, known_estimates, scores, estimates, SNRS)
    policy = noise_cutoff.fit_policies({"pair": fitted}, known_estimates, known_rows, plan["nominal_fpr"])["pair"]
    if tuple(ORDERS) != CLASSES:
        raise ValueError("Pattern columns must follow the classifier's type order.")
    known_misfits, misfits = (pattern_misfits(windows)[np.arange(len(windows)), chosen]
                              for windows, chosen in ((known, known_types), (test, types)))
    detector = PatternDetector(known_misfits, known_estimates, echo_strength(known), known_types, known_rows,
                               plan["nominal_fpr"])
    ranks, flagged = detector.flag(misfits, estimates, echo_strength(test), types)
    return {"v8_pair": {"scores": combined, "flagged": combined > noise_cutoff.cutoffs(policy, estimates)},
            "pattern": {"scores": ranks, "flagged": flagged}}, np.asarray(CLASSES)[types], rows


def evaluate(plan, scored):
    signals = plan["signals"]
    related, unrelated = signals["related_unknown"], signals["unrelated_unknown"]
    rows = [row for _, _, part in scored for row in part]
    seeds = np.concatenate([np.full(len(part), index) for index, (_, _, part) in enumerate(scored)])
    labels, groups, channels, snr = (np.array([row[key] for row in rows]) for key in ("label", "group", "channel", "snr"))
    predicted = np.concatenate([types for _, types, _ in scored])
    joined = {name: {key: np.concatenate([result[name][key] for result, _, _ in scored]) for key in ("scores", "flagged")}
              for name in ("v8_pair", "pattern")}
    known, clean = np.isin(labels, CLASSES), snr >= 6
    scopes = {"all": np.ones(len(rows), dtype=bool), "snr>=6": clean, "snr<=0": ~clean,
              **{f"seed-{entry['signal_seed']}": seeds == index for index, entry in enumerate(plan["seeds"])},
              **{f"snr>=6 {name}": clean & (channels == name) for name in signals["channels"]}}
    report = {}
    for name, result in joined.items():
        report[name] = {}
        for scope, mask in scopes.items():
            caught = {label: float(result["flagged"][mask & (labels == label)].mean()) for label in (*related, *unrelated)}
            kept = mask & (known | np.isin(labels, related))
            report[name][scope] = {"caught": caught, "false_alarms": float(result["flagged"][mask & known].mean()),
                                   "known_vs_related": metrics(result["scores"][kept], result["flagged"][kept],
                                                               ~known[kept], labels[kept], predicted[kept])}
    change = joined["pattern"]["flagged"].astype(float) - joined["v8_pair"]["flagged"]
    strata = np.array([f"{seed}/{label}" for seed, label in zip(seeds, labels)])
    masks = {"related": np.isin(labels, related), "unrelated": np.isin(labels, unrelated), "false_alarms": known,
             **{label: labels == label for label in (*related, *unrelated)}}
    changes = {name: interval(groups[mask], strata[mask], change[mask]) for name, mask in masks.items()}
    limits, result = plan["criteria"], report["pattern"]
    checks = {
        "related_gain": changes["related"]["ci95"][0] > limits["related_gain_lower_bound_above"],
        "64QAM_gain": changes["64QAM"]["ci95"][0] > limits["64QAM_gain_lower_bound_above"],
        "unrelated_gain": changes["unrelated"]["ci95"][0] > limits["unrelated_gain_lower_bound_above"],
        "4PAM_kept": changes["4PAM"]["change"] >= limits["4PAM_change_at_least"],
        "false_alarms": result["all"]["false_alarms"] <= limits["false_alarm_rate_at_most"],
        "false_alarms_each_clean_channel": all(result[f"snr>=6 {name}"]["false_alarms"]
                                                <= limits["clean_channel_false_alarm_rate_at_most"]
                                                for name in signals["channels"]),
    }
    return {"confirmed": all(checks.values()), "checks": checks, "changes": changes, "results": report}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("models", type=Path, help="Completed run_v8_pair output directory.")
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError("Choose a fresh output directory.")
    if subprocess.check_output(["git", "status", "--porcelain", "--", *LOCKED_FILES, str(args.plan)], text=True):
        raise ValueError("Commit the plan and code before evaluating.")
    plan = json.loads(args.plan.read_text())
    record = {"revision": revision(), "plan_sha256": sha(args.plan), "code": digest(Path("."), LOCKED_FILES),
              "models": {f"{entry['model_run']}/{name}": sha(args.models/entry["model_run"]/name/"spectranet.pt")
                         for entry in plan["seeds"] for name in ("current", "symbol")}}
    args.output.mkdir(parents=True)
    write_json(args.output/"lock.json", record)
    with ProcessPoolExecutor(args.workers) as pool:
        scored = list(pool.map(partial(score_seed, plan, args.models), plan["seeds"]))
    if digest(Path("."), LOCKED_FILES) != record["code"]:
        raise ValueError("The code changed during evaluation.")
    result = evaluate(plan, scored)
    write_json(args.output/"results.json", result)
    print(json.dumps({key: result[key] for key in ("confirmed", "checks", "changes")}))


if __name__ == "__main__":
    main()
