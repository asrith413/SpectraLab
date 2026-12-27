"""Lock, train and evaluate the two-model pair on predeclared seeds.

Results are only written once every declared seed has finished.
"""

import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from packages.rf_core import noise_cutoff
from packages.rf_core.core import metrics, sha, write_json
from packages.rf_core.model_pair import SavedModel, pair_scores
from packages.rf_core.offline_research import ResearchProfile, read_phase
from packages.rf_core.research_data import CLASSES, HOLDOUT, RESEARCH_FILES, SNRS, make_dataset
from packages.rf_core.study import digest, revision

LOCKED_FILES = (*RESEARCH_FILES, "packages/rf_core/model_pair.py", "scripts/run_v8_pair.py")


def source_revision():
    try:
        return revision()
    except (OSError, subprocess.CalledProcessError):
        return "not a git checkout; see lock.json for source checksums"


def lock(plan_path, root):
    record = {"plan_sha256": sha(plan_path), "code": digest(Path("."), LOCKED_FILES)}
    path = root/"lock.json"
    if path.exists():
        saved = json.loads(path.read_text())
        if {key: saved[key] for key in record} != record:
            raise ValueError("The plan or code changed after locking. Use a fresh output directory.")
        return
    if root.exists() and any(root.iterdir()):
        raise ValueError("Choose an empty output directory.")
    root.mkdir(parents=True, exist_ok=True)
    write_json(path, {**record, "revision": source_revision(), "plan": json.loads(plan_path.read_text())})


def prepare(plan, plan_path, root):
    trials = []
    for seed in plan["seeds"]:
        folder = root/f"seed-{seed['dataset_seed']}"
        folder.mkdir(exist_ok=True)
        profiles = {}
        for name, options in plan["models"].items():
            values = {**plan["training"], **options, "seed": seed["training_seed"]}
            ResearchProfile.model_validate(values)
            profiles[name] = folder/f"{name}.json"
            if not profiles[name].exists():
                write_json(profiles[name], values)
        make_dataset(folder/"data", {**plan["dataset"], "dataset_seed": seed["dataset_seed"]},
                     {name: sha(path) for name, path in profiles.items()}, sha(plan_path), source_revision())
        trials += [(folder, name, path) for name, path in profiles.items()]
    return trials


def train(trial):
    folder, name, profile = trial
    if (folder/name/"manifest.json").exists():
        return
    command = [sys.executable, "-m", "packages.rf_core.offline_research", str(folder/"data"), str(folder/name),
               "--holdout", HOLDOUT, "--config", str(profile)]
    if (folder/f"{name}.resume.pt").exists():
        command.append("--resume")
    with (folder/f"{name}.log").open("a") as log:
        subprocess.run(command, check=True, stdout=log, stderr=subprocess.STDOUT,
                       env={**os.environ, "OMP_NUM_THREADS": "2"})
    print(f"Finished {folder.name} {name}", flush=True)


def score_seed(folder, plan):
    names = list(plan["models"])
    models = [SavedModel(folder/name) for name in names]
    checksums = json.loads((folder/"data"/"dataset-manifest.json").read_text())["files"]
    if any(model.manifest["input_files"] != checksums for model in models):
        raise ValueError("Both models must use the same dataset.")
    development, _, rows = read_phase(folder/"data", "development", checksums)
    test, _, evaluated = read_phase(folder/"data", "test", checksums)
    selected = [i for i, row in enumerate(rows) if row["split"] == "calibration"]
    known_rows = [rows[i] for i in selected]
    known_estimates = noise_cutoff.estimate_snr(development[selected], SNRS[0], SNRS[-1])
    estimates = noise_cutoff.estimate_snr(test, SNRS[0], SNRS[-1])
    calibration = {name: model.score(development[selected], plan["score"])[0] for name, model in zip(names, models)}
    scored = {name: model.score(test, plan["score"]) for name, model in zip(names, models)}
    values = {name: result[0] for name, result in scored.items()}
    calibration["pair"], values["pair"] = pair_scores(
        [calibration[name] for name in names], known_estimates, [values[name] for name in names], estimates, SNRS)
    probabilities = {name: result[1] for name, result in scored.items()}
    probabilities["pair"] = sum(probabilities.values())/len(names)
    policies = noise_cutoff.fit_policies(calibration, known_estimates, known_rows, plan["training"]["nominal_fpr"])
    return {name: {"scores": values[name], "flagged": values[name] > noise_cutoff.cutoffs(policies[name], estimates),
                   "predicted": np.asarray(CLASSES)[probabilities[name].argmax(1)]} for name in values}, evaluated


def interval(groups, strata, change, seed=1, draws=4000):
    """Bootstrap whole sources within each seed and label."""
    rng = np.random.default_rng(seed)
    unique, first, inverse = np.unique(groups, return_index=True, return_inverse=True)
    per_source = np.bincount(inverse, change)/np.bincount(inverse)
    totals = np.zeros(draws)
    for stratum in np.unique(strata):
        members = per_source[strata[first] == stratum]
        totals += members[rng.integers(0, len(members), (draws, len(members)))].sum(1)
    return {"change": float(per_source.mean()),
            "ci95": [float(value) for value in np.quantile(totals/len(unique), (.025, .975))]}


def evaluate(plan, root):
    scored = [score_seed(root/f"seed-{seed['dataset_seed']}", plan) for seed in plan["seeds"]]
    rows = [row for _, evaluated in scored for row in evaluated]
    seeds = np.concatenate([np.full(len(evaluated), index) for index, (_, evaluated) in enumerate(scored)])
    labels, groups, channels = (np.array([row[key] for row in rows]) for key in ("label", "group", "channel"))
    snr = np.array([row["snr"] for row in rows])
    unknown = ~np.isin(labels, CLASSES)
    joined = {name: {key: np.concatenate([result[name][key] for result, _ in scored])
                     for key in ("scores", "flagged", "predicted")} for name in scored[0][0]}
    scopes = {"all": np.ones(len(rows), dtype=bool),
              **{f"seed-{seed['dataset_seed']}": seeds == index for index, seed in enumerate(plan["seeds"])},
              **{f"snr>=6 {name}": (snr >= 6) & (channels == name) for name in sorted(set(channels))},
              "snr>=6": snr >= 6}
    report = {}
    for name, result in joined.items():
        report[name] = {}
        for scope, mask in scopes.items():
            row = metrics(result["scores"][mask], result["flagged"][mask], unknown[mask], labels[mask],
                          result["predicted"][mask])
            row["caught"] = {label: float(result["flagged"][mask & (labels == label)].mean())
                             for label in HOLDOUT.split("+")}
            report[name][scope] = row
    baseline = next(iter(plan["models"]))
    change = joined["pair"]["flagged"].astype(float) - joined[baseline]["flagged"]
    strata = np.array([f"{seed}/{label}" for seed, label in zip(seeds, labels)])
    masks = {"unknown": unknown, "false_alarms": ~unknown, **{label: labels == label for label in HOLDOUT.split("+")}}
    changes = {name: interval(groups[mask], strata[mask], change[mask]) for name, mask in masks.items()}
    criteria = plan["criteria"]
    checks = {
        "unknown_gain": changes["unknown"]["ci95"][0] > criteria["unknown_gain_lower_bound_above"],
        "64QAM_gain": changes["64QAM"]["ci95"][0] > criteria["64QAM_gain_lower_bound_above"],
        "4PAM_kept": changes["4PAM"]["change"] >= criteria["4PAM_change_at_least"],
        "false_alarms": report["pair"]["all"]["fpr"] <= criteria["false_alarm_rate_at_most"],
    }
    return {"confirmed": all(checks.values()), "checks": checks, "changes": changes, "results": report}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    lock(args.plan, args.output)
    plan = json.loads(args.plan.read_text())
    if len(plan["models"]) != 2:
        raise ValueError("Declare exactly two models, the baseline first.")
    trials = sorted(prepare(plan, args.plan, args.output), key=lambda trial: trial[1], reverse=True)
    with ThreadPoolExecutor(args.workers) as pool:
        list(pool.map(train, trials))
    lock(args.plan, args.output)
    result = evaluate(plan, args.output)
    write_json(args.output/"results.json", result)
    print(json.dumps({"confirmed": result["confirmed"], "checks": result["checks"], "changes": result["changes"]}))


if __name__ == "__main__":
    main()
