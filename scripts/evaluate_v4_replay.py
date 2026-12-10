"""Audit the frozen V3 score direction and compare RadioML operating points."""
import argparse
import hashlib
import io
import json
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
import torch

from packages.rf_core.core import calibrate, metrics, operating_point, rejection_metrics, sha, threshold, write_json
from packages.rf_core.offline_research import read_phase
from packages.rf_core.open_set import feature_scores
from packages.rf_core.research_models import build_research_model
from packages.rf_core.study import digest

FINALISTS = ("hybrid-contrast", "spectranet-v3", "spectranet")
TARGET = .10


def read_json(path):
    return json.loads(path.read_text())


def cap_cut(known_scores, maximum):
    """Strict '>' empirical test threshold, retaining ties at the boundary."""
    scores = np.sort(known_scores)
    budget = int(np.floor(maximum * len(scores)))
    return float(scores[max(0, len(scores) - budget - 1)])


def intervals(rows, decisions, unknown, comparison=None):
    """Resample groups, preserving all windows and paired decisions within a group."""
    labels = np.array([r["label"] for r in rows])
    scopes = {"fpr": ~unknown, "recall": unknown, "64qam_recall": labels == "64QAM"}
    rng = np.random.default_rng(401)
    result = {}
    for key, mask in scopes.items():
        values = decisions.astype(int)
        if comparison is not None:
            values -= comparison.astype(int)
        groups = {}
        for i in np.flatnonzero(mask):
            groups.setdefault(rows[i]["group"], []).append(values[i])
        if len(groups) < 2:
            result[key] = None
            continue
        totals = np.array([(sum(v), len(v)) for v in groups.values()])
        sampled = totals[rng.integers(len(totals), size=(1000, len(totals)))].sum(1)
        result[key] = np.quantile(sampled[:, 0] / sampled[:, 1], [.025, .975]).tolist()
    return result


def evaluate(rows, scores, decisions, predicted, known, *, bootstrap=True):
    labels = np.array([row["label"] for row in rows])
    unknown = ~np.isin(labels, known)
    result = metrics(scores, decisions, unknown, labels, predicted)
    result.update(rejection_metrics(scores, unknown, ~unknown & (predicted == labels)))
    mask = labels == "64QAM"
    result["64qam_recall"] = float(decisions[mask].mean()) if mask.any() else None
    result["groups_by_label"] = {str(label): len({r["group"] for r in rows if r["label"] == label})
                                  for label in sorted(set(labels))}
    if bootstrap:
        result["intervals"] = intervals(rows, decisions, unknown)
    return result


def replay_trial(path, manifest):
    rows = [json.loads(line) for line in (path/"predictions.jsonl").read_text().splitlines()]
    scores = np.array([row["scores"]["mahalanobis"] for row in rows])
    prediction = np.array([row["predicted"] for row in rows])
    logits = np.array([row["logits"] for row in rows])
    if not np.array_equal(np.asarray(manifest["known"])[logits.argmax(axis=1)], prediction):
        raise ValueError(f"Class order does not reproduce saved predictions in {path}.")
    cut = read_json(path/"calibration.json")["cuts"]["mahalanobis"]
    if not np.array_equal(scores > cut, [r["rejected"]["mahalanobis"] for r in rows]):
        raise ValueError(f"Cut or score direction differs in {path}.")
    result = evaluate(rows, scores, scores > cut, prediction, manifest["known"])
    saved = read_json(path/"metrics.json")["mahalanobis"]
    for key in ("recall", "fpr", "auroc", "oscr", "known_accuracy", "average_precision"):
        if not np.isclose(result[key], saved[key]):
            raise ValueError(f"Historical metric {key} differs in {path}.")
    return rows, scores, prediction, cut, result


def audit_synthetic_cut(data, path, manifest):
    local = read_json(data/"dataset-manifest.json")
    if local["files"]["development.npz"] != manifest["input_files"]["development.npz"]:
        raise ValueError("Cannot replay calibration against mismatched I/Q bytes.")
    iq, _, rows = read_phase(data, "development", local["files"])
    saved = read_json(path/"calibration.json")
    model = build_research_model(len(manifest["known"]), manifest["profile"])
    model.load_state_dict(torch.load(path/"spectranet.pt", map_location="cpu", weights_only=True))
    model.eval()
    chosen = [i for i, row in enumerate(rows) if row["split"] == "calibration"]
    groups = {rows[i]["group"] for i in chosen}
    if any(rows[i]["label"] not in manifest["known"] for i in chosen):
        raise ValueError("Synthetic calibration contains an unknown label.")
    if groups & {r["group"] for r in rows if r["split"] != "calibration"}:
        raise ValueError("Synthetic calibration groups overlap fitting partitions.")
    with torch.inference_mode():
        embeddings = torch.cat([model(x)["embedding"] for x in torch.from_numpy(iq[chosen]).split(128)])
    scores = feature_scores(embeddings, saved["embedding_fit"])["mahalanobis"].numpy()
    cut = threshold(scores, manifest["profile"]["nominal_fpr"])
    if not np.isclose(cut, saved["cuts"]["mahalanobis"], rtol=.0005, atol=.00005):
        raise ValueError(f"Known-only cutoff replay differs for {path}.")
    return {"count": len(chosen), "groups": len(groups), "cpu_replay_cut": cut}


def synthetic(root, calibration_root=None):
    finals, evidence, paired = {}, {}, {}
    for path in sorted(root.glob("*/manifest.json")):
        manifest = read_json(path)
        if digest(path.parent, manifest["files"]) != manifest["files"]:
            raise ValueError(f"Artifact hash mismatch in {path}.")
        name = path.parent.name
        dataset = manifest["provenance"]["dataset"]["id"]
        flat_manifest = root/f"{dataset}-dataset-manifest.json"
        dataset_manifest = read_json(flat_manifest if flat_manifest.is_file() else root/dataset/"dataset-manifest.json")
        if dataset_manifest["files"] != manifest["input_files"]:
            raise ValueError(f"Dataset hash mismatch in {path}.")
        rows, scores, prediction, cut, original = replay_trial(path.parent, manifest)
        evidence[name] = {"device": manifest["device"], "runtime": manifest.get("runtime"),
                          "seed": manifest["profile"]["seed"], "epochs": len(read_json(path.parent/"history.json")),
                          "revision": manifest["provenance"]["frozen_revision"],
                          "checkpoint": manifest["files"]["spectranet.pt"],
                          "test": manifest["input_files"]["test.npz"]}
        if name.removeprefix(dataset+"-") not in FINALISTS:
            continue
        calibration = audit_synthetic_cut(calibration_root/dataset, path.parent, manifest) if calibration_root else None
        labels = np.array([row["label"] for row in rows])
        known = manifest["known"]
        unknown = ~np.isin(labels, known)
        strata = []
        for snr in (None, *sorted({row["snr"] for row in rows})):
            for label in sorted(set(labels)):
                mask = (labels == label) & np.array([snr is None or row["snr"] == snr for row in rows])
                strata.append({"snr": snr, "label": label, "windows": int(mask.sum()),
                               "groups": len({r["group"] for r, use in zip(rows, mask) if use}),
                               "quantiles": np.quantile(scores[mask], [.1, .25, .5, .75, .9]).tolist(),
                               "recall_or_fpr": float((scores[mask] > cut).mean())})
        curve = {}
        for fpr in (.05, .10, .15, .20):
            curve[str(fpr)] = evaluate(rows, scores, scores > cap_cut(scores[~unknown], fpr), prediction, known, bootstrap=False)
        finals[name] = {"calibration_target": manifest["profile"]["nominal_fpr"], "cut": cut,
                        "operating_point": original, "test_curve": curve, "strata": strata, "known_calibration": calibration}
        paired.setdefault(dataset, {})[name] = (rows, scores > cut, unknown)
    comparisons = {}
    for dataset, trials in paired.items():
        reference_rows, baseline, unknown = trials[dataset+"-spectranet"]
        for name, (rows, flags, _) in trials.items():
            if name != dataset+"-spectranet":
                if any(any(r[key] != s[key] for key in ("id", "group", "label", "snr"))
                                                  for r, s in zip(rows, reference_rows, strict=True)):
                    raise ValueError("Paired predictions use different test windows.")
                comparisons[name] = intervals(rows, flags, unknown, baseline)
    return {"evidence": evidence, "finalists": finals, "paired_delta_vs_spectranet": comparisons}


def row_hashes(iq):
    return {hashlib.sha256(np.ascontiguousarray(window)).digest() for window in iq}


def transfer(data, runs, historical):
    spec = read_json(data/"dataset-manifest.json")
    known = spec["known"]
    dev, _, dev_rows = read_phase(data, "development", spec["files"])
    cal_ids = [i for i, row in enumerate(dev_rows) if row["split"] == "calibration"]
    cal_rows = [dev_rows[i] for i in cal_ids]
    if not cal_rows or set(r["label"] for r in cal_rows) != set(known):
        raise ValueError("RadioML calibration must include only the declared known classes.")
    test, _, test_rows = read_phase(data, "test", spec["files"])
    if ({r["id"] for r in dev_rows} & {r["id"] for r in test_rows}
            or {r["group"] for r in dev_rows} & {r["group"] for r in test_rows}):
        raise ValueError("RadioML development and test overlap by ID or group.")
    with np.load(data/"development.npz", allow_pickle=False) as d, np.load(data/"test.npz", allow_pickle=False) as t:
        raw_dev, raw_test = d["iq"], t["iq"]
    raw_duplicates = len(row_hashes(raw_dev) & row_hashes(raw_test))
    if raw_duplicates or row_hashes(dev) & row_hashes(test):
        raise ValueError("RadioML development and test share identical windows.")
    # Check 64-sample exact overlaps at 32-sample strides on raw windows.
    dev_segments = set.union(*(row_hashes(raw_dev[:, :, offset:offset+64]) for offset in (0, 32, 64)))
    test_segments = set.union(*(row_hashes(raw_test[:, :, offset:offset+64]) for offset in (0, 32, 64)))
    segment_overlap = len(dev_segments & test_segments)
    historical = read_json(historical)
    if historical["test_sha256"] != spec["files"]["test.npz"] or historical["dataset_manifest_sha256"] != sha(data/"dataset-manifest.json"):
        raise ValueError("RadioML replay input differs from the historical transfer protocol.")
    records = {}
    for path in sorted(runs.glob("*/manifest.json")):
        source = path.parent
        if source.name not in historical["trials"]:
            continue
        manifest = read_json(path)
        dataset = manifest["provenance"]["dataset"]["id"]
        if source.name.removeprefix(dataset+"-") not in FINALISTS:
            continue
        if (manifest["known"] != known or manifest["holdout"] != spec["holdout"]
                or manifest["input_length"] != test.shape[-1]
                or digest(source, manifest["files"]) != manifest["files"]):
            raise ValueError("RadioML replay requires the verified matching checkpoint.")
        model = build_research_model(len(known), manifest["profile"])
        model.load_state_dict(torch.load(source/"spectranet.pt", map_location="cpu", weights_only=True))
        model.eval()
        saved = read_json(source/"calibration.json")
        def predict(iq):
            with torch.inference_mode():
                batches = [model(batch) for batch in torch.from_numpy(iq).split(128)]
                logits = torch.cat([b["logits"] for b in batches])
                scores = feature_scores(torch.cat([b["embedding"] for b in batches]), saved["embedding_fit"])
            return scores["mahalanobis"].numpy(), np.array(known)[logits.argmax(1).numpy()]
        cal_scores, _ = predict(dev[cal_ids])
        policy = calibrate(cal_scores, np.array([r["snr"] for r in cal_rows]),
                           SimpleNamespace(snrs=spec["snr_db"], fpr=TARGET), "oracle",
                           [r["group"] for r in cal_rows])
        scores, prediction = predict(test)
        frozen = scores > saved["cuts"]["mahalanobis"]
        replayed = evaluate(test_rows, scores, frozen, prediction, known)
        previous = historical["trials"][source.name]
        for key in ("fpr", "recall", "auroc"):
            if not np.isclose(replayed[key], previous["overall"][key], atol=1e-5):
                raise ValueError(f"RadioML frozen replay mismatch {source.name}: {key}.")
        global_flags = scores > policy["global_threshold"]
        oracle_flags = scores > np.array([operating_point(policy, r["snr"])[0] for r in test_rows])
        unknown = ~np.isin([r["label"] for r in test_rows], known)
        records[source.name] = {"frozen": replayed,
                                "global": evaluate(test_rows, scores, global_flags, prediction, known),
                                "global_delta_ci_vs_frozen": intervals(test_rows, global_flags, unknown, frozen),
                                "oracle_with_fallback": evaluate(test_rows, scores, oracle_flags, prediction, known),
                                "oracle_policy": policy,
                                "snr_rows": {str(snr): {
                                    name: evaluate([r for r, keep in zip(test_rows, mask) if keep],
                                                   scores[mask], flags[mask], prediction[mask], known, bootstrap=False)
                                    for name, flags in (("frozen", frozen), ("global", global_flags))}
                                    for snr in spec["snr_db"]
                                    for mask in [np.array([r["snr"] == snr for r in test_rows])]}}
    return {"manifest": spec, "development_test_exact_duplicates": raw_duplicates,
            "development_test_stride32_exact_64sample_overlaps": segment_overlap,
            "calibration_windows": len(cal_rows), "calibration_surrogate_groups": len({r["group"] for r in cal_rows}),
            "test_windows": len(test_rows), "test_surrogate_groups": len({r["group"] for r in test_rows}),
            "uncertainty_unit": "archive-index surrogate block, not a physical capture", "trials": records}


def verify_archive(path):
    with ZipFile(path) as archive:
        count = 0
        for line in archive.read("SHA256SUMS").decode().splitlines():
            expected, name = line.split(maxsplit=1)
            if hashlib.sha256(archive.read(name)).hexdigest() != expected:
                raise ValueError(f"Handoff member hash mismatch: {name}.")
            count += 1
        nested = archive.read("primary-results/cuda/SpectraLab_V3_Primary_cuda.zip")
        with ZipFile(io.BytesIO(nested)) as cuda:
            manifests = sum(n.endswith("/manifest.json") for n in cuda.namelist())
    return {"handoff_sha256": sha(path), "members_verified": count,
            "nested_cuda_sha256": hashlib.sha256(nested).hexdigest(), "nested_trial_manifests": manifests}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for positional in ("handoff", "cuda_runs", "cpu_runs", "radioml", "historical", "output"):
        parser.add_argument(positional, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    result = {"handoff": verify_archive(args.handoff), "cuda": synthetic(args.cuda_runs, args.cpu_runs),
              "cpu": synthetic(args.cpu_runs), "radioml": transfer(args.radioml, args.cuda_runs, args.historical)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, result)


if __name__ == "__main__":
    main()
