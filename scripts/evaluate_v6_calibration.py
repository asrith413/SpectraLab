"""Sequential selection and independent screening of known-only global cutoffs."""
import argparse
import hashlib
import io
import time
from decimal import Decimal
from pathlib import Path

import numpy as np
import torch

from packages.rf_core.core import sha, threshold, write_json
from scripts.evaluate_v5_qam import result_for, simulate
from scripts.evaluate_v5_signal_replication import fit_signal, signal_predict
from scripts.v5_common import (Mahalanobis, checkpoint_provenance, encode, load_checkpoint,
                                median_latency, paired_interval, read_json)


def array_sha(array):
    return hashlib.sha256(np.ascontiguousarray(array)).hexdigest()


def protocol(path):
    plan = read_json(path)
    signal_path, sealed_path = map(Path, (plan["signals"], plan["reserved_manifest"]))
    signal, sealed = read_json(signal_path), read_json(sealed_path)
    reserved = {sealed["new_synthetic_seed"], sealed["historical_reservation"]["seed"],
                signal["development_seed"], *signal["replication_seeds"]}
    proposed = plan["selection_seeds"] + plan["screen_seeds"]
    if reserved.intersection(proposed) or len(proposed) != len(set(proposed)):
        raise ValueError("V6 seed overlaps historical development or reserved confirmation.")
    if set(signal["development_unknown"]) & set(sealed["unknown"]):
        raise ValueError("V6 proxy label overlaps reserved confirmation.")
    if plan["gate"] != signal["gate"]:
        raise ValueError("V6 must preserve the V5 gate.")
    if len(set(plan["partition_domains"].values())) != len(plan["partition_domains"]):
        raise ValueError("V6 capture-generation domains must be unique.")
    return plan, signal, {"protocol_sha256": sha(path), "signal_sha256": sha(signal_path),
                          "reserved_manifest_sha256": sha(sealed_path), "implementation_sha256": sha(Path(__file__))}


def captures(plan, signal, seed, partition, condition):
    labels = list(signal["known"])
    if partition in ("selection", "screen"):
        labels.extend(signal["development_unknown"])
    config = {"heldout_a": ("combined", "heldout_a"), "heldout_b": ("combined", "heldout_b")}
    mode, profile = config.get(condition, (condition, "nominal"))
    if partition == "calibration_multipath":
        mode, profile = "multipath", "calibration_multipath"
    taps = np.array([complex(*pair) for pair in plan["channel_taps"][profile]])
    count = plan["captures_per_class"][partition]
    domain = plan["partition_domains"][partition]
    out, y, group, snr_db = [], [], [], []
    for class_id, label in enumerate(labels):
        for i in range(count):
            identifier = f"v6:{seed}:{partition}:{label}:{i}"
            for snr in signal["snrs"]:
                out.append(simulate(label, seed, domain, class_id, i, snr, mode, signal, taps=taps))
                y.append(label)
                group.append(identifier)
                snr_db.append(snr)
    return np.stack(out), np.asarray(y), np.asarray(group), np.asarray(snr_db)


def exact_cap(false_alarms, count, cap):
    """Decimal comparison on original counts, independent of displayed percentages."""
    return count > 0 and Decimal(false_alarms) <= Decimal(str(cap))*Decimal(count)


def fit_trial(plan, signal, seed, model, parent_score):
    fit, labels, groups, _ = captures(plan, signal, seed, "train", "combined")
    calibration = captures(plan, signal, seed, "calibration", "combined")
    extra = captures(plan, signal, seed, "calibration_multipath", "multipath")
    if (set(groups)&set(calibration[2]) or set(groups)&set(extra[2]) or set(calibration[2])&set(extra[2])):
        raise ValueError("Training and calibration capture IDs overlap.")
    known = signal["known"]
    scaler, classifier, state = fit_signal(fit.reshape(-1, 2, fit.shape[-1]),
                                           np.repeat(labels, fit.shape[1]), known)
    scorer = Mahalanobis(state)
    def baseline(iq):
        _, emb, logits = encode(model, iq)
        return parent_score(emb), np.array(known)[logits.argmax(1)]

    def candidate(iq):
        return signal_predict(iq, scaler, scorer, classifier)

    cal_x, cal_y, cal_groups, _ = calibration
    extra_x, extra_y, extra_groups, _ = extra
    prev = baseline(cal_x[:,0])[0]
    values = candidate(cal_x[:,0])[0]
    more = candidate(extra_x[:,0])[0]
    mix_values, mix_groups = equal_budget_mix(values, cal_y, cal_groups, more, extra_y, extra_groups, known)
    times = {key: median_latency(lambda row: infer(row[:1]), cal_x[:120])
             for key, infer in (("parent", baseline), ("candidate", candidate))}
    fitted = {"mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist(),
              "classifier_classes": classifier.classes_.tolist(), "classifier_coef": classifier.coef_.tolist(),
              "classifier_intercept": classifier.intercept_.tolist(), "score_state": state}
    sources = {"train": groups, "cal": cal_groups, "extra": extra_groups}
    evidence = {"cut_parent": threshold(prev, plan["baseline_target"]), "candidate_calibration": values,
                "mixed_calibration": mix_values, "mixed_groups": mix_groups,
                "calibration_labels": cal_y, "calibration_groups": cal_groups,
                "parent_calibration": prev, "latency_ms": times,
                "calibration_sha256": array_sha(cal_x), "extra_calibration_sha256": array_sha(extra_x),
                "training_sha256": array_sha(fit)}
    return baseline, candidate, fitted, sources, evidence


def equal_budget_mix(values, labels, groups, additional, labels2, groups2, known):
    if set(groups) & set(groups2):
        raise ValueError("Mixed cutoff requires independent added calibration sources.")
    selections, selections2 = [], []
    for label in known:
        first = np.unique(groups[labels == label])
        second = np.unique(groups2[labels2 == label])
        n = len(first)//2
        if len(first) % 2 or len(second) < n or not n:
            raise ValueError("Need a balanced equal-size mixture of whole calibration sources.")
        selections.extend(first[:n])
        selections2.extend(second[:n])
    use, use2 = np.isin(groups, selections), np.isin(groups2, selections2)
    return np.r_[values[use], additional[use2]], np.r_[groups[use], groups2[use2]]


def score_captures(plan, signal, seed, partition, condition, trial):
    baseline, candidate, _, sources, _ = trial
    test, labels, groups, snrs = captures(plan, signal, seed, partition, condition)
    if any(set(groups) & set(past) for past in sources.values()):
        raise ValueError("Scored groups overlap training or calibration.")
    ps, pp = baseline(test[:,0])
    cs, cp = candidate(test[:,0])
    return {"labels": labels, "groups": groups, "snrs": snrs, "parent_scores": ps, "parent_pred": pp,
            "candidate_scores": cs, "candidate_pred": cp, "iq_sha256": array_sha(test)}


def compare(plan, signal, trial, raw, target, mixed=False):
    known = signal["known"]
    e = trial[-1]
    cut = threshold(e["mixed_calibration" if mixed else "candidate_calibration"], target)
    y, g, snrs = (raw[k] for k in ("labels", "groups", "snrs"))
    parent, pf = result_for(y, g, raw["parent_pred"], raw["parent_scores"], e["cut_parent"], known, snrs)
    candidate, cf = result_for(y, g, raw["candidate_pred"], raw["candidate_scores"], cut, known, snrs)
    delta = cf.astype(int)-pf.astype(int)
    masks = {"unknown": ~np.isin(y, known), "qam": y == "256QAM", "psk": np.isin(y, ["8PSK","16PSK"]),
             "known": np.isin(y, known)}
    effects = {key: float(delta[mask].mean()) for key, mask in masks.items()}
    effects.update(macro_f1=candidate["overall"]["macro_f1"]-parent["overall"]["macro_f1"],
                   latency_ratio=e["latency_ms"]["candidate"]/e["latency_ms"]["parent"])
    gate = plan["gate"]
    summary = candidate["overall"]
    checks = {"unknown_gain": effects["unknown"] >= gate["unknown_recall_gain"],
              "qam_gain": effects["qam"] >= gate["near_family_recall_gain"],
              "psk": effects["psk"] >= -gate["psk_recall_maximum_loss"],
              "f1": effects["macro_f1"] >= -gate["known_macro_f1_maximum_loss"],
              "latency": effects["latency_ratio"] <= gate["compute_latency_ratio"],
              "fpr": exact_cap(summary["false_positive"], summary["known"], gate["max_fpr"])}
    intervals = {key: paired_interval(y, g, mask, delta, plan["bootstrap_draws"]) for key, mask in masks.items()}
    fixed_fpr = paired_interval(y, g, masks["known"], cf.astype(int), plan["bootstrap_draws"])
    return {"parent": parent, "candidate": candidate, "paired_effects": effects,
            "paired_intervals": intervals, "conditional_fpr_interval": fixed_fpr,
            "checks": checks, "passed": all(checks.values())}


def support_variability(plan, signal, raw, evidence, target):
    rng = np.random.default_rng(60229)
    cal_groups, cal_y = evidence["calibration_groups"], evidence["calibration_labels"]
    scores = evidence["candidate_calibration"]
    unknown = ~np.isin(raw["labels"], signal["known"])
    qam = raw["labels"] == "256QAM"
    strata = [np.unique(cal_groups[cal_y == label]) for label in signal["known"]]
    output = {}
    for n in plan["sensitivity_groups_per_known_class"]:
        if n > min(map(len, strata)):
            raise ValueError("Refit requested more whole sources than available.")
        records = []
        draws = plan["calibration_refits"] if any(n < len(s) for s in strata) else 1
        for _ in range(draws):
            selection = np.concatenate([rng.choice(stratum, size=n, replace=False) for stratum in strata])
            cut = threshold(scores[np.isin(cal_groups, selection)], target)
            flags = raw["candidate_scores"] > cut
            records.append([cut, flags[~unknown].mean(), flags[unknown].mean(), flags[qam].mean()])
        output[n*len(strata)] = {"draws": draws, "p025_median_p975": {
            key: np.quantile(values, [.025,.5,.975]).tolist()
            for key, values in zip(("cutoff","fpr","unknown_recall","256qam_recall"), np.asarray(records).T, strict=True)}}
    return output


def choose_global(plan, selection):
    eligible = [target for target in plan["targets"] if all(
        row["combined_grid"][str(target)]["passed"] for row in selection)]
    if not eligible:
        return min(plan["targets"]), False
    def key(target):
        average = np.mean([[r["combined_grid"][str(target)]["candidate"]["overall"]["recall"],
                            r["combined_grid"][str(target)]["candidate"]["overall"]["per_label"]["256QAM"]]
                           for r in selection], axis=0)
        return *average, -target
    return max(eligible, key=key), True


def emit_predictions(output, name, values):
    # No object arrays or raw I/Q. Group IDs expose the exact grouping used by uncertainty estimates.
    handle = io.BytesIO()
    np.savez_compressed(handle, **{k: v for k, v in values.items() if isinstance(v, np.ndarray)})
    path = output/f"{name}.npz"
    path.write_bytes(handle.getvalue())
    return {"path": path.name, "score_file_sha256": sha(path), "iq_sha256": values.get("iq_sha256")}


def run_selection(plan, signal, hashes, model, score, provenance, output):
    selection, rows = [], []
    for seed in plan["selection_seeds"]:
        trial = fit_trial(plan, signal, seed, model, score)
        raw = {arm: score_captures(plan, signal, seed, "selection", arm, trial)
               for arm in ("combined", "multipath", "clean")}
        rec = {"seed": seed, "combined_grid": {str(t): compare(plan, signal, trial, raw["combined"], t)
                                              for t in plan["targets"]}}
        selection.append(rec)
        rows.append((trial, raw))
    target, qualified = choose_global(plan, selection)
    sensitivity = []
    for trial, raw in rows:
        sensitivity.append(compare(plan, signal, trial, raw["multipath"], target)["candidate"]["overall"]["fpr"]
                           - compare(plan, signal, trial, raw["clean"], target)["candidate"]["overall"]["fpr"])
    mix = float(np.mean(sensitivity)) >= .05
    for rec, (trial, raw) in zip(selection, rows, strict=True):
        rec["locked_global"] = {arm: compare(plan, signal, trial, raw[arm], target) for arm in raw}
        rec["mixed"] = {arm: compare(plan, signal, trial, raw[arm], target, mixed=True) for arm in raw} if mix else {}
        rec["refits"] = support_variability(plan, signal, raw["combined"], trial[-1], target)
        rec["score_files"] = {arm: emit_predictions(output, f"selection-{rec['seed']}-{arm}", raw[arm]) for arm in raw}
    selection_path = output/"selection.json"
    write_json(selection_path, {**hashes, "parent": provenance, "results": selection,
                               "target": target, "selection_passed": qualified, "mix_triggered": mix})
    write_json(output/"lock.json", {**hashes, "parent": provenance, "target": target,
                                 "global_eligible": qualified, "mix_triggered": mix,
                                 "mixed_eligible": mix and all(r["mixed"]["combined"]["passed"] for r in selection),
                                 "selection_sha256": sha(selection_path), "screen_seeds": plan["screen_seeds"],
                                 "confirmation_opened": False})


def run_screen(plan, signal, hashes, model, score, provenance, output):
    lock = read_json(output/"lock.json")
    if (any(lock[k] != v for k,v in hashes.items()) or lock["parent"] != provenance
            or lock["selection_sha256"] != sha(output/"selection.json") or lock["screen_seeds"] != plan["screen_seeds"]):
        raise ValueError("V6 lock does not match the committed protocol, parent, or recorded selection.")
    target = lock["target"]
    output_rows = []
    for seed in plan["screen_seeds"]:
        trial = fit_trial(plan, signal, seed, model, score)
        rec = {"seed": seed, "conditions": {}, "latency_ms": trial[-1]["latency_ms"],
               "fitted": trial[2], "group_counts": {k: len(set(v)) for k,v in trial[3].items()},
               "calibration_sha256": trial[-1]["calibration_sha256"], "training_sha256": trial[-1]["training_sha256"]}
        cal_arrays = {k: v for k, v in trial[-1].items() if isinstance(v, np.ndarray)}
        rec["calibration_score_file"] = emit_predictions(output, f"screen-{seed}-cutoffs", cal_arrays)
        for condition in plan["conditions"]:
            raw = score_captures(plan, signal, seed, "screen", condition, trial)
            item = {"locked_global": compare(plan, signal, trial, raw, target),
                    "untouched_target10": compare(plan, signal, trial, raw, .10),
                    "score_file": emit_predictions(output, f"screen-{seed}-{condition}", raw)}
            if lock["mix_triggered"]:
                item["mixed"] = compare(plan, signal, trial, raw, target, mixed=True)
            if condition == "combined":
                item["refits"] = support_variability(plan, signal, raw, trial[-1], target)
            rec["conditions"][condition] = item
        output_rows.append(rec)
    qualified = [name for name in ("locked_global", "mixed") if lock["global_eligible" if name=="locked_global" else "mixed_eligible"]
                 and all(row["conditions"]["combined"][name]["passed"] for row in output_rows)]
    write_json(output/"screen.json", {**hashes, "lock_sha256": sha(output/"lock.json"),
                                    "parent": provenance, "results": output_rows,
                                    "qualified_for_freeze": qualified, "confirmation_opened": False})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("select", "screen"))
    for name in ("plan","checkpoints","output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    plan, signal, hashes = protocol(args.plan)
    checkpoint = args.checkpoints/plan["parent"]
    model, manifest, saved = load_checkpoint(checkpoint)
    torch.set_num_threads(2)
    args.output.mkdir(parents=True, exist_ok=True)
    result_file = args.output/("lock.json" if args.stage=="select" else "screen.json")
    if result_file.exists():
        raise ValueError("Results already exist for this partition. Preserve them and use a fresh protocol for revisions.")
    provenance = checkpoint_provenance(checkpoint, manifest)
    start = time.monotonic()
    runner = run_selection if args.stage == "select" else run_screen
    runner(plan, signal, hashes, model, Mahalanobis(saved["embedding_fit"]), provenance, args.output)
    write_json(args.output/f"{args.stage}-runtime.json", {"device":"cpu", "elapsed_seconds": time.monotonic()-start,
                                                        "torch": torch.__version__, "threads": torch.get_num_threads()})


if __name__ == "__main__":
    main()
