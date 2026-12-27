"""Run the locked V7 candidate on independently allocated RadioML archive blocks."""
import argparse
from pathlib import Path
import time

import numpy as np
import torch

from packages.rf_core.core import sha, threshold, write_json
from scripts.evaluate_v5_external import duplicate_overlap, sample_cuts, select
from scripts.evaluate_v5_qam import result_for
from scripts.evaluate_v6_calibration import array_sha, exact_cap
from scripts.evaluate_v6_external import ranges_check
from scripts.evaluate_v7_robustness import SignalModel, Windows, evidence, load_v6, parent_inference, protocol, verify_lock
from scripts.prepare_v3_radioml import ARCHIVE_SHA256, LICENSE, SOURCE, read_archive
from scripts.v5_common import median_latency, paired_interval


def external_checks(plan, parent, candidate):
    margin = plan["radio"]["maximum_gap"]
    return {"fpr": exact_cap(candidate["false_positive"], candidate["known"], plan["radio"]["maximum_fpr"]),
            "overall_recall": candidate["recall"]-parent["recall"] >= -margin["overall_recall"],
            "64qam_recall": candidate["per_label"]["64QAM"]-parent["per_label"]["64QAM"] >= -margin["64qam_recall"],
            "macro_f1": candidate["macro_f1"]-parent["macro_f1"] >= -margin["known_macro_f1"],
            "auroc": candidate["auroc"]-parent["auroc"] >= -margin["auroc"]}


def run(args):
    start = time.monotonic()
    plan, signal, _, hashes = protocol(args.plan)
    lock = verify_lock(args.output, hashes)
    radio = plan["radio"]
    cal_id, test_id = radio["calibration_indices"], radio["evaluation_indices"]
    ranges_check(cal_id, test_id, radio["prior_ranges"])
    if radio["known"] != signal["known"]:
        raise ValueError("Synthetic and RadioML known order must match.")
    if (args.output/"external-cutoff-lock.json").exists():
        raise ValueError("This external run already has a cutoff lock. Use recorded evidence for audit.")
    table = read_archive(args.archive)
    xcal, cy, cg, cs = select(table, radio["known"], cal_id)
    if not np.isfinite(xcal).all():
        raise ValueError("Nonfinite calibration I/Q.")
    model, provenance = parent_inference(args.checkpoints/plan["external_parent"], radio["known"])
    v6, _ = load_v6(args.history)
    models = {"parent": model, "v6": v6, "candidate": SignalModel(lock["fit"])}
    cal_values = {name: fn(xcal) for name, fn in models.items()}
    cuts = {name: threshold(raw[0], plan["target_fpr"]) for name, raw in cal_values.items()}
    cut_lock = args.output/"external-cutoff-lock.json"
    write_json(cut_lock, {"archive_sha256": ARCHIVE_SHA256, "calibration_indices": cal_id,
                          "calibration_groups_sha256": array_sha(cg), "calibration_iq_sha256": array_sha(xcal),
                          "calibration_groups": len(set(cg)), "cutoffs": cuts, "parent": provenance,
                          "lock_sha256": sha(args.output/"selection-lock.json")})
    test, y, g, snrs = select(table, radio["known"]+radio["unknown"], test_id)
    with np.load(args.historical_test, allow_pickle=False) as prior:
        historic = prior["iq"]
    duplicates = duplicate_overlap(xcal, test, historic)
    if any(duplicates.values()) or set(cg)&set(g) or not np.isfinite(test).all():
        raise ValueError(f"RadioML split check failed: {duplicates}")
    source = Windows(test, y, g, snrs, np.full(len(y),"archive"))
    cal = Windows(xcal, cy, cg, cs, np.full(len(cy),"archive"))
    evidence(args.output, "external-calibration", cal, {k: (*v, cuts[k]) for k,v in cal_values.items()})
    results, arms, flags, resampling = {}, {}, {}, {}
    for name, fn in models.items():
        scores, pred = fn(test)
        results[name], flags[name] = result_for(y, g, pred, scores, cuts[name], signal["known"], snrs)
        arms[name] = (scores, pred, cuts[name])
        refit = sample_cuts(cal_values[name][0], cg, cy, cs, [1, 2], plan["calibration_refits"], plan["target_fpr"])
        resampling[name] = {}
        for budget, candidates in refit.items():
            decisions = scores[:,None] > np.asarray(candidates)
            known_mask = np.isin(y, radio["known"])
            values = [candidates, decisions[known_mask].mean(0), decisions[~known_mask].mean(0),
                      decisions[y == "64QAM"].mean(0)]
            resampling[name][budget] = np.quantile(values,[.025,.5,.975],axis=1).T.tolist()
    checks = external_checks(plan, results["parent"]["overall"], results["candidate"]["overall"])
    known = np.isin(y, signal["known"])
    delta = flags["candidate"].astype(int)-flags["parent"].astype(int)
    paired = {key: {"difference": float(delta[mask].mean()),
                    "interval": paired_interval(y,g,mask,delta,plan["bootstrap_draws"])}
              for key, mask in (("fpr",known),("unknown_recall",~known),("64qam_recall",y=="64QAM"))}
    write_json(args.output/"external.json", {
        "source": SOURCE, "license": LICENSE, "archive_sha256": ARCHIVE_SHA256,
        "surrogate_group_size": radio["surrogate_group_size"], "physical_capture_independence": False,
        "calibration": {**cal.manifest(), "indices": cal_id}, "evaluation": {**source.manifest(), "indices": test_id},
        "duplicates": duplicates, "evaluation_scores": evidence(args.output, "external-predictions", source, arms),
        "latency_ms": {k: median_latency(fn, xcal[:120,None]) for k,fn in models.items()},
        "results": results, "paired": paired, "refit_order": ["cutoff","fpr","unknown_recall","64qam_recall"],
        "resampling": resampling, "checks": checks, "passed": all(checks.values()),
        "cutoff_lock_sha256": sha(cut_lock), "wall_seconds": time.monotonic()-start})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("plan","checkpoints","history","archive","historical_test","output"):
        p.add_argument(name, type=Path)
    torch.set_num_threads(2)
    run(p.parse_args())


if __name__ == "__main__":
    main()
