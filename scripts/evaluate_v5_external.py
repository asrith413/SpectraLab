"""Global calibration support and transfer on unused RadioML archive blocks."""
import argparse
import hashlib
from pathlib import Path
import numpy as np
import torch

from packages.rf_core.core import sha, threshold, write_json
from packages.rf_core.research_data import SNRS
from scripts.prepare_v3_radioml import ALIAS, ARCHIVE_SHA256, BLOCKS, GROUP_SIZE, LICENSE, SOURCE, read_archive
from scripts.v5_common import Mahalanobis, checkpoint_provenance, encode, load_checkpoint, measures, paired_interval, read_json


def validate_ranges(cal, test):
    limits = [*BLOCKS.values(), cal, test]
    for lo, hi in (cal, test):
        if not 0 <= lo < hi <= 1000 or lo % GROUP_SIZE or hi % GROUP_SIZE:
            raise ValueError("RadioML V5 ranges must consist of complete archive groups.")
    for i, (lo, hi) in enumerate(limits):
        if any(lo < other_hi and other_lo < hi for other_lo, other_hi in limits[i+1:]):
            raise ValueError("RadioML archive ranges overlap.")


def select(table, classes, interval):
    start, stop = interval
    arr, labels, groups, snrs = [], [], [], []
    for label in classes:
        for snr in SNRS:
            values = table[(ALIAS[label], snr)]
            if values.shape != (1000, 2, 128) or values.dtype != np.float32:
                raise ValueError("RadioML schema mismatch.")
            for index in range(start, stop):
                arr.append(values[index])
                labels.append(label)
                groups.append(f"{label}:{snr}:{index//GROUP_SIZE}")
                snrs.append(snr)
    return np.stack(arr), np.array(labels), np.array(groups), np.array(snrs)


def sample_cuts(scores, groups, labels, snrs, budgets, draws, target):
    rng = np.random.default_rng(50330)
    members = {key: np.flatnonzero(groups == key) for key in np.unique(groups)}
    strata = [np.unique(groups[(labels == label) & (snrs == snr)])
              for label in np.unique(labels) for snr in np.unique(snrs)]
    result = {}
    for budget in budgets:
        if not 0 < budget <= min(map(len, strata)):
            raise ValueError("Requested too many calibration groups per class/SNR stratum.")
        result[budget] = [
            threshold(scores[np.concatenate([members[key] for stratum in strata
                                            for key in rng.choice(stratum, size=budget, replace=False)])], target)
            for _ in range(draws if any(len(s) != budget for s in strata) else 1)]
    return result


def norm_digest(array):
    return hashlib.sha256(np.ascontiguousarray(array)).hexdigest()


def duplicate_overlap(cal, test, historical):
    def hashes(windows):
        return {norm_digest(x) for x in windows}
    return {"full": len(hashes(cal)&hashes(test)),
            "historical_eval_full": len(hashes(historical)&(hashes(cal)|hashes(test))),
            "stride32_exact64": len(set.union(*(hashes(cal[:, :, i:i+64]) for i in (0,32,64)))
                                  & set.union(*(hashes(test[:, :, i:i+64]) for i in (0,32,64))))}


def quantiles(values):
    return np.quantile(values, [.025, .5, .975]).tolist()


def evaluate_external(archive, historical_test, checkpoints, plan):
    settings = plan["radio"]
    known = plan["known"]
    holdout = ["64QAM", "4PAM"]
    cal_range = settings["calibration_indices"]
    test_range = settings["evaluation_indices"]
    validate_ranges(cal_range, test_range)
    table = read_archive(archive)
    cal, cy, cg, cs = select(table, known, cal_range)
    if not np.isfinite(cal).all():
        raise ValueError("Non-finite calibration I/Q.")
    policies = {}
    for suffix in (plan["external_reference_family"], "hybrid-contrast"):
        for key in "abc":
            path = checkpoints/f"primary-{key}-{suffix}"
            model, manifest, saved = load_checkpoint(path)
            if manifest["known"] != known or manifest["holdout"].split("+") != holdout or manifest["input_length"] != 128:
                raise ValueError("Checkpoint is incompatible with the external split.")
            score = Mahalanobis(saved["embedding_fit"])
            _, embed, _ = encode(model, cal)
            cal_scores = score(embed)
            cuts = sample_cuts(cal_scores, cg, cy, cs, settings["blocks_per_known_class_snr"],
                               settings["subsamples"], plan["calibration_target"])
            policies[path.name] = (model, manifest, score, saved["cuts"]["mahalanobis"], cuts)
    # Evaluation samples are selected only after all global cutoffs have been fixed.
    test, y, groups, snrs = select(table, known+holdout, test_range)
    with np.load(historical_test, allow_pickle=False) as past:
        historical = past["iq"]
    duplicates = duplicate_overlap(cal, test, historical)
    if not np.isfinite(test).all() or set(cg)&set(groups) or any(duplicates.values()):
        raise ValueError(f"External validation failed split checks: {duplicates}")
    results = {}
    unknown = ~np.isin(y, known)
    for name, (model, manifest, score, frozen_cut, cut_sets) in policies.items():
        _, embed, logits = encode(model, test)
        scores, predicted = score(embed), np.array(known)[logits.argmax(axis=1)]
        frozen = scores > frozen_cut
        full_cut = cut_sets[max(cut_sets)][0]
        full = scores > full_cut
        scored = {"frozen_cutoff": frozen_cut, "known_only_cutoff": full_cut,
                  "frozen": measures(y, groups, predicted, scores, frozen, known),
                  "calibrated": measures(y, groups, predicted, scores, full, known)}
        delta = full.astype(int)-frozen.astype(int)
        scored["paired_delta_ci"] = {key: paired_interval(y, groups, mask, delta, settings["bootstrap_draws"])
                                     for key, mask in (("fpr", ~unknown), ("recall", unknown), ("64QAM", y=="64QAM"))}
        scored["snr"] = {int(snr): {key: measures(y[snrs==snr], groups[snrs==snr], predicted[snrs==snr],
                                                scores[snrs==snr], flags[snrs==snr], known)
                                   for key, flags in (("frozen", frozen), ("calibrated", full))}
                         for snr in np.unique(snrs)}
        budgets = {}
        for budget, cuts in cut_sets.items():
            rates = [scores > cut for cut in cuts]
            budgets[budget*len(known)*len(SNRS)] = {
                "cutoff_quantiles": quantiles(cuts),
                "fpr_quantiles": quantiles([flag[~unknown].mean() for flag in rates]),
                "recall_quantiles": quantiles([flag[unknown].mean() for flag in rates]),
                "64qam_quantiles": quantiles([flag[y=="64QAM"].mean() for flag in rates]),
                "draws": len(cuts)}
        scored["support_sensitivity"] = budgets
        scored["checkpoint"] = checkpoint_provenance(checkpoints/name, manifest)
        results[name] = scored
    return {"source": SOURCE, "license": LICENSE, "archive_sha256": ARCHIVE_SHA256,
            "calibration_iq_sha256": norm_digest(cal), "evaluation_iq_sha256": norm_digest(test),
            "calibration_group_sha256": norm_digest(cg), "evaluation_group_sha256": norm_digest(groups),
            "historical_test_sha256": sha(historical_test), "duplicate_audit": duplicates,
            "calibration_rows": len(cal), "calibration_surrogate_groups": len(set(cg)),
            "evaluation_rows": len(test), "evaluation_surrogate_groups": len(set(groups)),
            "calibration_range": cal_range, "evaluation_range": test_range,
            "group_scope": "non-overlapping archive indices, physical capture independence unknown",
            "conditioning": "global only; nominal SNR used for retrospective reporting and support stratification",
            "results": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("plan", "archive", "historical_test", "checkpoints", "output"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    result = evaluate_external(args.archive, args.historical_test, args.checkpoints, read_json(args.plan))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, {"protocol_sha256": sha(args.plan), **result})


if __name__ == "__main__":
    main()
