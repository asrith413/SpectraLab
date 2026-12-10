"""Transfer the V6 signal-feature scorer to fresh RadioML archive-index blocks."""
import argparse
import time
from pathlib import Path

import numpy as np
import torch

from packages.rf_core.core import sha, threshold, write_json
from scripts.evaluate_v5_external import duplicate_overlap, select, validate_ranges
from scripts.evaluate_v5_qam import result_for
from scripts.evaluate_v5_signal_replication import fit_signal, signal_predict
from scripts.evaluate_v6_calibration import array_sha, captures, emit_predictions, protocol
from scripts.prepare_v3_radioml import ARCHIVE_SHA256, LICENSE, SOURCE, read_archive
from scripts.v5_common import Mahalanobis, checkpoint_provenance, encode, load_checkpoint, paired_interval, read_json


def ranges_check(calibration, evaluation, previous):
    validate_ranges(calibration, evaluation)
    for interval in (calibration, evaluation):
        if any(interval[0] < old[1] and old[0] < interval[1] for old in previous):
            raise ValueError("V6 RadioML blocks overlap the prior V5 archive ranges.")


def scores_for(y, g, snrs, pred, scores, cutoffs, known, draws):
    results, decisions = {}, {}
    for key, cut in cutoffs.items():
        results[key], decisions[key] = result_for(y, g, pred, scores, cut, known, snrs)
    unknown = ~np.isin(y, known)
    baseline = decisions["synthetic_frozen"].astype(int)
    for key, row in results.items():
        flags = decisions[key].astype(int)
        row["conditional_fpr_interval"] = paired_interval(y, g, ~unknown, flags, draws)
        row["paired_delta_ci_vs_synthetic"] = {
            label: paired_interval(y, g, mask, flags-baseline, draws)
            for label, mask in (("fpr",~unknown),("unknown_recall",unknown),("64qam_recall",y=="64QAM"))}
    return results


def external(plan, signal, checkpoints, archive, historic_test, lock, output):
    radio = plan["radio"]
    ranges_check(radio["calibration_indices"], radio["evaluation_indices"], radio["previous_v5_indices"])
    known, held = radio["known"], radio["evaluation_unknown"]
    if known != signal["known"]:
        raise ValueError("RadioML must use the exact synthetic class order.")
    waveforms = read_archive(archive)
    cal, cy, cg, cs = select(waveforms, known, radio["calibration_indices"])
    if not np.isfinite(cal).all():
        raise ValueError("Non-finite external calibration I/Q.")
    path = checkpoints/plan["external_parent"]
    model, manifest, saved = load_checkpoint(path)
    if manifest["known"] != known or manifest["holdout"].split("+") != held or manifest["input_length"] != 128:
        raise ValueError("SpectraNet-V3 checkpoint is incompatible with the external classes/window.")
    model_score = Mahalanobis(saved["embedding_fit"])

    fit, labels, _, _ = captures(plan, signal, radio["signal_fit_seed"], "train", "combined")
    scaler, classifier, state = fit_signal(fit.reshape(-1,2,fit.shape[-1]), np.repeat(labels,fit.shape[1]), known)
    signal_score = Mahalanobis(state)
    synthetic_cal, _, _, _ = captures(plan, signal, radio["signal_fit_seed"], "calibration", "combined")

    def spectral(iq):
        _, features, logits = encode(model, iq)
        return model_score(features), np.array(known)[logits.argmax(axis=1)]

    def lightweight(iq):
        return signal_predict(iq, scaler, signal_score, classifier)

    policies = {}
    for name, infer, frozen in (("spectranet_v3", spectral, saved["cuts"]["mahalanobis"]),
                                ("signal_features", lightweight, threshold(lightweight(synthetic_cal[:,0])[0], lock["target"]))):
        values, _ = infer(cal)
        cutoffs = {"synthetic_frozen": frozen, "external_target10": threshold(values,.10)}
        if name == "signal_features":
            cutoffs["external_locked_target"] = threshold(values,lock["target"])
        policies[name] = {"cutoffs": cutoffs, "calibration_scores": values}
    # The external cutoff policy is durable before any test windows are selected from the archive.
    write_json(output/"external-cutoff-lock.json", {
        "source": SOURCE, "calibration_indices": radio["calibration_indices"],
        "calibration_iq_sha256": array_sha(cal), "calibration_groups_sha256": array_sha(cg),
        "target": lock["target"], "parent": checkpoint_provenance(path, manifest),
        "signal_training_sha256": array_sha(fit),
        "signal_fitted": {"mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist(),
                          "classes": classifier.classes_.tolist(), "coef": classifier.coef_.tolist(),
                          "intercept": classifier.intercept_.tolist(), "score_state": state},
        "cutoffs": {k: v["cutoffs"] for k,v in policies.items()}})
    test, y, groups, snrs = select(waveforms, known+held, radio["evaluation_indices"])
    with np.load(historic_test, allow_pickle=False) as previous:
        historic = previous["iq"]
    duplicates = duplicate_overlap(cal, test, historic)
    if not np.isfinite(test).all() or any(duplicates.values()) or set(cg)&set(groups):
        raise ValueError(f"RadioML split/check failed: {duplicates}")
    results = {}
    for name, infer in (("spectranet_v3", spectral), ("signal_features", lightweight)):
        scores, pred = infer(test)
        f = emit_predictions(output, f"radioml-{name}", {"labels":y,"groups":groups,"snrs":snrs,
                              "scores":scores,"predictions":pred,"calibration_scores":policies[name]["calibration_scores"],
                              "calibration_groups":cg,"calibration_labels":cy,"calibration_snrs":cs,"iq_sha256":array_sha(test)})
        results[name] = {"score_file":f,"operating_points":scores_for(y, groups, snrs, pred, scores,
                         policies[name]["cutoffs"], known, plan["bootstrap_draws"])}
    return {"source":SOURCE,"license":LICENSE,"archive_sha256":ARCHIVE_SHA256,"normalization":"128 samples, per-window RMS normalization",
            "calibration_rows":len(cal),"calibration_groups":len(set(cg)),"evaluation_rows":len(test),
            "evaluation_groups":len(set(groups)),"calibration_groups_sha256":array_sha(cg),
            "evaluation_groups_sha256":array_sha(groups),"evaluation_iq_sha256":array_sha(test),
            "calibration_range": radio["calibration_indices"], "evaluation_range":radio["evaluation_indices"],
            "duplicates":duplicates,"independence":"surrogate archive-index groups, capture provenance unavailable",
            "external_cutoff_lock_sha256":sha(output/"external-cutoff-lock.json"),"results":results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("plan","checkpoints","archive","historical_test","output"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    plan, signal, hashes = protocol(args.plan)
    lock_path = args.output/"lock.json"
    lock = read_json(lock_path)
    if any(lock[k] != v for k,v in hashes.items()) or lock["selection_sha256"] != sha(args.output/"selection.json"):
        raise ValueError("External protocol differs from the frozen selection lock.")
    if (args.output/"external.json").exists():
        raise ValueError("This external evaluation partition has already been opened.")
    torch.set_num_threads(2)
    start = time.monotonic()
    result = external(plan, signal, args.checkpoints, args.archive, args.historical_test, lock, args.output)
    write_json(args.output/"external.json", {**hashes,"lock_sha256":sha(lock_path),
                                             "wall_seconds":time.monotonic()-start,**result})


if __name__ == "__main__":
    main()
