"""CPU research stages for V7 paired robustness and locked independent screening."""
import argparse
from dataclasses import dataclass
from pathlib import Path
import time

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import torch

from packages.rf_core.core import sha, threshold, write_json
from packages.rf_core.open_set import fit_feature_scores
from scripts.audit_v7_v6 import FEATURE_ORDER, GROUPS, feature_values
from scripts.evaluate_v5_qam import result_for, simulate
from scripts.evaluate_v6_calibration import array_sha, emit_predictions, exact_cap
from scripts.v5_common import (Mahalanobis, checkpoint_provenance, encode, load_checkpoint,
                                median_latency, paired_interval, read_json)

HISTORICAL_SEEDS = {202612191, 202612193, 202612197, 202612211, 202612223, 202612227,
                    202612233, 202612239, 202612241, 202612243, 202612245, 202612251, 202612257}


def protocol(path):
    plan = read_json(path)
    signal_file, channel_file, reserve_file = map(Path, (plan["signal_plan"], plan["channel_plan"],
                                                         plan["historical_reservation"]))
    signal, channel, reserve = map(read_json, (signal_file, channel_file, reserve_file))
    seeds = plan["selection_seeds"]+plan["screen_seeds"]+plan["confirmation_seeds"]
    domains = list(plan["partition_domains"].values())
    if set(seeds) & (HISTORICAL_SEEDS | set(reserve["synthetic_seeds"])) or len(seeds) != len(set(seeds)):
        raise ValueError("All V7 stages require fresh disjoint seeds.")
    if len(domains) != len(set(domains)) or min(domains) <= 32:
        raise ValueError("All V7 stages require disjoint generator domains.")
    if (plan["gate"] != channel["gate"] or plan["confirmation_unknown"] != reserve["unknown"]
            or set(plan["confirmation_unknown"]) & set(signal["development_unknown"])):
        raise ValueError("V7 must preserve the nominal gate and protect confirmation classes.")
    paths = (path, signal_file, channel_file, reserve_file, Path(__file__), Path("scripts/audit_v7_v6.py"),
             Path("scripts/evaluate_v7_external.py"), Path("scripts/evaluate_v7_confirmation.py"),
             Path("scripts/evaluate_v5_qam.py"), Path("scripts/v5_common.py"),
             Path("packages/rf_core/core.py"), Path("packages/rf_core/open_set.py"))
    return plan, signal, channel, {str(p): sha(p) for p in paths}


@dataclass(frozen=True)
class Windows:
    iq: np.ndarray
    labels: np.ndarray
    groups: np.ndarray
    snrs: np.ndarray
    profiles: np.ndarray

    def manifest(self):
        return {"rows": len(self.labels), "groups": len(np.unique(self.groups)), "iq_sha256": array_sha(self.iq),
                "groups_sha256": array_sha(self.groups),
                "source_profiles": {p: len(np.unique(self.groups[self.profiles == p]))
                                    for p in np.unique(self.profiles)}}


def source_set(plan, signal, channel, seed, partition, profiles, *, unknown=(), grids=None):
    labels = signal["known"]+list(unknown)
    if unknown and partition not in ("selection", "screen", "confirmation"):
        raise ValueError("Fit and calibration partitions require known labels only.")
    if partition in ("fit", "calibration", "confirmation_calibration") and len(profiles) > 1:
        if plan["groups_per_class"][partition] % len(profiles):
            raise ValueError("Need a balanced whole-source allocation.")
    parameters = {"heldout_a": ("combined", "heldout_a"), "heldout_b": ("combined", "heldout_b")}
    out, y, groups, snrs, assignments = [], [], [], [], []
    domain = plan["partition_domains"][partition]
    for code, label in enumerate(labels):
        for source in range(plan["groups_per_class"][partition]):
            profile = profiles[source % len(profiles)]
            mode, taps = parameters.get(profile, (profile, "nominal"))
            coeffs = np.array([complex(*i) for i in channel["channel_taps"][taps]])
            for snr in signal["snrs"]:
                grid = None if grids is None else grids.get(label)
                out.append(simulate(label, seed, domain, code, source, snr, mode, signal, taps=coeffs, grid=grid))
                y.append(label)
                groups.append(f"v7:{seed}:{domain}:{label}:{source}")
                snrs.append(snr)
                assignments.append(profile)
    return Windows(np.stack(out), np.array(y), np.array(groups), np.array(snrs), np.array(assignments))


def check_disjoint(*parts):
    seen = set()
    for part in parts:
        groups = set(part.groups)
        if not groups or groups & seen:
            raise ValueError("Source sets must be nonempty and disjoint.")
        seen |= groups


class SignalModel:
    def __init__(self, fitted):
        self.state = fitted
        self.keep = np.asarray(fitted["keep"])
        self.mean, self.scale = map(np.asarray, (fitted["mean"], fitted["scale"]))
        self.classes, self.coef, self.intercept = map(np.asarray, (fitted["classes"], fitted["coef"],
                                                                  fitted["intercept"]))
        self.score = Mahalanobis(fitted["score"])

    def score_features(self, values):
        z = (values[:, self.keep]-self.mean)/self.scale
        return self.score(z), self.classes[(z @ self.coef.T+self.intercept).argmax(1)]

    def __call__(self, x):
        return self.score_features(feature_values(x))


def train(features, labels, known, keep, training):
    if set(labels) != set(known):
        raise ValueError("fit must contain exactly the known labels")
    use = features[:, keep]
    scale = StandardScaler().fit(use)
    z = scale.transform(use)
    indices = np.asarray([known.index(label) for label in labels])
    classifier = LogisticRegression(max_iter=250).fit(z, labels)
    return SignalModel({"keep": list(keep), "mean": scale.mean_.tolist(), "scale": scale.scale_.tolist(),
                        "classes": classifier.classes_.tolist(), "coef": classifier.coef_.tolist(),
                        "intercept": classifier.intercept_.tolist(),
                        "score": fit_feature_scores(z, indices, len(known), .1), "training": training})


def load_v6(history):
    rec = read_json(history/"confirmation-freeze.json")["candidate_fitted"]
    historical_cut = read_json(history/"external-cutoff-lock.json")["cutoffs"]["signal_features"]["synthetic_frozen"]
    return SignalModel({"keep": list(range(len(FEATURE_ORDER))), "mean": rec["mean"], "scale": rec["scale"],
                        "classes": rec["classifier_classes"], "coef": rec["classifier_coef"],
                        "intercept": rec["classifier_intercept"],
                        "score": rec["score_state"]}), historical_cut


def parent_inference(path, known):
    model, manifest, saved = load_checkpoint(path)
    if manifest["known"] != known or manifest["input_length"] != 128:
        raise ValueError("Checkpoint incompatible with V7 I/Q or classes.")
    maha = Mahalanobis(saved["embedding_fit"])

    def infer(iq):
        _, emb, logits = encode(model, iq)
        return maha(emb), np.asarray(known)[logits.argmax(1)]

    return infer, checkpoint_provenance(path, manifest)


def cut(source, scores, target, known):
    if set(source.labels) != set(known) or len(scores) != len(source.labels) or not np.isfinite(scores).all():
        raise ValueError("Cutoff requires finite scores on an independent known-only partition.")
    return threshold(scores, target)


def compare(plan, signal, source, pair, conditions, latency_ratio, qam="256QAM", intervals=False):
    actual, lists = {}, {}
    y, g, snrs = source.labels, source.groups, source.snrs
    for name, (scores, pred, cutoff) in pair.items():
        actual[name], lists[name] = result_for(y, g, pred, scores, cutoff, signal["known"], snrs)
    overall, parent = (actual[key]["overall"] for key in ("candidate", "parent"))
    delta = lists["candidate"].astype(int)-lists["parent"].astype(int)
    masks = {"unknown": ~np.isin(y, signal["known"]), "qam": y == qam,
             "psk": np.isin(y, ["8PSK", "16PSK"]), "known": np.isin(y, signal["known"])}
    effects = {name: float(delta[mask].mean()) for name, mask in masks.items() if mask.any()}
    gate = plan["gate"]
    checks = {}
    if conditions == "combined":
        checks = {"fpr": exact_cap(overall["false_positive"], overall["known"], gate["max_fpr"]),
                  "unknown_gain": effects["unknown"] >= gate["unknown_recall_gain"],
                  "qam_gain": effects["qam"] >= gate["near_family_recall_gain"],
                  "macro_f1": overall["macro_f1"]-parent["macro_f1"] >= -gate["known_macro_f1_maximum_loss"],
                  "latency": latency_ratio <= gate["compute_latency_ratio"],
                  "unknown_floor": overall["recall"] >= plan["nominal_recall_floor"]["overall"],
                  "qam_floor": overall["per_label"][qam] >= plan["nominal_recall_floor"]["qam"]}
        if "psk" in effects:
            checks["psk"] = effects["psk"] >= -gate["psk_recall_maximum_loss"]
    if conditions in plan["gate_stress_profiles"]:
        stress = plan["stress_gate"]
        checks = {"support": overall["known_groups"] >= stress["minimum_known_groups"],
                  "fpr": exact_cap(overall["false_positive"], overall["known"], stress["maximum_fpr"]),
                  "unknown_floor": overall["recall"] >= stress["minimum_unknown_recall"]}
    output = {"results": actual, "effects": effects, "checks": checks, "passed": all(checks.values())}
    if intervals:
        output["paired_intervals"] = {k: paired_interval(y, g, mask, delta, plan["bootstrap_draws"])
                                      for k, mask in masks.items() if mask.any()}
        output["fixed_fpr_interval"] = paired_interval(y, g, masks["known"], lists["candidate"],
                                                       plan["bootstrap_draws"])
    return output


def evidence(output, name, source, arms):
    values = {"labels": source.labels, "groups": source.groups, "snrs": source.snrs,
              "profiles": source.profiles, "iq_sha256": array_sha(source.iq)}
    values.update({f"{key}_{tag}": vals[i] for key, vals in arms.items()
                   for i, tag in enumerate(("scores", "pred"))})
    return emit_predictions(output, name, values)


def refits(plan, source, scores, test, predicted_scores, qam="256QAM"):
    rng = np.random.default_rng(70427)
    strata = [np.unique(source.groups[(source.labels == label) & (source.profiles == profile)])
              for label in np.unique(source.labels) for profile in np.unique(source.profiles)]
    unknown = ~np.isin(test.labels, np.unique(source.labels))
    result = {}
    profiles = len(np.unique(source.profiles))
    for budget in plan["group_budgets_per_class"]:
        n = budget//profiles
        if budget % profiles or n > min(map(len, strata)):
            raise ValueError("Invalid equal-profile refit group budget.")
        draws = plan["calibration_refits"] if n < min(map(len, strata)) else 1
        values = []
        for _ in range(draws):
            groups = np.concatenate([rng.choice(s, n, replace=False) for s in strata])
            cutoff = threshold(scores[np.isin(source.groups, groups)], plan["target_fpr"])
            flags = predicted_scores > cutoff
            values.append([cutoff, flags[~unknown].mean(), flags[unknown].mean(), flags[test.labels == qam].mean()])
        result[str(budget)] = dict(zip(("cutoff", "fpr", "recall", "qam"),
                                      np.quantile(values, [.025,.5,.975], axis=0).T.tolist(), strict=True))
    return result


def calibration_parts(make, fit_parts, policies, signal, plan, parent):
    pairs = {"nominal_global": make("calibration", ["combined"]),
             "balanced_global": make("calibration", plan["fit_and_alternative_calibration_profiles"])}
    for data in pairs.values():
        check_disjoint(*fit_parts, data)
    np.testing.assert_array_equal(pairs["nominal_global"].groups, pairs["balanced_global"].groups)
    cache = {key: (pairs[key], feature_values(pairs[key].iq[:,0])) for key in policies}
    nominal = pairs["nominal_global"]
    p_scores, _ = parent(nominal.iq[:,0])
    return pairs, cache, cut(nominal, p_scores, plan["target_fpr"], signal["known"])


def selection(plan, signal, channel, hashes, parent, provenance, v6, v6_cut, out, audit, plan_sha):
    if audit["protocol_sha256"] != plan_sha:
        raise ValueError("Audit is from another protocol.")
    drop = GROUPS[audit["drop_group"]]
    all_features = list(range(len(FEATURE_ORDER)))
    kept = {"all": all_features, "drop": [i for i in all_features if i not in all_features[drop]]}
    rows = []
    for seed in plan["selection_seeds"]:
        make = lambda partition, modes, **kwargs: source_set(plan, signal, channel, seed, partition, modes, **kwargs)
        fits = {"single": make("fit", ["combined"]), "balanced": make("fit", plan["fit_and_alternative_calibration_profiles"])}
        np.testing.assert_array_equal(fits["single"].groups, fits["balanced"].groups)
        _, cal, p_cut = calibration_parts(make, [fits["single"]], plan["candidate_policies"], signal, plan, parent)
        outcomes, models, cutoffs, raw_cal, latencies = {}, {}, {}, {}, {}
        for family, fit in fits.items():
            values = feature_values(fit.iq.reshape(-1,2,128))
            labels = np.repeat(fit.labels, fit.iq.shape[1])
            for name, keep in kept.items():
                models[f"{family}_{name}"] = train(values, labels, signal["known"], keep, fit.manifest())
        speed_sample = cal["nominal_global"][0].iq[:96,0:1]
        p_ms = median_latency(parent, speed_sample)
        for name, model in models.items():
            cutoffs[name], raw_cal[name], outcomes[name] = {}, {}, {}
            latencies[name] = median_latency(model, speed_sample)
            for policy, (source, features) in cal.items():
                raw_cal[name][policy] = model.score_features(features)
                cutoffs[name][policy] = cut(source, raw_cal[name][policy][0], plan["target_fpr"], signal["known"])
                outcomes[name][policy] = {"conditions": {}}
        for condition in plan["score_profiles"]:
            src = make("selection", [condition], unknown=signal["development_unknown"])
            check_disjoint(fits["single"], cal["nominal_global"][0], src)
            p = parent(src.iq[:,0])
            values = feature_values(src.iq[:,0])
            reference = v6.score_features(values)
            all_arms = {"parent": (*p, p_cut), "v6": (*reference, v6_cut)}
            for name, model in models.items():
                scores = model.score_features(values)
                all_arms[name] = (*scores, cutoffs[name]["nominal_global"])
                for policy in plan["candidate_policies"]:
                    arms = {"parent": (*p, p_cut), "v6": (*reference, v6_cut),
                            "candidate": (*scores, cutoffs[name][policy])}
                    report = compare(plan, signal, src, arms, condition, latencies[name]/p_ms)
                    outcomes[name][policy]["conditions"][condition] = report
            evidence(out, f"selection-{seed}-{condition}", src, all_arms)
        for name in models:
            for policy, (src, _) in cal.items():
                scores, pred = raw_cal[name][policy]
                evidence(out, f"selection-cal-{seed}-{name}-{policy}", src,
                         {"candidate": (scores, pred, cutoffs[name][policy])})
        rows.append({"seed": seed, "fits": {k: v.state for k, v in models.items()}, "results": outcomes,
                     "cutoffs": cutoffs, "calibration": {k: s.manifest() for k, (s, _) in cal.items()},
                     "latency_ms": {"parent": p_ms, **latencies}})
    def rank(name, policy):
        results = [row["results"][name][policy]["conditions"] for row in rows]
        failures = sum(not c for r in results for v in r.values() for c in v["checks"].values())
        nominal = [r["combined"]["results"]["candidate"]["overall"] for r in results]
        return failures, -min(r["recall"] for r in nominal), -min(r["per_label"]["256QAM"] for r in nominal), name, policy

    ranked = sorted(rank(n, p) for n in models for p in plan["candidate_policies"]
                    if (n,p) != ("single_all","nominal_global"))
    failures, _, _, name, policy = ranked[0]
    record = out/"selection.json"
    write_json(record, {"hashes": hashes, "dropped_group": audit["drop_group"], "results": rows,
                        "rank": ranked, "parent": provenance})
    write_json(out/"selection-lock.json", {"hashes": hashes, "parent": provenance, "method": name, "policy": policy,
                                          "fit_seed": rows[0]["seed"], "fit": rows[0]["fits"][name],
                                          "selection_passed": failures == 0, "selection_sha256": sha(record),
                                          "audit_sha256": sha(out/"audit.json")})


def verify_lock(out, hashes):
    lock = read_json(out/"selection-lock.json")
    if (lock["hashes"] != hashes or lock["selection_sha256"] != sha(out/"selection.json")
            or lock["audit_sha256"] != sha(out/"audit.json")):
        raise ValueError("Candidate lock does not match this protocol and selection evidence.")
    return lock


def independent(plan, signal, channel, hashes, parent, provenance, v6, v6_cut, out):
    lock = verify_lock(out, hashes)
    if provenance != lock["parent"]:
        raise ValueError("Locked baseline is different from current checkpoint.")
    model = SignalModel(lock["fit"])
    rows = []
    for seed in plan["screen_seeds"]:
        make = lambda partition, modes, **kwargs: source_set(plan, signal, channel, seed, partition, modes, **kwargs)
        _, cal, p_cut = calibration_parts(make, [], [lock["policy"]], signal, plan, parent)
        calibration, features = cal[lock["policy"]]
        cal_scores, cal_pred = model.score_features(features)
        c_cut = cut(calibration, cal_scores, plan["target_fpr"], signal["known"])
        evidence(out, f"screen-cal-{seed}", calibration, {"candidate": (cal_scores, cal_pred, c_cut)})
        speed = calibration.iq[:120,0:1]
        times = {key: median_latency(fn, speed) for key, fn in (("parent",parent),("candidate",model),("v6",v6))}
        row = {"seed": seed, "latency_ms": times, "conditions": {}, "calibration": calibration.manifest()}
        for condition in plan["score_profiles"]:
            source = make("screen", [condition], unknown=signal["development_unknown"])
            check_disjoint(calibration, source)
            iq = source.iq[:,0]
            values = feature_values(iq)
            arms = {"parent": (*parent(iq), p_cut), "v6": (*v6.score_features(values), v6_cut),
                    "candidate": (*model.score_features(values), c_cut)}
            results = compare(plan, signal, source, arms, condition, times["candidate"]/times["parent"], intervals=True)
            results["scores"] = evidence(out, f"screen-{seed}-{condition}", source, arms)
            results["manifest"] = source.manifest()
            row["conditions"][condition] = results
            if condition == "combined":
                row["cutoff_refits_p025_median_p975"] = refits(plan, calibration, cal_scores, source, arms["candidate"][0])
        rows.append(row)
    write_json(out/"screen.json", {"hashes": hashes, "lock_sha256": sha(out/"selection-lock.json"),
                                   "results": rows, "passed": all(r["passed"] for row in rows
                                                                  for r in row["conditions"].values())})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("select", "screen"))
    for name in ("plan", "checkpoints", "history", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    plan, signal, channel, hashes = protocol(args.plan)
    path = args.output/("selection-lock.json" if args.stage == "select" else "screen.json")
    if path.exists():
        raise ValueError(f"{args.stage} already recorded in {path}")
    start = time.monotonic()
    parent, provenance = parent_inference(args.checkpoints/plan["synthetic_parent"], signal["known"])
    v6, v6_cut = load_v6(args.history)
    if args.stage == "select":
        selection(plan, signal, channel, hashes, parent, provenance, v6, v6_cut, args.output,
                  read_json(args.output/"audit.json"), sha(args.plan))
    else:
        independent(plan, signal, channel, hashes, parent, provenance, v6, v6_cut, args.output)
    write_json(args.output/f"{args.stage}-runtime.json", {"wall_seconds": time.monotonic()-start, "device": "CPU"})


if __name__ == "__main__":
    main()
