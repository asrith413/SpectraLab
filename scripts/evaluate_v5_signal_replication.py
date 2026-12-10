"""Post-screen preregistered replication of the simple signal-feature baseline."""
import argparse
from pathlib import Path
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from packages.rf_core.core import normalize, sha, threshold, write_json
from packages.rf_core.open_set import fit_feature_scores
from scripts.evaluate_v5_qam import basic_features, capture_set, result_for
from scripts.v5_common import (Mahalanobis, checkpoint_provenance, encode, load_checkpoint,
                                median_latency, paired_interval, read_json)


def fit_signal(x, labels, known):
    norm, _ = normalize(x)
    features = basic_features(norm)
    scaler = StandardScaler().fit(features)
    z = scaler.transform(features)
    labels_as_int = np.array([known.index(label) for label in labels])
    state = fit_feature_scores(z, labels_as_int, len(known), .1)
    classifier = LogisticRegression(max_iter=250).fit(z, labels)
    return scaler, classifier, state


def signal_predict(x, scaler, score, classifier):
    normalized, _ = normalize(x)
    z = scaler.transform(basic_features(normalized))
    return score(z), classifier.predict(z)


def experiment(plan, seed, model, score):
    x, y, train_groups, _ = capture_set(plan, seed, "train", "combined")
    xcal, _, cal_groups, _ = capture_set(plan, seed, "calibration", "combined")
    scaler, classifier, state = fit_signal(x.reshape(-1, 2, x.shape[-1]), np.repeat(y, x.shape[1]), plan["known"])
    candidate = Mahalanobis(state)

    def parent_predict(samples):
        _, embed, logits = encode(model, samples)
        return score(embed), np.array(plan["known"])[logits.argmax(axis=1)]

    def feature_predict(samples):
        return signal_predict(samples, scaler, candidate, classifier)

    cut_parent = threshold(parent_predict(xcal[:, 0])[0], plan["calibration_target"])
    cut_candidate = threshold(feature_predict(xcal[:, 0])[0], plan["calibration_target"])
    processing = {name: median_latency(lambda row: infer(row[:1]), xcal[:120])
                  for name, infer in (("parent", parent_predict), ("candidate", feature_predict))}
    test, labels, groups, snrs = capture_set(plan, seed, "development", "combined")
    if set(train_groups) & set(cal_groups) or set(groups) & (set(cal_groups) | set(train_groups)):
        raise ValueError("Signal replication sources overlap.")
    p, pp = parent_predict(test[:, 0])
    c, cp = feature_predict(test[:, 0])
    prior, pf = result_for(labels, groups, pp, p, cut_parent, plan["known"], snrs)
    new, cf = result_for(labels, groups, cp, c, cut_candidate, plan["known"], snrs)
    delta = cf.astype(int)-pf.astype(int)
    unk = ~np.isin(labels, plan["known"])
    qam = labels == "256QAM"
    psk = np.isin(labels, ["8PSK", "16PSK"])
    effects = {"unknown": float(delta[unk].mean()), "qam": float(delta[qam].mean()),
               "psk": float(delta[psk].mean()), "macro_f1": new["overall"]["macro_f1"]-prior["overall"]["macro_f1"],
               "fpr": new["overall"]["fpr"], "latency_ratio": processing["candidate"]/processing["parent"]}
    ci = {key: paired_interval(labels, groups, mask, delta, plan["bootstrap_draws"])
          for key, mask in (("unknown", unk), ("qam", qam), ("psk", psk), ("fpr", ~unk))}
    g = plan["gate"]
    passed = (effects["unknown"] >= g["unknown_recall_gain"] and effects["qam"] >= g["near_family_recall_gain"]
              and effects["psk"] >= -g["psk_recall_maximum_loss"] and effects["fpr"] <= g["max_fpr"]
              and effects["macro_f1"] >= -g["known_macro_f1_maximum_loss"]
              and effects["latency_ratio"] <= g["compute_latency_ratio"])
    return {"seed": seed, "captures": [len(set(g)) for g in (train_groups, cal_groups, groups)], "parent": prior,
            "candidate": new, "paired_effects": effects, "paired_ci95": ci, "latency_ms": processing, "passed": passed}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("protocol", "replication", "sealed", "checkpoints", "output"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    plan, replication, sealed = (read_json(x) for x in (args.protocol, args.replication, args.sealed))
    reserved = {sealed["new_synthetic_seed"], sealed["historical_reservation"]["seed"], plan["development_seed"]}
    seeds = replication["replication_seeds"]
    if set(seeds) & reserved or set(plan["development_unknown"]) & set(sealed["unknown"]):
        raise ValueError("Replication would use an ineligible seed or label.")
    torch.set_num_threads(2)
    path = args.checkpoints / replication["parent"]
    model, manifest, saved = load_checkpoint(path)
    results = [experiment(plan, seed, model, Mahalanobis(saved["embedding_fit"])) for seed in seeds]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, {"protocol_sha256": sha(args.replication), "parent": checkpoint_provenance(path, manifest),
                             "results": results, "qualified": all(r["passed"] for r in results),
                             "confirmation_opened": False})


if __name__ == "__main__":
    main()
