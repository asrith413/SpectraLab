"""Paired impairment diagnosis and frozen-encoder V5 development comparisons."""
import argparse
import hashlib
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.signal import upfirdn
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import torch

from packages.rf_core.core import add_noise, normalize, rrc, sha, symbol_map, threshold, write_json
from packages.rf_core.open_set import fit_feature_scores
from scripts.v5_common import (Mahalanobis, checkpoint_provenance, encode, load_checkpoint, measures,
                                median_latency, paired_interval, read_json)

CONDITIONS = ("clean", "noise", "phase", "frequency", "timing", "multipath", "combined")


@lru_cache
def constellation(label):
    if label != "256QAM":
        return symbol_map(label)
    levels = np.arange(-15, 16, 2)
    grid = (levels[:, None] + 1j * levels[None, :]).ravel() / np.sqrt(170)
    if (len(np.unique(grid)) != 256 or len(np.unique(grid.real)) != 16
            or not np.isclose(np.square(abs(grid)).mean(), 1) or not np.isclose(grid.mean(), 0)):
        raise ValueError("Invalid 256QAM constellation.")
    return grid


@lru_cache
def pulse():
    return rrc()


def simulate(label, seed, split_id, label_id, index, snr, mode, plan, *, taps=None, grid=None):
    symbols, nuisance, noise = np.random.SeedSequence([seed, split_id, label_id, index]).spawn(3)
    gen = np.random.default_rng(symbols)
    random = np.random.default_rng(nuisance)
    if grid is None:
        grid = constellation(label)
    wave = upfirdn(pulse(), grid[gen.integers(len(grid), size=plan["capture_symbols"]+32)], up=4)
    length = plan["window_count"] * plan["window_samples"]
    axis = 56 + np.arange(length, dtype=float)
    phase = random.uniform(-np.pi, np.pi)
    df = random.uniform(-.009, .009)  # cycles per sample
    timing = random.uniform(.5, 3.5)  # samples, four samples per symbol
    if taps is None:
        taps = np.array([1, 0, .42j, 0, 0, -.28])
    if mode in ("timing", "combined"):
        axis += timing
    if mode in ("multipath", "combined"):
        wave = np.convolve(wave, taps)
    signal = np.interp(axis, np.arange(len(wave)), wave)
    if mode in ("phase", "combined"):
        signal *= np.exp(1j*phase)
    if mode in ("frequency", "combined"):
        signal *= np.exp(2j*np.pi*df*np.arange(length))
    iq = np.stack((signal.real, signal.imag)).astype(np.float32)
    if mode in ("noise", "combined"):
        iq, _ = add_noise(iq, snr, int(noise.generate_state(1)[0]))
    return iq.reshape(2, plan["window_count"], plan["window_samples"]).transpose(1, 0, 2)


def capture_set(plan, seed, split, mode):
    split_id, count_key = {"train": (1, "train_sources_per_known"),
                           "calibration": (2, "calibration_sources_per_known"),
                           "development": (3, "evaluation_sources_per_class")}[split]
    known = plan["known"]
    labels = known + plan["development_unknown"] if split == "development" else known
    iqs, classes, groups, snrs = [], [], [], []
    for label_id, label in enumerate(labels):
        for index in range(plan[count_key]):
            for snr in plan["snrs"]:
                iqs.append(simulate(label, seed, split_id, label_id, index, snr, mode, plan))
                classes.append(label)
                groups.append(f"v5-dev:{seed}:{split}:{label}:{index}")
                snrs.append(snr)
    return np.asarray(iqs), np.asarray(classes), np.asarray(groups), np.asarray(snrs)


def basic_features(x):
    z = x[:, 0] + 1j*x[:, 1]
    phase = z[:, 1:] * z[:, :-1].conj()
    phase /= np.maximum(np.abs(phase), 1e-8)
    return np.column_stack((np.quantile(abs(z), [.1, .25, .5, .75, .9], axis=1).T,
                            phase.real.mean(1), phase.imag.mean(1), (phase**2).real.mean(1),
                            (phase**2).imag.mean(1)))


def polyphase_features(x):
    """Quantile shape of the amplitude at each of four polyphase positions."""
    a = abs(x[:, 0] + 1j*x[:, 1]).reshape(len(x), -1, 4)
    quantiles = np.quantile(a, [.1, .25, .5, .75, .9], axis=1)
    return np.sort(quantiles, axis=-1).transpose(1, 0, 2).reshape(len(x), -1)


def frozen_scores(encoder, iq, score, augmented=None):
    x, embeddings, logits = encode(encoder, iq.reshape(-1, *iq.shape[-2:]))
    predictions = logits.reshape(len(iq), iq.shape[1], -1).argmax(axis=2)
    scores = score(embeddings).reshape(len(iq), iq.shape[1])
    if augmented:
        scaler, fit = augmented
        extra = scaler.transform(polyphase_features(x))
        return scores, predictions, fit(np.column_stack((embeddings, extra))).reshape(scores.shape), x
    return scores, predictions, None, x


def result_for(labels, groups, pred, scores, cut, known, snrs):
    flags = scores > cut
    measures_all = measures(labels, groups, pred, scores, flags, known)
    strata = {}
    for snr in np.unique(snrs):
        keep = snrs == snr
        strata[int(snr)] = measures(labels[keep], groups[keep], pred[keep], scores[keep], flags[keep], known)
    return {"threshold": cut, "overall": measures_all, "by_snr": strata}, flags


def run_seed(plan, seed, checkpoints, reference_only=False):
    known = np.array(plan["known"])
    parent, manifest, saved = load_checkpoint(checkpoints/plan["synthetic_reference"])
    score = Mahalanobis(saved["embedding_fit"])
    xtrain, ytrain, training_groups, _ = capture_set(plan, seed, "train", "combined")
    xcal, _, calibration_groups, _ = capture_set(plan, seed, "calibration", "combined")
    nwin = plan["window_count"]
    train_iq, train_embedding, _ = encode(parent, xtrain.reshape(-1, 2, plan["window_samples"]))
    cal_iq, _ = normalize(xcal.reshape(-1, 2, plan["window_samples"]))
    train_codes = np.repeat(np.array([list(known).index(y) for y in ytrain]), nwin)
    ascale = StandardScaler().fit(polyphase_features(train_iq))
    astate = fit_feature_scores(np.column_stack((train_embedding, ascale.transform(polyphase_features(train_iq)))),
                                train_codes, len(known), .1)
    augmented = (ascale, Mahalanobis(astate))
    fscale = StandardScaler().fit(basic_features(train_iq))
    ftrain = fscale.transform(basic_features(train_iq))
    fscore = Mahalanobis(fit_feature_scores(ftrain, train_codes, len(known), .1))
    classifier = LogisticRegression(max_iter=250).fit(ftrain, np.repeat(ytrain, nwin))
    cs, _, ca, _ = frozen_scores(parent, xcal, score, augmented)
    methods = {"single": cs[:, 0], "mean3": cs.mean(axis=1), "median3": np.median(cs, axis=1),
               "polyphase": ca[:, 0], "simple_signal": fscore(fscale.transform(basic_features(cal_iq))).reshape(-1,nwin)[:,0]}
    cuts = {name: threshold(values, plan["calibration_target"]) for name, values in methods.items()}

    def work(iq, method):
        norm, emb, _ = encode(parent, iq if method in ("mean3", "median3") else iq[:1])
        if method == "polyphase":
            return augmented[1](np.column_stack((emb, ascale.transform(polyphase_features(norm)))))[0]
        values = score(emb)
        return np.median(values) if method == "median3" else values.mean()

    # Time CPU microbatches in separate deterministic trials, using the same captures.
    latencies = {name: median_latency(lambda iq, method=name: work(iq, method), xcal[:120])
                 for name in ("single", "mean3", "median3", "polyphase")}
    output, gates, input_hashes = {}, {}, {}
    for mode in (("combined",) if reference_only else CONDITIONS):
        x, labels, groups, snrs = capture_set(plan, seed, "development", mode)
        if set(groups) & (set(training_groups) | set(calibration_groups)):
            raise ValueError("Source groups cross development partitions.")
        input_hashes[mode] = hashlib.sha256(x.tobytes()).hexdigest()
        scores, predictions, augmented_scores, features = frozen_scores(parent, x, score, augmented)
        fs = fscale.transform(basic_features(features[::nwin]))
        pred = known[predictions[:, 0]]
        variants = {"single": (scores[:,0], pred), "mean3": (scores.mean(axis=1), pred),
                    "median3": (np.median(scores, axis=1), pred), "polyphase": (augmented_scores[:,0], pred),
                    "simple_signal": (fscore(fs), classifier.predict(fs))}
        results, decisions = {}, {}
        for name, (values, classes) in variants.items():
            results[name], decisions[name] = result_for(labels, groups, classes, values, cuts[name], known, snrs)
        if mode == "combined":
            secondary, secondary_manifest, secondary_saved = load_checkpoint(checkpoints/plan["synthetic_secondary"])
            _, embeddings_cal, _ = encode(secondary, xcal[:, 0])
            hscore = Mahalanobis(secondary_saved["embedding_fit"])
            hcut = threshold(hscore(embeddings_cal), plan["calibration_target"])
            _, embedding, logits = encode(secondary, x[:, 0])
            results["hybrid_secondary"], _ = result_for(labels, groups, known[logits.argmax(axis=1)],
                                                         hscore(embedding), hcut, known, snrs)
            for name in ("mean3", "median3", "polyphase"):
                base, candidate = (results[key]["overall"] for key in ("single", name))
                delta = decisions[name].astype(int)-decisions["single"].astype(int)
                psk = np.isin(labels, ["8PSK", "16PSK"])
                near = labels == "256QAM"
                unknown = ~np.isin(labels, known)
                ci = {key: paired_interval(labels, groups, mask, delta, plan["bootstrap_draws"])
                      for key, mask in (("overall", unknown), ("qam", near), ("psk", psk), ("fpr", ~unknown))}
                changes = {"unknown": float(delta[unknown].mean()), "qam": float(delta[near].mean()),
                           "psk": float(delta[psk].mean()), "macro_f1": candidate["macro_f1"]-base["macro_f1"],
                           "fpr": candidate["fpr"], "compute_latency_ratio": latencies[name]/latencies["single"]}
                g = plan["gate"]
                gates[name] = {"deltas": changes, "intervals": ci,
                               "passed": changes["unknown"] >= g["unknown_recall_gain"]
                               and changes["qam"] >= g["near_family_recall_gain"]
                               and changes["psk"] >= -g["psk_recall_maximum_loss"]
                               and changes["fpr"] <= g["max_fpr"]
                               and changes["macro_f1"] >= -g["known_macro_f1_maximum_loss"]
                               and changes["compute_latency_ratio"] <= g["compute_latency_ratio"]}
        output[mode] = results
    return {"seed": seed, "checkpoint": checkpoint_provenance(checkpoints/plan["synthetic_reference"], manifest),
            "secondary": checkpoint_provenance(checkpoints/plan["synthetic_secondary"], secondary_manifest),
            "captures": {"train": len(np.unique(training_groups)), "calibration": len(np.unique(calibration_groups)),
                         "development": len(np.unique(groups))}, "iq_sha256": input_hashes, "latency_ms": latencies,
            "results": output, "gates": gates}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("plan", "sealed", "checkpoints", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    plan, sealed = read_json(args.plan), read_json(args.sealed)
    if set(plan["development_unknown"]) & set(sealed["unknown"]):
        raise ValueError("Development includes a reserved confirmation class.")
    seeds = [plan["development_seed"], *plan["replication_seeds"]]
    if len(set(seeds)) != len(seeds) or {sealed["new_synthetic_seed"], sealed["historical_reservation"]["seed"]} & set(seeds):
        raise ValueError("Development includes a reserved confirmation seed.")
    torch.set_num_threads(2)
    initial = run_seed(plan, seeds[0], args.checkpoints)
    passed = [key for key, result in initial["gates"].items() if result["passed"]]
    replicas = [run_seed(plan, seed, args.checkpoints, reference_only=True) for seed in seeds[1:]] if passed else []
    qualified = [key for key in passed if all(rep["gates"][key]["passed"] for rep in replicas)]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, {"protocol_sha256": sha(args.plan), "sealed_manifest_sha256": sha(args.sealed),
                             "screening": initial, "replications": replicas, "qualified_for_freeze": qualified,
                             "confirmation_opened": False})


if __name__ == "__main__":
    main()
