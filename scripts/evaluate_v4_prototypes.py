"""Fixed two-prototype ablation using training data and the V4 proxy holdouts."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from scipy.linalg import solve_triangular
from sklearn.cluster import KMeans

from packages.rf_core.core import threshold, write_json
from packages.rf_core.offline_research import ResearchProfile, indices_by_partition, read_phase
from packages.rf_core.open_set import fit_feature_scores
from packages.rf_core.research_models import build_research_model
from packages.rf_core.study import digest
from scripts.evaluate_v4_replay import evaluate, intervals
from scripts.run_v4_window_pilot import compare


def fit_prototypes(features, labels, groups, centroids, minimum=12):
    result = []
    support = {}
    for label, centroid in enumerate(centroids):
        mask = labels == label
        if len(set(groups[mask])) < 2*minimum:
            result.append(centroid)
            support[label] = {"fallback": True, "groups": [len(set(groups[mask]))]}
            continue
        fit = KMeans(n_clusters=2, n_init=10, random_state=229).fit(features[mask])
        counts = [len(set(groups[mask][fit.labels_ == k])) for k in range(2)]
        fallback = min(counts) < minimum
        result.extend([centroid] if fallback else fit.cluster_centers_)
        support[label] = {"fallback": fallback, "groups": counts}
    return np.stack(result), support


def squared_distances(features, centres):
    return np.square(features[:, None]-centres[None]).sum(axis=-1).min(axis=1)


def amplitude_feature(iq):
    power = np.square(iq.astype(np.float64)).sum(axis=1)
    return np.divide(np.square(power).mean(axis=1), np.maximum(np.square(power.mean(axis=1)), 1e-12))


def ablate(data, run_path, *, amplitude=False):
    manifest = json.loads((run_path/"manifest.json").read_text())
    if digest(run_path, manifest["files"]) != manifest["files"]:
        raise ValueError("Invalid pilot checkpoint or evidence.")
    known = manifest["known"]
    x, _, rows = read_phase(data, "development", manifest["input_files"])
    partitions = indices_by_partition(rows, known)
    saved = json.loads((run_path/"calibration.json").read_text())
    state = saved["embedding_fit"]
    cholesky = np.asarray(state["cholesky"])
    model = build_research_model(len(known), manifest["profile"])
    model.load_state_dict(torch.load(run_path/"spectranet.pt", map_location="cpu", weights_only=True))
    model.eval()

    def predict(windows):
        with torch.inference_mode():
            batches = [model(batch) for batch in torch.from_numpy(windows).split(128)]
        features = torch.cat([b["embedding"] for b in batches]).numpy()
        embedding = solve_triangular(cholesky, features.astype(np.float64).T, lower=True).T
        logits = torch.cat([b["logits"] for b in batches]).numpy()
        return embedding, np.asarray(known)[logits.argmax(1)]

    whitened_means = solve_triangular(cholesky, np.array(state["centroids"]).T, lower=True).T
    train = partitions["train"]
    embeddings, _ = predict(x[train])
    prototypes, support = fit_prototypes(embeddings, np.array([known.index(rows[i]["label"]) for i in train]),
                                         np.array([rows[i]["group"] for i in train]), whitened_means)
    cal, _ = predict(x[partitions["calibration"]])
    cuts = (saved["cuts"]["mahalanobis"], threshold(squared_distances(cal, prototypes), .10))
    test, _, test_rows = read_phase(data, "test", manifest["input_files"])
    features, predictions = predict(test)
    known_mask = np.isin([row["label"] for row in test_rows], known)
    results, decisions = {}, []
    for name, centres, cut in zip(("original", "two_prototypes"), (whitened_means, prototypes), cuts, strict=True):
        scores = squared_distances(features, centres)
        flags = scores > cut
        decisions.append(flags)
        result = evaluate(test_rows, scores, flags, predictions, known)
        start = time.perf_counter_ns()
        for _ in range(100):
            squared_distances(features[:1], centres)
        result["distance_only_mean_ms"] = (time.perf_counter_ns()-start)/100_000_000
        results[name] = {"threshold": cut, **result}
    paired = {"two_prototypes": intervals(test_rows, decisions[1], ~known_mask, decisions[0])}
    if amplitude:
        train_feature = amplitude_feature(x[train])
        center, scale = train_feature.mean(), max(train_feature.std(), 1e-8)

        def augment(embedding, iq):
            return np.column_stack((embedding @ cholesky.T, (amplitude_feature(iq)-center)/scale))

        state = fit_feature_scores(augment(embeddings, x[train]), [known.index(rows[i]["label"]) for i in train],
                                   len(known), manifest["profile"]["covariance_shrinkage"])
        coefficients = np.asarray(state["cholesky"])
        centres = solve_triangular(coefficients, np.asarray(state["centroids"]).T, lower=True).T

        def detect(embedding, iq):
            whitened = solve_triangular(coefficients, augment(embedding, iq).T, lower=True).T
            return squared_distances(whitened, centres)

        cal_scores = detect(cal, x[partitions["calibration"]])
        scores = detect(features, test)
        cut = threshold(cal_scores, .10)
        flags = scores > cut
        results["amplitude"] = {"threshold": cut, **evaluate(test_rows, scores, flags, predictions, known)}
        paired["amplitude"] = intervals(test_rows, flags, ~known_mask, decisions[0])
    return {"results": results, "class_cluster_support": support, "paired_intervals": paired}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("proxy", type=Path)
    parser.add_argument("plan", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    plan = json.loads(args.plan.read_text())
    proxy = ablate(args.proxy/"datasets"/"128", args.proxy/"128-14", amplitude=True)
    base = proxy["results"]["original"]
    eligible = [key for key, candidate in proxy["results"].items() if key != "original"
                and candidate["recall"]-base["recall"] >= plan["minimum_proxy_recall_gain"]
                and candidate["fpr"] <= plan["maximum_known_fpr"]]
    selected = max(eligible, key=lambda key: proxy["results"][key]["recall"], default=None)
    args.output.mkdir(parents=True, exist_ok=True)
    write_json(args.output/"proxy.json", {"method": "fixed K=2 on whitened known training embeddings",
                                          "selected": selected, **proxy})
    if selected:
        manifest = json.loads((args.proxy/"128-14"/"manifest.json").read_text())
        fresh = args.output/"fresh"
        compare(fresh, args.plan, [(128, 14, ResearchProfile.model_validate(manifest["profile"]))],
                plan["confirmation_seed"]+1, ("64QAM", "4PAM"))
        write_json(args.output/"confirmation.json", ablate(fresh/"datasets"/"128", fresh/"128-14", amplitude=selected == "amplitude"))


if __name__ == "__main__":
    main()
