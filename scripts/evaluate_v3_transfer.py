"""Measure synthetic-to-RadioML transfer with frozen weights and thresholds."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from packages.rf_core.core import grouped_intervals, metrics, sha, write_json
from packages.rf_core.hybrid import HybridSpectraNet
from packages.rf_core.offline_research import read_phase
from packages.rf_core.open_set import feature_scores
from packages.rf_core.spectranet import SpectraNet
from packages.rf_core.study import digest


def evaluate(data, candidates, output):
    spec = json.loads((data/"dataset-manifest.json").read_text())
    iq, _, rows = read_phase(data, "test", spec["files"])
    labels = np.asarray([row["label"] for row in rows])
    unknown = np.isin(labels, spec["holdout"].split("+"))
    torch.set_num_threads(2)
    results = {}
    for source in candidates:
        manifest = json.loads((source/"manifest.json").read_text())
        if (manifest["known"] != spec["known"] or manifest["holdout"] != spec["holdout"]
                or manifest["input_length"] != iq.shape[-1]
                or manifest["provenance"]["source"] != "SpectraLab V3 synthetic generator"
                or digest(source, manifest["files"]) != manifest["files"]):
            raise ValueError("Transfer requires a verified matching synthetic checkpoint.")
        profile = manifest["profile"]
        args = len(manifest["known"]), profile["latent"]
        mode, temporal = profile["feature_mode"], profile["temporal_decoder"]
        model = HybridSpectraNet(*args, mode, temporal) if mode != "raw" or temporal else SpectraNet(*args)
        model.load_state_dict(torch.load(source/"spectranet.pt", map_location="cpu", weights_only=True))
        model.eval()
        calibration = json.loads((source/"calibration.json").read_text())
        with torch.inference_mode():
            batches = [model(x) for x in torch.from_numpy(iq).split(128)]
            prediction = np.asarray(spec["known"])[torch.cat([batch["logits"] for batch in batches]).argmax(1)]
            score = feature_scores(torch.cat([batch["embedding"] for batch in batches]),
                                   calibration["embedding_fit"])["mahalanobis"].numpy()
        flagged = score > calibration["cuts"]["mahalanobis"]
        overall = metrics(score, flagged, unknown, labels, prediction)
        overall["ci95"] = grouped_intervals(rows, flagged, np.ones(len(rows), dtype=bool), unknown, 311)
        results[source.name] = {
            "checkpoint_sha256": manifest["files"]["spectranet.pt"], "cut": calibration["cuts"]["mahalanobis"],
            "overall": overall, "recall_by_unknown": {key: float(flagged[labels == key].mean())
                                                     for key in spec["holdout"].split("+")},
        }
    write_json(output, {"source": spec["source"], "test_sha256": spec["files"]["test.npz"],
                        "dataset_manifest_sha256": sha(data/"dataset-manifest.json"), "trials": results})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("checkpoints", nargs="+", type=Path)
    args = parser.parse_args()
    evaluate(args.dataset, args.checkpoints, args.output)
