"""Measure the effect of skips while holding residual CNN parameters fixed."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from packages.rf_core.classifier_benchmark import evaluate_predictions, write_results
from packages.rf_core.core import fit, normalize, sha
from packages.rf_core.models import ResidualBlock, ResidualPredictor
from packages.rf_core.study import SCIENCE_FILES, Protocol, digest, load_phase


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    root = args.study
    freeze = json.loads((root/"freeze.json").read_text())
    config = root/"protocol.json"
    if sha(config) != freeze["protocol_sha"] or digest(Path("."), SCIENCE_FILES) != freeze["code"]:
        raise ValueError("Study source or protocol changed since the freeze.")
    protocol = Protocol.model_validate_json(config.read_text())
    holdout = protocol.holdouts[0]
    iq, _, rows = load_phase(root, "development", freeze["files"])
    x = torch.from_numpy(normalize(iq)[0])
    y = torch.tensor([protocol.known.index(row["label"]) for row in rows])
    train = np.flatnonzero([row["split"] == "train" for row in rows])
    validation = np.flatnonzero([row["split"] == "validation" for row in rows])
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    trained = []
    for seed in protocol.training_seeds:
        for name in ("plain_cnn", "residual_cnn"):
            torch.manual_seed(seed)
            model = ResidualPredictor(len(protocol.known))
            if name == "plain_cnn":
                for index, layer in enumerate(model.features):
                    if isinstance(layer, ResidualBlock):
                        model.features[index] = nn.Sequential(layer.layers, nn.ReLU())
            fit(model,x,y,train,validation,protocol.config(seed,holdout),name,
                lambda *_: None,lambda: False,nn.CrossEntropyLoss())
            trained.append((seed, name, model))
    iq, _, rows = load_phase(root, "test-"+holdout, freeze["files"])
    keep = np.array([row["label"] in protocol.known for row in rows])
    rows = [row for row, selected in zip(rows, keep) if selected]
    x = torch.from_numpy(normalize(iq[keep])[0])
    with torch.inference_mode():
        runs = [{"seed": seed, "model": name, "parameters": sum(p.numel() for p in model.parameters()),
                 "scopes": evaluate_predictions(rows, [protocol.known[i] for i in model(x).argmax(1).tolist()],
                                                protocol.known, protocol.snrs)}
                for seed, name, model in trained]
    if len({run["parameters"] for run in runs}) != 1:
        raise ValueError("The plain and residual architectures must match in parameter count.")
    write_results(args.output, {"classes": protocol.known, "runs": runs, "freeze_sha256": sha(root/"freeze.json")})


if __name__ == "__main__":
    main()
