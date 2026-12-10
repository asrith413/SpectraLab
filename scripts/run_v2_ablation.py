"""Run the fixed V2 bottleneck and classifier ablation on a single CPU seed."""

import argparse
import csv
import json
from pathlib import Path

from packages.rf_core.core import write_json
from packages.rf_core.study import freeze, run_study, sha


VARIANTS = {
    "historical": {"reconstruction": "historical"},
    "bottleneck-16": {"bottleneck": 16},
    "bottleneck-32": {"bottleneck": 32},
    "bottleneck-64": {"bottleneck": 64},
    "bottleneck-128": {"bottleneck": 128},
    "residual-bottleneck-32": {"reconstruction": "residual_bottleneck"},
    "residual-spectral-32": {"reconstruction": "residual_bottleneck", "denoising_frequency_weight": 0.2},
    "mlp-bottleneck-32": {"classifier": "mlp"},
}
SCORES = ("ae-global", "dae-global", "cnn-global", "energy-global", "mahalanobis-global", "prototype-global")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    root = args.output
    root.mkdir(parents=True, exist_ok=True)
    base = json.loads(Path("configs/confirmation-osr-v2.json").read_text())
    base.update(dataset_seed=202612103, training_seeds=[107], holdouts=["4PAM"])
    records = []
    for name, options in VARIANTS.items():
        folder, config = root/name, root/(name+".json")
        definition = {**base, "protocol_id": "spectralab-v2-ablation-"+name,
                      "models": {**base["models"], **options}}
        if config.exists() and json.loads(config.read_text()) != definition:
            raise ValueError(f"Ablation config changed for {name}. Use a fresh output directory.")
        if not config.exists():
            write_json(config, definition)
        if not folder.exists():
            freeze(folder, config)
        run_study(folder)
        run = folder/"runs"/"4pam-seed-107"
        manifest = json.loads((run/"manifest.json").read_text())
        evaluation = json.loads((run/"evaluation.json").read_text())
        quality_path = run/"signal-quality.json"
        quality = json.loads(quality_path.read_text())["reconstruction"]
        for score in SCORES:
            pooled = evaluation[score]["pooled"]
            model = score.split("-")[0]
            records.append({
                "variant": name, "score": score, "seed": 107, "dataset": manifest["fingerprint"],
                "freeze_sha256": sha(folder/"freeze.json"),
                "latent_scalars": manifest["architectures"]["latent_scalars"],
                "classifier_parameters": manifest["architectures"]["classifier_parameters"],
                **{key: pooled[key] for key in ("known_accuracy", "auroc", "recall", "fpr", "oscr")},
                **{key: quality.get(model, {}).get(key) for key in (
                    "reference_mse", "reference_rmse", "mean_output_snr_gain_db", "waveform_correlation")},
            })
    if len({row["dataset"] for row in records}) != 1:
        raise ValueError("Ablations did not evaluate the same waveform fingerprint.")
    with (root/"comparison.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, list(records[0]))
        writer.writeheader()
        writer.writerows(records)


if __name__ == "__main__":
    main()
