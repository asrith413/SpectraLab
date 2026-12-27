"""Train and evaluate SpectraNet on separately hashed development and test files."""

import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal
from zipfile import ZipFile

import numpy as np
import torch
from pydantic import BaseModel, Field
from sklearn.metrics import classification_report, confusion_matrix

from . import noise_cutoff
from .core import (grouped_intervals, metrics, normalize, reconstruction_quality,
                   rejection_metrics, sha, threshold, write_json)
from .hybrid import HybridSpectraNet
from .open_set import energy, feature_scores, fit_feature_scores
from .research_data import EXPOSURE_LABELS, RESEARCH_FILES, online_windows
from .research_models import build_research_model
from .research_fit import OUTLIER, checked_outputs, fit
from .study import SCIENCE_FILES, Protocol, digest


class ResearchProfile(BaseModel):
    contrastive_temperature: float = Field(.1, ge=.02, le=2)
    export_embeddings: bool = False
    architecture: Literal["original_cnn", "matched_cnn", "residual_cnn", "spectranet", "spectranet_v3"] = "spectranet"
    feature_mode: Literal["raw", "physical", "frequency", "hybrid", "symbol", "hybrid_symbol"] = "raw"
    temporal_decoder: bool = False
    covariance_shrinkage: float = Field(.1, gt=0, le=1)
    seed: int = Field(107, ge=0, le=2**31-1)
    epochs: int = Field(8, ge=1, le=200)
    online_sources: int = Field(0, ge=0, le=5000)
    exposure_labels: tuple[Literal[EXPOSURE_LABELS], ...] = ()
    exposure_weight: float = Field(.5, gt=0, le=10)
    batch_size: int = Field(96, ge=2, le=512)
    learning_rate: float = Field(.001, gt=0, le=.1)
    weight_decay: float = Field(.01, ge=0, le=.5)
    optimizer: Literal["adam", "adamw", "sgd"] = "adamw"
    schedule: Literal["none", "cosine", "plateau"] = "none"
    patience: int = Field(0, ge=0)
    gradient_clip: float = Field(1.0, ge=0)
    latent: Literal[32, 64, 128] = 64
    snr_weight: float = Field(.2, ge=0, le=10)
    reconstruction_weight: float = Field(0, ge=0, le=10)
    contrastive_weight: float = Field(0, ge=0, le=10)
    energy_temperature: float = Field(1, ge=.05, le=20)
    nominal_fpr: float = Field(.1, gt=0, lt=.5)
    noise_cutoffs: bool = False
    device: Literal["cpu", "cuda", "auto"] = "cpu"
    mixed_precision: bool = False


def read_phase(root, stem, checksums):
    names = (stem+".npz", stem+".json")
    if digest(root, names) != {name: checksums[name] for name in names}:
        raise ValueError(f"{stem} files differ from the manifest.")
    with ZipFile(root/names[0]) as archive:
        names_in_archive = archive.namelist()
        if (len(set(names_in_archive)) != len(names_in_archive)
                or set(names_in_archive)-{"iq.npy", "reference_iq.npy"}
                or sum(item.file_size for item in archive.infolist()) > 128*1024*1024):
            raise ValueError("Dataset archive exceeds the numeric I/Q contract.")
    with np.load(root/names[0], allow_pickle=False) as data:
        iq = data["iq"]
        clean = data.get("reference_iq")
    rows = json.loads((root/names[1]).read_text())
    if iq.ndim != 3 or iq.shape[1] != 2 or iq.shape[2] not in (128, 256, 512, 1024) or not 0 < len(iq) == len(rows) <= 20000:
        raise ValueError("Use 1 to 20,000 I/Q windows of length 128, 256, 512 or 1024 with matching metadata.")
    if clean is not None and (clean.shape != iq.shape or not np.isfinite(clean).all()):
        raise ValueError("Aligned reference I/Q must be finite and match the input shape.")
    if any(not row.get("group") or not row.get("id") for row in rows):
        raise ValueError("Each window requires a documented source group and unique identifier.")
    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError("The phase contains duplicate window identifiers.")
    for row in rows:
        value = row.get("snr")
        row["snr"] = value if isinstance(value, (int, float)) and not isinstance(value, bool) and np.isfinite(value) else None
    return (*normalize(iq, clean), rows)


def get_data(root, holdout, profile_sha=None):
    if (root/"freeze.json").is_file():
        spec = json.loads((root/"freeze.json").read_text())
        protocol_file = root/"protocol.json"
        if sha(protocol_file) != spec["protocol_sha"] or digest(Path("."), SCIENCE_FILES) != spec["code"]:
            raise ValueError("The synthetic data freeze does not match the tracked study source and config.")
        protocol = Protocol.model_validate_json(protocol_file.read_text())
        if holdout not in protocol.holdouts:
            raise ValueError("Choose a holdout from the frozen protocol.")
        return protocol.known, "test-"+holdout, spec["files"], {"source": protocol.protocol_id}
    spec = json.loads((root/"dataset-manifest.json").read_text())
    evidence = {key: spec[key] for key in ("source", "license", "grouping")}
    known = spec["known"]
    unknown = holdout.split("+")
    if (holdout != spec["holdout"] or len(known) < 2 or len(known) != len(set(known))
            or len(set(unknown)) != len(unknown) or set(unknown).intersection(known) or not all(isinstance(v, str) and v.strip() for v in evidence.values())):
        raise ValueError("Provide the declared external holdout, distinct known labels and documented provenance.")
    if "plan_sha256" in spec:
        if (spec["code"] != digest(Path("."), RESEARCH_FILES)
                or profile_sha not in spec["profiles"].values()):
            raise ValueError("The V3 training profile or scientific source differs from the predeclared study.")
        evidence.update(plan_sha256=spec["plan_sha256"], dataset=spec["spec"], frozen_revision=spec["revision"])
    return known, "test", spec["files"], evidence


def indices_by_partition(rows, known):
    assignments = {}
    for row in rows:
        split = row["split"]
        if split not in ("train", "validation", "calibration") or row["label"] not in known:
            raise ValueError("Development partitions must contain known classes only.")
        if assignments.setdefault(row["group"], split) != split:
            raise ValueError("Source groups cross development partitions.")
    indices = {key: [i for i, row in enumerate(rows) if row["split"] == key]
               for key in ("train", "validation", "calibration")}
    for key, selected in indices.items():
        if {rows[i]["label"] for i in selected} != set(known):
            raise ValueError(f"Every known class must appear in the {key} partition.")
    return indices


def open_set_scores(result, state, temperature):
    logits = result["logits"]
    embeddings = result["embedding"]
    vectors = torch.nn.functional.normalize(embeddings, dim=1)
    centroids = torch.nn.functional.normalize(embeddings.new_tensor(state["centroids"]), dim=1)
    return {"cosine": (1-(vectors @ centroids.T).amax(dim=1)).clamp(0,2).numpy(),
            "softmax": (1-logits.softmax(1).amax(1)).numpy(),
            "energy": energy(logits, temperature).numpy(),
            **{name: values.numpy() for name, values in feature_scores(result["embedding"], state).items()}}


def run(root, output, holdout, cfg, *, resume=False, profile_sha=None):
    if output.exists():
        raise ValueError("Choose a fresh research output directory.")
    known, test_stem, checksums, provenance = get_data(root, holdout, profile_sha)
    if cfg.device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was explicitly requested and is unavailable.")
    device = torch.device("cuda" if cfg.device != "cpu" and torch.cuda.is_available() else "cpu")
    torch.set_num_threads(2)
    if device.type == "cuda":
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(cfg.seed)
    inputs, clean, rows = read_phase(root, "development", checksums)
    indices = indices_by_partition(rows, known)
    if cfg.reconstruction_weight and clean is None:
        raise ValueError("Reconstruction training requires aligned reference I/Q.")
    if cfg.snr_weight and any(row.get("snr") is None or not np.isfinite(row["snr"]) for row in rows):
        raise ValueError("SNR regression requires finite development SNR labels.")
    if cfg.online_sources and "dataset" not in provenance:
        raise ValueError("Online training sources require a dataset made by the V3 synthetic generator.")
    if cfg.noise_cutoffs and "dataset" not in provenance:
        raise ValueError("Noise-level cutoffs require the V3 synthetic generator's known signal bandwidth.")
    if cfg.feature_mode in ("symbol", "hybrid_symbol") and "dataset" not in provenance:
        raise ValueError("Symbol features require the V3 synthetic generator's known pulse shape and symbol rate.")
    if cfg.exposure_labels:
        if not cfg.online_sources:
            raise ValueError("Outlier exposure requires online training sources.")
        if (len(set(cfg.exposure_labels)) != len(cfg.exposure_labels)
                or set(cfg.exposure_labels) & {*known, *holdout.split("+")}):
            raise ValueError("Exposure labels must be distinct and differ from every known and held-out label.")
    x = torch.from_numpy(inputs)
    y = torch.tensor([known.index(row["label"]) for row in rows])
    snr = torch.tensor([row["snr"]/20 for row in rows], dtype=torch.float32) if cfg.snr_weight else torch.zeros(len(rows))
    reference = torch.from_numpy(clean) if clean is not None else x
    model = build_research_model(len(known), cfg.model_dump())
    if isinstance(model, HybridSpectraNet):
        model.fit_scaler(x[indices["train"]])
    elif cfg.architecture.endswith("_cnn") and (cfg.snr_weight or cfg.reconstruction_weight
                                                 or cfg.feature_mode != "raw" or cfg.temporal_decoder):
        raise ValueError("Historical CNN profiles support raw I/Q classification and contrastive learning.")
    model.to(device)
    implementation = digest(Path("."), RESEARCH_FILES)
    identity = {"checksums": checksums, "profile_sha256": profile_sha, "implementation": implementation, "device": str(device),
                "profile": cfg.model_dump(), "holdout": holdout, "torch": str(torch.__version__)}
    if device.type == "cuda":
        identity["gpu_name"] = torch.cuda.get_device_name(device)
        identity["cuda"] = str(torch.version.cuda)
    recovery = output.with_name(output.name+".resume.pt")
    if recovery.exists() and not resume:
        raise ValueError("Recovery checkpoint exists. Pass --resume or choose a different output directory.")

    def epoch_data(epoch):
        observed, references, metadata = online_windows(provenance["dataset"], cfg.seed, epoch, cfg.online_sources,
                                                        (*known, *cfg.exposure_labels))
        windows, targets = normalize(observed, references)
        return torch.utils.data.TensorDataset(
            torch.from_numpy(windows), torch.tensor([known.index(row["label"]) if row["label"] in known else OUTLIER
                                                      for row in metadata]),
            torch.tensor([row["snr"]/20 for row in metadata], dtype=torch.float32), torch.from_numpy(targets))

    history = fit(model, torch.utils.data.TensorDataset(x, y, snr, reference), indices, cfg, device,
                  recovery=recovery, identity=identity, resume=resume,
                  epoch_data=epoch_data if cfg.online_sources else None)

    def predict(windows, reconstruct=False):
        with torch.inference_mode():
            chunks = [checked_outputs(model(batch.to(device), reconstruct=reconstruct)) for batch in windows.split(cfg.batch_size)]
            return {key: torch.cat([part[key].cpu() for part in chunks]) for key in chunks[0]}

    model.eval()
    train = indices["train"]
    state = fit_feature_scores(predict(x[train])["embedding"], y[train], len(known), cfg.covariance_shrinkage)
    calibration = indices["calibration"]
    calibration_scores = open_set_scores(predict(x[calibration]), state, cfg.energy_temperature)
    cuts = {name: threshold(values, cfg.nominal_fpr) for name, values in calibration_scores.items()}
    policies = None
    if cfg.noise_cutoffs:
        calibration_rows = [rows[i] for i in calibration]
        levels = [row["snr"] for row in calibration_rows]
        snr_range = min(levels), max(levels)
        policies = noise_cutoff.fit_policies(calibration_scores,
                                             noise_cutoff.estimate_snr(inputs[calibration], *snr_range),
                                             calibration_rows, cfg.nominal_fpr)
    test, target, evaluated = read_phase(root, test_stem, checksums)
    if ({r["group"] for r in evaluated} & {r["group"] for r in rows}
            or {r["id"] for r in evaluated} & {r["id"] for r in rows}
            or any(r["split"] != "test" for r in evaluated)
            or {r["label"] for r in evaluated} != {*known, *holdout.split("+")}):
        raise ValueError("Test phase has unexpected labels, partitions or overlapping sources.")
    labels = np.array([row["label"] for row in evaluated])
    unknown = np.isin(labels, holdout.split("+"))
    result = predict(torch.from_numpy(test), reconstruct=bool(cfg.reconstruction_weight and target is not None))
    predicted = np.asarray(known)[result["logits"].argmax(1).numpy()]
    metrics_by_score = {}
    sample_scores = open_set_scores(result, state, cfg.energy_temperature)
    if policies:
        estimates = noise_cutoff.estimate_snr(test, *snr_range)
        noise_report, noise_rejected = noise_cutoff.evaluate(policies, sample_scores, estimates, evaluated,
                                                             unknown, labels, predicted)
    for name, values in sample_scores.items():
        row = metrics(values, values > cuts[name], unknown, labels, predicted)
        row.update(rejection_metrics(values, unknown, ~unknown & (predicted == labels)))
        metrics_by_score[name] = row
    def scoped(mask):
        return {name: metrics(values[mask], values[mask] > cuts[name], unknown[mask], labels[mask], predicted[mask])
                for name, values in sample_scores.items()}

    for name, values in sample_scores.items():
        metrics_by_score[name]["ci95"] = grouped_intervals(
            evaluated, values > cuts[name], np.ones(len(labels), dtype=bool), unknown, cfg.seed)
    snrs = np.array([row.get("snr") for row in evaluated], dtype=object)
    channels = np.array([row.get("channel") for row in evaluated], dtype=object)
    scopes = {"snr": {str(snr): scoped(snrs == snr) for snr in sorted(set(snrs)-{None})},
              "channel": {name: scoped(channels == name) for name in sorted(set(channels)-{None})},
              "holdout": {label: scoped((labels == label) | ~unknown) for label in holdout.split("+")}}
    confidence = result["logits"][~unknown].softmax(1).amax(1).numpy()
    correct = predicted[~unknown] == labels[~unknown]
    reliability = []
    for lo, hi in zip(np.linspace(0, 1, 11)[:-1], np.linspace(0, 1, 11)[1:]):
        in_bin = (confidence >= lo) & ((confidence < hi) if hi < 1 else (confidence <= hi))
        if in_bin.any():
            reliability.append({"low": float(lo), "high": float(hi), "count": int(in_bin.sum()),
                                "confidence": float(confidence[in_bin].mean()), "accuracy": float(correct[in_bin].mean())})
    diagnostics = {
        "known_classification": classification_report(labels[~unknown], predicted[~unknown], labels=known,
                                                       output_dict=True, zero_division=0),
        "known_confusion_matrix": confusion_matrix(labels[~unknown], predicted[~unknown], labels=known).tolist(),
        "scopes": scopes, "known_reliability": reliability,
        "known_ece": sum(row["count"]*abs(row["confidence"]-row["accuracy"]) for row in reliability)/len(correct),
    }
    if "reconstruction" in result:
        diagnostics["reconstruction"] = reconstruction_quality(test, target, result["reconstruction"].numpy())
    numeric_snr = [i for i, row in enumerate(evaluated) if row.get("snr") is not None and np.isfinite(row["snr"])]
    if cfg.snr_weight and numeric_snr:
        error = result["snr"][numeric_snr].numpy()*20 - np.array([evaluated[i]["snr"] for i in numeric_snr])
        diagnostics["snr"] = {"mae_db": float(np.abs(error).mean()), "rmse_db": float(np.sqrt((error**2).mean()))}
    destination = output
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent, prefix="."+destination.name+"-") as staging:
        output = Path(staging)/"bundle"
        output.mkdir()
        torch.save(model.cpu().state_dict(), output/"spectranet.pt")
        write_json(output/"history.json", history)
        write_json(output/"calibration.json", {"cuts": cuts, "embedding_fit": state})
        write_json(output/"metrics.json", metrics_by_score)
        if policies:
            write_json(output/"noise-cutoffs.json", {"policies": policies, **noise_report})
        write_json(output/"diagnostics.json", diagnostics)
        with (output/"predictions.jsonl").open("w", encoding="utf-8") as stream:
            for index, meta in enumerate(evaluated):
                entry = {"id": meta["id"], "group": meta["group"], "label": meta["label"],
                         "snr": meta.get("snr"), "channel": meta.get("channel"),
                         "predicted": str(predicted[index]), "logits": result["logits"][index].tolist(),
                         "predicted_snr": float(result["snr"][index]*20) if cfg.snr_weight else None,
                         "scores": {name: float(values[index]) for name, values in sample_scores.items()},
                         "rejected": {name: bool(values[index] > cuts[name]) for name, values in sample_scores.items()}}
                if policies:
                    entry["estimated_snr"] = float(estimates[index])
                    entry["rejected_per_level"] = {name: bool(values[index]) for name, values in noise_rejected.items()}
                if cfg.export_embeddings:
                    entry["embedding"] = result["embedding"][index].tolist()
                stream.write(json.dumps(entry, allow_nan=False, separators=(",", ":"))+"\n")
        write_json(output/"manifest.json", {
            "provenance": provenance, "input_files": checksums, "profile": cfg.model_dump(),
            "known": known, "holdout": holdout, "device": str(device), "torch": str(torch.__version__),
            "profile_sha256": profile_sha,
            "parameters": sum(p.numel() for p in model.parameters()), "input_length": int(test.shape[-1]),
            "implementation": implementation, "runtime": {k: identity[k] for k in ("gpu_name", "cuda") if k in identity},
            "actual_mixed_precision": cfg.mixed_precision and device.type == "cuda",
            "epochs_completed": len(history), "optimization_steps": history[-1]["steps"],
            "training_seconds": sum(row["epoch_seconds"] for row in history),
            "files": digest(output, [path.name for path in output.iterdir()]),
        })
        output.rename(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--holdout", required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--resume", action="store_true", help="Resume at the last complete epoch.")
    args = parser.parse_args()
    run(args.data, args.output, args.holdout, ResearchProfile.model_validate_json(args.config.read_text()),
        resume=args.resume, profile_sha=sha(args.config))


if __name__ == "__main__":
    main()
