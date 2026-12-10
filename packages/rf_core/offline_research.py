"""Train and evaluate SpectraNet on separately hashed development and test files."""

import argparse
import json
import os
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from pydantic import BaseModel, Field
from torch import nn

from .core import metrics, normalize, rejection_metrics, sha, threshold, write_json
from .open_set import energy, feature_scores, fit_feature_scores
from .spectranet import SpectraNet, phase_rotate, supervised_contrastive
from .study import SCIENCE_FILES, Protocol, digest


class ResearchProfile(BaseModel):
    seed: int = Field(107, ge=0, le=2**31-1)
    epochs: int = Field(8, ge=1, le=200)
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
    device: Literal["cpu", "cuda", "auto"] = "cpu"
    mixed_precision: bool = False


def read_phase(root, stem, checksums):
    names = (stem+".npz", stem+".json")
    if digest(root, names) != {name: checksums[name] for name in names}:
        raise ValueError(f"{stem} files differ from the manifest.")
    with np.load(root/names[0], allow_pickle=False) as data:
        iq = data["iq"]
        clean = data.get("reference_iq")
    rows = json.loads((root/names[1]).read_text())
    if iq.ndim != 3 or iq.shape[1] != 2 or iq.shape[2] not in (128, 256) or len(iq) != len(rows):
        raise ValueError("Input must have shape [windows, 2, 128 or 256] with one metadata row per window.")
    if clean is not None and (clean.shape != iq.shape or not np.isfinite(clean).all()):
        raise ValueError("Aligned reference I/Q must be finite and match the input shape.")
    if any(not row.get("group") or not row.get("id") for row in rows):
        raise ValueError("Each window requires a documented source group and unique identifier.")
    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError("The phase contains duplicate window identifiers.")
    return (*normalize(iq, clean), rows)


def get_data(root, holdout):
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
    if (holdout != spec["holdout"] or len(known) < 2 or len(known) != len(set(known))
            or holdout in known or not all(isinstance(v, str) and v.strip() for v in evidence.values())):
        raise ValueError("Provide the declared external holdout, distinct known labels and documented provenance.")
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


def fit(model, dataset, indices, cfg, device):
    optimizer = {"adam": torch.optim.Adam, "adamw": torch.optim.AdamW, "sgd": torch.optim.SGD}[cfg.optimizer](
        model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay
    )
    schedule = None
    if cfg.schedule == "cosine":
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, cfg.epochs)
    elif cfg.schedule == "plateau":
        schedule = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer)
    mixed = cfg.mixed_precision and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=mixed)

    def loss(batch, training):
        iq, labels, snr, clean = (value.to(device) for value in batch)
        result = model(iq, reconstruct=bool(cfg.reconstruction_weight))
        ce = nn.functional.cross_entropy(result["logits"], labels)
        snr_loss = nn.functional.mse_loss(result["snr"], snr)
        denoise = nn.functional.mse_loss(result["reconstruction"], clean) if cfg.reconstruction_weight else ce.new_zeros(())
        contrast = ce.new_zeros(())
        if training and cfg.contrastive_weight:
            augmented = model(phase_rotate(iq))["embedding"]
            contrast = supervised_contrastive(torch.cat((result["embedding"], augmented)), labels.repeat(2))
        terms = {"classification": ce, "snr": snr_loss, "denoising": denoise, "contrastive": contrast}
        total = ce + cfg.snr_weight*snr_loss + cfg.reconstruction_weight*denoise + cfg.contrastive_weight*contrast
        return total, terms

    history, best, snapshot, stale = [], float("inf"), None, 0
    train = torch.utils.data.Subset(dataset, indices["train"])
    validation = torch.utils.data.Subset(dataset, indices["validation"])
    for epoch in range(1, cfg.epochs+1):
        dataloader = torch.utils.data.DataLoader(train, batch_size=cfg.batch_size, shuffle=True,
                                                 generator=torch.Generator().manual_seed(cfg.seed + epoch))
        model.train()
        sums = {name: 0.0 for name in ("classification", "snr", "denoising", "contrastive")}
        for batch in dataloader:
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, enabled=mixed):
                total, terms = loss(batch, True)
            scaler.scale(total).backward()
            if cfg.gradient_clip:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), cfg.gradient_clip)
            scaler.step(optimizer)
            scaler.update()
            for name, value in terms.items():
                sums[name] += float(value.detach()) * len(batch[0])
        model.eval()
        with torch.inference_mode():
            validation_loss = sum(float(loss(batch, False)[0]) * len(batch[0]) for batch in
                                  torch.utils.data.DataLoader(validation, batch_size=cfg.batch_size)) / len(validation)
        if not np.isfinite(validation_loss):
            raise ValueError("Validation loss is non-finite.")
        history.append({"epoch": epoch, "learning_rate": optimizer.param_groups[0]["lr"],
                        "validation_loss": validation_loss, **{name: value/len(train) for name, value in sums.items()}})
        if validation_loss < best:
            best, stale = validation_loss, 0
            snapshot = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
        else:
            stale += 1
        if isinstance(schedule, torch.optim.lr_scheduler.ReduceLROnPlateau):
            schedule.step(validation_loss)
        elif schedule is not None:
            schedule.step()
        if cfg.patience and stale >= cfg.patience:
            break
    model.load_state_dict(snapshot)
    return history


def run(root, output, holdout, cfg):
    if output.exists():
        raise ValueError("Choose a fresh research output directory.")
    known, test_stem, checksums, provenance = get_data(root, holdout)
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
    x = torch.from_numpy(inputs)
    y = torch.tensor([known.index(row["label"]) for row in rows])
    snr = torch.tensor([row["snr"]/20 if row.get("snr") is not None else 0 for row in rows], dtype=torch.float32)
    reference = torch.from_numpy(clean) if clean is not None else x
    model = SpectraNet(len(known), cfg.latent).to(device)
    history = fit(model, torch.utils.data.TensorDataset(x, y, snr, reference), indices, cfg, device)

    def predict(windows):
        with torch.inference_mode():
            chunks = [model(batch.to(device)) for batch in windows.split(cfg.batch_size)]
            return {key: torch.cat([part[key].cpu() for part in chunks]) for key in chunks[0]}

    def scores(result, state):
        logits = result["logits"]
        return {"softmax": (1-logits.softmax(1).amax(1)).numpy(),
                "energy": energy(logits, cfg.energy_temperature).numpy(),
                **{name: values.numpy() for name, values in feature_scores(result["embedding"], state).items()}}

    model.eval()
    train = indices["train"]
    state = fit_feature_scores(predict(x[train])["embedding"], y[train], len(known), .1)
    cuts = {name: threshold(values, cfg.nominal_fpr)
            for name, values in scores(predict(x[indices["calibration"]]), state).items()}
    test, _, evaluated = read_phase(root, test_stem, checksums)
    if ({r["group"] for r in evaluated} & {r["group"] for r in rows}
            or {r["id"] for r in evaluated} & {r["id"] for r in rows}
            or any(r["split"] != "test" for r in evaluated)
            or {r["label"] for r in evaluated} != {*known, holdout}):
        raise ValueError("Test phase has unexpected labels, partitions or overlapping sources.")
    labels = np.array([row["label"] for row in evaluated])
    unknown = labels == holdout
    result = predict(torch.from_numpy(test))
    predicted = np.asarray(known)[result["logits"].argmax(1).numpy()]
    metrics_by_score = {}
    for name, values in scores(result, state).items():
        row = metrics(values, values > cuts[name], unknown, labels, predicted)
        row.update(rejection_metrics(values, unknown, ~unknown & (predicted == labels)))
        metrics_by_score[name] = row
    output.mkdir(parents=True, exist_ok=False)
    torch.save(model.cpu().state_dict(), output/"spectranet.pt")
    write_json(output/"history.json", history)
    write_json(output/"calibration.json", {"cuts": cuts, "embedding_fit": state})
    write_json(output/"metrics.json", metrics_by_score)
    write_json(output/"manifest.json", {
        "provenance": provenance, "input_files": checksums, "profile": cfg.model_dump(),
        "known": known, "holdout": holdout, "device": str(device), "torch": str(torch.__version__),
        "parameters": sum(p.numel() for p in model.parameters()), "input_length": int(test.shape[-1]),
        "implementation": digest(Path("."), (*SCIENCE_FILES, "packages/rf_core/offline_research.py",
                                               "packages/rf_core/spectranet.py")),
        "files": digest(output, [path.name for path in output.iterdir()]),
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--holdout", required=True)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    run(args.data, args.output, args.holdout, ResearchProfile.model_validate_json(args.config.read_text()))


if __name__ == "__main__":
    main()
