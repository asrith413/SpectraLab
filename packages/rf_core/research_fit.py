"""Deterministic epoch checkpoints for offline RF training."""

import math
import os
import tempfile
import time

import torch
from sklearn.metrics import f1_score
from torch import nn

from .spectranet import phase_rotate, supervised_contrastive


def checked_outputs(result):
    if not all(bool(torch.isfinite(value).all()) for value in result.values()):
        raise ValueError("Model produced a non-finite output.")
    return result


def objective(model, batch, cfg, training):
    iq, labels, snr, clean = batch
    result = checked_outputs(model(iq, reconstruct=bool(cfg.reconstruction_weight)))
    ce = nn.functional.cross_entropy(result["logits"], labels)
    snr_loss = nn.functional.mse_loss(result["snr"], snr) if cfg.snr_weight else ce.new_zeros(())
    denoise = nn.functional.mse_loss(result["reconstruction"], clean) if cfg.reconstruction_weight else ce.new_zeros(())
    contrast = ce.new_zeros(())
    if training and cfg.contrastive_weight:
        augmented = checked_outputs(model(phase_rotate(iq)))["embedding"]
        contrast = supervised_contrastive(torch.cat((result["embedding"], augmented)), labels.repeat(2),
                                          cfg.contrastive_temperature)
    terms = {"classification": ce, "snr": snr_loss, "denoising": denoise, "contrastive": contrast}
    total = ce + cfg.snr_weight*snr_loss + cfg.reconstruction_weight*denoise + cfg.contrastive_weight*contrast
    if not bool(torch.isfinite(total)):
        raise ValueError("Training objective is non-finite.")
    return total, terms, result["logits"].argmax(1)


def save_recovery(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.name+".", delete=False) as handle:
        temporary = handle.name
    try:
        torch.save(payload, temporary)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def snapshot(model):
    return {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()}


def summary(labels, decisions, classes):
    actual = torch.cat(labels).numpy()
    predicted = torch.cat(decisions).numpy()
    return {"accuracy": float((actual == predicted).mean()),
            "macro_f1": float(f1_score(actual, predicted, labels=range(classes), average="macro", zero_division=0))}


def fit(model, dataset, indices, cfg, device, *, recovery=None, identity=None, resume=False):
    optimizer = {"adam": torch.optim.Adam, "adamw": torch.optim.AdamW, "sgd": torch.optim.SGD}[cfg.optimizer](
        model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay
    )
    schedule = None
    if cfg.schedule == "cosine":
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, cfg.epochs)
    elif cfg.schedule == "plateau":
        schedule = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer)
    cuda = device.type == "cuda"
    mixed = cfg.mixed_precision and cuda
    scaler = torch.amp.GradScaler("cuda", init_scale=4096, enabled=mixed)
    train = torch.utils.data.Subset(dataset, indices["train"])
    validation = torch.utils.data.Subset(dataset, indices["validation"])
    classes = len(set(dataset.tensors[1][indices["train"]].tolist()))
    history, best, best_state, stale = [], float("inf"), None, 0
    first_epoch, steps = 1, 0

    if resume:
        payload = torch.load(recovery, map_location="cpu", weights_only=True)
        if payload["identity"] != identity or payload["format"] != 1:
            raise ValueError("Recovery checkpoint does not match this source, data, profile or device.")
        model.load_state_dict(payload["model"])
        optimizer.load_state_dict(payload["optimizer"])
        if schedule is not None:
            schedule.load_state_dict(payload["scheduler"])
        scaler.load_state_dict(payload["scaler"])
        torch.set_rng_state(payload["rng_cpu"])
        if cuda:
            torch.cuda.set_rng_state(payload["rng_cuda"], device)
        first_epoch, steps = payload["epoch"]+1, payload["steps"]
        history, best, best_state, stale = payload["history"], payload["best_loss"], payload["best_model"], payload["stale"]

    for epoch in range(first_epoch, cfg.epochs+1):
        if cfg.patience and stale >= cfg.patience:
            break
        started = time.perf_counter()
        if cuda:
            torch.cuda.reset_peak_memory_stats(device)
        loader = torch.utils.data.DataLoader(train, batch_size=cfg.batch_size, shuffle=True,
                                             generator=torch.Generator().manual_seed(cfg.seed + epoch))
        model.train()
        sums = {name: 0.0 for name in ("classification", "snr", "denoising", "contrastive")}
        train_labels, train_predictions, gradients = [], [], []
        skipped_steps = 0
        for batch in loader:
            optimizer.zero_grad(set_to_none=True)
            devices = tuple(value.to(device) for value in batch)
            with torch.autocast(device.type, enabled=mixed):
                total, terms, predicted = objective(model, devices, cfg, True)
            scaler.scale(total).backward()
            scaler.unscale_(optimizer)
            parameters = [p for p in model.parameters() if p.grad is not None]
            norm = nn.utils.get_total_norm([p.grad for p in parameters], error_if_nonfinite=not mixed)
            norm_value = float(norm)
            if math.isfinite(norm_value):
                nn.utils.clip_grads_with_norm_(parameters, cfg.gradient_clip or math.inf, norm)
                gradients.append(norm_value)
                steps += 1
            else:
                skipped_steps += 1
            scaler.step(optimizer)
            scaler.update()
            train_labels.append(batch[1])
            train_predictions.append(predicted.detach().cpu())
            for name, value in terms.items():
                sums[name] += float(value.detach()) * len(batch[0])

        if not gradients:
            raise ValueError("No finite gradient updates in this training epoch.")
        model.eval()
        val_labels, val_predictions, validation_loss = [], [], 0.0
        with torch.inference_mode():
            for batch in torch.utils.data.DataLoader(validation, batch_size=cfg.batch_size):
                loss, _, predicted = objective(model, tuple(value.to(device) for value in batch), cfg, False)
                validation_loss += float(loss) * len(batch[0]) / len(validation)
                val_labels.append(batch[1])
                val_predictions.append(predicted.cpu())
        history.append({"epoch": epoch, "steps": steps, "learning_rate": optimizer.param_groups[0]["lr"],
                        "validation_loss": validation_loss, "gradient_norm_mean": sum(gradients)/len(gradients),
                        "amp_skipped_steps": skipped_steps,
                        "epoch_seconds": time.perf_counter()-started,
                        "peak_cuda_bytes": torch.cuda.max_memory_allocated(device) if cuda else None,
                        "train": summary(train_labels, train_predictions, classes),
                        "validation": summary(val_labels, val_predictions, classes),
                        **{name: value/len(train) for name, value in sums.items()}})
        if validation_loss < best:
            best, stale, best_state = validation_loss, 0, snapshot(model)
        else:
            stale += 1
        if isinstance(schedule, torch.optim.lr_scheduler.ReduceLROnPlateau):
            schedule.step(validation_loss)
        elif schedule is not None:
            schedule.step()
        if recovery is not None:
            save_recovery(recovery, {"format": 1, "identity": identity, "epoch": epoch, "steps": steps,
                                     "model": snapshot(model), "best_model": best_state, "best_loss": best,
                                     "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(),
                                     "scheduler": schedule.state_dict() if schedule else None, "stale": stale,
                                     "history": history, "rng_cpu": torch.get_rng_state(),
                                     "rng_cuda": torch.cuda.get_rng_state(device) if cuda else None})
    model.load_state_dict(best_state)
    return history
