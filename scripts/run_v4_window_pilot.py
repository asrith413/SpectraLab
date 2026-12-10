"""Screen window length and training duration on proxy modulations."""
import argparse
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

from packages.rf_core.core import add_noise, sha, write_json
from packages.rf_core.offline_research import ResearchProfile, run
from packages.rf_core.research_data import CLASSES, RESEARCH_FILES, SNRS, channel, waveform
from packages.rf_core.research_models import build_research_model
from packages.rf_core.study import digest
from scripts.evaluate_v4_replay import intervals

CHANNELS = ("awgn", "rayleigh", "rician")


def create_phase(seed, phase_counts, holdout):
    iq, rows = [], []
    for partition, count in phase_counts.items():
        labels = CLASSES if partition != "test" else (*CLASSES, *holdout)
        for label_index, label in enumerate(labels):
            for source in range(count):
                partition_index = ("train", "validation", "calibration", "test").index(partition)
                rng = np.random.default_rng(np.random.SeedSequence([seed, partition_index, label_index, source]))
                condition = CHANNELS[source % len(CHANNELS)]
                signal = channel(waveform(label, 256, rng), rng, condition)
                clean = np.stack((signal.real, signal.imag)).astype(np.float32)
                group = f"{seed}:{partition}:{label}:{source}"
                for snr in SNRS:
                    observed, _ = add_noise(clean, snr, int(rng.integers(2**31)))
                    iq.append(observed)
                    rows.append({"id": f"{group}:{snr}", "group": group, "label": label,
                                 "split": partition, "snr": snr, "channel": condition})
    return np.stack(iq), rows


def make_crops(root, lengths, seed, holdout, plan, profile_hashes):
    if any((root/str(length)).exists() for length in lengths):
        raise ValueError("Use an empty pilot output root to preserve the frozen comparison.")
    training = {"train": 72, "validation": 20, "calibration": 32}
    phases = {"development": create_phase(seed, training, holdout),
              "test": create_phase(seed, {"test": 48}, holdout)}
    code = digest(Path("."), RESEARCH_FILES)
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    for length in lengths:
        target = root/str(length)
        target.mkdir(parents=True)
        names = []
        for phase, (samples, rows) in phases.items():
            # Use the prefix of the exact same noisy waveform at both lengths.
            np.savez(target/f"{phase}.npz", iq=samples[:, :, :length])
            write_json(target/f"{phase}.json", rows)
            names.extend([f"{phase}.npz", f"{phase}.json"])
        write_json(target/"dataset-manifest.json",
                   {"source": "SpectraLab V4 paired synthetic windows", "license": "Original project simulation",
                    "grouping": "Independent source waveform before six SNR variants and prefix cropping",
                    "known": CLASSES, "holdout": "+".join(holdout), "files": digest(target, names),
                    "code": code, "plan_sha256": sha(plan), "profiles": profile_hashes,
                    "revision": revision, "spec": {"seed": seed, "length": length, "holdouts": holdout,
                                                   "generator_sha256": sha(Path(__file__))}})


def latency(model_path, cfg, length):
    model = build_research_model(len(CLASSES), cfg.model_dump())
    model.load_state_dict(torch.load(model_path, map_location="cpu", weights_only=True))
    model.eval()
    observations = torch.zeros(1, 2, length)
    with torch.inference_mode():
        for _ in range(20):
            model(observations)
        timings = []
        for _ in range(100):
            start = time.perf_counter_ns()
            model(observations)
            timings.append((time.perf_counter_ns()-start)/1e6)
    return float(np.median(timings))


def compare(root, plan_path, specs, seed, holdout):
    root.mkdir(parents=True, exist_ok=True)
    profiles, hashes = {}, {}
    for length, epochs, cfg in specs:
        key = f"{length}-{epochs}"
        profiles[key] = cfg
        profile = root/f"{key}.json"
        write_json(profile, cfg.model_dump())
        hashes[key] = sha(profile)
    make_crops(root/"datasets", sorted({length for length, _, _ in specs}), seed, holdout, plan_path, hashes)
    results = {}
    for length, epochs, cfg in specs:
        key = f"{length}-{epochs}"
        out = root/key
        run(root/"datasets"/str(length), out, "+".join(holdout), cfg, profile_sha=hashes[key])
        metrics = json.loads((out/"metrics.json").read_text())["mahalanobis"]
        diagnostics = json.loads((out/"diagnostics.json").read_text())
        history = json.loads((out/"history.json").read_text())
        results[key] = {"metrics": metrics, "known_macro_f1": diagnostics["known_classification"]["macro avg"]["f1-score"],
                        "holdout": {k: v["mahalanobis"]["recall"] for k, v in diagnostics["scopes"]["holdout"].items()},
                        "selected_epoch": min(history, key=lambda row: row["validation_loss"])["epoch"],
                        "validation_loss": min(row["validation_loss"] for row in history),
                        "epoch_seconds": [row["epoch_seconds"] for row in history],
                        "peak_cuda_bytes": max((row["peak_cuda_bytes"] or 0) for row in history) or None,
                        "latency_ms": latency(out/"spectranet.pt", cfg, length)}
    for key in results.keys()-{"128-14"}:
        baseline = [json.loads(x) for x in (root/"128-14"/"predictions.jsonl").read_text().splitlines()]
        candidate = [json.loads(x) for x in (root/key/"predictions.jsonl").read_text().splitlines()]
        if any(a["id"] != b["id"] for a, b in zip(candidate, baseline, strict=True)):
            raise ValueError("Pilot variants must share paired source-window IDs.")
        results[key]["paired_intervals"] = intervals(
            candidate, np.array([r["rejected"]["mahalanobis"] for r in candidate]),
            np.array([r["label"] in holdout for r in candidate]),
            np.array([r["rejected"]["mahalanobis"] for r in baseline]))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    if subprocess.check_output(["git", "status", "--porcelain", "--", str(args.plan), __file__, *RESEARCH_FILES], text=True):
        raise ValueError("Commit the pilot and protocol before using it.")
    plan = json.loads(args.plan.read_text())
    specs = [(length, epochs, ResearchProfile(architecture="spectranet_v3", feature_mode="hybrid",
               seed=plan["training_seed"], epochs=epochs, batch_size=128, schedule="cosine",
               snr_weight=0, reconstruction_weight=0, device=args.device, mixed_precision=args.device=="cuda"))
             for length, epochs in plan["variants"]]
    pilot = compare(args.output/"proxy", args.plan, specs, plan["development_seed"], ("8PSK", "16PSK"))
    baseline = pilot["128-14"]
    eligible = [k for k, v in pilot.items() if k != "128-14"
                and v["metrics"]["recall"] - baseline["metrics"]["recall"] >= plan["minimum_proxy_recall_gain"]
                and v["metrics"]["fpr"] <= plan["maximum_known_fpr"]
                and v["known_macro_f1"] >= baseline["known_macro_f1"]-plan["maximum_known_macro_f1_loss"]
                and v["latency_ms"] <= plan["maximum_latency_ratio"]*baseline["latency_ms"]
                and (k != "128-28" or v["validation_loss"] < baseline["validation_loss"])]
    selection = max(eligible, key=lambda k: pilot[k]["metrics"]["recall"], default=None)
    write_json(args.output/"selection.json", {"plan_sha256": sha(args.plan), "proxy": pilot, "selected": selection})
    if selection:
        # Freeze the selected specification before generating new confirmation examples.
        chosen = [item for item in specs if f"{item[0]}-{item[1]}" in ("128-14", selection)]
        confirmation = compare(args.output/"confirmation", args.plan, chosen, plan["confirmation_seed"],
                               ("64QAM", "4PAM"))
        write_json(args.output/"confirmation.json", confirmation)


if __name__ == "__main__":
    main()
