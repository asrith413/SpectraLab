"""Attributions for one verified offline SpectraNet checkpoint."""

import argparse
import json
from pathlib import Path

import torch

from .core import sha, write_json
from .hybrid import HybridSpectraNet
from .offline_research import read_phase
from .spectranet import SpectraNet


def integrated_gradients(logit, iq, steps=64):
    """Integrate input gradients on the straight path from silence to the input."""
    alpha = torch.linspace(0, 1, steps + 1, dtype=iq.dtype, device=iq.device)
    path = (alpha[:, None, None] * iq).detach().requires_grad_()
    out = logit(path)
    (gradients,) = torch.autograd.grad(out.sum(), path)
    attribution = iq * torch.trapezoid(gradients, x=alpha, dim=0)
    logit_change = float((out[-1] - out[0]).detach())
    return attribution.detach(), logit_change


def explain(run, data, stem, sample_index, output):
    manifest = json.loads((run/"manifest.json").read_text())
    filename = "spectranet.pt"
    if sha(run/filename) != manifest["files"][filename]:
        raise ValueError("Model checkpoint failed checksum verification.")
    iq, _, rows = read_phase(data, stem, manifest["input_files"])
    if sample_index < 0 or sample_index >= len(rows):
        raise ValueError("Sample index is outside the verified phase.")
    profile = manifest["profile"]
    mode, temporal = profile.get("feature_mode", "raw"), profile.get("temporal_decoder", False)
    model = (SpectraNet(len(manifest["known"]), profile["latent"]) if mode == "raw" and not temporal
             else HybridSpectraNet(len(manifest["known"]), profile["latent"], mode, temporal))
    model.load_state_dict(torch.load(run/filename, weights_only=True, map_location="cpu"))
    model.eval()
    torch.set_num_threads(2)
    window = torch.from_numpy(iq[sample_index])
    with torch.no_grad():
        logits = model(window[None])["logits"][0]
        target = int(logits.argmax())
    attribution, difference = integrated_gradients(lambda x: model(x)["logits"][:, target], window)
    write_json(output, {
        "target": manifest["known"][target], "logit": float(logits[target]),
        "sample_id": rows[sample_index]["id"], "label": rows[sample_index]["label"],
        "nominal_snr_db": rows[sample_index]["snr"], "iq": window.tolist(),
        "integrated_gradients": attribution.tolist(), "logit_change": difference,
        "completeness_error": float(attribution.sum())-difference, "steps": 64,
        "checkpoint_sha256": manifest["files"][filename],
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--phase", required=True)
    parser.add_argument("--index", type=int, default=0)
    args = parser.parse_args()
    explain(args.run, args.data, args.phase, args.index, args.output)


if __name__ == "__main__":
    main()
