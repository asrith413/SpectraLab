"""Flag a signal when either of two models finds it unusual for its noise level."""

import json

import numpy as np
import torch

from .offline_research import open_set_scores
from .research_models import build_research_model
from .study import digest


def level_ranks(calibration, calibration_levels, values, levels):
    """Share of known calibration windows at the same noise level that score no higher."""
    ranks = np.empty(len(values))
    for level in np.unique(levels):
        reference = np.sort(calibration[calibration_levels == level])
        if not len(reference):
            raise ValueError("Every noise level needs known calibration windows.")
        selected = levels == level
        ranks[selected] = np.searchsorted(reference, values[selected], side="right")/len(reference)
    return ranks


def pair_scores(calibration, calibration_estimates, values, estimates, snrs):
    """Combine two models' scores by their larger rank, for calibration and new windows.

    calibration and values each hold one score array per model. Only known
    calibration windows set the ranks.
    """
    edges = [(low+high)/2 for low, high in zip(snrs, snrs[1:])]
    known_levels, levels = np.digitize(calibration_estimates, edges), np.digitize(estimates, edges)
    fitted = [level_ranks(scores, known_levels, scores, known_levels) for scores in calibration]
    scored = [level_ranks(reference, known_levels, new, levels)
              for reference, new in zip(calibration, values, strict=True)]
    return np.maximum.reduce(fitted), np.maximum.reduce(scored)


class SavedModel:
    """A completed research run, reloaded after its files are verified."""

    def __init__(self, run):
        self.manifest = json.loads((run/"manifest.json").read_text())
        if digest(run, self.manifest["files"]) != self.manifest["files"]:
            raise ValueError("A completed run failed its integrity check.")
        profile = self.manifest["profile"]
        self.temperature, self.batch = profile["energy_temperature"], profile["batch_size"]
        self.state = json.loads((run/"calibration.json").read_text())["embedding_fit"]
        self.model = build_research_model(len(self.manifest["known"]), profile)
        self.model.load_state_dict(torch.load(run/"spectranet.pt", weights_only=True))
        self.model.eval()

    def score(self, windows, name):
        with torch.inference_mode():
            parts = [self.model(batch) for batch in torch.from_numpy(windows).split(self.batch)]
        result = {key: torch.cat([part[key] for part in parts]) for key in ("embedding", "logits")}
        return open_set_scores(result, self.state, self.temperature)[name], result["logits"].softmax(1).numpy()
