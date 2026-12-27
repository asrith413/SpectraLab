import json

import numpy as np
import pytest

from packages.rf_core import noise_cutoff, research_data
from packages.rf_core.core import normalize, sha, write_json
from packages.rf_core.offline_research import ResearchProfile, run
from packages.rf_core.research_data import HOLDOUT, SNRS, make_dataset, phase_windows

from .test_v8_online_training import SPEC


@pytest.mark.parametrize("length", [128, 512])
def test_noise_estimate_is_accurate_for_known_and_unknown_types(length):
    iq, _, rows = phase_windows(77, {"test": 12}, length, ["awgn", "rayleigh", "rician"])
    windows, _ = normalize(iq)
    estimates = noise_cutoff.estimate_snr(windows, SNRS[0], SNRS[-1])
    np.testing.assert_allclose(estimates, noise_cutoff.estimate_snr(windows*3, SNRS[0], SNRS[-1]), atol=1e-4)
    assert estimates.min() >= SNRS[0] and estimates.max() <= SNRS[-1]
    snr, labels = (np.array([row[key] for row in rows]) for key in ("snr", "label"))
    for label in set(labels):
        usable = (labels == label) & (snr >= 0)
        assert np.abs(estimates-snr)[usable].mean() < 1.5


def test_per_level_cutoffs_recover_unknowns_hidden_by_noisy_known_windows():
    rng = np.random.default_rng(4)

    def draw(unknown):
        rows, values = [], []
        for index in range(400):
            snr = (0, 12)[index % 2]
            rows.append({"group": f"{unknown}-{index}", "snr": snr, "channel": "awgn"})
            values.append(rng.normal(5 if snr == 0 else 2*unknown, .3))
        return rows, np.array(values)

    calibration_rows, calibration = draw(False)
    estimates = np.array([row["snr"] for row in calibration_rows], dtype=float)
    policies = noise_cutoff.fit_policies({"score": calibration}, estimates, calibration_rows, .1)
    known_rows, known = draw(False)
    unknown_rows, unknown = draw(True)
    rows, flags = known_rows+unknown_rows, np.repeat([False, True], 400)
    labels = np.where(flags, "64QAM", "BPSK")
    report, rejected = noise_cutoff.evaluate(policies, {"score": np.r_[known, unknown]},
                                             np.array([row["snr"] for row in rows], dtype=float), rows, flags, labels,
                                             np.repeat("BPSK", 800))
    result = report["metrics"]["score"]
    assert result["single"]["snr"]["12"]["recall"] == 0
    assert result["per_level"]["snr"]["12"]["recall"] > .95
    assert result["per_level"]["overall"]["all"]["fpr"] < .17
    assert result["per_level"]["overall"]["all"]["true_positive"] == int(rejected["score"][flags].sum())


def test_noise_cutoffs_run_end_to_end_without_changing_other_results(tmp_path, monkeypatch):
    monkeypatch.setattr(research_data, "revision", lambda: "test")
    base = {"epochs": 1, "snr_weight": 0, "online_sources": 4}
    profiles = {"off": base, "on": {**base, "noise_cutoffs": True}}
    for name, values in profiles.items():
        write_json(tmp_path/f"{name}.json", values)
    checksums = {name: sha(tmp_path/f"{name}.json") for name in profiles}
    make_dataset(tmp_path/"data", SPEC, checksums, "plan")
    for name, values in profiles.items():
        run(tmp_path/"data", tmp_path/name, HOLDOUT, ResearchProfile(**values), profile_sha=checksums[name])
    assert (tmp_path/"off"/"metrics.json").read_bytes() == (tmp_path/"on"/"metrics.json").read_bytes()
    assert not (tmp_path/"off"/"noise-cutoffs.json").exists()

    saved = json.loads((tmp_path/"on"/"noise-cutoffs.json").read_text())
    single = json.loads((tmp_path/"on"/"metrics.json").read_text())
    rows = [json.loads(line) for line in (tmp_path/"on"/"predictions.jsonl").read_text().splitlines()]
    for name, policy in saved["policies"].items():
        assert policy["source_groups"] == 32*3 and len(policy["bins"]) == len(SNRS)
        assert saved["metrics"][name]["single"]["overall"]["all"]["recall"] == single[name]["recall"]
        flagged = sum(row["rejected_per_level"][name] for row in rows)
        overall = saved["metrics"][name]["per_level"]["overall"]["all"]
        assert flagged == overall["true_positive"] + overall["false_positive"]

    manifest = tmp_path/"data"/"dataset-manifest.json"
    external = json.loads(manifest.read_text())
    del external["plan_sha256"]
    write_json(manifest, external)
    with pytest.raises(ValueError, match="known signal bandwidth"):
        run(tmp_path/"data", tmp_path/"external", HOLDOUT, ResearchProfile(epochs=1, snr_weight=0, noise_cutoffs=True))


def test_extra_calibration_sources_only_append_to_the_default_ones(tmp_path, monkeypatch):
    monkeypatch.setattr(research_data, "revision", lambda: "test")
    rows, windows = {}, {}
    for name, spec in (("default", SPEC), ("larger", {**SPEC, "calibration_sources": 40})):
        make_dataset(tmp_path/name, spec, {}, "plan")
        rows[name] = json.loads((tmp_path/name/"development.json").read_text())
        with np.load(tmp_path/name/"development.npz") as saved:
            windows[name] = {row["id"]: window for row, window in zip(rows[name], saved["iq"], strict=True)}
        assert sum(row["split"] == "calibration" for row in rows[name]) == spec.get("calibration_sources", 32)*3*6
    for key, window in windows["default"].items():
        np.testing.assert_array_equal(window, windows["larger"][key])
    assert (tmp_path/"default"/"test.npz").read_bytes() == (tmp_path/"larger"/"test.npz").read_bytes()
