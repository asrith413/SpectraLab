"""Project verified study and attribution artifacts into the research dashboard."""

import argparse
import json
from pathlib import Path
from statistics import mean

from packages.rf_core.core import write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study_summary", type=Path)
    parser.add_argument("attribution", type=Path)
    parser.add_argument("spectranet_manifest", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    study = json.loads(args.study_summary.read_text())
    explanation = json.loads(args.attribution.read_text())
    spectranet = json.loads(args.spectranet_manifest.read_text())
    if explanation["checkpoint_sha256"] != spectranet["files"]["spectranet.pt"]:
        raise ValueError("The explanation and model manifest identify different checkpoints.")
    fields = ("auroc", "recall", "fpr", "known_accuracy")
    rows = []
    for name in study["conditions"]:
        if not name.endswith("-global"):
            continue
        metrics = [run["metrics"][name] for run in study["runs"]]
        rows.append({
            "name": name,
            **{field: mean(metric["pooled"][field] for metric in metrics) for field in fields},
            "recall_by_snr": [mean(metric["per_snr"][i]["recall"] for metric in metrics)
                              for i in range(len(study["snrs"]))],
            "fpr_by_snr": [mean(metric["per_snr"][i]["fpr"] for metric in metrics)
                           for i in range(len(study["snrs"]))],
        })
    write_json(args.output, {"protocol": study["protocol_id"], "freeze": study["freeze_sha"],
                            "runs": len(study["runs"]), "snrs": study["snrs"],
                            "methods": rows, "explanation": explanation,
                            "spectranet_parameters": spectranet["parameters"]})


if __name__ == "__main__":
    main()
