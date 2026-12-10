"""Execute the predeclared V3 matrix using immutable profiles and datasets."""

import argparse
import json
import subprocess
from pathlib import Path

from packages.rf_core.core import sha, write_json
from packages.rf_core.offline_research import ResearchProfile, run
from packages.rf_core.research_data import HOLDOUT, RESEARCH_FILES, make_dataset
from packages.rf_core.study import digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    if subprocess.check_output(["git", "status", "--porcelain", "--", *RESEARCH_FILES, str(args.plan)], text=True):
        raise ValueError("Commit the scientific implementation and plan before executing.")
    plan = json.loads(args.plan.read_text())
    plan_sha = sha(args.plan)
    root = args.output
    root.mkdir(parents=True, exist_ok=True)
    for group in plan["datasets"]:
        dataset = root/group["id"]
        profiles = {}
        for name in group["variants"]:
            configuration = {**plan["training"], **plan["variants"][name],
                             "device": args.device, "mixed_precision": args.device == "cuda"}
            path = root/f"{group['id']}-{name}.json"
            if path.exists() and json.loads(path.read_text()) != configuration:
                raise ValueError("A frozen profile changed. Use a fresh output directory.")
            if not path.exists():
                write_json(path, configuration)
            profiles[name] = path
        make_dataset(dataset, group, {name: sha(path) for name, path in profiles.items()}, plan_sha)
        for name, profile in profiles.items():
            destination = root/f"{group['id']}-{name}"
            manifest = destination/"manifest.json"
            if manifest.exists():
                completed = json.loads(manifest.read_text())
                frozen = json.loads((dataset/"dataset-manifest.json").read_text())
                if (digest(destination, completed["files"]) != completed["files"]
                        or completed["profile_sha256"] != sha(profile)
                        or completed["input_files"] != frozen["files"]):
                    raise ValueError("A completed trial failed its integrity check.")
                continue
            print(f"Running {group['id']} / {name}", flush=True)
            run(dataset, destination, HOLDOUT, ResearchProfile.model_validate_json(profile.read_text()),
                resume=destination.with_name(destination.name+".resume.pt").exists(), profile_sha=sha(profile))


if __name__ == "__main__":
    main()
