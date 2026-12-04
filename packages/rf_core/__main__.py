import argparse
import json
from pathlib import Path

import numpy as np

from .core import Config, add_noise, infer, train_run, write_json

parser = argparse.ArgumentParser(description="SpectraLab RF research CLI")
sub = parser.add_subparsers(dest="action", required=True)
p = sub.add_parser("train")
p.add_argument("--config", type=Path, default=Path("configs/pilot.json"))
p.add_argument("--output", type=Path, required=True)
p.add_argument("--public", type=Path)
p = sub.add_parser("infer")
p.add_argument("run", type=Path)
p.add_argument("bundle")
p.add_argument("sample")
args = parser.parse_args()
if args.action == "train":
    if args.config.suffix.lower() in (".yaml", ".yml"):
        import yaml
        cfg = Config.model_validate(yaml.safe_load(args.config.read_text()))
    else:
        cfg = Config.model_validate_json(args.config.read_text())
    manifest = train_run(args.output,cfg,emit=lambda *a: print(*a,flush=True),portable=bool(args.public))
    if args.public:
        args.public.mkdir(parents=True,exist_ok=True)
        for name in ("manifest.json","calibration.json","evaluation.json","weights.json"):
            (args.public/name).write_bytes((args.output/name).read_bytes())
        from .core import reference
        examples = []
        rng = np.random.default_rng(830942)
        for label in cfg.known+cfg.unknown:
            for snr in (-6, 6, 18):
                ref = reference(label,rng)
                seed = int(rng.integers(0,2**31-1))
                iq, realized = add_noise(ref,snr,seed)
                examples.append(dict(id=f"{label.lower()}-{snr:+d}", label=label,
                                     group=f"demo-{label}-{snr}",snr=snr,realized=float(realized),
                                     noise_seed=seed,iq=iq.tolist(),reference=ref.tolist()))
        write_json(args.public/"examples.json",examples)
    print(json.dumps(manifest,indent=2))
else:
    rows = json.loads((args.run/"samples.json").read_text())
    index = next(i for i,row in enumerate(rows) if row["id"] == args.sample)
    with np.load(args.run/"dataset.npz",allow_pickle=False) as data:
        print(json.dumps(infer(args.run,args.bundle,data["iq"][index],rows[index]["snr"]),indent=2))
