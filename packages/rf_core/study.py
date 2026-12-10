"""Freeze and execute the bounded independent SpectraLab CPU study."""
import argparse
import csv
import hashlib
import json
import os
import subprocess
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import numpy as np
from pydantic import BaseModel, Field, model_validator

from .core import (METHODS, MODES, PARTITIONS, RATE, SCORE_DEFINITIONS, Config, ModelOptions, add_noise,
                   reference, rrc, sha, symbol_map, train_run, validate_split, write_json)

SCIENCE_FILES = (
    "packages/rf_core/core.py", "packages/rf_core/models.py", "packages/rf_core/open_set.py",
    "packages/rf_core/study.py", "packages/rf_core/classifier_benchmark.py", "uv.lock",
)
CONDITIONS = [f"{method}-{mode}" for method in METHODS for mode in MODES]


class Protocol(BaseModel):
    protocol_id: str
    dataset_seed: int = Field(ge=0, le=2**31-1)
    training_seeds: list[int]
    known: list[str]
    holdouts: list[str]
    epochs: int
    latent: int
    snrs: list[int]
    nominal_fpr: float
    known_source_counts_per_class: dict[str,int]
    unknown_test_sources_per_holdout: int = Field(ge=12,le=150)
    paired_bootstrap_draws: int = Field(ge=200,le=5000)
    paired_bootstrap_seed: int = Field(ge=0,le=2**31-1)
    comparison_reference: str
    metrics: list[str]
    primary_scope: str
    promotion_rule: str
    models: ModelOptions = Field(default_factory=ModelOptions)

    @property
    def conditions(self):
        return [f"{method}-{mode}" for method in self.models.methods for mode in MODES]

    def config(self, seed, holdout):
        return Config(seed=seed,epochs=self.epochs,sources=sum(self.known_source_counts_per_class.values()),
                      fpr=self.nominal_fpr,known=self.known,unknown=[holdout],
                      latent=self.latent,snrs=self.snrs,**self.models.model_dump())

    @model_validator(mode="after")
    def validate_matrix(self):
        if not 1 <= len(self.training_seeds) <= 3 or len(set(self.training_seeds)) != len(self.training_seeds):
            raise ValueError("Declare one to three unique training seeds.")
        if not 1 <= len(self.holdouts) <= 3 or len(set(self.holdouts)) != len(self.holdouts):
            raise ValueError("Declare one to three unique holdouts.")
        if set(self.known_source_counts_per_class) != set(PARTITIONS):
            raise ValueError("Declare source counts for all four phases.")
        if any(not 12 <= n <= 200 for n in self.known_source_counts_per_class.values()):
            raise ValueError("Each phase requires 12 to 200 sources per known class.")
        if self.comparison_reference not in self.conditions:
            raise ValueError("Select a known comparison reference.")
        for seed in self.training_seeds:
            for holdout in self.holdouts:
                self.config(seed,holdout)
        return self


def revision():
    return subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()


def digest(root, files):
    return {name:sha(root/name) for name in sorted(files)}


def phase_data(protocol, phase, known=False, holdout=None):
    iq, refs, rows = [], [], []
    labels = protocol.known if known else [holdout]
    count = protocol.known_source_counts_per_class[phase] if known else protocol.unknown_test_sources_per_holdout
    for label in labels:
        entropy = int.from_bytes(hashlib.sha256(f"{phase}/{label}".encode()).digest()[:4],"big")
        rng = np.random.default_rng(np.random.SeedSequence([protocol.dataset_seed,entropy]))
        for index in range(count):
            group = f"confirm-{protocol.dataset_seed}-{phase}-{label}-{index:04}"
            channel_reference = reference(label,rng)
            for snr in protocol.snrs:
                seed = int(rng.integers(0,2**31-1))
                observed, realized = add_noise(channel_reference,snr,seed)
                iq.append(observed)
                refs.append(channel_reference)
                rows.append(dict(id=f"{group}:{snr}",group=group,label=label,split=phase,
                                 snr=snr,realized=float(realized),noise_seed=seed,
                                 received_power=float(np.mean(np.sum(observed**2,axis=0)))))
    return np.stack(iq),np.stack(refs),rows


def join(*parts):
    return (np.concatenate([p[0] for p in parts]),np.concatenate([p[1] for p in parts]),
            [row for p in parts for row in p[2]])


def save_phase(root, name, data):
    iq, refs, rows = data
    np.savez(root/(name+".npz"),iq=iq,reference_iq=refs)
    write_json(root/(name+".json"),rows)


def load_phase(root,name,files):
    if digest(root,(name+".npz",name+".json")) != {f:files[f] for f in (name+".npz",name+".json")}:
        raise ValueError(f"Frozen {name} checksums differ.")
    with np.load(root/(name+".npz"),allow_pickle=False) as arrays:
        return arrays["iq"],arrays["reference_iq"],json.loads((root/(name+".json")).read_text())


def freeze(path, config):
    protocol = Protocol.model_validate_json(config.read_text())
    code_revision = revision()
    checked = subprocess.check_output(["git","status","--porcelain","--",*SCIENCE_FILES],text=True)
    if checked.strip():
        raise ValueError("Commit the study implementation and dependency lock before freezing.")
    for label in protocol.known+protocol.holdouts:
        symbols=symbol_map(label)
        if len(set(symbols))!=len(symbols) or not np.isclose(np.mean(np.abs(symbols)**2),1):
            raise ValueError(f"{label} symbol energy or uniqueness failed.")
    pulse=rrc()
    if len(pulse)!=41 or not np.allclose(pulse,pulse[::-1]) or not np.isclose(np.sum(pulse**2),1):
        raise ValueError("Pulse length, symmetry or energy failed.")
    path.mkdir(parents=True,exist_ok=False)
    dev = join(*(phase_data(protocol,phase,known=True) for phase in PARTITIONS[:-1]))
    known_test = phase_data(protocol,"test",known=True)
    save_phase(path,"development",dev)
    for holdout in protocol.holdouts:
        test = join(known_test,phase_data(protocol,"test",holdout=holdout))
        validate_split(dev[2]+test[2],protocol.config(protocol.training_seeds[0],holdout))
        save_phase(path,"test-"+holdout,test)
    (path/"protocol.json").write_bytes(config.read_bytes())
    write_json(path/"freeze.json",dict(protocol_id=protocol.protocol_id,revision=code_revision,
        frozen_at=datetime.now(timezone.utc).isoformat(),protocol_sha=sha(path/"protocol.json"),
        code=digest(Path("."),SCIENCE_FILES),
        files=digest(path,[f.name for f in path.iterdir()]),
        conventions=dict(nominal_snr="Declared AWGN target",
                         standard_deviation="sqrt(received reference power / (2 * 10^(SNR/10)))",
                         quantile="higher",operator=">",threshold_space="raw score",
                         bin_rule="Adjacent SNR midpoint edges, left inclusive; closed min/max support",
                         sparsity="max(12, ceil(1 / target)) windows and independent source groups",
                         fallback="Known global threshold for sparse, out-of-range or missing SNR",
                         score_definitions={key:SCORE_DEFINITIONS[key] for key in protocol.models.methods}, conditions=protocol.conditions,
                         training_budget=f"{protocol.epochs} epochs per model; one thread pair per run",
                         confidence_supervision="CNN uses known class IDs. AE and DAE use paired inputs and are label-free within known training scope.")))
    print("Frozen",path,code_revision,sha(path/"freeze.json"),flush=True)


def run_study(path):
    manifest = json.loads((path/"freeze.json").read_text())
    protocol = Protocol.model_validate_json((path/"protocol.json").read_text())
    if digest(Path("."),SCIENCE_FILES) != manifest["code"] or sha(path/"protocol.json") != manifest["protocol_sha"]:
        raise ValueError("Code, dependencies or protocol differ from the frozen inputs.")
    dev = load_phase(path,"development",manifest["files"])
    run_root = path/"runs"
    run_root.mkdir(exist_ok=True)
    for holdout in protocol.holdouts:
        name = "test-"+holdout
        for seed in protocol.training_seeds:
            label = f"{holdout.lower()}-seed-{seed}"
            dest = run_root/label
            partial = run_root/("."+label+"-"+uuid4().hex[:10])
            if dest.exists():
                completed = json.loads((dest/"manifest.json").read_text())
                if digest(dest,completed["files"]) != completed["files"] or completed["study"]["freeze_sha"] != sha(path/"freeze.json"):
                    raise ValueError(f"Completed run {label} differs from frozen manifest.")
                continue
            started = time.monotonic()
            print(label,"started",flush=True)
            info = dict(protocol_id=protocol.protocol_id,frozen_revision=manifest["revision"],
                        freeze_sha=sha(path/"freeze.json"),protocol_sha=manifest["protocol_sha"],
                        dataset_seed=protocol.dataset_seed,holdout=holdout,run_id=label,
                        heldout_test_file_sha=manifest["files"][name+".npz"])
            cfg = protocol.config(seed,holdout)
            train_run(partial,cfg,dataset=dev,sampling=(RATE,"nominal simulation target"),
                      frozen_test=lambda:load_phase(path,name,manifest["files"]),study_details=info,
                      emit=lambda stage,epoch,budget,val: print(label,stage,epoch,budget,val,flush=True))
            os.replace(partial,dest)
            print(label,f"finished in {time.monotonic()-started:.2f}s",flush=True)


def paired_interval(candidate, comparator, rng, draws):
    """Return paired source-bootstrap differences in unknown recall and known FPR."""
    original = {r["id"]:r for r in comparator}
    if set(original) != {r["id"] for r in candidate}:
        raise ValueError("Paired comparison requires identical held-out window IDs.")
    groups = {True:defaultdict(list),False:defaultdict(list)}
    for row in candidate:
        baseline = original[row["id"]]
        if (row["unknown"],row["group"]) != (baseline["unknown"],baseline["group"]):
            raise ValueError("Paired comparison requires identical labels and source groups.")
        groups[row["unknown"]][row["group"]].append(int(row["flagged"])-int(baseline["flagged"]))
    result = {}
    for key,label in (("recall",True),("fpr",False)):
        members = groups[label]
        values = np.array([(sum(members[k]),len(members[k])) for k in sorted(members)])
        if len(values)<2:
            result[key] = {"estimate":None,"ci95":None,"reason":"At least two source groups are required."}
            continue
        indices = rng.integers(0,len(values),size=(draws,len(values)))
        totals = values[indices].sum(axis=1)
        result[key] = dict(estimate=float(values[:,0].sum()/values[:,1].sum()),
                           ci95=np.quantile(totals[:,0]/totals[:,1],[.025,.975]).tolist(),
                           groups=len(values))
    return result


def summarize(path,output):
    protocol = Protocol.model_validate_json((path/"protocol.json").read_text())
    lock = json.loads((path/"freeze.json").read_text())
    runs = []
    scope_rows = []
    for holdout in protocol.holdouts:
        for seed in protocol.training_seeds:
            source = path/"runs"/f"{holdout.lower()}-seed-{seed}"
            manifest = json.loads((source/"manifest.json").read_text())
            if digest(source,manifest["files"]) != manifest["files"] or sha(path/"freeze.json") != manifest["study"]["freeze_sha"]:
                raise ValueError("Run checksum does not match its frozen provenance.")
            result = json.loads((source/"evaluation.json").read_text())
            if set(result) != set(protocol.conditions):
                raise ValueError("A prespecified condition is missing.")
            policies = json.loads((source/"calibration.json").read_text())
            scored = defaultdict(list)
            for row in json.loads((source/"scores.json").read_text()):
                scored[row["bundle"]].append(row)
            paired = {}
            for bundle,value in result.items():
                rng = np.random.default_rng(protocol.paired_bootstrap_seed)
                paired[bundle] = paired_interval(scored[bundle],scored[protocol.comparison_reference],
                                                rng,protocol.paired_bootstrap_draws)
                for scope,group,metric in [("pooled","all",value["pooled"]),
                        *(("snr",r["snr"],r) for r in value["per_snr"]),
                        *(("class",r["label"],r) for r in value["per_class"])]:
                    interval = metric.get("ci95",{})
                    scope_rows.append(dict(holdout=holdout,seed=seed,run=manifest["id"],fingerprint=manifest["fingerprint"],
                        bundle=bundle,score_definition=value["score_definition"],scope=scope,group=group,
                        **{k:metric[k] for k in ("count","known","unknown","source_groups","prevalence","recall","fpr","auroc","average_precision","known_accuracy","reference_mse")},
                        recall_low=(interval.get("recall") or [None,None])[0],recall_high=(interval.get("recall") or [None,None])[1],
                        fpr_low=(interval.get("fpr") or [None,None])[0],fpr_high=(interval.get("fpr") or [None,None])[1]))
            quality_path = source/"signal-quality.json"
            quality = {"signal_quality": json.loads(quality_path.read_text())} if "signal-quality.json" in manifest["files"] else {}
            runs.append(dict(holdout=holdout,seed=seed,run=manifest["id"],fingerprint=manifest["fingerprint"],
                             **quality,
                             metrics=result,calibration=policies,paired_deltas=paired,counts=manifest["counts"],
                             heldout_test_file_sha=manifest["study"]["heldout_test_file_sha"]))
    summary = dict(protocol_id=protocol.protocol_id,protocol_sha=lock["protocol_sha"],freeze_sha=sha(path/"freeze.json"),
        revision=lock["revision"],nominal_fpr=protocol.nominal_fpr,dataset_seed=protocol.dataset_seed,
        training_seeds=protocol.training_seeds,known=protocol.known,holdouts=protocol.holdouts,snrs=protocol.snrs,
        scope=protocol.primary_scope,conditions=protocol.conditions, comparison_reference=protocol.comparison_reference,
        paired_bootstrap_draws=protocol.paired_bootstrap_draws,runs=runs)
    output.mkdir(parents=True,exist_ok=True)
    write_json(output/"summary.json",summary)
    fields = list(scope_rows[0])
    with (output/"metrics.csv").open("w",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=fields)
        writer.writeheader()
        writer.writerows(scope_rows)
    from .study_report import render
    render(summary,output/"report.pdf")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    tasks = parser.add_subparsers(dest="action",required=True)
    prep = tasks.add_parser("freeze")
    prep.add_argument("config",type=Path)
    prep.add_argument("output",type=Path)
    execute = tasks.add_parser("run")
    execute.add_argument("study",type=Path)
    build = tasks.add_parser("summarize")
    build.add_argument("study",type=Path)
    build.add_argument("output",type=Path)
    args = parser.parse_args()
    if args.action=="freeze":
        freeze(args.output,args.config)
    elif args.action=="run":
        run_study(args.study)
    else:
        summarize(args.study,args.output)


if __name__=="__main__":
    main()
