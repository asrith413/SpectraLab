"""Probe equal-budget multipath calibration on new, non-confirmatory captures."""
import argparse
from pathlib import Path

import numpy as np
import torch

from packages.rf_core.core import sha, write_json
from scripts.evaluate_v6_calibration import compare, emit_predictions, fit_trial, protocol, score_captures
from scripts.v5_common import Mahalanobis, load_checkpoint, paired_interval, read_json


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("plan","diagnostic","checkpoints","output"):
        p.add_argument(key,type=Path)
    args=p.parse_args()
    plan,signal,hashes=protocol(args.plan)
    diagnostic=read_json(args.diagnostic)
    lock_path=Path(diagnostic["selection_lock"])
    lock=read_json(lock_path)
    if any(lock[k]!=v for k,v in hashes.items()):
        raise ValueError("Unverified global comparator.")
    protected=(plan["selection_seeds"]+plan["screen_seeds"]+
               read_json("configs/v6-confirmation.json")["synthetic_seeds"])
    if set(diagnostic["seed_ids"])&set(protected):
        raise ValueError("Diagnostic seeds overlap a protected evaluation set.")
    torch.set_num_threads(2)
    model,_,saved=load_checkpoint(args.checkpoints/plan["parent"])
    results=[]
    for seed in diagnostic["seed_ids"]:
        trial=fit_trial(plan,signal,seed,model,Mahalanobis(saved["embedding_fit"]))
        row={}
        for condition in diagnostic["conditions"]:
            raw=score_captures(plan,signal,seed,"screen",condition,trial)
            a=compare(plan,signal,trial,raw,lock["target"])
            b=compare(plan,signal,trial,raw,lock["target"],mixed=True)
            diff=(raw["candidate_scores"]>b["candidate"]["threshold"]).astype(int)-(raw["candidate_scores"]>a["candidate"]["threshold"]).astype(int)
            known=np.isin(raw["labels"],signal["known"])
            intervals={k:paired_interval(raw["labels"],raw["groups"],scope,diff,plan["bootstrap_draws"])
                       for k,scope in (("fpr",known),("unknown_recall",~known),("256qam_recall",raw["labels"]=="256QAM"))}
            row[condition]={"global":a,"mixed":b,"paired_ci":intervals,
                            "score_evidence":emit_predictions(args.output,f"diagnostic-{seed}-{condition}",raw)}
        meta=trial[-1]
        results.append({"seed":seed,"conditions":row,"known_calibration_groups":len(set(meta["calibration_groups"])),
                        "mixed_calibration_groups":len(set(meta["mixed_groups"]))})
    write_json(args.output/"multipath-diagnostic.json",{"diagnostic_sha256":sha(args.diagnostic),
               "selection_lock_sha256":sha(lock_path),"target":lock["target"],"results":results})


if __name__=="__main__":
    main()
