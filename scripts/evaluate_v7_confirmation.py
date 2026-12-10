"""Freeze and open reserved V7 synthetic confirmation only after every screen passes."""
import argparse
from pathlib import Path

import torch

from packages.rf_core.core import sha, write_json
from scripts.evaluate_v6_confirmation import apsk_constellation
from scripts.evaluate_v7_robustness import (SignalModel, calibration_parts, check_disjoint, compare, cut,
                                            evidence, parent_inference, protocol, source_set, verify_lock)
from scripts.v5_common import median_latency, read_json


def confirmation_record(out, plan, hashes, lock):
    if not (lock["selection_passed"] and read_json(out/"screen.json")["passed"]
            and read_json(out/"external.json")["passed"]):
        raise ValueError("Confirmation is sealed because selection or independent screening failed.")
    screen_sha, lock_sha = sha(out/"screen.json"), sha(out/"selection-lock.json")
    if read_json(out/"screen.json")["lock_sha256"] != lock_sha:
        raise ValueError("Screen evaluated a different lock.")
    cut = out/"external-cutoff-lock.json"
    if (read_json(out/"external.json")["cutoff_lock_sha256"] != sha(cut)
            or read_json(cut)["lock_sha256"] != lock_sha):
        raise ValueError("External evaluation does not trace to the selection lock.")
    return {"hashes": hashes, "lock_sha256": lock_sha, "screen_sha256": screen_sha,
            "external_sha256": sha(out/"external.json"), "seeds": plan["confirmation_seeds"],
            "fit": lock["fit"], "policy": lock["policy"], "target": plan["target_fpr"],
            "score_direction": "higher is more unknown; strict greater-than",
            "domains": {k: v for k,v in plan["partition_domains"].items() if k.startswith("confirmation")},
            "experimental_only": True}


def evaluate(args, plan, signal, channel, lock):
    parent, provenance = parent_inference(args.checkpoints/plan["synthetic_parent"], signal["known"])
    if provenance != lock["parent"]:
        raise ValueError("Baseline differs from the locked checkpoint.")
    grid = {"16APSK": apsk_constellation(read_json(plan["historical_reservation"])["16apsk"])}
    candidate = SignalModel(lock["fit"])
    records = []
    for seed in plan["confirmation_seeds"]:
        def make(part, modes, **kw):
            return source_set(plan, signal, channel, seed, part, modes, grids=grid, **kw)

        def make_cal(_partition, modes):
            return make("confirmation_calibration", modes)

        _, cache, p_cut = calibration_parts(make_cal, [], [lock["policy"]], signal, plan, parent)
        cal, features = cache[lock["policy"]]
        cal_scores, cal_pred = candidate.score_features(features)
        c_cut = cut(cal, cal_scores, plan["target_fpr"], signal["known"])
        evidence(args.output, f"confirm-cal-{seed}", cal, {"candidate": (cal_scores, cal_pred, c_cut)})
        speed = cal.iq[:120,0:1]
        latency = {k: median_latency(fn,speed) for k,fn in (("parent",parent),("candidate",candidate))}
        result = {"seed":seed,"latency_ms":latency,"calibration":cal.manifest(),"conditions":{}}
        for condition in plan["score_profiles"]:
            src = make("confirmation", [condition], unknown=plan["confirmation_unknown"])
            check_disjoint(cal,src)
            iq = src.iq[:,0]
            arms = {"parent": (*parent(iq),p_cut),"candidate": (*candidate(iq),c_cut)}
            row = compare(plan,signal,src,arms,condition,latency["candidate"]/latency["parent"],
                          qam="64QAM",intervals=True)
            row["scores"] = evidence(args.output, f"confirmation-{seed}-{condition}", src, arms)
            row["manifest"] = src.manifest()
            result["conditions"][condition] = row
        records.append(result)
    write_json(args.output/"confirmation.json", {"experimental_only":True, "results":records,
                                                 "passed":all(v["passed"] for r in records
                                                              for v in r["conditions"].values())})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("freeze","evaluate"))
    for name in ("plan","checkpoints","output"):
        p.add_argument(name,type=Path)
    args = p.parse_args()
    torch.set_num_threads(2)
    plan, signal, channel, hashes = protocol(args.plan)
    lock = verify_lock(args.output,hashes)
    freeze = confirmation_record(args.output,plan,hashes,lock)
    path = args.output/"confirmation-freeze.json"
    if args.stage == "freeze":
        if path.exists():
            raise ValueError("Confirmation is already frozen.")
        write_json(path,freeze)
        return
    if read_json(path) != freeze:
        raise ValueError("Confirmation requires a matching durable freeze.")
    with (args.output/"confirmation-opened.txt").open("x") as marker:
        marker.write(sha(path)+"\n")
    evaluate(args,plan,signal,channel,lock)


if __name__ == "__main__":
    main()
