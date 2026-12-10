"""Freeze a screened V6 candidate before materializing reserved synthetic signals."""
import argparse
from pathlib import Path
import time

import numpy as np
import torch

from packages.rf_core.core import normalize, sha, threshold, write_json
from scripts.evaluate_v5_external import duplicate_overlap, select
from scripts.evaluate_v5_qam import basic_features, constellation, result_for, simulate
from scripts.evaluate_v6_calibration import array_sha, captures, emit_predictions, exact_cap, fit_trial, protocol
from scripts.evaluate_v6_external import ranges_check, scores_for
from scripts.prepare_v3_radioml import ARCHIVE_SHA256, read_archive, SOURCE
from scripts.v5_common import Mahalanobis, checkpoint_provenance, encode, load_checkpoint, median_latency, paired_interval, read_json


def apsk_constellation(settings):
    a, b = settings["inner_count"], settings["outer_count"]
    r = settings["outer_inner_radius_ratio"]
    inner = np.exp(1j*(2*np.pi*np.arange(a)/a+np.pi/a))
    outer = r*np.exp(1j*(2*np.pi*np.arange(b)/b+np.pi/b))
    result = np.r_[inner, outer] / np.sqrt((a+b*r*r)/(a+b))
    if a!=4 or b!=12 or r<=1 or len(set(result))!=16 or not np.isclose(np.mean(abs(result)**2),1):
        raise ValueError("Invalid synthetic 16APSK constellation.")
    return result


def plan_ids(conf, signal, reserved, seed, partition):
    known = signal["known"]
    labels = known if partition=="calibration" else known+conf["unknown"]
    n = conf["groups_per_calibration_class" if partition=="calibration" else "groups_per_evaluation_class"]
    return [(code, label, i, f"{reserved['new_synthetic_source_namespace']}:{seed}:{partition}:{label}:{i}")
            for code,label in enumerate(labels) for i in range(n)]


def source_manifest(conf, signal, reserved):
    if conf["unknown"] != reserved["unknown"] or set(conf["unknown"])&set(signal["development_unknown"]):
        raise ValueError("Reserved confirmation labels differ from the protected manifest.")
    apsk_constellation(conf["16apsk"])
    out = {}
    for seed in conf["synthetic_seeds"]:
        out[seed] = {}
        for split in ("calibration","evaluation"):
            rows = plan_ids(conf, signal, reserved, seed, split)
            out[seed][split] = array_sha(np.array([g for _,_,_,g in rows]))
    return out


def instantiate(fitted):
    score = Mahalanobis(fitted["score_state"])
    mean = np.array(fitted["mean"])
    scale = np.array(fitted["scale"])
    classes = np.array(fitted["classifier_classes"])
    coef = np.array(fitted["classifier_coef"])
    bias = np.array(fitted["classifier_intercept"])

    def classify(samples):
        norm, _ = normalize(samples)
        x = (basic_features(norm)-mean)/scale
        return score(x), classes[(x@coef.T+bias).argmax(axis=1)]
    return classify


def capture_confirmation(plan, signal, conf, reserved, seed, partition, condition):
    labels, groups, snrs, windows = [], [], [], []
    domain = conf["calibration_domain"] if partition=="calibration" else conf["evaluation_domain"]
    mode = "combined" if condition in ("heldout_a", "heldout_b") else condition
    taps = np.array([complex(*pair) for pair in plan["channel_taps"][
        condition if condition in ("heldout_a", "heldout_b") else "nominal"]])
    for code,label,index,g in plan_ids(conf, signal, reserved, seed, partition):
        grid = apsk_constellation(conf["16apsk"]) if label=="16APSK" else constellation(label)
        for snr in signal["snrs"]:
            # Use the reviewed constellation with the same frozen channel implementation.
            windows.append(simulate(label, seed, domain, code, index, snr, mode, signal, taps=taps, grid=grid)[0])
            labels.append(label)
            groups.append(g)
            snrs.append(snr)
    return np.stack(windows), np.array(labels), np.array(groups), np.array(snrs)


def paired_result(plan, signal, raw, prev, next_, cuts, latency_ratio):
    x,y,g,snrs = raw
    ps,pp = prev(x)
    cs,cp = next_(x)
    known = signal["known"]
    parent,pf = result_for(y,g,pp,ps,cuts[0],known,snrs)
    candidate,cf = result_for(y,g,cp,cs,cuts[1],known,snrs)
    diff=cf.astype(int)-pf.astype(int)
    masks={"unknown":~np.isin(y,known),"64qam":y=="64QAM","known":np.isin(y,known)}
    deltas={key:float(diff[mask].mean()) for key,mask in masks.items()}
    ci={key:paired_interval(y,g,mask,diff,plan["bootstrap_draws"]) for key,mask in masks.items()}
    overall=candidate["overall"]
    f1=overall["macro_f1"]-parent["overall"]["macro_f1"]
    gate=plan["gate"]
    success=(deltas["unknown"]>=gate["unknown_recall_gain"] and deltas["64qam"]>=gate["near_family_recall_gain"]
             and exact_cap(overall["false_positive"],overall["known"],gate["max_fpr"])
             and f1>=-gate["known_macro_f1_maximum_loss"] and latency_ratio<=gate["compute_latency_ratio"])
    return {"parent":parent,"candidate":candidate,"paired_differences":deltas,
            "paired_ci":ci,"macro_f1_difference":f1,"fpr_ci":paired_interval(y,g,masks["known"],cf.astype(int),plan["bootstrap_draws"]),
            "gate_passed":success}, {"labels":y,"groups":g,"snrs":snrs,"parent_scores":ps,"candidate_scores":cs,
                                     "parent_pred":pp,"candidate_pred":cp,"iq_sha256":array_sha(x)}


def freeze(args, plan, signal, conf, reserved, hashes, screen, lock, model, parent, saved):
    if conf["approved_candidate"] not in screen["qualified_for_freeze"]:
        raise ValueError("Candidate did not clear the independent development screen.")
    if (sha(args.output/"lock.json") != screen["lock_sha256"] or any(hashes[k]!=screen[k] for k in hashes)
            or any(hashes[k]!=lock[k] for k in hashes)):
        raise ValueError("Parent screen and calibration lock hashes disagree.")
    if (conf["candidate_training_seed"] != plan["selection_seeds"][0]
            or set(conf["synthetic_seeds"]) & set(plan["selection_seeds"]+plan["screen_seeds"])
            or conf["synthetic_seeds"][0]!=reserved["new_synthetic_seed"]):
        raise ValueError("Confirmation seed or deterministic training seed selection is invalid.")
    ranges_check(conf["external_calibration_indices"], conf["external_evaluation_indices"], conf["external_prior_ranges"])
    external_model, external_manifest, _ = load_checkpoint(args.checkpoints/plan["external_parent"])
    del external_model
    trial = fit_trial(plan, signal, conf["candidate_training_seed"], model, Mahalanobis(saved["embedding_fit"]))
    prev, historical_infer, fitted, _, e = trial
    synthetic, _, _, _ = captures(plan, signal, conf["candidate_training_seed"], "calibration", "combined")
    recomputed = instantiate(fitted)
    scores1, pred1 = historical_infer(synthetic[:32,0])
    scores2, pred2 = recomputed(synthetic[:32,0])
    np.testing.assert_allclose(scores1, scores2, rtol=1e-7, atol=1e-7)
    np.testing.assert_array_equal(pred1,pred2)
    write_json(args.output/"confirmation-freeze.json",{
        **hashes,"confirmation_protocol_sha256":sha(args.confirmation),"screen_sha256":sha(args.output/"screen.json"),
        "lock_sha256":sha(args.output/"lock.json"),"confirmation_implementation_sha256":sha(Path(__file__)),
        "generator_sha256":sha(Path("scripts/evaluate_v5_qam.py")),
        "group_manifests":source_manifest(conf,signal,reserved),"candidate_fitted":fitted,
        "candidate_training_sha256":e["training_sha256"],"target":lock["target"],"score_direction":">",
        "synthetic_reference":checkpoint_provenance(args.checkpoints/plan["parent"],parent),
        "external_reference":checkpoint_provenance(args.checkpoints/plan["external_parent"],external_manifest),
        "experimental_only":True,"confirmation_opened":False})


def evaluate(args, plan, signal, conf, reserved, hashes, model, parent, saved):
    fpath = args.output/"confirmation-freeze.json"
    frozen = read_json(fpath)
    if (any(frozen[k]!=v for k,v in hashes.items()) or frozen["confirmation_protocol_sha256"]!=sha(args.confirmation)
            or frozen["screen_sha256"]!=sha(args.output/"screen.json") or frozen["lock_sha256"]!=sha(args.output/"lock.json")
            or frozen["confirmation_implementation_sha256"]!=sha(Path(__file__))
            or frozen["generator_sha256"]!=sha(Path("scripts/evaluate_v5_qam.py"))
            or frozen["synthetic_reference"]!=checkpoint_provenance(args.checkpoints/plan["parent"],parent)):
        raise ValueError("Frozen protocol, source, or checkpoint has changed.")
    expected_ids=source_manifest(conf,signal,reserved)
    if frozen["group_manifests"]!={str(k):v for k,v in expected_ids.items()}:
        raise ValueError("Frozen capture identifiers disagree.")
    parent_score=Mahalanobis(saved["embedding_fit"])
    def prev(x):
        _,embed,logits=encode(model,x)
        return parent_score(embed),np.array(signal["known"])[logits.argmax(1)]
    next_=instantiate(frozen["candidate_fitted"])
    # Persist an opening receipt before generating the first evaluation waveform.
    marker=args.output/"confirmation-opened.json"
    with marker.open("x") as handle:
        import json
        json.dump({"freeze_sha256":sha(fpath),"experimental_only":True},handle)
    started=time.monotonic()
    results=[]
    all_gate=[]
    for seed in conf["synthetic_seeds"]:
        cal,_,cg,_=capture_confirmation(plan,signal,conf,reserved,seed,"calibration","combined")
        if array_sha(np.array(list(dict.fromkeys(cg))))!=expected_ids[seed]["calibration"]:
            raise ValueError("Confirmation calibration groups differ from freeze.")
        cuts=[threshold(prev(cal)[0],plan["baseline_target"]),threshold(next_(cal)[0],frozen["target"])]
        latency={name:median_latency(lambda iq: fn(iq[None]),cal[:120]) for name,fn in (("parent",prev),("candidate",next_))}
        metrics={}
        for condition in conf["conditions"]:
            raw=capture_confirmation(plan,signal,conf,reserved,seed,"evaluation",condition)
            if set(cg)&set(raw[2]) or array_sha(np.array(list(dict.fromkeys(raw[2]))))!=expected_ids[seed]["evaluation"]:
                raise ValueError("Confirmation evaluation groups differ or overlap.")
            result,record=paired_result(plan,signal,raw,prev,next_,cuts,latency["candidate"]/latency["parent"])
            result["evidence"]=emit_predictions(args.output,f"confirmation-{seed}-{condition}",record)
            metrics[condition]=result
        all_gate.append(metrics[conf["primary_condition"]]["gate_passed"])
        results.append({"seed":seed,"cutoffs":cuts,"latency_ms":latency,"calibration_groups":len(set(cg)),
                        "calibration_iq_sha256":array_sha(cal),"conditions":metrics})
    radio=read_archive(args.archive)
    known=signal["known"]
    ext_model,ext_manifest,ext_saved=load_checkpoint(args.checkpoints/plan["external_parent"])
    if frozen["external_reference"]!=checkpoint_provenance(args.checkpoints/plan["external_parent"],ext_manifest):
        raise ValueError("External comparator has changed after freeze.")
    ext_score=Mahalanobis(ext_saved["embedding_fit"])
    def ext_parent(x):
        _, emb, logits=encode(ext_model,x)
        return ext_score(emb),np.array(known)[logits.argmax(1)]
    cal, _, gcal, _=select(radio,known,conf["external_calibration_indices"])
    ext_cuts=[threshold(ext_parent(cal)[0],plan["baseline_target"]),threshold(next_(cal)[0],frozen["target"])]
    write_json(args.output/"confirmation-external-cutoffs.json",{"freeze_sha256":sha(fpath),"cutoffs":ext_cuts,
              "calibration_sha256":array_sha(cal)})
    ex=select(radio,known+conf["external_unknown"],conf["external_evaluation_indices"])
    historical = select(radio, known+conf["external_unknown"], plan["radio"]["evaluation_indices"])[0]
    duplicates = duplicate_overlap(cal, ex[0], historical)
    if set(gcal)&set(ex[2]) or any(duplicates.values()) or not np.isfinite(cal).all() or not np.isfinite(ex[0]).all():
        raise ValueError(f"External confirmation archive failed split checks: {duplicates}")
    ext_latency={name:median_latency(lambda iq: fn(iq[None]),cal[:120]) for name,fn in (("parent",ext_parent),("candidate",next_))}
    ext, records=paired_result(plan,signal,ex,ext_parent,next_,ext_cuts,ext_latency["candidate"]/ext_latency["parent"])
    pscore, ppred = ext_parent(ex[0])
    cscore, cpred = next_(ex[0])
    ext["frozen_reference"], _ = result_for(ex[1], ex[2], ppred, pscore, ext_saved["cuts"]["mahalanobis"], known, ex[3])
    ext["candidate_by_snr"] = {int(snr): {"rates": result_for(ex[1][ex[3]==snr],ex[2][ex[3]==snr],cpred[ex[3]==snr],
                                      cscore[ex[3]==snr],ext_cuts[1],known,ex[3][ex[3]==snr])[0]["overall"]}
                               for snr in np.unique(ex[3])}
    ext["evidence"]=emit_predictions(args.output,"confirmation-radioml",records)
    ext.update({"archive_sha256":ARCHIVE_SHA256,"source":SOURCE,"evaluation_sha256":array_sha(ex[0]),
                "calibration_groups":len(set(gcal)),"evaluation_groups":len(set(ex[2])),"latency_ms":ext_latency,
                "duplicate_audit":duplicates})
    write_json(args.output/"confirmation.json",{"freeze_sha256":sha(fpath),"synthetic":results,"external":ext,
               "all_synthetic_seeds_passed":all(all_gate),"experimental_only":True,
               "wall_seconds":time.monotonic()-started})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("freeze","evaluate"))
    for name in ("plan","confirmation","checkpoints","archive","output"):
        parser.add_argument(name,type=Path)
    args=parser.parse_args()
    plan,signal,hashes=protocol(args.plan)
    conf=read_json(args.confirmation)
    reserved=read_json(plan["reserved_manifest"])
    model,parent,saved=load_checkpoint(args.checkpoints/plan["parent"])
    torch.set_num_threads(2)
    if args.stage=="freeze":
        if (args.output/"confirmation-freeze.json").exists():
            raise ValueError("Confirmation has already been frozen.")
        freeze(args,plan,signal,conf,reserved,hashes,read_json(args.output/"screen.json"),read_json(args.output/"lock.json"),
               model,parent,saved)
    else:
        evaluate(args,plan,signal,conf,reserved,hashes,model,parent,saved)


if __name__=="__main__":
    main()
