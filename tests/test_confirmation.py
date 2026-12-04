import json

import numpy as np
import pytest
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from packages.rf_core.core import (CONFIDENCE_SCORE, PARTITIONS, Config, Predictor, generate, infer,
                                   normalize, operating_point, selection, symbol_map, train_run, validate_split)
from packages.rf_core.study import CONDITIONS, Protocol, join, paired_interval, phase_data


def test_declared_sources_and_symbol_energy():
    protocol=Protocol.model_validate_json(open("configs/confirmation-cpu-v2.json").read())
    dev=join(*(phase_data(protocol,phase,known=True) for phase in PARTITIONS[:-1]))
    known_test=phase_data(protocol,"test",known=True)
    unknown_test=phase_data(protocol,"test",holdout=protocol.holdouts[0])
    all_data=join(dev, known_test, unknown_test)
    for seed in protocol.training_seeds:
        validate_split(all_data[2],protocol.config(seed,protocol.holdouts[0]))
    assert np.array_equal(known_test[0],phase_data(protocol,"test",known=True)[0])
    assert not {r["group"] for r in known_test[2]} & {r["group"] for r in dev[2]}
    for name in protocol.known+protocol.holdouts:
        points=symbol_map(name)
        assert len(set(points))==len(points)
        assert float(np.mean(np.abs(points)**2))==pytest.approx(1)
    assert all(r["label"] in protocol.known for r in dev[2])
    assert len({r["group"] for r in unknown_test[2]})==protocol.unknown_test_sources_per_holdout


def test_frozen_calibration_and_raw_metrics(tmp_path):
    cfg=Config(epochs=2,sources=80)
    data=generate(cfg)
    test=[r["split"]=="test" for r in data[2]]
    dest=tmp_path/"checked"

    def open_test():
        assert (dest/"classifier.pt").is_file()
        assert not (dest/"evaluation.json").exists()
        policies=json.loads((dest/"calibration.json").read_text())
        assert set(policies)==set(CONDITIONS)
        assert all(policy["source_groups"]==45 for policy in policies.values())
        return selection(data,test)

    train_run(dest,cfg,dataset=selection(data,np.logical_not(test)),frozen_test=open_test)
    scores=json.loads((dest/"scores.json").read_text())
    evaluation=json.loads((dest/"evaluation.json").read_text())
    calibration=json.loads((dest/"calibration.json").read_text())
    for bundle in CONDITIONS:
        policy=calibration[bundle]
        rows=[row for row in scores if row["bundle"]==bundle]
        positive=np.array([row["unknown"] for row in rows])
        values=np.array([row["score"] for row in rows])
        flagged=np.array([row["flagged"] for row in rows])
        for row in rows:
            snr=row["estimated"] if bundle.endswith("estimated") else row["snr"]
            assert row["threshold"]==operating_point(policy,snr)[0]
            assert row["flagged"]==(row["score"]>row["threshold"])
        metric=evaluation[bundle]["pooled"]
        assert metric["auroc"]==roc_auc_score(positive,values)
        assert metric["average_precision"]==average_precision_score(positive,values)
        assert metric["recall"]==flagged[positive].mean()
        assert metric["fpr"]==flagged[~positive].mean()
        assert all(x["auroc"] is None and x["undefined_reasons"]["auroc"] for x in evaluation[bundle]["per_class"])
    for method in ("ae","dae","cnn"):
        assert len({evaluation[f"{method}-{mode}"]["pooled"]["auroc"] for mode in ("global","estimated","oracle")})==1

    iq=data[0][test][0]
    predictor=Predictor(len(cfg.known)).eval()
    predictor.load_state_dict(torch.load(dest/"classifier.pt",weights_only=True))
    with torch.no_grad():
        expected=1-float(predictor(torch.from_numpy(normalize(iq[None])[0])).softmax(1).amax())
    prediction=infer(dest,"cnn-estimated",iq)
    assert prediction["score"]==pytest.approx(expected)
    assert prediction["score_version"]==CONFIDENCE_SCORE
    assert prediction["reconstruction"] is None
    assert evaluation["cnn-estimated"]["pooled"]["reference_mse"] is None


def test_paired_bootstrap_keeps_window_groups():
    original=[dict(id=f"{u}:{g}:{i}",group=f"{u}:{g}",unknown=u,flagged=False)
              for u in (True,False) for g in range(4) for i in range(2)]
    candidate=[{**r,"flagged":r["unknown"]} for r in reversed(original)]
    result=paired_interval(candidate, original, np.random.default_rng(42), 200)
    assert result["recall"]["ci95"]==[1,1]
    assert result["fpr"]["ci95"]==[0,0]
    with pytest.raises(ValueError,match="identical"):
        paired_interval(candidate[1:],original,np.random.default_rng(42),200)
