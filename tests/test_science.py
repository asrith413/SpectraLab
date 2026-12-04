import io
import json
from pathlib import Path

import numpy as np
import pytest

from packages.rf_core.core import Config, add_noise, calibrate, generate, infer, normalize, operating_point, reference, validate_split
from services.api.imports import UploadManifest, import_data


def test_partitions_and_heldout_sources():
    cfg=Config(sources=80,epochs=2)
    iq,refs,rows=generate(cfg)
    assert iq.shape==refs.shape==(1530,2,128)
    validate_split(rows,cfg)
    assert {r["split"] for r in rows if r["label"] in cfg.unknown}=={"test"}
    row=rows[0]
    with pytest.raises(ValueError,match="overlap"):
        validate_split(rows+[{**row,"id":"new-id","split":"test"}],cfg)
    assert np.array_equal(refs[0],refs[1])


def test_shared_normalization_and_noise():
    ref=reference("QPSK",np.random.default_rng(7))
    iq, measured=add_noise(ref,6,173)
    higher, measured_higher=add_noise(ref,12,173)
    x,target=normalize(iq[None],ref[None])
    assert float(np.mean(np.sum(x*x,axis=1)))==pytest.approx(1.0)
    assert np.allclose((x-target)[0],x[0]-target[0])
    scale=np.sqrt(np.mean(np.sum(iq.astype(float)**2,axis=0)))
    assert np.allclose(target[0],ref/scale)
    assert np.allclose(higher-ref,(iq-ref)*10**(-6/20),atol=1e-6)
    assert measured_higher-measured==pytest.approx(6,abs=1e-5)
    assert abs(measured-6)<1.5


def test_calibration_sparse_and_outside_support():
    cfg=Config()
    scores=np.linspace(0,1,60)
    nominal=np.repeat([-40,-12,0,18,40],12)
    p=calibrate(scores,nominal,cfg,"estimated")
    assert p["count"]==60 and sum(x["count"] for x in p["bins"])==36
    assert operating_point(p,6)[2]=="sparse-bin-global-fallback"
    assert operating_point(p,19)[2]=="out-of-range-global-fallback"
    assert operating_point(p,None)[2]=="missing-snr-global-fallback"
    assert operating_point(p,0)[2]=="conditional"


def test_import_numeric_only(tmp_path):
    valid=np.random.default_rng(3).normal(size=(3,2,128)).astype(np.float32)
    stream=io.BytesIO()
    np.save(stream,valid)
    info=import_data(stream.getvalue(),"numeric.npy",UploadManifest(),tmp_path/"valid")
    assert info["shape"]==[3,2,128] and not info["grouping"]
    assert not info["reference"]
    for name,value in [("unsafe",np.array([None],dtype=object)),("flat",np.zeros((1,2,128))),("invalid",valid[:,:,:8])]:
        stream=io.BytesIO()
        np.save(stream,value)
        with pytest.raises(ValueError):
            import_data(stream.getvalue(),name+".npy",UploadManifest(),tmp_path/name)


def test_frozen_raw_score_auc_and_known_calibration():
    root=Path("public/pilot")
    ev=json.loads((root/"evaluation.json").read_text())
    cal=json.loads((root/"calibration.json").read_text())
    for model in ("ae","dae"):
        vals=[ev[model+"-"+mode]["pooled"]["auroc"] for mode in ("global","oracle","estimated")]
        assert len(set(vals))==1
    assert all(x["count"]==540 for x in cal.values())
    assert ev["dae-global"]["pooled"]["count"]==720
    assert all(x["auroc"] is None and x["ranking_reason"] for x in ev["dae-global"]["per_class"])
