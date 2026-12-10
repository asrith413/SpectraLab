from pathlib import Path

import numpy as np
import pytest

from scripts.audit_v7_v6 import feature_values, inspect_distances
from scripts.evaluate_v7_confirmation import confirmation_record
from scripts.evaluate_v7_external import external_checks
from scripts.evaluate_v7_robustness import Windows, check_disjoint, cut, protocol, source_set, train


def setup_plan():
    return protocol(Path("configs/v7-robustness.json"))[:3]


def test_channel_iq_layout_and_invariant_features():
    iq = np.random.default_rng(3).normal(size=(5,2,128)).astype(np.float32)
    rotated = np.stack([-iq[:,1], iq[:,0]], axis=1)
    np.testing.assert_allclose(feature_values(iq), feature_values(2*rotated), atol=1e-7)
    with pytest.raises(ValueError, match="channel-first"):
        feature_values(iq.transpose(0,2,1))


def test_fit_score_matches_direct_mahalanobis_and_diagnostic():
    rng = np.random.default_rng(13)
    features = rng.normal(size=(30,9))
    classes = ["BPSK","QPSK","16QAM"]
    labels = np.repeat(classes,10)
    model = train(features,labels,classes,list(range(9)),{})
    fitted = model.state
    details = {**fitted, "classifier_classes": fitted["classes"], "classifier_coef": fitted["coef"],
               "classifier_intercept": fitted["intercept"], "score_state": fitted["score"]}
    scores, pred = model.score_features(features)
    audit_score, audit_pred, dist, *_ = inspect_distances(features, details, labels, classes)
    np.testing.assert_allclose(audit_score,scores)
    np.testing.assert_array_equal(audit_pred,pred)
    centre = np.asarray(fitted["score"]["centroids"])
    chol = np.asarray(fitted["score"]["cholesky"])
    z = (features-fitted["mean"])/fitted["scale"]
    direct = np.stack([np.square(np.linalg.solve(chol,(z-c).T)).sum(0) for c in centre],axis=1)
    np.testing.assert_allclose(dist,direct)


def test_source_group_profiles_and_disjoint_splits():
    plan, signal, channel = setup_plan()
    plan["groups_per_class"].update(fit=4,calibration=4)
    seed = plan["selection_seeds"][0]
    profiles = plan["fit_and_alternative_calibration_profiles"]
    train = source_set(plan,signal,channel,seed,"fit",profiles)
    calibration = source_set(plan,signal,channel,seed,"calibration",profiles)
    check_disjoint(train,calibration)
    for group in np.unique(train.groups):
        use = train.groups == group
        assert len(set(train.profiles[use])) == 1
        np.testing.assert_array_equal(train.snrs[use],signal["snrs"])
    with pytest.raises(ValueError, match="disjoint"):
        check_disjoint(train,train)
    with pytest.raises(ValueError, match="known"):
        source_set(plan,signal,channel,seed,"fit",profiles,unknown=["256QAM"])


def test_cutoff_known_only_and_strict_tie():
    labels = np.repeat(["BPSK","QPSK","16QAM"],4)
    groups = np.array([str(i) for i in range(12)])
    src = Windows(np.empty(0),labels,groups,np.zeros(12),np.full(12,"clean"))
    scores = np.array([0,0,1,1,2,2,3,3,4,5,5,6])
    cutoff = cut(src,scores,.25,list(np.unique(labels)))
    assert cutoff == 5 and (scores > cutoff).sum() == 1
    with pytest.raises(ValueError, match="known"):
        cut(src,scores,.25,["BPSK"])
    with pytest.raises(ValueError, match="finite"):
        cut(src,np.full(12,np.nan),.25,list(np.unique(labels)))


def test_external_gate_checks_exact_counts_and_near_family():
    plan, _, _ = setup_plan()
    row = {"false_positive": 138, "known": 1152, "recall": .3, "per_label": {"64QAM": .2},
           "macro_f1": .5, "auroc": .65}
    assert all(external_checks(plan,row,row).values())
    bad = {**row, "false_positive": 139, "per_label": {"64QAM": .1}}
    checks = external_checks(plan,row,bad)
    assert not checks["fpr"] and not checks["64qam_recall"]


def test_confirmation_fails_closed_before_assets(tmp_path):
    plan, *_ = setup_plan()
    with pytest.raises(ValueError, match="sealed"):
        confirmation_record(tmp_path,plan,{},{"selection_passed":False})
