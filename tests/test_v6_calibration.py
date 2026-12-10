import numpy as np
import pytest

from scripts.evaluate_v5_qam import symbol_map
from scripts.evaluate_v6_calibration import captures, choose_global, equal_budget_mix, exact_cap, protocol
from scripts.evaluate_v6_confirmation import apsk_constellation, source_manifest
from scripts.evaluate_v6_external import ranges_check
from scripts.v5_common import read_json


def test_exact_count_preserves_v5_boundary():
    assert exact_cap(138,1152,.12)
    assert not exact_cap(139,1152,.12)
    assert exact_cap(12,100,.12)
    assert not exact_cap(0,0,.12)


def test_target_selected_only_if_all_selection_seeds_pass():
    plan = {"targets":[.10,.09,.08]}
    def result(success, recall, qam):
        return {"passed":success,"candidate":{"overall":{"recall":recall,"per_label":{"256QAM":qam}}}}
    selection = [
        {"combined_grid":{"0.1":result(True,.4,.5),"0.09":result(True,.35,.45),"0.08":result(False,.3,.4)}},
        {"combined_grid":{"0.1":result(False,.5,.6),"0.09":result(True,.36,.46),"0.08":result(True,.31,.41)}}]
    assert choose_global(plan,selection)==(.09,True)


def test_mixed_calibration_preserves_budget_and_uses_independent_groups():
    values=np.arange(8)
    labels=np.repeat(["BPSK","QPSK"],4)
    groups=np.repeat(["a","b","c","d"],2)
    extra=np.repeat(["e","f","g","h"],2)
    mixed, ids=equal_budget_mix(values,labels,groups,values+10,labels,extra,["BPSK","QPSK"])
    assert len(mixed)==len(values)
    assert set(ids)=={"a","c","e","g"}
    with pytest.raises(ValueError, match="independent"):
        equal_budget_mix(values,labels,groups,values+10,labels,groups,["BPSK","QPSK"])


def test_v6_captures_keep_impairments_and_snr_cohorts_in_same_partition():
    from pathlib import Path
    plan,signal,_=protocol(Path("configs/v6-calibration.json"))
    plan["captures_per_class"]={key:2 for key in plan["captures_per_class"]}
    signal["snrs"]=[0,6]
    params=(plan,signal,plan["screen_seeds"][0])
    _, labels, groups, _=captures(*params,"screen","combined")
    _, y2, g2, _=captures(*params,"screen","heldout_b")
    _, cy, cg, _=captures(*params,"calibration","combined")
    _, _, tg, _=captures(*params,"train","combined")
    np.testing.assert_array_equal(labels,y2)
    np.testing.assert_array_equal(groups,g2)
    assert not (set(groups)&set(cg) or set(groups)&set(tg) or set(cg)&set(tg))
    assert set(cy)==set(signal["known"])
    assert len(np.unique(groups))*2==len(groups)


def test_reserved_apsk_geometry_and_id_plan_are_disjoint_without_opening():
    conf=read_json("configs/v6-confirmation.json")
    reserved=read_json(conf["reserved_manifest"])
    signal=read_json("configs/v5-development.json")
    z=apsk_constellation(conf["16apsk"])
    unique,counts=np.unique(np.round(np.abs(z),8),return_counts=True)
    assert counts.tolist()==[4,12]
    assert np.isclose(unique[1]/unique[0],2.85)
    assert np.isclose(np.sqrt(np.mean(np.abs(z)**2)),1)
    assert not np.array_equal(z,symbol_map("16QAM"))
    roles=source_manifest(conf,signal,reserved)
    assert len({h for counts in roles.values() for h in counts.values()})==2*len(conf["synthetic_seeds"])


def test_radioml_ranges_reject_prior_v5_use():
    ranges_check((160,240),(352,480),[(544,704),(832,992)])
    with pytest.raises(ValueError, match="prior V5"):
        ranges_check((160,240),(832,992),[(544,704),(832,992)])


def test_ota_audit_rejects_cross_session_reuse_and_overlapping_windows(tmp_path):
    import hashlib
    from scripts.audit_v6_capture_manifest import audit

    sessions=[{"session_id":sid,"acquired_utc":"2026-12-10T00:00:00Z","receiver_id":"rx",
               "setup_id":"setup","collection_authorization_ref":"local/test"}
              for sid in ("a","b")]
    captures=[]
    for sid, split in (("a","calibration"),("b","evaluation")):
        for i,label in enumerate(("BPSK","QPSK","16QAM")):
            asset=f"{sid}-{i}.iq"
            content=(sid+str(i)).encode()*256
            (tmp_path/asset).write_bytes(content)
            captures.append({"capture_id":f"{sid}-{i}","session_id":sid,"source_waveform_id":asset,
                             "split":split,"label":label,"sample_rate_hz":10,"samples":256,"asset":asset,
                             "iq_sha256":hashlib.sha256(content).hexdigest()})
    windows=[{"capture_id":c["capture_id"],"start_sample":0,"sample_count":128} for c in captures]
    manifest={"sessions":sessions,"captures":captures,"windows":windows}
    assert audit(manifest,tmp_path)["asset_hashes_verified"]
    captures[3]["source_waveform_id"]=captures[0]["source_waveform_id"]
    with pytest.raises(ValueError,match=" crosses partitions"):
        audit(manifest,tmp_path)
    captures[3]["source_waveform_id"]=captures[3]["asset"]
    windows.append({**windows[-1],"start_sample":64})
    with pytest.raises(ValueError,match="overlap within a capture"):
        audit(manifest,tmp_path)
