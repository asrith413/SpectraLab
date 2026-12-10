import io
import json
from datetime import timedelta

import jwt
import numpy as np
import pytest
from cryptography.hazmat.primitives.asymmetric import ec
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, select

from services.api import app as api
from services.api import db, storage
from services.worker import jobs

PREFIX="/api/v1/workspaces/test-workspace"


@pytest.fixture
def env(tmp_path,monkeypatch):
    engine=create_engine("sqlite:///"+str(tmp_path/"test.db"))
    db.meta.create_all(engine)
    monkeypatch.setattr(api,"engine",engine)
    monkeypatch.setattr(jobs,"engine",engine)
    monkeypatch.setattr(storage,"ROOT",tmp_path/"artifacts")
    monkeypatch.setattr(api,"DEV",True)
    with engine.begin() as con:
        con.execute(db.workspaces.insert().values(id="test-workspace",name="Test"))
        con.execute(db.members.insert().values(workspace="test-workspace",subject=api.DEV_SUBJECT,role="owner"))
    with TestClient(api.app) as client:
        yield client,engine


def submit(client,key):
    response=client.post(PREFIX+"/experiments/pilot/runs",json={"epochs":2,"sources":80},
                         headers={"Idempotency-Key":key})
    assert response.status_code==202,response.text
    return response.json()["id"]


def test_guarded_numeric_upload(env):
    client,engine=env
    assert client.get("/api/v1/workspaces/elsewhere/runs").status_code==404
    assert client.get(PREFIX+"/runs",headers={"Authorization":"Bearer invalid"}).status_code in (401,503)
    r=client.post(PREFIX+"/datasets",json={"name":"Example"})
    dest=PREFIX+"/datasets/"+r.json()["id"]+"/finalize"
    stream=io.BytesIO()
    np.save(stream,np.random.default_rng(2).standard_normal((2,2,128)))
    raw=stream.getvalue()
    assert client.post(dest,files={"file":("x.pkl",raw)}).status_code==422
    assert client.post(dest,files={"file":("x.npy",raw)}).status_code==201
    assert client.post(dest,files={"file":("x.npy",raw)}).status_code==409
    with engine.begin() as con:
        con.execute(db.members.update().values(role="viewer"))
    assert client.post(PREFIX+"/datasets",json={"name":"Other"}).status_code==403


def test_cancel_and_lease_fencing(env):
    client,engine=env
    run=submit(client,"cancel")
    response=client.post(PREFIX+f"/runs/{run}/cancel")
    assert response.json()["state"]=="cancelled"
    jobs.execute(run)
    assert client.get(PREFIX+f"/runs/{run}").json()["state"]=="cancelled"
    stale=submit(client,"stale")
    with engine.begin() as con:
        con.execute(db.runs.update().where(db.runs.c.id==stale).values(
            state="running",attempt="discarded",lease=db.now()-timedelta(seconds=10)))
        assert not jobs.finish(con,stale,"discarded","succeeded",{"unsafe":True})
    jobs.recover()
    assert client.get(PREFIX+f"/runs/{stale}").json()["state"]=="failed"


def test_run_report_reconnect_and_exploration(env):
    client,engine=env
    run=submit(client,"idempotent")
    assert submit(client,"idempotent")==run
    jobs.execute(run)
    jobs.execute(run)
    completed=client.get(PREFIX+f"/runs/{run}").json()
    assert completed["state"]=="succeeded",completed
    with engine.connect() as con:
        assert len(con.execute(select(db.attempts).where(db.attempts.c.run==run)).all())==1
    route=PREFIX+f"/runs/{run}"
    timeline=client.get(route+"/events").json()
    assert timeline[-1]["stage"]=="succeeded"
    response=client.get(route+"/events",headers={"Accept":"text/event-stream","Last-Event-ID":str(timeline[-3]["id"])})
    assert "id: "+str(timeline[-1]["id"]) in response.text
    assert "id: "+str(timeline[-3]["id"])+"\n" not in response.text
    metrics=client.get(route+"/metrics").json()
    sample=client.get(route+"/samples").json()[0]
    bundle="dae-estimated"
    req={"run":run,"sample_id":sample["id"]}
    pred=client.post(PREFIX+f"/models/{bundle}/infer",json=req).json()
    assert pred["decision"] in ("accepted_known","suspected_unknown")
    assert pred["score_definition"]
    numeric=client.post(PREFIX+f"/models/{bundle}/infer",json={"run":run,"iq":sample["iq"]}).json()
    assert numeric["score"]==pytest.approx(pred["score"])
    assert numeric["threshold"]==pytest.approx(pred["threshold"])
    local_manifest=engine.connect()
    try:
        record=jobs.run_lookup(local_manifest,run)
        from packages.rf_core.core import infer
        result=infer(storage.ROOT/record["manifest"]["scope"],bundle,sample["iq"],sample["snr"])
        assert result["score"]==pred["score"]
    finally:
        local_manifest.close()
    analyzed=client.post(PREFIX+"/analyses",json={**req,"bundle":bundle,"override":0.0}).json()
    saved=client.get(PREFIX+"/analyses/"+analyzed["id"]).json()
    assert saved["exploration"]["decision"]=="suspected_unknown"
    assert saved["calibrated"]["threshold"]==pred["threshold"]
    assert saved["sample"]["iq"]==sample["iq"]
    assert saved["manifest"]["fingerprint"]==pred["fingerprint"]
    simulated=client.post(PREFIX+"/analyses",json={"run":run,"source_sample_id":sample["id"],"iq":sample["iq"],
                          "snr":sample["snr"],"noise_seed":179,"bundle":bundle})
    assert simulated.status_code==201,simulated.text
    frozen_sim=client.get(PREFIX+"/analyses/"+simulated.json()["id"]).json()
    assert frozen_sim["sample"]["iq"]==sample["iq"]
    assert frozen_sim["sample"]["reference"]==sample["reference"]
    assert frozen_sim["sample"]["realized"]==pytest.approx(sample["realized"],abs=1e-6)
    assert frozen_sim["sample"]["noise_seed"]==179
    assert metrics==client.get(route+"/metrics").json()
    report=client.post(PREFIX+"/reports",json={"run":run}).json()["id"]
    jobs.execute(report)
    reports=PREFIX+"/reports/"+report
    assert client.get(reports+"/json").json()["evaluation"]==metrics["evaluation"]
    assert client.get(reports+"/csv").text.startswith("bundle,scope,group")
    assert client.get(reports+"/pdf").content.startswith(b"%PDF-")
    assert client.get("/api/v1/workspaces/elsewhere/reports/"+report+"/pdf").status_code==404

    batch_path=PREFIX+f"/models/{bundle}/batches"
    assert client.post(batch_path,json={"run":run,"sample_ids":[sample["id"]]*25}).status_code==422
    response=client.post(batch_path,json={"run":run,"sample_ids":[sample["id"]]})
    assert response.status_code==202,response.text
    batch=response.json()["id"]
    assert client.get(PREFIX+f"/batches/{batch}/json").status_code==404
    jobs.execute(batch)
    batch_json=client.get(PREFIX+f"/batches/{batch}/json").json()
    assert batch_json["count"]==1
    assert batch_json["predictions"][0]["score"]==pred["score"]
    assert client.get(PREFIX+f"/batches/{batch}/csv").text.startswith("source_run,sample_id,")
    assert client.get(PREFIX+f"/batches/{report}/json").status_code==404


def test_authenticated_isolation_and_expiry(env,monkeypatch):
    client,engine=env
    private_key=ec.generate_private_key(ec.SECP256R1())
    public_jwk=jwt.algorithms.ECAlgorithm.to_jwk(private_key.public_key(),as_dict=True)
    public_jwk.update(kid="test-signing-key",alg="ES256",use="sig")
    issuer="https://test.supabase.example/auth/v1"
    jwks=jwt.PyJWKClient(issuer+"/.well-known/jwks.json")
    monkeypatch.setattr(jwks,"fetch_data",lambda: {"keys":[public_jwk]})
    monkeypatch.setattr(api,"JWT",jwks)
    monkeypatch.setattr(api,"ISSUER",issuer)
    monkeypatch.setattr(api,"AUDIENCE","authenticated")
    monkeypatch.setattr(api,"DEV",False)

    def token(user,expires=60,audience="authenticated",issued_by=issuer):
        bearer=jwt.encode({"sub":user,"exp":db.now()+timedelta(seconds=expires),"iss":issued_by,"aud":audience},
                          private_key,algorithm="ES256",headers={"kid":"test-signing-key"})
        return {"Authorization":f"Bearer {bearer}"}

    owner=token("principal-a")
    other=token("principal-b")
    root_b="/api/v1/workspaces/second"
    with engine.begin() as con:
        con.execute(db.workspaces.insert().values(id="second",name="Separate"))
        con.execute(db.members.insert(),[dict(workspace="test-workspace",subject="principal-a",role="owner"),
                                       dict(workspace="second",subject="principal-b",role="owner")])
    assert client.get("/api/v1/workspaces",headers=owner).json()[0]["id"]=="test-workspace"
    assert client.get("/api/v1/workspaces",headers=other).json()[0]["id"]=="second"
    assert client.get("/api/v1/workspaces").status_code==401
    for auth in (token("principal-a",expires=-2),token("principal-a",audience="other"),
                 token("principal-a",issued_by="https://other.example/auth/v1")):
        assert client.get("/api/v1/workspaces",headers=auth).status_code==401
    run=client.post(PREFIX+"/experiments/pilot/runs",json={"epochs":2,"sources":80},headers=owner).json()["id"]
    jobs.execute(run)
    sample=client.get(PREFIX+f"/runs/{run}/samples",headers=owner).json()[0]
    payload={"run":run,"sample_id":sample["id"]}
    assert client.post(PREFIX+"/models/dae-global/infer",json=payload,headers=owner).status_code==200
    report=client.post(PREFIX+"/reports",json={"run":run},headers=owner).json()["id"]
    jobs.execute(report)
    saved=client.post(PREFIX+"/analyses",json={**payload,"bundle":"dae-global"},headers=owner).json()["id"]
    dataset=client.post(PREFIX+"/datasets",json={"name":"Owned"},headers=owner).json()["id"]
    for base in (PREFIX,root_b):
        for path in (f"/runs/{run}",f"/runs/{run}/events",f"/runs/{run}/metrics",f"/runs/{run}/attempts",
                     f"/reports/{report}/pdf",f"/analyses/{saved}",f"/datasets/{dataset}/samples"):
            assert client.get(base+path,headers=other).status_code==404,path
        assert client.post(base+"/models/dae-global/infer",json=payload,headers=other).status_code==404
    with engine.begin() as con:
        con.execute(db.members.insert().values(workspace="test-workspace",subject="principal-b",role="viewer"))
    assert client.get(PREFIX+f"/reports/{report}/pdf",headers=other).status_code==200
    assert client.post(PREFIX+"/analyses",json={**payload,"bundle":"dae-global"},headers=other).status_code==403


def test_outbox_recovery_worker_loss_and_resubmission(env,monkeypatch):
    client,engine=env
    run=submit(client,"reliable")
    monkeypatch.setattr(jobs,"LOCAL",False)

    def broker_down(**kwargs):
        raise ConnectionError("isolated broker outage")

    monkeypatch.setattr(jobs.execute,"apply_async",broker_down)
    with pytest.raises(ConnectionError):
        jobs.dispatch_once()
    with engine.connect() as con:
        assert con.execute(select(db.outbox.c.sent).where(db.outbox.c.run==run)).scalar_one() is None
    dispatched=[]
    monkeypatch.setattr(jobs.execute,"apply_async",lambda args,**kwargs:dispatched.extend(args))
    jobs.dispatch_once()
    assert dispatched==[run]

    def lose_worker(attempt):
        with engine.begin() as con:
            con.execute(db.runs.update().where(db.runs.c.id==run).values(state="running",attempt=attempt,
                        lease=db.now()-timedelta(seconds=5)))
            con.execute(db.attempts.insert().values(id=attempt,run=run,started=db.now()))

    lose_worker("first")
    jobs.recover()
    assert client.get(PREFIX+f"/runs/{run}").json()["state"]=="queued"
    with engine.begin() as con:
        assert not jobs.finish(con,run,"first","succeeded",{"stale":True})
        assert con.execute(select(db.outbox.c.sent).where(db.outbox.c.run==run)).scalar_one() is None
    lose_worker("second")
    jobs.recover()
    assert client.get(PREFIX+f"/runs/{run}").json()["state"]=="failed"
    assert [x["outcome"] for x in client.get(PREFIX+f"/runs/{run}/attempts").json()]==["worker_lost","failed"]
    retry=client.post(PREFIX+f"/runs/{run}/retry",headers={"Idempotency-Key":"fresh-attempt"})
    assert retry.status_code==202 and retry.json()["id"]!=run
    assert client.post(PREFIX+f"/runs/{run}/retry",headers={"Idempotency-Key":"fresh-attempt"}).json()==retry.json()


def test_publication_is_complete_immutable_and_checksummed(env,tmp_path):
    client,_=env
    incomplete=tmp_path/"incomplete"
    incomplete.mkdir()
    with pytest.raises(ValueError,match="missing required"):
        storage.publish("test/scope",incomplete,("report.json",))
    (incomplete/"report.json").write_text("{}")
    checksums=storage.publish("test/scope",incomplete,("report.json",))
    assert "publication.json" in checksums
    duplicate=tmp_path/"duplicate"
    duplicate.mkdir()
    (duplicate/"report.json").write_text('{"corrupt":true}')
    with pytest.raises(OSError):
        storage.publish("test/scope",duplicate,("report.json",))
    with storage.read_files("test/scope",("report.json",),checksums) as path:
        assert path.joinpath("report.json").read_text()=="{}"
        path.joinpath("report.json").write_text("modified")
    with pytest.raises(storage.ArtifactUnavailable):
        with storage.read_files("test/scope",("report.json",),checksums):
            pass
    limited=client.post(PREFIX+"/datasets",content="x"*131073,headers={"Content-Type":"application/json"})
    assert limited.status_code==413


def test_worker_publishes_v2_score_statistics_and_supports_signed_thresholds(env):
    client, _ = env
    response = client.post(PREFIX + "/experiments/pilot/runs", json={
        "epochs": 2, "sources": 80, "snrs": [-6, 6, 18],
        "classifier": "residual_cnn", "reconstruction": "bottleneck", "bottleneck": 16,
        "open_set_scores": ["energy", "mahalanobis"],
    }, headers={"Idempotency-Key": "v2-model"})
    assert response.status_code == 202, response.text
    run = response.json()["id"]
    jobs.execute(run)
    route = PREFIX + f"/runs/{run}"
    row = client.get(route).json()
    assert row["state"] == "succeeded", row
    sample = client.get(route+"/samples").json()[0]
    body = {"run": run, "sample_id": sample["id"]}
    for bundle in ("energy-global", "mahalanobis-global"):
        score = client.post(PREFIX+f"/models/{bundle}/infer", json=body)
        assert score.status_code == 200, score.text
        assert score.json()["reconstruction"] is None
    saved = client.post(PREFIX+"/analyses", json={**body, "bundle": "energy-global", "override": -2})
    assert saved.status_code == 201, saved.text
