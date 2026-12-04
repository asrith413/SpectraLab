import asyncio
import json
import logging
import os
import threading
import time
import zipfile
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Annotated
from uuid import uuid4

import jwt
from fastapi import APIRouter, Depends, FastAPI, File, Form, Header, HTTPException, Query, Request, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from jwt import PyJWKClient
from pydantic import BaseModel, Field, model_validator
from sqlalchemy import func, select, text
from sqlalchemy.exc import IntegrityError
from starlette.concurrency import run_in_threadpool

from packages.rf_core.core import Config, validate_split
from .db import analyses,attempts,datasets,engine,event,events,members,now,outbox,preferences,runs,workspaces
from .imports import MAX_BYTES, UploadManifest, import_data
from .inference import DetectorUnavailable, SampleUnavailable, detector, waveform as frozen_waveform
from .storage import ArtifactUnavailable, probe_storage, publish, read_files, staging

log=logging.getLogger("uvicorn.error")
DEV=os.getenv("SPECTRA_DEV_IDENTITY")=="1"
ISSUER=os.getenv("SPECTRA_SUPABASE_URL","").rstrip("/")+"/auth/v1"
AUDIENCE=os.getenv("SPECTRA_AUTH_AUDIENCE","authenticated")
JWT=PyJWKClient(ISSUER+"/.well-known/jwks.json",lifespan=300,timeout=5) if os.getenv("SPECTRA_SUPABASE_URL") else None
DEV_SUBJECT="local-researcher"
PREFIX="/api/v1"
BATCH_LIMIT=24


@asynccontextmanager
async def lifespan(app):
    if os.getenv("SPECTRA_ENV")=="production":
        if DEV or not JWT or os.getenv("SPECTRA_EXECUTOR")=="local" or not ISSUER.startswith("https://"):
            raise RuntimeError("Production requires HTTPS Supabase Auth and dedicated workers.")
        if engine.dialect.name!="postgresql":
            raise RuntimeError("Production requires PostgreSQL.")
    stop=threading.Event()
    if os.getenv("SPECTRA_EXECUTOR")=="local":
        from services.worker.jobs import dispatch_forever
        thread=threading.Thread(target=dispatch_forever,args=(stop.is_set,),daemon=True)
        thread.start()
    yield
    stop.set()


app=FastAPI(title="SpectraLab API",version="1.0.0",lifespan=lifespan)
app.add_middleware(CORSMiddleware,allow_origins=os.getenv("SPECTRA_ORIGINS","http://localhost:3000,http://127.0.0.1:3000").split(","),
                   allow_methods=["GET","POST","OPTIONS"],allow_headers=["Authorization","Content-Type","Idempotency-Key","Last-Event-ID"])
api=APIRouter(prefix=PREFIX)
private=APIRouter(prefix=PREFIX+"/workspaces/{workspace}")


class BoundedRequestBody:
    def __init__(self, app):
        self.app=app

    async def __call__(self, scope, receive, send):
        if scope["type"]!="http" or scope["method"]!="POST":
            await self.app(scope,receive,send)
            return
        limit=36*1024*1024 if scope["path"].endswith("/finalize") else 128*1024
        size=dict(scope["headers"]).get(b"content-length")
        if size and size.isdigit() and int(size)>limit:
            response=JSONResponse({"error":{"status":413,"message":"Request body exceeds the upload limit."}},status_code=413)
            await response(scope,receive,send)
            return
        received=0

        async def bounded_receive():
            nonlocal received
            message=await receive()
            received+=len(message.get("body",b""))
            if received>limit:
                raise HTTPException(413,"Request body exceeds the upload limit.")
            return message

        await self.app(scope,bounded_receive,send)


app.add_middleware(BoundedRequestBody)


@app.middleware("http")
async def request_trace(request, call_next):
    started=time.perf_counter()
    request_id=uuid4().hex
    response=await call_next(request)
    response.headers["X-Request-ID"]=request_id
    response.headers["Cache-Control"]="no-store"
    route=getattr(request.scope.get("route"),"path","unmatched")
    log.info("request=%s method=%s route=%s status=%s elapsed_ms=%.1f",request_id,request.method,route,response.status_code,(time.perf_counter()-started)*1000)
    return response


@api.get("/health")
def health():
    try:
        with engine.connect() as con:
            con.execute(text("SELECT 1"))
    except Exception:
        raise HTTPException(503,"Database unavailable.")
    return {"status":"ok","local_identity":DEV}


@api.get("/ready")
def ready():
    try:
        with engine.connect() as con:
            con.execute(select(runs.c.id).limit(0))
    except Exception:
        raise HTTPException(503,"Database schema unavailable. Apply migrations before starting workers.")
    try:
        probe_storage()
    except Exception:
        raise HTTPException(503,"Artifact storage unavailable.")
    if os.getenv("SPECTRA_EXECUTOR","celery")!="local":
        try:
            from redis import Redis
            with Redis.from_url(os.getenv("SPECTRA_REDIS","redis://localhost:6379/0"),socket_connect_timeout=2,socket_timeout=2) as broker:
                broker.ping()
        except Exception:
            raise HTTPException(503,"Job broker unavailable. Existing queued jobs will resume after recovery.")
    return {"status":"ready"}


@dataclass(frozen=True)
class Identity:
    subject:str
    expires_at:float|None=None


def identity(authorization:Annotated[str|None,Header()]=None):
    if DEV and not authorization:
        return Identity(DEV_SUBJECT)
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(401,"Sign in to access the research workspace.")
    if not JWT:
        raise HTTPException(503,"Supabase Auth is unavailable.")
    token=authorization.removeprefix("Bearer ")
    try:
        if jwt.get_unverified_header(token).get("alg") not in ("ES256","RS256"):
            raise jwt.InvalidAlgorithmError()
        key=JWT.get_signing_key_from_jwt(token).key
        claims=jwt.decode(token,key,algorithms=["ES256","RS256"],issuer=ISSUER,audience=AUDIENCE,
                          options={"require":["exp","sub","iss","aud"]})
        if not claims["sub"] or len(claims["sub"])>120 or not isinstance(claims["exp"],(int,float)):
            raise jwt.InvalidSubjectError()
        return Identity(claims["sub"],claims["exp"])
    except jwt.PyJWKClientConnectionError:
        raise HTTPException(503,"The identity provider is temporarily unavailable.")
    except jwt.PyJWTError:
        raise HTTPException(401,"The session could not be verified.")


def subject(principal:Identity=Depends(identity)):
    return principal.subject


def member(workspace:str, principal=Depends(subject)):
    with engine.connect() as con:
        role=con.execute(select(members.c.role).where(members.c.workspace==workspace,members.c.subject==principal)).scalar_one_or_none()
    if role not in ("owner","editor","viewer"):
        raise HTTPException(404,"Workspace unavailable.")
    return role


def editor(role=Depends(member)):
    if role not in ("owner","editor"):
        raise HTTPException(403,"Editor permission is required.")
    return role


@api.get("/workspaces")
def discover(principal=Depends(subject)):
    with engine.connect() as con:
        rows=con.execute(select(workspaces.c.id,workspaces.c.name,members.c.role).join(members,members.c.workspace==workspaces.c.id)
                         .where(members.c.subject==principal).order_by(workspaces.c.name)).mappings().all()
    return list(rows)


@private.get("/settings")
def settings(workspace:str,role=Depends(member)):
    with engine.connect() as con:
        query=select(members.c.subject,members.c.role).where(members.c.workspace==workspace)
        roster=[dict(x) for x in con.execute(query).mappings()] if role=="owner" else []
        active=con.execute(select(preferences.c.detector).where(preferences.c.workspace==workspace)).scalar_one_or_none()
    return dict(role=role,active=active,members=roster,limits=dict(max_epochs=40,max_sources=600,max_upload_mib=32,max_active_jobs=3,max_batch_windows=BATCH_LIMIT,queue="cpu"))


class RoleUpdate(BaseModel):
    subject:str=Field(min_length=1,max_length=120)
    role:Annotated[str,Field(pattern="^(editor|viewer)$")]


@private.post("/settings/members")
def set_member(workspace:str,body:RoleUpdate,role=Depends(member)):
    if role!="owner":
        raise HTTPException(403,"Owner permission is required.")
    with engine.begin() as con:
        found=con.execute(select(members.c.role).where(members.c.workspace==workspace,members.c.subject==body.subject)).scalar_one_or_none()
        if found=="owner":
            raise HTTPException(409,"The owner role is preserved.")
        if found:
            con.execute(members.update().where(members.c.workspace==workspace,members.c.subject==body.subject).values(role=body.role))
        else:
            con.execute(members.insert().values(workspace=workspace,**body.model_dump()))
    return {"status":"saved"}


def owned(table,workspace,id_):
    with engine.connect() as con:
        row=con.execute(select(table).where(table.c.id==id_,table.c.workspace==workspace)).mappings().one_or_none()
    if not row:
        raise HTTPException(404,"Resource unavailable.")
    return row


def completed(workspace,id_):
    row=owned(runs,workspace,id_)
    if row["state"]!="succeeded" or row["kind"]!="experiment":
        raise HTTPException(409,"Select a completed evaluation.")
    return row["manifest"]


def queued(workspace,kind,config,key):
    effective=key or uuid4().hex
    jid=uuid4().hex
    try:
        with engine.begin() as con:
            con.execute(select(workspaces.c.id).where(workspaces.c.id==workspace).with_for_update()).one()
            prior=con.execute(select(runs.c.id,runs.c.kind,runs.c.config).where(
                runs.c.workspace==workspace,runs.c.idempotency==effective)).mappings().one_or_none()
            if prior:
                if prior["kind"]!=kind or prior["config"]!=config:
                    raise HTTPException(409,"The idempotency key already identifies a different request.")
                return {"id":prior["id"]}
            active=con.execute(select(func.count()).select_from(runs).where(
                runs.c.workspace==workspace,runs.c.state.in_(("queued","running","cancelling")))).scalar_one()
            if active>=3:
                raise HTTPException(429,"This workspace can have up to three active jobs.")
            con.execute(runs.insert().values(id=jid,workspace=workspace,kind=kind,state="queued",config=config,
                                             created=now(),idempotency=effective))
            event(con,jid,"queued")
            con.execute(outbox.insert().values(run=jid))
    except IntegrityError:
        with engine.connect() as con:
            existing=con.execute(select(runs.c.id,runs.c.kind,runs.c.config).where(
                runs.c.workspace==workspace,runs.c.idempotency==effective)).mappings().one_or_none()
        if not existing or existing["kind"]!=kind or existing["config"]!=config:
            raise HTTPException(409,"The idempotency key already identifies a different request.")
        jid=existing["id"]
    return {"id":jid}


class JobID(BaseModel):
    id:str


@private.post("/experiments/pilot/runs",status_code=202,response_model=JobID)
def launch(workspace:str,cfg:Config,key:Annotated[str|None,Header(alias="Idempotency-Key",max_length=120)]=None,role=Depends(editor)):
    if cfg.dataset_id!="generate":
        d=owned(datasets,workspace,cfg.dataset_id)
        if not d["ready"] or not d["metadata"]["reference"] or not d["metadata"]["grouping"] or not all(d["metadata"]["partitions"].values()):
            raise HTTPException(422,"Training requires aligned references and four grouped partitions.")
        rows=read_json(d["metadata"],"samples.json")
        try:
            validate_split([r for r in rows if r["label"] in cfg.known+cfg.unknown and r["snr"] in cfg.snrs],cfg)
        except ValueError as exc:
            raise HTTPException(422,str(exc))
    return queued(workspace,"experiment",cfg.model_dump(),key)


def run_view(row):
    payload={k:row[k] for k in ("id","kind","state","config","created","started","finished","failure")}
    if row["manifest"]:
        payload["manifest"]=row["manifest"].get("run")
    return payload


@private.get("/runs")
def list_runs(workspace:str,offset:Annotated[int,Query(ge=0)]=0,role=Depends(member)):
    with engine.connect() as con:
        rows=con.execute(select(runs).where(runs.c.workspace==workspace).order_by(runs.c.created.desc()).offset(offset).limit(100)).mappings()
        return [run_view(r) for r in rows]


@private.get("/runs/{id_}")
def run_info(workspace:str,id_:str,role=Depends(member)):
    return run_view(owned(runs,workspace,id_))


@private.get("/runs/{id_}/attempts")
def run_attempts(workspace:str,id_:str,role=Depends(member)):
    owned(runs,workspace,id_)
    with engine.connect() as con:
        entries=con.execute(select(attempts).where(attempts.c.run==id_).order_by(attempts.c.started)).mappings().all()
    return [dict(entry) for entry in entries]


@private.post("/runs/{id_}/cancel")
def cancel(workspace:str,id_:str,role=Depends(editor)):
    with engine.begin() as con:
        state=con.execute(select(runs.c.state).where(runs.c.id==id_,runs.c.workspace==workspace)
                          .with_for_update()).scalar_one_or_none()
        if state is None:
            raise HTTPException(404,"Resource unavailable.")
        new={"queued":"cancelled","running":"cancelling"}.get(state)
        if new:
            values={"state":new}
            if new=="cancelled":
                values["finished"]=now()
            if con.execute(runs.update().where(runs.c.id==id_,runs.c.state==state).values(**values)).rowcount:
                event(con,id_,new)
    return run_info(workspace,id_,role)


@private.post("/runs/{id_}/retry",status_code=202,response_model=JobID)
def retry(workspace:str,id_:str,key:Annotated[str|None,Header(alias="Idempotency-Key",max_length=120)]=None,role=Depends(editor)):
    row=owned(runs,workspace,id_)
    if row["state"] not in ("failed","cancelled"):
        raise HTTPException(409,"Only failed or cancelled runs can be resubmitted.")
    if key and key==row["idempotency"]:
        raise HTTPException(409,"Use a new idempotency key to resubmit this run.")
    return queued(workspace,row["kind"],{**row["config"],"retried_from":id_},key)


def event_items(id_,after):
    with engine.connect() as con:
        rows=con.execute(select(events).where(events.c.run==id_,events.c.id>after).order_by(events.c.id).limit(100)).mappings().all()
    return [dict(id=r["id"],stage=r["stage"],at=r["at"].isoformat(),**r["payload"]) for r in rows]


@private.get("/runs/{id_}/events")
async def progress(request:Request,workspace:str,id_:str,after:Annotated[int,Query(ge=0)]=0,
                   last:Annotated[int|None,Header(alias="Last-Event-ID",ge=0)]=None,role=Depends(member),
                   principal:Identity=Depends(identity)):
    run=await run_in_threadpool(owned,runs,workspace,id_)
    cursor=max(after,last or 0)
    if "text/event-stream" not in request.headers.get("accept",""):
        return await run_in_threadpool(event_items,id_,cursor)
    async def stream():
        nonlocal cursor
        yield ": connected\n\n"
        allowed=min(22,max(0,principal.expires_at-time.time())) if principal.expires_at is not None else 22
        deadline=time.monotonic()+allowed
        keep_alive=time.monotonic()+8
        terminal=("succeeded","failed","cancelled")
        while time.monotonic()<deadline and not await request.is_disconnected():
            items=await run_in_threadpool(event_items,id_,cursor)
            for item in items:
                if time.monotonic()>=deadline:
                    return
                cursor=item["id"]
                yield f"id: {cursor}\ndata: {json.dumps(item)}\n\n"
                if item["stage"] in terminal:
                    return
            if len(items)<100 and run["state"] in terminal:
                return
            if time.monotonic()>=keep_alive:
                yield ": keep-alive\n\n"
                keep_alive=time.monotonic()+8
            if len(items)<100:
                await asyncio.sleep(min(1,max(0,deadline-time.monotonic())))
        yield ": reconnect\n\n"
    return StreamingResponse(stream(),media_type="text/event-stream",headers={"X-Accel-Buffering":"no"})


def read_json(committed,name):
    try:
        with read_files(committed["scope"],(name,),committed["files"]) as path:
            return json.loads((path/name).read_text())
    except (ValueError,OSError):
        raise HTTPException(409,"The committed artifact could not be verified.")


@private.get("/runs/{id_}/metrics")
def evaluation(workspace:str,id_:str,role=Depends(member)):
    committed=completed(workspace,id_)
    return dict(manifest=committed["run"],evaluation=read_json(committed,"evaluation.json"),
                calibration=read_json(committed,"calibration.json"))


def waveform(committed,selected,offset=0,limit=60):
    try:
        return frozen_waveform(committed,selected=(selected,) if selected is not None else None,offset=offset,limit=limit)
    except SampleUnavailable as exc:
        raise HTTPException(404,str(exc))
    except (ArtifactUnavailable,OSError):
        raise HTTPException(409,"The committed samples could not be verified.")


@private.get("/runs/{id_}/samples")
def run_samples(workspace:str,id_:str,offset:Annotated[int,Query(ge=0)]=0,role=Depends(member)):
    committed=completed(workspace,id_)
    data=waveform(committed,None,offset)
    return [{**x,"sample_rate":committed["run"]["sample_rate"]} for x in data]


@private.get("/runs/{id_}/samples/{sample_id}")
def run_sample(workspace:str,id_:str,sample_id:str,role=Depends(member)):
    committed=completed(workspace,id_)
    return {**waveform(committed,sample_id)[0],"sample_rate":committed["run"]["sample_rate"]}


@private.get("/datasets")
def list_data(workspace:str,offset:Annotated[int,Query(ge=0)]=0,role=Depends(member)):
    with engine.connect() as con:
        data=con.execute(select(datasets).where(datasets.c.workspace==workspace,datasets.c.ready)
                         .order_by(datasets.c.created.desc()).offset(offset).limit(100)).mappings().all()
    return [dict(id=r["id"],name=r["name"],metadata=r["metadata"]) for r in data]


class DatasetName(BaseModel):
    name:str=Field(min_length=1,max_length=120)


@private.post("/datasets",status_code=201,response_model=JobID)
def begin_upload(workspace:str,body:DatasetName,role=Depends(editor)):
    id_=uuid4().hex
    with engine.begin() as con:
        con.execute(datasets.insert().values(id=id_,workspace=workspace,name=body.name,ready=False,created=now()))
    return {"id":id_}


@private.post("/datasets/{id_}/finalize",status_code=201)
def finalize_upload(workspace:str,id_:str,file:Annotated[UploadFile,File()],manifest:Annotated[str,Form()]="{}",role=Depends(editor)):
    row=owned(datasets,workspace,id_)
    if row["ready"]:
        raise HTTPException(409,"This dataset version is already frozen.")
    if not file.filename or len(manifest)>4_000_000:
        raise HTTPException(422,"Supply a numeric dataset file and a bounded manifest.")
    try:
        parsed=UploadManifest.model_validate_json(manifest)
        with staging() as temp:
            metadata=import_data(file.file.read(MAX_BYTES+1),file.filename,parsed,temp/"dataset")
            scope=f"datasets/{workspace}/{id_}/{uuid4().hex}"
            metadata.update(scope=scope,files=publish(scope,temp/"dataset",("dataset.npz","samples.json")))
        with engine.begin() as con:
            updated=con.execute(datasets.update().where(datasets.c.id==id_,~datasets.c.ready).values(ready=True,metadata=metadata))
            if not updated.rowcount:
                raise HTTPException(409,"Another upload already finalized this version.")
        return {"id":id_,"name":row["name"],"metadata":metadata}
    except (ValueError,EOFError,zipfile.BadZipFile,OverflowError) as exc:
        raise HTTPException(422,str(exc)[:500])


@private.get("/datasets/{id_}/samples")
def dataset_samples(workspace:str,id_:str,offset:Annotated[int,Query(ge=0)]=0,role=Depends(member)):
    row=owned(datasets,workspace,id_)
    if not row["ready"]:
        raise HTTPException(409,"The dataset upload is incomplete.")
    return [{**x,"sample_rate":row["metadata"]["sample_rate"]} for x in waveform(row["metadata"],None,offset)]


type Trace = Annotated[list[Annotated[float,Field(allow_inf_nan=False,ge=-1e7,le=1e7)]],Field(min_length=128,max_length=128)]
class Inference(BaseModel):
    run:str=Field(min_length=1,max_length=32)
    sample_id:str|None=Field(default=None,max_length=100)
    iq:Annotated[list[Trace],Field(min_length=2,max_length=2)]|None=None
    snr:float|None=Field(default=None,ge=-100,le=100,allow_inf_nan=False)
    noise_seed:int|None=Field(default=None,ge=0,le=2**32-1)

    @model_validator(mode="after")
    def one_input(self):
        if (self.sample_id is None)==(self.iq is None):
            raise ValueError("Choose one saved sample or one numeric input.")
        if self.noise_seed is not None and (self.iq is None or self.snr is None):
            raise ValueError("A noise seed requires numeric simulation input and nominal SNR.")
        return self


class Prediction(BaseModel):
    score:float
    threshold:float
    threshold_origin:str
    snr:float|None
    estimated_snr:float
    snr_bin:int|None
    snr_source:str
    decision:str
    classifier:str|None
    observed:list[list[float]]
    reconstruction:list[list[float]]|None
    bundle:str
    fingerprint:str
    input_version:str
    score_version:str
    score_definition:str
    milliseconds:float
    input_id:str
    run_id:str


def score_definition(result):
    if result.get("score_definition"):
        return result["score_definition"]
    if result["bundle"].startswith("cnn-"):
        return "1 − maximum known-class softmax confidence"
    return "Mean squared residual between normalized input and its reconstruction"


def prediction(committed,bundle,body,sample=None):
    started=time.perf_counter()
    normalized_body=sample["iq"] if sample else body.iq
    try:
        with detector(committed,bundle) as infer:
            result=infer(normalized_body,sample["snr"] if sample else body.snr)
    except DetectorUnavailable as exc:
        raise HTTPException(404,str(exc))
    except (ArtifactUnavailable,OSError):
        raise HTTPException(409,"The detector's committed artifacts could not be verified.")
    except ValueError as exc:
        raise HTTPException(422,str(exc))
    result.update(milliseconds=(time.perf_counter()-started)*1000,input_id=body.sample_id or "numeric-window",
                  run_id=body.run,score_definition=score_definition(result))
    if body.noise_seed is not None and result["snr_source"]=="nominal provided":
        result["snr_source"]="nominal simulation target"
    return result


@private.get("/models")
def models(workspace:str,role=Depends(member)):
    completed_runs=[r for r in list_runs(workspace,0,role) if r["kind"]=="experiment" and r["state"]=="succeeded"]
    return [dict(run=r["id"],bundle=bundle,manifest=r["manifest"],calibration=policy)
            for r in completed_runs for bundle,policy in evaluation(workspace,r["id"],role)["calibration"].items()]


class ActiveModel(BaseModel):
    run:str
    bundle:str


@private.post("/models/active")
def set_active_model(workspace:str,body:ActiveModel,role=Depends(editor)):
    payload=evaluation(workspace,body.run,role)
    if body.bundle not in payload["calibration"]:
        raise HTTPException(404,"Detector unavailable.")
    with engine.begin() as con:
        row=con.execute(preferences.update().where(preferences.c.workspace==workspace).values(detector=body.model_dump()))
        if not row.rowcount:
            con.execute(preferences.insert().values(workspace=workspace,detector=body.model_dump()))
    return {"status":"saved"}


@private.post("/models/{bundle}/infer",response_model=Prediction)
def handle_prediction(workspace:str,bundle:str,body:Inference,role=Depends(member)):
    committed=completed(workspace,body.run)
    sample=waveform(committed,body.sample_id)[0] if body.sample_id else None
    return prediction(committed,bundle,body,sample)


class BatchRequest(BaseModel):
    run:str=Field(min_length=1,max_length=32)
    sample_ids:list[Annotated[str,Field(min_length=1,max_length=100)]]=Field(min_length=1,max_length=BATCH_LIMIT)

    @model_validator(mode="after")
    def unique_samples(self):
        if len(set(self.sample_ids))!=len(self.sample_ids):
            raise ValueError("Batch sample IDs must be unique.")
        return self


@private.post("/models/{bundle}/batches",status_code=202,response_model=JobID)
def start_batch(workspace:str,bundle:str,body:BatchRequest,key:Annotated[str|None,Header(alias="Idempotency-Key",max_length=120)]=None,role=Depends(editor)):
    committed=completed(workspace,body.run)
    if bundle not in read_json(committed,"calibration.json"):
        raise HTTPException(404,"Detector unavailable in the frozen run.")
    available={row["id"] for row in read_json(committed,"samples.json")}
    if not set(body.sample_ids)<=available:
        raise HTTPException(404,"One or more samples are unavailable in the frozen run.")
    return queued(workspace,"batch",{"source":body.run,"bundle":bundle,"sample_ids":body.sample_ids},key)


class AnalysisBody(Inference):
    bundle:str=Field(min_length=1,max_length=40)
    override:float|None=Field(default=None,ge=0,le=10,allow_inf_nan=False)
    source_sample_id:str|None=Field(default=None,min_length=1,max_length=100)

    @model_validator(mode="after")
    def simulation_source(self):
        if self.source_sample_id is not None and self.noise_seed is None:
            raise ValueError("A simulation source requires numeric input and a noise seed.")
        return self


def numeric_sample(body,source=None,sample_rate=None):
    from math import log10

    reference=source["reference"] if source else None
    realized=None
    if reference is not None:
        signal=sum(x*x for channel in reference for x in channel)
        noise=sum((x-y)**2 for clean,received in zip(reference,body.iq) for x,y in zip(clean,received))
        if signal>0 and noise>0:
            realized=10*log10(signal/noise)
    return dict(id="numeric-window",label=source["label"] if source else "Unlabeled",
                group=source["group"] if source else None,snr=body.snr,realized=realized,
                noise_seed=body.noise_seed or 0,sample_rate=sample_rate if source else None,
                iq=body.iq,reference=reference)


@private.post("/analyses",status_code=201,response_model=JobID)
def save_analysis(workspace:str,body:AnalysisBody,role=Depends(editor)):
    id_=uuid4().hex
    committed=completed(workspace,body.run)
    manifest=committed["run"]
    sample=waveform(committed,body.sample_id)[0] if body.sample_id else None
    result=prediction(committed,body.bundle,body,sample)
    if sample is None:
        source=waveform(committed,body.source_sample_id)[0] if body.source_sample_id else None
        sample=numeric_sample(body,source,manifest["sample_rate"])
    else:
        sample={**sample,"sample_rate":manifest["sample_rate"]}
    data=dict(input=body.model_dump(exclude={"override"}),sample=sample,manifest=manifest,calibrated=result,override=body.override,
              exploration=None if body.override is None else dict(decision="suspected_unknown" if result["score"]>body.override else "accepted_known"))
    with engine.begin() as con:
        con.execute(analyses.insert().values(id=id_,workspace=workspace,run=body.run,data=data,created=now()))
    return {"id":id_}


@private.get("/analyses")
def list_analyses(workspace:str,role=Depends(member)):
    with engine.connect() as con:
        rows=con.execute(select(analyses.c.id,analyses.c.run,analyses.c.created,analyses.c.data)
                         .where(analyses.c.workspace==workspace).order_by(analyses.c.created.desc()).limit(50)).mappings()
        return [{"id":r["id"],"run":r["run"],"created":r["created"],"score":r["data"]["calibrated"]["score"],
                 "override":r["data"]["override"],"bundle":r["data"]["calibrated"]["bundle"],
                 "decision":(r["data"]["exploration"] or r["data"]["calibrated"])["decision"]} for r in rows]


@private.get("/analyses/{id_}")
def analysis_details(workspace:str,id_:str,role=Depends(member)):
    row=owned(analyses,workspace,id_)
    frozen=row["data"]
    if "manifest" not in frozen:
        committed=completed(workspace,row["run"])
        manifest=committed["run"]
        body=Inference.model_validate(frozen["input"])
        sample=waveform(committed,body.sample_id)[0] if body.sample_id else numeric_sample(body)
        frozen={**frozen,"manifest":manifest,"sample":{**sample,"sample_rate":manifest["sample_rate"] if body.sample_id else None}}
    result=frozen["calibrated"]
    return {"id":id_,"created":row["created"],**frozen,"calibrated":{**result,"score_definition":score_definition(result)}}


class ReportRequest(BaseModel):
    run:str=Field(min_length=1,max_length=32)


@private.post("/reports",status_code=202,response_model=JobID)
def report_job(workspace:str,body:ReportRequest,key:Annotated[str|None,Header(alias="Idempotency-Key",max_length=120)]=None,role=Depends(editor)):
    completed(workspace,body.run)
    return queued(workspace,"report",{"source":body.run},key)


def download(workspace,id_,kind,category,files):
    row=owned(runs,workspace,id_)
    mime={"csv":"text/csv","json":"application/json","pdf":"application/pdf"}
    if row["kind"]!=category or row["state"]!="succeeded" or kind not in files:
        raise HTTPException(404,"Artifact unavailable.")
    committed=row["manifest"]
    name=files[kind]
    try:
        with read_files(committed["scope"],(name,),committed["files"]) as path:
            return Response((path/name).read_bytes(),media_type=mime[kind],headers={"Content-Disposition":f'attachment; filename="spectralab-{id_[:8]}.{kind}"'})
    except (ValueError,OSError):
        raise HTTPException(409,"The committed artifact could not be verified.")


@private.get("/reports/{id_}/{kind}")
def report_download(workspace:str,id_:str,kind:str,role=Depends(member)):
    return download(workspace,id_,kind,"report",{"csv":"report.csv","json":"report.json","pdf":"report.pdf"})


@private.get("/batches/{id_}/{kind}")
def batch_download(workspace:str,id_:str,kind:str,role=Depends(member)):
    return download(workspace,id_,kind,"batch",{"csv":"predictions.csv","json":"predictions.json"})


app.include_router(api)
app.include_router(private)


@app.exception_handler(HTTPException)
async def error_response(request, exc):
    return JSONResponse({"error":{"status":exc.status_code,"message":exc.detail}},status_code=exc.status_code,headers=exc.headers)
