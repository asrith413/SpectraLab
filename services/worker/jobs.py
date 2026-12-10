import csv
import json
import logging
import os
import time
from datetime import timedelta
from uuid import uuid4

import numpy as np
from celery import Celery
from sqlalchemy import func, or_, select

from packages.rf_core.core import Config, train_run
from services.api.db import attempts, datasets, engine, event, now, outbox, runs
from services.api.inference import detector, waveform
from services.api.reports import reports
from services.api.storage import publish, read_files, staging

log = logging.getLogger(__name__)
LOCAL = os.getenv("SPECTRA_EXECUTOR","celery")=="local"
celery = Celery("spectralab",broker=os.getenv("SPECTRA_REDIS","redis://localhost:6379/0"))
celery.conf.update(task_acks_late=True,task_reject_on_worker_lost=True,worker_prefetch_multiplier=1,
                   task_time_limit=1200,broker_transport_options={"visibility_timeout":1800},broker_connection_timeout=3,
                   task_default_queue="cpu",broker_connection_retry_on_startup=True)
LEASE = 90
TERMINAL = ("succeeded","failed","cancelled")
MAX_ATTEMPTS = 2
TRAIN_ARTIFACTS = ("manifest.json","dataset.npz","samples.json","evaluation.json","calibration.json","scores.json",
                   "AE.pt","DAE.pt","classifier.pt","snr.pt")
REPORT_ARTIFACTS = ("report.json","report.csv","report.pdf")
BATCH_ARTIFACTS = ("predictions.json","predictions.csv")


def run_lookup(con, id_):
    return con.execute(select(runs).where(runs.c.id==id_)).mappings().one_or_none()


def csv_value(value):
    if isinstance(value,str) and value.lstrip().startswith(("=","+","-","@")):
        return "'"+value
    return value


def batch_predictions(work, committed, source_id, config, emit, stopped):
    samples = waveform(committed, selected=config["sample_ids"])
    bundle = config["bundle"]
    outputs = []
    work.mkdir()
    with detector(committed,bundle) as infer:
        emit("Predicting sample batch",0,len(samples))
        for index,sample in enumerate(samples,1):
            if stopped():
                raise InterruptedError("The worker lost its lease or cancellation was requested.")
            prediction = infer(sample["iq"],sample["snr"])
            values = {key:value for key,value in prediction.items() if key not in ("observed","reconstruction")}
            outputs.append({"sample_id":sample["id"],**values})
            emit("Predicting sample batch",index,len(samples))
    metadata = {"source_run":source_id,"bundle":bundle,"count":len(outputs),
                "fingerprint":committed["run"]["fingerprint"],"predictions":outputs}
    (work/"predictions.json").write_text(json.dumps(metadata,allow_nan=False),encoding="utf-8")
    fieldnames = ["source_run", *outputs[0]]
    with (work/"predictions.csv").open("w",encoding="utf-8",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows({"source_run":source_id,**{key:csv_value(value) for key,value in row.items()}} for row in outputs)
    return {key:value for key,value in metadata.items() if key!="predictions"}


def finish(con,id_,attempt,state,manifest=None,failure=None):
    expected = "cancelling" if state=="cancelled" else "running"
    authorized = [runs.c.id==id_,runs.c.attempt==attempt,runs.c.state==expected]
    if state=="succeeded":
        authorized.append(runs.c.lease>now())
    update = con.execute(runs.update().where(*authorized)
                         .values(state=state,finished=now(),lease=None,manifest=manifest,failure=failure))
    if update.rowcount:
        con.execute(attempts.update().where(attempts.c.id==attempt).values(finished=now(),outcome=state))
        event(con,id_,state,**({"message":failure} if failure else {}))
    return bool(update.rowcount)


@celery.task(name="spectralab.execute")
def execute(id_):
    attempt=uuid4().hex
    with engine.begin() as con:
        update=con.execute(runs.update().where(runs.c.id==id_,runs.c.state=="queued").values(
            state="running",attempt=attempt,started=now(),lease=now()+timedelta(seconds=LEASE)))
        if not update.rowcount:
            return
        run=run_lookup(con,id_)
        con.execute(attempts.insert().values(id=attempt,run=id_,started=now()))
        event(con,id_,"running",attempt=attempt)
    log.info("event=job_claimed run=%s attempt=%s kind=%s",id_,attempt,run["kind"])
    next_renew=0.0

    def stopped():
        nonlocal next_renew
        if time.monotonic()<next_renew:
            return False
        with engine.begin() as con:
            changed=con.execute(runs.update().where(runs.c.id==id_,runs.c.attempt==attempt,runs.c.state=="running",
                                                     runs.c.lease>now())
                                .values(lease=now()+timedelta(seconds=LEASE))).rowcount
            if changed:
                event(con,id_,"heartbeat")
        next_renew=time.monotonic()+2
        return not changed

    def emit(stage,epoch=0,epochs=0,validation=None):
        if stopped():
            raise InterruptedError("The worker lost its lease or cancellation was requested.")
        with engine.begin() as con:
            if con.execute(select(runs.c.id).where(runs.c.id==id_,runs.c.attempt==attempt,runs.c.state=="running")).scalar_one_or_none():
                event(con,id_,stage,epoch=epoch,epochs=epochs,validation=validation)

    try:
        with staging() as temp:
            scope=f"runs/{run['workspace']}/{id_}/{attempt}"
            if run["kind"]=="experiment":
                cfg=Config(**run["config"])
                dataset=None
                sampling=None
                if cfg.dataset_id!="generate":
                    with engine.connect() as con:
                        record=con.execute(select(datasets).where(datasets.c.id==cfg.dataset_id,datasets.c.workspace==run["workspace"],datasets.c.ready)).mappings().one()
                    m=record["metadata"]
                    sampling=(m["sample_rate"],m["snr_origin"])
                    with read_files(m["scope"],("dataset.npz","samples.json"),m["files"]) as path:
                        with np.load(path/"dataset.npz",allow_pickle=False) as npz:
                            dataset=npz["iq"],npz.get("reference_iq"),json.loads((path/"samples.json").read_text())
                work=temp/id_
                run_manifest=train_run(work,cfg,emit=emit,cancelled=stopped,dataset=dataset, sampling=sampling)
                public=dict(run=run_manifest,scope=scope)
                required=(*TRAIN_ARTIFACTS, "training.json")
                required += tuple(name for name in ("embedding.json", "signal-quality.json")
                                  if name in run_manifest["files"])
            elif run["kind"]=="report":
                emit("Rendering report")
                with engine.connect() as con:
                    source=run_lookup(con,run["config"]["source"])
                committed=source["manifest"]
                work=temp/"report"
                with read_files(committed["scope"],("manifest.json","evaluation.json","calibration.json"),committed["files"]) as path:
                    reports(path,work)
                public=dict(source=source["id"],scope=scope)
                required=REPORT_ARTIFACTS
            elif run["kind"]=="batch":
                with engine.connect() as con:
                    source=run_lookup(con,run["config"]["source"])
                work=temp/"batch"
                summary=batch_predictions(work,source["manifest"],source["id"],run["config"],emit,stopped)
                public=dict(run=summary,scope=scope)
                required=BATCH_ARTIFACTS
            else:
                raise ValueError("The submitted job type is unavailable.")
            next_renew=0
            emit("Publishing artifacts")
            public["files"]=publish(scope,work,required)
            next_renew=0
            if stopped():
                raise InterruptedError("The job no longer owns its attempt.")
        with engine.begin() as con:
            if finish(con,id_,attempt,"succeeded",manifest=public):
                log.info("event=job_succeeded run=%s attempt=%s kind=%s",id_,attempt,run["kind"])
            else:
                if not finish(con,id_,attempt,"cancelled"):
                    finish(con,id_,attempt,"failed",failure="Worker lease expired before results were committed.")
    except Exception as exc:
        log.exception("Job %s attempt %s ended without publishing",id_,attempt)
        with engine.begin() as con:
            if not finish(con,id_,attempt,"cancelled"):
                message = str(exc)[:450] if isinstance(exc,(ValueError,InterruptedError)) else "The worker failed while processing this job. Inspect its server logs."
                finish(con,id_,attempt,"failed",failure=message)


def recover():
    with engine.begin() as con:
        cutoff = now()
        expired=con.execute(select(runs.c.id,runs.c.attempt,runs.c.state).where(
            runs.c.state.in_(("running","cancelling")),runs.c.lease<=cutoff).with_for_update(skip_locked=True)).all()
        for id_,attempt,state in expired:
            recorded=con.execute(select(attempts.c.id).where(attempts.c.id==attempt)).scalar_one_or_none()
            count=con.execute(select(func.count()).select_from(attempts).where(attempts.c.run==id_)).scalar_one()
            if state=="running" and recorded and count<MAX_ATTEMPTS:
                changed=con.execute(runs.update().where(runs.c.id==id_,runs.c.attempt==attempt,runs.c.state=="running",
                                                        runs.c.lease<=cutoff).values(state="queued",attempt=None,
                                                        lease=None,started=None,manifest=None,failure=None)).rowcount
                if changed:
                    con.execute(attempts.update().where(attempts.c.id==attempt).values(finished=now(),outcome="worker_lost"))
                    con.execute(outbox.update().where(outbox.c.run==id_).values(sent=None))
                    event(con,id_,"queued",reason="worker_lost_retry",attempt=attempt)
                    continue
            finish(con,id_,attempt,"cancelled" if state=="cancelling" else "failed",
                   failure=None if state=="cancelling" else "Worker lease expired before an artifact could be committed.")


def dispatch_once():
    recover()
    with engine.connect() as con:
        ids=con.execute(select(outbox.c.run).join(runs,runs.c.id==outbox.c.run).where(
            runs.c.state=="queued",or_(outbox.c.sent.is_(None),outbox.c.sent<now()-timedelta(seconds=20))).limit(20)).scalars().all()
    for id_ in ids:
        if LOCAL:
            execute(id_)
        else:
            execute.apply_async(args=[id_],retry=False,expires=1200)
        with engine.begin() as con:
            con.execute(outbox.update().where(outbox.c.run==id_).values(sent=now()))


def dispatch_forever(stop=lambda:False):
    while not stop():
        try:
            dispatch_once()
        except Exception:
            log.exception("Dispatch unavailable; durable jobs remain queued.")
        for _ in range(10):
            if stop():
                return
            time.sleep(.2)


if __name__=="__main__":
    logging.basicConfig(level=logging.INFO,format="%(asctime)s %(levelname)s %(message)s")
    dispatch_forever()
