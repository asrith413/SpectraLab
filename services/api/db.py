import os
from datetime import datetime, timezone

from sqlalchemy import JSON, Boolean, Column, DateTime, ForeignKey, Integer, String, Table, UniqueConstraint, MetaData, create_engine

meta = MetaData()
engine = create_engine(os.getenv("SPECTRA_DATABASE", "sqlite:///./artifacts/workspace.db"), pool_pre_ping=True)
workspaces = Table("workspaces",meta,Column("id",String(60),primary_key=True),Column("name",String(120),nullable=False))
members = Table("memberships",meta,Column("workspace",ForeignKey("workspaces.id"),primary_key=True),Column("subject",String(120),primary_key=True),Column("role",String(12),nullable=False))
runs = Table("runs",meta,Column("id",String(32),primary_key=True),Column("workspace",ForeignKey("workspaces.id"),nullable=False,index=True),
             Column("kind",String(12),nullable=False),Column("state",String(20),nullable=False),Column("config",JSON,nullable=False),
             Column("created",DateTime(timezone=True),nullable=False),Column("started",DateTime(timezone=True)),Column("finished",DateTime(timezone=True)),
             Column("lease",DateTime(timezone=True)),Column("attempt",String(32)),Column("manifest",JSON),Column("failure",String(500)),
             Column("idempotency",String(120),nullable=False),UniqueConstraint("workspace","idempotency"))
events = Table("run_events",meta,Column("id",Integer,primary_key=True,autoincrement=True),Column("run",ForeignKey("runs.id"),index=True,nullable=False),
               Column("at",DateTime(timezone=True),nullable=False),Column("stage",String(80),nullable=False),Column("payload",JSON,nullable=False))
attempts = Table("attempts",meta,Column("id",String(32),primary_key=True),Column("run",ForeignKey("runs.id"),nullable=False),
                 Column("started",DateTime(timezone=True),nullable=False),Column("finished",DateTime(timezone=True)),Column("outcome",String(20)))
outbox = Table("outbox",meta,Column("run",ForeignKey("runs.id"),primary_key=True),Column("sent",DateTime(timezone=True)))
datasets = Table("datasets",meta,Column("id",String(32),primary_key=True),Column("workspace",ForeignKey("workspaces.id"),nullable=False,index=True),
                 Column("name",String(120),nullable=False),Column("metadata",JSON),Column("ready",Boolean,nullable=False,default=False),Column("created",DateTime(timezone=True),nullable=False))
analyses = Table("analyses",meta,Column("id",String(32),primary_key=True),Column("workspace",ForeignKey("workspaces.id"),nullable=False,index=True),
                 Column("run",ForeignKey("runs.id"),nullable=False),Column("data",JSON,nullable=False),Column("created",DateTime(timezone=True),nullable=False))
preferences = Table("workspace_preferences",meta,Column("workspace",ForeignKey("workspaces.id"),primary_key=True),Column("detector",JSON))

def now():
    return datetime.now(timezone.utc)

def event(con, run, stage, **payload):
    con.execute(events.insert().values(run=run,at=now(),stage=stage,payload=payload))
