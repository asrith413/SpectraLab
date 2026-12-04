import argparse

from sqlalchemy import select

from .db import engine, members, workspaces

parser=argparse.ArgumentParser()
parser.add_argument("--subject",default="local-researcher")
parser.add_argument("--workspace",default="research-lab")
parser.add_argument("--name",default="RF research lab")
args=parser.parse_args()
if not args.workspace.replace("-","").isalnum() or len(args.workspace)>60:
    parser.error("Use up to 60 letters, numbers, and hyphens for a workspace ID.")
with engine.begin() as con:
    if not con.execute(select(workspaces.c.id).where(workspaces.c.id==args.workspace)).scalar_one_or_none():
        con.execute(workspaces.insert().values(id=args.workspace,name=args.name))
    if not con.execute(select(members.c.role).where(members.c.workspace==args.workspace,members.c.subject==args.subject)).scalar_one_or_none():
        con.execute(members.insert().values(workspace=args.workspace,subject=args.subject,role="owner"))
