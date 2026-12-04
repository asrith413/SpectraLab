"""Start a disposable database and in-process dispatcher for browser workflow tests."""
import os
import tempfile
from pathlib import Path

import uvicorn
from alembic import command
from alembic.config import Config

with tempfile.TemporaryDirectory() as root:
    os.environ.update(SPECTRA_DEV_IDENTITY="1",SPECTRA_EXECUTOR="local",
                      SPECTRA_ORIGINS="http://127.0.0.1:4178",
                      SPECTRA_ARTIFACTS=root,
                      SPECTRA_DATABASE="sqlite:///"+str(Path(root)/"test.db"))
    command.upgrade(Config("alembic.ini"),"head")
    from services.api.db import engine, members, workspaces
    with engine.begin() as con:
        con.execute(workspaces.insert().values(id="research-lab",name="Test research lab"))
        con.execute(members.insert().values(workspace="research-lab",subject="local-researcher",role="owner"))
    uvicorn.run("services.api.app:app",host="127.0.0.1",port=8000,log_level="warning")
