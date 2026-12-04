"""Private, attempt-scoped artifact publication for files or S3."""
import json
import os
import tempfile
from contextlib import contextmanager
from pathlib import Path

from botocore.exceptions import BotoCoreError, ClientError

from packages.rf_core.core import sha

ROOT = Path(os.getenv("SPECTRA_ARTIFACTS","./artifacts")).resolve()
BUCKET = os.getenv("SPECTRA_S3_BUCKET")
if BUCKET:
    import boto3
    from botocore.config import Config
    client = boto3.client("s3",endpoint_url=os.getenv("SPECTRA_S3_ENDPOINT"),
                          config=Config(connect_timeout=4,read_timeout=15,retries={"max_attempts":2}))


class ArtifactUnavailable(ValueError):
    """A committed artifact is inaccessible or failed verification."""


def probe_storage():
    if BUCKET:
        client.head_bucket(Bucket=BUCKET)
    with staging():
        pass


def publish(scope, source, required):
    files = {p.name:sha(p) for p in source.iterdir() if p.is_file()}
    if not set(required) <= files.keys():
        raise ValueError("Publication is missing required artifact components.")
    if "manifest.json" in files:
        manifest = json.loads((source/"manifest.json").read_text())
        if not all(files.get(name) == digest for name, digest in manifest["files"].items()):
            raise ValueError("Publication does not match its scientific manifest.")
    marker = "publication.json"
    (source/marker).write_text(json.dumps({"version":1,"files":files},sort_keys=True),encoding="utf-8")
    files[marker] = sha(source/marker)
    if BUCKET:
        for name in files:
            with (source/name).open("rb") as stream:
                client.put_object(Bucket=BUCKET,Key=f"{scope}/{name}",Body=stream,
                                  IfNoneMatch="*",Metadata={"sha256":files[name]})
    else:
        dest = ROOT/scope
        dest.parent.mkdir(parents=True,exist_ok=True)
        source.rename(dest)
    return files


@contextmanager
def read_files(scope, names, checksums):
    if not all(name in checksums for name in names):
        raise ArtifactUnavailable("A required artifact is missing from the committed manifest.")
    if BUCKET:
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            try:
                for name in names:
                    client.download_file(BUCKET,f"{scope}/{name}",str(path/name))
            except (BotoCoreError,ClientError) as exc:
                raise ArtifactUnavailable("The committed artifact could not be retrieved.") from exc
            verify(path,names,checksums)
            yield path
    else:
        path = ROOT/scope
        verify(path,names,checksums)
        yield path


def verify(path,names,checksums):
    for name in names:
        if not (path/name).is_file() or sha(path/name) != checksums.get(name):
            raise ArtifactUnavailable("A required artifact is missing or failed its checksum.")


@contextmanager
def staging():
    ROOT.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="staging-",dir=ROOT) as temp:
        yield Path(temp)
