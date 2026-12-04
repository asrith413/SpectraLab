"""Package the frozen research evidence with hard links for byte-identical artifacts."""
import argparse
import hashlib
import json
import os
import shutil
import tarfile
import tempfile
from pathlib import Path

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument("study",type=Path)
parser.add_argument("exports",type=Path)
parser.add_argument("output",type=Path)
parser.add_argument("--log",type=Path,required=True)
parser.add_argument("--rehearsal",type=Path)
parser.add_argument("--rehearsal-exports",type=Path)
args=parser.parse_args()

with tempfile.TemporaryDirectory(prefix="spectralab-archive-") as temporary:
    release=Path(temporary)/"SpectraLab_Confirmation"
    seen={}
    def add(file,destination):
        destination.parent.mkdir(parents=True,exist_ok=True)
        with file.open("rb") as stream:
            signature=hashlib.file_digest(stream,"sha256").hexdigest()
        if signature in seen:
            os.link(seen[signature],destination)
        else:
            shutil.copy2(file,destination)
            seen[signature]=destination

    def tree(source,destination):
        for file in sorted(x for x in source.rglob("*") if x.is_file()):
            relative=file.relative_to(source)
            if not any(part.startswith(".") for part in relative.parts):
                add(file,release/destination/relative)

    tree(args.study,Path("frozen_study"))
    tree(args.exports,Path("report"))
    add(args.log,release/"training.log")
    tree(Path("docs/audit"),Path("historical_pilot_audit"))
    add(Path("docs/pilot-audit.md"),release/"historical_pilot_audit"/"pilot-audit.md")
    add(Path("docs/confirmation-study.md"),release/"README.md")
    if args.rehearsal and args.rehearsal_exports:
        rehearsal=release/"engineering_rehearsal"
        for file in ("protocol.json","freeze.json"):
            add(args.rehearsal/file,rehearsal/file)
        tree(args.rehearsal_exports,Path("engineering_rehearsal/report"))
        for directory in sorted((args.rehearsal/"runs").iterdir()):
            if directory.is_dir() and not directory.name.startswith("."):
                for file in ("manifest.json","scores.json","evaluation.json","calibration.json","splits.json"):
                    add(directory/file,rehearsal/"runs"/directory.name/file)
        (rehearsal/"README.txt").write_text("Superseded engineering rehearsal. QPSK received normalization canceled the inherited symbol gain analytically, but the symbol-map invariant failed. These outputs do not enter the final confirmation study. The freeze and run manifests identify the full retained local source artifacts.\n")
    with tarfile.open(args.output,"w:gz",compresslevel=6) as archive:
        archive.add(release,arcname=release.name)
