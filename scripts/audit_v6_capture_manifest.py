"""Validate capture/session provenance before any over-the-air benchmark scoring."""
import argparse
import re
from collections import Counter, defaultdict
from pathlib import Path

from packages.rf_core.core import sha, write_json
from scripts.v5_common import read_json

KNOWN = {"BPSK", "QPSK", "16QAM"}
SPLITS = {"fit", "calibration", "development", "evaluation"}


def independently_partition(records, key):
    found = {}
    for row in records:
        value = row.get(key)
        if not isinstance(value,str) or not value.strip():
            raise ValueError(f"Missing required provenance field {key}.")
        if found.setdefault(value,row["split"])!=row["split"]:
            raise ValueError(f"{key} crosses partitions: {value}")


def audit(manifest, root=None):
    sessions={s["session_id"]:s for s in manifest["sessions"]}
    captures={c["capture_id"]:c for c in manifest["captures"]}
    if (not sessions or not captures or len(sessions)!=len(manifest["sessions"])
            or len(captures)!=len(manifest["captures"])):
        raise ValueError("Missing or duplicate session/capture IDs.")
    for s in sessions.values():
        for key in ("session_id","acquired_utc","receiver_id","setup_id","collection_authorization_ref"):
            if not isinstance(s.get(key),str) or not s[key].strip():
                raise ValueError(f"Missing session field {key}.")
    for c in captures.values():
        if c["session_id"] not in sessions or c["split"] not in SPLITS:
            raise ValueError("Unknown session or split.")
        if (not isinstance(c.get("label"),str) or not c["label"] or
                not isinstance(c.get("sample_rate_hz"),int) or c["sample_rate_hz"]<=0 or
                not isinstance(c.get("samples"),int) or c["samples"]<128 or
                not re.fullmatch("[0-9a-f]{64}",c.get("iq_sha256",""))):
            raise ValueError("Invalid capture label, dimensions or SHA-256.")
        if c["split"] in {"fit","calibration"} and c["label"] not in KNOWN:
            raise ValueError("Fit and calibration are known-only.")
        if root is not None:
            recording=(root/c["asset"]).resolve()
            if not recording.is_relative_to(root.resolve()) or sha(recording)!=c["iq_sha256"]:
                raise ValueError("Recording asset path or digest disagrees with manifest.")
    for field in ("session_id","source_waveform_id","iq_sha256"):
        independently_partition(captures.values(),field)
    windows=defaultdict(list)
    for row in manifest["windows"]:
        capture=row["capture_id"]
        start,length=row["start_sample"],row["sample_count"]
        if (capture not in captures or type(start) is not int or
                length!=128 or start<0 or start+length>captures[capture]["samples"]):
            raise ValueError("Window falls outside its source recording or has wrong length.")
        windows[capture].append((start,start+length))
    if set(windows)!=set(captures):
        raise ValueError("Every capture must include its window-index map.")
    for items in windows.values():
        items.sort()
        if any(a[1]>b[0] for a,b in zip(items,items[1:])):
            raise ValueError("Window indices overlap within a capture.")
    # A digest replicated in one split still represents the same I/Q, so reject it.
    if len({c["iq_sha256"] for c in captures.values()})!=len(captures):
        raise ValueError("Recording bytes are duplicated.")
    coverage={}
    for split in sorted(SPLITS):
        members=[c for c in captures.values() if c["split"]==split]
        counts=Counter(c["label"] for c in members)
        if members and not KNOWN<=set(counts):
            raise ValueError("A populated split must include all known labels.")
        coverage[split]={"sessions":len({c["session_id"] for c in members}),"captures":len(members),
                         "windows":sum(len(windows[c["capture_id"]]) for c in members),
                         "captures_by_label":dict(sorted(counts.items()))}
    return {"structurally_valid":True,"asset_hashes_verified":root is not None,
            "coverage":coverage,"evaluation_has_64qam":"64QAM" in coverage["evaluation"]["captures_by_label"]}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--asset-root",type=Path)
    args=p.parse_args()
    evidence=audit(read_json(args.manifest),args.asset_root)
    write_json(args.output,{"manifest_sha256":sha(args.manifest),**evidence})


if __name__=="__main__":
    main()
