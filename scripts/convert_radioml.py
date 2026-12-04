"""Convert a locally trusted RadioML 2016.10A pickle opened by its custodian."""
import argparse
import json
import pickle
from pathlib import Path

import numpy as np

parser=argparse.ArgumentParser()
parser.add_argument("trusted_pickle",type=Path)
parser.add_argument("output",type=Path)
parser.add_argument("--trust-local-pickle",action="store_true",required=True,
                    help="Open only when you have verified the source of this local historical benchmark file.")
parser.add_argument("--per-cell",type=int,default=25)
args=parser.parse_args()
if args.per_cell < 1 or args.per_cell > 25:
    parser.error("Use 1 to 25 windows per modulation/SNR cell.")
with args.trusted_pickle.open("rb") as stream:
    data=pickle.load(stream,encoding="latin1")
arrays, rows, ids = [], [], []
mapping = {}
for (label,snr), capture in sorted(data.items()):
    label=label.decode("ascii") if isinstance(label,bytes) else str(label)
    number=mapping.setdefault(label,len(mapping))
    numeric=np.asarray(capture)
    if numeric.ndim!=3 or numeric.shape[1:]!=(2,128) or numeric.dtype.kind not in "fiu":
        raise ValueError("Invalid RadioML array shape or dtype.")
    for i,iq in enumerate(numeric[:args.per_cell]):
        if len(rows)>=10000:
            raise ValueError("Converted windows exceed the import limit.")
        arrays.append(iq.astype(np.float32))
        rows.append(dict(id=f"{label}:{snr}:{i}",label=label,snr=int(snr)))
        ids.append(number)
np.savez(args.output,iq=np.stack(arrays),class_ids=np.array(ids,dtype=np.int32))
args.output.with_suffix(".json").write_text(json.dumps(
    dict(snr_origin="RadioML nominal label",classes={v:k for k,v in mapping.items()},samples=rows),indent=2))
