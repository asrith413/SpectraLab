import io
import zipfile
from pathlib import Path

import numpy as np
from pydantic import BaseModel, Field, model_validator

from packages.rf_core.core import CLASSES, PARTITIONS, normalize, sha, write_json

MAX_BYTES = 32*1024*1024
MAX_WINDOWS = 10000


class Row(BaseModel):
    id: str = Field(min_length=1,max_length=100)
    label: str = Field(default="Unlabeled",max_length=30)
    group: str | None = Field(default=None,max_length=100)
    split: str | None = None
    snr: int | None = Field(default=None,ge=-100,le=100)
    realized: float | None = Field(default=None,allow_inf_nan=False)

    @model_validator(mode="after")
    def metadata(self):
        if self.split is not None and self.split not in PARTITIONS:
            raise ValueError("Invalid partition name.")
        return self


class UploadManifest(BaseModel):
    sample_rate: int | None = Field(default=None,gt=0,le=100_000_000)
    snr_origin: str = "unavailable"
    classes: dict[int,str] = Field(default_factory=dict)
    samples: list[Row] = Field(default_factory=list,max_length=MAX_WINDOWS)


def vetted_npy(data,key):
    version = np.lib.format.read_magic(data)
    reader = { (1,0):np.lib.format.read_array_header_1_0, (2,0):np.lib.format.read_array_header_2_0 }.get(version)
    if not reader:
        raise ValueError("Only standard NPY header versions 1 and 2 are supported.")
    shape, _, dtype = reader(data)
    if dtype.kind not in "fiu" or dtype.itemsize>8 or not shape or not 0 < shape[0] <= MAX_WINDOWS:
        raise ValueError("Only bounded, fixed-size numeric arrays are supported.")
    if key == "class_ids":
        if len(shape)!=1 or dtype.kind not in "iu":
            raise ValueError("class_ids must be a one-dimensional integer array.")
    elif len(shape)!=3 or shape[1:]!=(2,128):
        raise ValueError("I/Q arrays must have shape [N, 2, 128].")
    raw = data.read()
    if len(raw) != int(np.prod(shape))*dtype.itemsize:
        raise ValueError("Array length does not match its declared shape.")
    data.seek(0)
    return np.load(data,allow_pickle=False)


def import_data(raw, name, manifest, dest):
    if not raw or len(raw)>MAX_BYTES:
        raise ValueError("Dataset must be between 1 byte and 32 MiB.")
    if name.lower().endswith(".npy"):
        arrays = {"iq":vetted_npy(io.BytesIO(raw),"iq")}
    elif name.lower().endswith(".npz"):
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            entries = z.infolist()
            allowed = {"iq.npy","reference_iq.npy","class_ids.npy"}
            names = [x.filename for x in entries]
            if "iq.npy" not in names or len(set(names))!=len(names) or not set(names)<=allowed or sum(x.file_size for x in entries)>MAX_BYTES:
                raise ValueError("Invalid NPZ entries or decompressed size.")
            arrays = {n[:-4]:vetted_npy(io.BytesIO(z.read(n)),n[:-4]) for n in names}
    else:
        raise ValueError("Only numeric NPY and NPZ files are supported.")
    iq = arrays["iq"].astype(np.float32)
    ref = arrays.get("reference_iq")
    if ref is not None:
        ref = ref.astype(np.float32)
        if ref.shape!=iq.shape or not np.isfinite(ref).all():
            raise ValueError("Reference windows must be finite and match the received shape.")
    normalize(iq,ref)
    if np.max(np.abs(iq))>1e7 or (ref is not None and np.max(np.abs(ref))>1e7):
        raise ValueError("Amplitude exceeds the numeric input limit.")
    rows = [r.model_dump() for r in manifest.samples] or [Row(id=f"import-{i+1}").model_dump() for i in range(len(iq))]
    if len(rows)!=len(iq) or len({r["id"] for r in rows})!=len(rows):
        raise ValueError("Supply one unique sample ID per window.")
    if "class_ids" in arrays:
        ids = arrays["class_ids"]
        if len(ids)!=len(rows) or any(int(i) not in manifest.classes for i in ids):
            raise ValueError("Each class ID needs a manifest class mapping.")
        for r,i in zip(rows,ids):
            value=manifest.classes[int(i)]
            if r["label"] not in ("Unlabeled",value):
                raise ValueError("Sample labels conflict with the class ID array.")
            r["label"]=value
    groups = {}
    for row in rows:
        group=row["group"]
        if group and groups.setdefault(group,row["split"])!=row["split"]:
            raise ValueError("Source groups overlap partitions.")
        row["noise_seed"] = 0
    dest.mkdir()
    np.savez(dest/"dataset.npz",**{"iq":iq,**({"reference_iq":ref} if ref is not None else {})})
    write_json(dest/"samples.json",rows)
    return dict(shape=list(iq.shape),dtype="float32",checksum=sha(dest/"dataset.npz"),
                classes=sorted({r["label"] for r in rows}),snrs=sorted({r["snr"] for r in rows if r["snr"] is not None}),
                partitions={s:sum(r["split"]==s for r in rows) for s in PARTITIONS},
                grouping=all(r["group"] for r in rows),reference=ref is not None,
                sample_rate=manifest.sample_rate,snr_origin=manifest.snr_origin,
                validation="Numeric shape, finiteness, power, and group assignment checked")
