"""Convert the checksum-pinned Zenodo RadioML archive into the V3 numeric input contract."""

import argparse
import hashlib
import pickle
import tarfile
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from numpy._core.multiarray import _reconstruct

from packages.rf_core.core import sha, write_json
from packages.rf_core.research_data import CLASSES, HOLDOUT, SNRS
from packages.rf_core.study import digest

ARCHIVE_MD5 = "ffedb2c24e33b826d3d0df4aa8f32c1b"
ARCHIVE_BYTES = 212669459
MEMBER = "RML2016.10a_dict_optimized.pkl"
MEMBER_BYTES = 225292173
ALIAS = {"BPSK": "BPSK", "QPSK": "QPSK", "16QAM": "QAM16", "64QAM": "QAM64", "4PAM": "PAM4"}
BLOCKS = {"train": (0, 128), "validation": (256, 288), "calibration": (512, 544), "test": (768, 816)}
GROUP_SIZE = 16
LICENSE = "CC BY-NC-SA 4.0 (https://creativecommons.org/licenses/by-nc-sa/4.0/)"
SOURCE = "DeepSig RadioML 2016.10A, Zenodo curated archive https://doi.org/10.5281/zenodo.18397070"


class WaveformReader(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) == ("numpy.core.multiarray", "_reconstruct"):
            return _reconstruct
        if (module, name) == ("numpy", "ndarray"):
            return np.ndarray
        if (module, name) == ("numpy", "dtype"):
            return np.dtype
        raise pickle.UnpicklingError(f"Unexpected RadioML global {module}.{name}.")


def read_archive(path):
    if path.stat().st_size != ARCHIVE_BYTES:
        raise ValueError("The RadioML archive size differs from the Zenodo record.")
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "md5", _usedforsecurity=False).hexdigest() != ARCHIVE_MD5:
            raise ValueError("The RadioML archive differs from the checksum published by Zenodo.")
    with tarfile.open(path, "r:bz2") as archive:
        member = archive.next()
        if not member or not member.isfile() or member.name != MEMBER or member.size != MEMBER_BYTES:
            raise ValueError("Unexpected RadioML archive member.")
        stream = archive.extractfile(member)
        with stream:
            # The source is a checksum-pinned legacy pickle. Allow only the observed NumPy constructors.
            return WaveformReader(BytesIO(stream.read(MEMBER_BYTES))).load()


def prepare(archive, output):
    if output.exists():
        raise ValueError("Choose a fresh dataset directory.")
    table = read_archive(archive)
    if type(table) is not dict or len(table) != 220:
        raise ValueError("Expected 220 modulation/SNR arrays from the RadioML archive.")
    seen = set()
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as name:
        stage = Path(name)/"dataset"
        stage.mkdir()
        for filename, splits in (("development", ("train", "validation", "calibration")), ("test", ("test",))):
            iq, rows = [], []
            labels = (*CLASSES, *HOLDOUT.split("+")) if filename == "test" else CLASSES
            for split in splits:
                for label in labels:
                    for snr in SNRS:
                        array = table[(ALIAS[label], snr)]
                        if type(array) is not np.ndarray or array.shape != (1000, 2, 128) or array.dtype != np.float32:
                            raise ValueError("Unexpected RadioML I/Q array.")
                        start, end = BLOCKS[split]
                        for index in range(start, end):
                            sample = array[index]
                            checksum = hashlib.sha256(sample.tobytes()).digest()
                            if checksum in seen:
                                raise ValueError("Exact repeated I/Q detected in selected partitions.")
                            seen.add(checksum)
                            if not np.isfinite(sample).all():
                                raise ValueError("RadioML contains non-finite I/Q.")
                            iq.append(sample)
                            group = f"rml2016a:{label}:{snr}:block{index//GROUP_SIZE}"
                            rows.append({"id": f"rml2016a:{label}:{snr}:{index}", "label": label, "group": group,
                                         "split": split, "snr": snr})
            np.savez(stage/f"{filename}.npz", iq=np.stack(iq))
            write_json(stage/f"{filename}.json", rows)
        parts = ("development.npz", "development.json", "test.npz", "test.json")
        write_json(stage/"dataset-manifest.json", {
            "source": SOURCE, "license": LICENSE,
            "grouping": "Surrogate contiguous archive-index blocks within modulation/SNR, with discarded gaps. Physical source and cross-SNR IDs are unavailable.",
            "archive_sha256": sha(archive), "archive_md5": ARCHIVE_MD5, "prep_sha256": sha(Path(__file__)),
            "partition_index_ranges": BLOCKS, "surrogate_group_size": GROUP_SIZE, "snr_db": SNRS,
            "known": CLASSES, "holdout": HOLDOUT, "files": digest(stage, parts),
        })
        stage.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    prepare(args.archive, args.output)
