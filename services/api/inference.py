"""Read immutable, checksum-verified inputs and run the common detector."""

import json
from contextlib import contextmanager

import numpy as np

from packages.rf_core import core
from .storage import read_files


class SampleUnavailable(ValueError):
    pass


class DetectorUnavailable(ValueError):
    pass


def waveform(committed, *, selected=None, offset=0, limit=60):
    names = ("samples.json", "dataset.npz")
    with read_files(committed["scope"], names, committed["files"]) as path:
        rows = json.loads((path / "samples.json").read_text())
        if selected is None:
            indices = range(offset, min(offset + limit, len(rows)))
        else:
            index = {row["id"]: i for i, row in enumerate(rows)}
            try:
                indices = [index[sample_id] for sample_id in selected]
            except KeyError as exc:
                raise SampleUnavailable("Sample unavailable in the frozen run.") from exc
        with np.load(path / "dataset.npz", allow_pickle=False) as data:
            iq, reference = data["iq"], data.get("reference_iq")
            return [{**rows[i], "iq": iq[i].tolist(),
                     "reference": reference[i].tolist() if reference is not None else None} for i in indices]


@contextmanager
def detector(committed, bundle):
    scope, checksums = committed["scope"], committed["files"]
    with read_files(scope, ("calibration.json",), checksums) as path:
        calibration = json.loads((path / "calibration.json").read_text())
    if bundle not in calibration:
        raise DetectorUnavailable("Detector unavailable in the frozen run.")
    with read_files(scope, core.detector_files(bundle), checksums) as path:
        yield lambda iq, snr: core.infer(path, bundle, iq, snr)
