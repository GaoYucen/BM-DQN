import hashlib
import json
import os
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent

DATA = Path(os.environ.get("BMDQN_DATA", HERE.parent / "data/Huawei-East-1.csv"))
CANONICAL = "1399233c7fa167aeac6f8bff2b14e7761f573f66ae1e99718be17316175420cb"


def canonical(raw):
    normalized = raw.replace(bytes([13, 10]), bytes([10]))
    if hashlib.sha256(normalized).hexdigest() != CANONICAL:
        raise ValueError(
            "Trace differs from the pinned Huawei-East-1 file. See DATA.md."
        )
    return normalized


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read():
    import io

    buf = io.BytesIO(canonical(DATA.read_bytes()))
    arr = np.loadtxt(buf, delimiter=",", skiprows=1)
    assert np.all(np.diff(arr[:, 3]) >= 0)
    raw = np.ascontiguousarray(arr[:, [0, 1, 2, 4]], dtype=np.int32)
    creates = raw[raw[:, 3] == 0]
    assert len(creates) == len(np.unique(creates[:, 0]))
    return raw, arr[:, 3]


CFG = json.loads((HERE / "design.json").read_text())


def scenario(raw, part, kind):
    a, b = CFG["splits"][part]
    segment = raw[a:b].copy()
    if kind != "raw":
        if not kind.startswith("burst_"):
            raise ValueError(f"Unknown workload: {kind}")
        # Resize both creation and deletion events for each selected VM.
        created = segment[segment[:, 3] == 0, 0]
        p, width = map(int, kind.split("_")[-2:])
        vm = created[p:][np.arange(max(0, len(created) - p)) % p < width]
        segment[np.isin(segment[:, 0], vm), 1:3] = CFG["large"]
    assert np.array_equal(segment[:, [0, 3]], raw[a:b, [0, 3]])
    return segment


def starts(part):
    a, b = CFG["splits"][part]
    return np.arange(0, b - a - CFG["horizon"] + 1, CFG["stride"], dtype="i")
