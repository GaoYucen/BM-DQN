import ctypes as ct

import numpy as np

from traces import CFG, HERE

P = ct.c_void_p
lib = ct.CDLL(str(HERE / "cluster.so"))
lib.roll.argtypes = [
    P,
    ct.c_int,
    P,
    ct.c_int,
    ct.c_int,
    ct.c_int,
    ct.c_int,
    ct.c_uint,
    P,
    P,
    P,
    P,
    P,
]
lib.roll.restype = None


def play(seg, idx, n, policy, record=False, *, seed=11, retry=False):
    idx = np.ascontiguousarray(idx, dtype="i")
    assert (
        idx.ndim == 1 and 0 <= idx.min() and idx.max() < len(seg) and n in CFG["sizes"]
    )
    assert seg.dtype == np.int32 and seg.flags.c_contiguous and seg.shape[1] == 4
    mode = policy if isinstance(policy, int) else (6 if retry else 1)
    assert mode in (0, 1, 2, 3, 4, 5, 6) and not (
        isinstance(policy, int) and mode in (1, 6)
    )
    if mode in (1, 6):
        w = np.ascontiguousarray(policy, dtype="d")
        assert w.shape == (372,) and np.isfinite(w).all()
    h = CFG["horizon"]
    r = np.zeros((len(idx), 6), dtype="i")
    if record:
        assert len(idx) == 1
        acts = np.empty(h, dtype="i")
        feat = np.zeros((h, 20, 20), dtype="f")
        state = np.zeros((h, 43), dtype="f")
    lib.roll(
        seg.ctypes.data,
        len(seg),
        idx.ctypes.data,
        len(idx),
        n,
        h,
        mode,
        seed,
        w.ctypes.data if mode in (1, 6) else None,
        r.ctypes.data,
        *([x.ctypes.data for x in (acts, feat, state)] if record else [None] * 3),
    )
    if record:
        k = r[0, 0]
        return r[0], acts[:k], feat[:k], state[:k]
    return r
