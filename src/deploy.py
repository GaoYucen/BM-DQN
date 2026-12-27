"""CPU inference with the full dueling Q-network. Does not import the simulator."""

import hashlib
import json
from pathlib import Path

from network import BMDQN, np, torch


def load_model(run, seed=11):
    """Load a validation-selected BM-DQN checkpoint from a completed run."""
    root = Path(run)
    tag = f"full_{int(seed)}"
    entry = json.loads((root / "locked.json").read_text())["models"][tag]
    path = root / tag / f"{int(entry['checkpoint'])}.pt"
    if hashlib.sha256(path.read_bytes()).hexdigest() != entry["sha"]:
        raise ValueError("Checkpoint hash mismatch")
    model = BMDQN()
    model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
    return model.double().eval()


def inputs(free, cpu, memory):
    """free[k] is the remaining pair (cores, GB) at NUMA k. Two adjacent NUMAs per server."""
    n = len(free) // 2
    if n not in (5, 10) or 2 * n != len(free) or cpu <= 0 or memory <= 0:
        raise ValueError("Expected 5 or 10 servers and a positive request")
    split = memory >= 16
    c, m = (cpu / 2, memory / 2) if split else (cpu, memory)
    f = np.zeros((20, 20), dtype=np.float32)
    g = np.zeros(43, dtype=np.float32)
    g[40:] = [cpu / 80, memory / 180, n / 10]
    for a, (lc, lm) in enumerate(free):
        g[a * 2 : a * 2 + 2] = [lc / 40, lm / 90]
        if split and a % 2:
            continue
        rc, rm = free[a ^ 1]
        u, v = lc - c, lm - m
        p, q = (rc - c, rm - m) if split else (rc, rm)
        if min(u, v, p, q) < 0:
            continue
        b, d = min(2 * lc, lm), min(2 * rc, rm)
        i, j = min(2 * u, v), min(2 * p, q)
        before, after = min(b, d), min(i, j)
        f[a] = [
            lc / 40,
            lm / 90,
            rc / 40,
            rm / 90,
            c / 40,
            m / 90,
            split,
            (a // 2) / n,
            (b + d) / 160,
            (b - d) / 80,
            (before - after) / (2 * c),
            (abs(2 * u - v) + abs(2 * p - q) - abs(2 * lc - lm) - abs(2 * rc - rm))
            / (2 * c),
            before // 8 - after // 8,
            before // 64 - after // 64,
            (i % 4 + j % 4 - b % 4 - d % 4) / 4,
            int(u == 0 or v == 0) + int(split and (p == 0 or q == 0)),
            (min(u, v // 4) + min(p, q // 4) - min(lc, lm // 4) - min(rc, rm // 4)) / c,
            (abs(9 * (lc - rc) + 4 * (lm - rm)) - abs(9 * (u - p) + 4 * (v - q)))
            / (9 * c + 4 * m),
            min(u, p) / 40,
            min(v, q) / 90,
        ]
    return f, g


@torch.inference_mode()
def choose(net, free, cpu, memory):
    f, g = inputs(free, cpu, memory)
    if not f[:, 0].any():
        return -1
    values = net(torch.from_numpy(f[None]).double(), torch.from_numpy(g[None]).double())
    for k in torch.argsort(values[0], descending=True, stable=True).tolist():
        if f[k, 0] > 0:
            return k
    raise AssertionError("no valid action")
