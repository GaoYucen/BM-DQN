import copy
import json
import sys
from pathlib import Path

import numpy as np
from torch.nn import functional as F

from env import play
from network import BMDQN, reward, torch
from traces import CFG, HERE, read, scenario, sha, starts

GAMMA = 0.95
CAP = 50000
BATCH = 96


def pack(x, g, a, r, k):
    n = len(a)
    y = np.arange(n) + k
    returns = np.convolve(r, GAMMA ** np.arange(k)[::-1], "full")[k - 1 :]
    return (
        x,
        g,
        a.astype("int64"),
        returns.astype("f"),
        np.minimum(y, n - 1),
        ((y < n) * GAMMA**k).astype("f"),
    )


class Buffer:
    def __init__(self):
        self.pos = self.size = 0
        self.arrays = []

    def add(self, x, g, a, r, k):
        parts = list(pack(x, g, a, r, k))
        # Store explicit bootstrap states, so ring wrap cannot invalidate a transition.
        j = parts[4]
        parts[4:5] = [x[j], g[j]]
        if not self.arrays:
            self.arrays = [np.empty((CAP, *p.shape[1:]), p.dtype) for p in parts]
        idx = (np.arange(len(a)) + self.pos) % CAP
        for arr, v in zip(self.arrays, parts):
            arr[idx] = v
        self.pos = (self.pos + len(a)) % CAP
        self.size = min(self.size + len(a), CAP)

    def sample(self, rng):
        idx = rng.integers(0, self.size, size=BATCH)
        return [torch.from_numpy(v[idx]) for v in self.arrays]


def step(batch, net, target, opt):
    x, g, a, r, x2, g2, discount = batch
    net.reset_noise()
    target.reset_noise()
    with torch.no_grad():
        action = net(x2, g2).argmax(1, keepdim=True)
        bootstrap = target(x2, g2).gather(1, action).squeeze(-1)
        y = r + discount * bootstrap
    q = net(x, g).gather(1, a[:, None]).squeeze(1)
    loss = F.smooth_l1_loss(q, y)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0, error_if_nonfinite=True)
    opt.step()
    return float(loss.detach())


def development(out, seed, kind="full", k=5, episodes=192, updates=12):
    out.mkdir(exist_ok=False, parents=True)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    raw, _ = read()
    choice = CFG["benchmark"]
    tasks = [
        (choice["kind"], choice["n"]),
        ("raw", 5),
        (choice["kind"], choice["n"]),
        ("raw", 10),
    ]
    train = [scenario(raw, "train", name) for name, _ in tasks]
    valid = scenario(raw, "validation", choice["kind"])
    vi = starts("validation")
    ref = play(valid, vi, choice["n"], 0)[:, 0].mean()
    schedule = np.random.default_rng(seed).choice(starts("train"), size=episodes)
    retry = kind == "no_mask"
    (out / "config.json").write_text(
        json.dumps(
            {
                "seed": seed,
                "kind": kind,
                "k": k,
                "episodes": episodes,
                "updates": updates,
                "validation_baseline": float(ref),
                "scenario": choice,
                "train_hash": sha(HERE / "train.py"),
                "design_hash": sha(HERE / "design.json"),
                "net_hash": sha(HERE / "network.py"),
                "sim_hash": sha(HERE / "cluster.cpp"),
                "trace_hash": sha(HERE / "traces.py"),
            },
            indent=2,
        )
    )
    model = BMDQN(unmasked=retry)
    target = copy.deepcopy(model).requires_grad_(False)
    opt = torch.optim.Adam(model.parameters(), lr=0.002)
    buf = Buffer()
    logs = []
    vals = []
    best = -np.inf

    def validate(ep):
        nonlocal best
        model.eval()
        w = model.export()
        metric = play(valid, vi, choice["n"], w, retry=retry)[:, 0].mean()
        gain = 100 * (metric / ref - 1)
        vals.append([ep, metric, gain])
        print(kind, seed, ep, round(metric, 4), round(gain, 4), flush=True)
        torch.save(model.state_dict(), out / f"{ep}.pt")
        if ep > 0 and gain.mean() > best:
            best = gain.mean()
        model.train()

    validate(0)
    steps = 0
    for ep in range(1, episodes + 1):
        j = (ep - 1) % len(tasks)
        name, n = tasks[j]
        t = int(schedule[ep - 1])
        model.reset_noise()
        _r, a, x, g = play(train[j], [t], n, model.export(), True, retry=retry)
        assert _r[4] > 0 and len(a)
        rew = reward(x, a, kind)
        buf.add(x, g, a, rew, k)
        losses = []
        for u in range(updates):
            if buf.size >= BATCH:
                losses.append(step(buf.sample(rng), model, target, opt))
                steps += 1
                if steps % 100 == 0:
                    target.load_state_dict(model.state_dict())
        logs.append(
            [
                ep,
                name,
                n,
                t,
                len(a),
                steps,
                float(np.mean(losses)) if losses else None,
            ]
        )
        if ep % 32 == 0 or ep == episodes:
            validate(ep)
        if ep == episodes * 2 // 3:
            opt.param_groups[0]["lr"] *= 0.25
    np.savetxt(
        out / "validation.csv",
        vals,
        delimiter=",",
        header="episode,completed,gain_pct",
        comments="",
    )
    import csv

    with (out / "train.csv").open("x") as f:
        wr = csv.writer(f)
        wr.writerow(
            ["episode", "kind", "servers", "local_row", "count", "updates", "loss"]
        )
        wr.writerows(logs)
    chosen = max(vals[1:], key=lambda v: v[-1])
    (out / "monitor.json").write_text(
        json.dumps(
            {
                "checkpoint": chosen[0],
                "sha": sha(out / f"{chosen[0]}.pt"),
                "score": best,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    development(Path(sys.argv[1]), int(sys.argv[2]), sys.argv[3], int(sys.argv[4]))
