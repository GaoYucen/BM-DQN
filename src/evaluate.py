"""Evaluate trained checkpoints and heuristic baselines on test windows."""

import json
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from check import replay, upper_check
from env import play
from network import BMDQN, torch
from traces import CFG, HERE, read, scenario, sha, starts


def policies():
    lock = json.loads((HERE / "locked.json").read_text())
    for name, digest in lock["hashes"].items():
        assert sha(HERE / name) == digest, name
    for label, mode in [("FirstFit", 3), ("BestFit", 4), ("BalanceFit", 0)]:
        yield label, 0, mode
    for seed in CFG["train_seeds"]:
        yield "RandomFit", seed, 5
    for kind, label in [
        ("full", "BM-DQN"),
        ("no_mask", "w/o Mask"),
        ("no_br", "w/o BR"),
    ]:
        for seed in CFG["train_seeds"]:
            tag = f"{kind}_{seed}"
            entry = lock["models"][tag]
            path = HERE / tag / f"{entry['checkpoint']}.pt"
            assert sha(path) == entry["sha"]
            net = BMDQN(unmasked=kind == "no_mask")
            net.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
            yield label, seed, net.double().eval()


def evaluate():
    torch.set_num_threads(1)
    models = list(policies())
    choice = CFG["benchmark"]
    raw, _ = read()
    out = HERE / "results"
    out.mkdir()
    summaries, by_seed, checks = [], [], []
    for scene, n in [
        (choice["kind"], choice["n"]),
        ("raw", 10),
        ("raw", 5),
    ]:
        data = scenario(raw, "test", scene)
        offset = CFG["splits"]["test"][0]
        idx = starts("test")
        upper = play(data, idx, n, 2)
        assert (upper[:, 4] > 0).all()
        upper_check(data, zip(idx, upper[:, 0]), n)

        def one(item, data=data, idx=idx, n=n, upper=upper):
            _label, seed, p = item
            learned = not isinstance(p, int)
            res = play(
                data,
                idx,
                n,
                p.export() if learned else p,
                seed=seed,
                retry=learned and p.unmasked,
            )
            assert (res[:, 0] <= upper[:, 0]).all() and (res[:, 4] > 0).all()
            assert (res[:, 1] <= upper[:, 1]).all()
            return res

        with ThreadPoolExecutor(max_workers=3) as pool:
            runs = list(pool.map(one, models))
        frames = []
        for (label, seed, p), values in zip(models, runs):
            df = pd.DataFrame(
                values,
                columns=["completed", "end", "cpu", "mem", "fail_cpu", "fail_mem"],
            )
            df["end"] += offset
            df["start"] = idx + offset
            df["upper"] = upper[:, 0]
            df["pool_end"] = upper[:, 1] + offset
            df["seed"] = seed
            df["method"] = label
            frames.append(df)
            for j in (0, len(idx) // 2, len(idx) - 1):
                checked = replay(data, n, int(idx[j]), p, seed, values[j])
                checks.append((scene, n, label, seed, offset + idx[j], checked))
        frame = pd.concat(frames, ignore_index=True)
        frame.to_csv(out / f"{scene}_{n}.csv", index=False)
        b = (
            frame[frame.method == "BalanceFit"]
            .set_index("start")
            .completed.sort_index()
        )
        for label, grp in frame.groupby("method", sort=False):
            table = grp.pivot(
                index="start", columns="seed", values="completed"
            ).sort_index()
            assert not table.isna().to_numpy().any() and table.index.equals(b.index)
            assert table.shape[1] == (
                3 if label in ("RandomFit", "BM-DQN", "w/o Mask", "w/o BR") else 1
            )
            means = table.mean()
            for seed, v in means.items():
                by_seed.append((scene, n, label, seed, v, 100 * (v / b.mean() - 1)))
            diff = table.sum(axis=1) - len(means) * b
            summaries.append(
                {
                    "scene": scene,
                    "n": n,
                    "method": label,
                    "windows": len(b),
                    "seeds": len(means),
                    "completed": means.mean(),
                    "sd": means.std(ddof=1) if len(means) > 1 else 0.0,
                    "gain_pct": 100 * (means.mean() / b.mean() - 1),
                    "cpu_pct": 100 * grp.cpu.mean() / (80 * n),
                    "mem_pct": 100 * grp.mem.mean() / (180 * n),
                    "wins": (diff > 0).sum(),
                    "ties": (diff == 0).sum(),
                    "losses": (diff < 0).sum(),
                    "pool": upper[:, 0].mean(),
                }
            )
        print(scene, n, "checked", flush=True)
    pd.DataFrame(
        by_seed, columns=["scene", "n", "method", "seed", "completed", "gain_pct"]
    ).to_csv(out / "seeds.csv", index=False)
    pd.DataFrame(
        checks, columns=["scene", "n", "method", "seed", "start", "placements"]
    ).to_csv(out / "replay_checks.csv", index=False)
    result = pd.DataFrame(summaries)
    result.to_csv(out / "summary.csv", index=False)
    print(result.round(3).to_string(index=False))


if __name__ == "__main__":
    evaluate()
