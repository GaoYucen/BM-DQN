"""Build and run the BM-DQN benchmarks in a new directory."""

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from traces import canonical, sha


def main():
    if not __debug__:
        raise SystemExit(
            "Run without Python optimization flags to enable runtime checks."
        )
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/Huawei-East-1.csv")
    parser.add_argument("--out", type=Path, required=True, help="New output directory")
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Run offline tests without data or training",
    )
    parser.add_argument("--jobs", type=int, default=2, choices=range(1, 5))
    parser.add_argument("--train-only", action="store_true")
    parser.add_argument(
        "--replay",
        type=Path,
        help="Folder containing locked.json and selected checkpoints",
    )
    args = parser.parse_args()
    if not args.smoke:
        if not args.data.is_file():
            parser.error("Supply --data or use prepare_data.py. See DATA.md.")
        canonical(args.data.read_bytes())
    dest = args.out.resolve()
    if dest.exists():
        parser.error("Choose a new directory for --out")
    dest.mkdir(parents=True)
    for p in (ROOT / "src").iterdir():
        if p.suffix in (".py", ".cpp", ".json"):
            shutil.copyfile(p, dest / p.name)
    env = dict(
        os.environ,
        BMDQN_DATA=str(args.data.resolve()),
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
    )

    def run(*cmd):
        subprocess.run(cmd, check=True, cwd=dest, env=env)

    def python(*args):
        run(sys.executable, "-B", "-u", *args)

    compiler = env.get("CXX", "c++")
    run(
        compiler,
        "-std=c++17",
        "-O3",
        "-ffp-contract=off",
        "-fPIC",
        "-shared",
        "cluster.cpp",
        "-o",
        "cluster.so",
    )
    python("-m", "unittest", "-v", "test_core")
    if args.smoke:
        return
    import numpy as np
    import pandas as pd
    import torch

    meta = {
        "python": platform.python_version(),
        "platform": platform.system(),
        "cpu": platform.machine(),
        "torch": torch.__version__,
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "input_sha256": sha(args.data),
        "compiler": subprocess.check_output(
            [compiler, "--version"], text=True
        ).splitlines()[0],
    }
    (dest / "environment.json").write_text(json.dumps(meta, indent=2))
    from concurrent.futures import ThreadPoolExecutor

    from traces import CFG

    tasks = [
        (kind, seed)
        for kind in ("full", "no_mask", "no_br")
        for seed in CFG["train_seeds"]
    ]

    def train(pair):
        kind, seed = pair
        tag = f"{kind}_{seed}"
        python("train.py", tag, str(seed), kind, "5")

    if args.replay:
        if args.train_only:
            parser.error("Choose either training or replay")
        shutil.copyfile(args.replay / "locked.json", dest / "locked.json")
        lock = json.loads((dest / "locked.json").read_text())
        for kind, seed in tasks:
            tag = f"{kind}_{seed}"
            (dest / tag).mkdir()
            name = f"{int(lock['models'][tag]['checkpoint'])}.pt"
            shutil.copyfile(args.replay / tag / name, dest / tag / name)
    else:
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            list(pool.map(train, tasks))
        lock = {
            "models": {},
            "hashes": {
                p.name: sha(p)
                for p in dest.iterdir()
                if p.name
                in (
                    "train.py",
                    "network.py",
                    "cluster.cpp",
                    "design.json",
                    "env.py",
                    "traces.py",
                )
            },
        }
        for kind, seed in tasks:
            tag = f"{kind}_{seed}"
            entry = json.loads((dest / tag / "monitor.json").read_text())
            assert sha(dest / tag / f"{entry['checkpoint']}.pt") == entry["sha"]
            lock["models"][tag] = entry
        (dest / "locked.json").write_text(json.dumps(lock, indent=2))
    if not args.train_only:
        python("evaluate.py")
        keys = ["scene", "n", "method"]
        metrics = ["completed", "gain_pct", "cpu_pct", "mem_pct"]
        expected = pd.read_csv(ROOT / "reference/summary.csv").set_index(keys)
        measured = pd.read_csv(dest / "results/summary.csv").set_index(keys)
        if not measured.index.sort_values().equals(expected.index.sort_values()):
            raise ValueError("Unexpected benchmark rows")
        delta = (measured[metrics] - expected[metrics]).abs()
        delta.to_csv(dest / "results/absolute_differences.csv")
        print("Maximum absolute differences from reference:")
        print(delta.max().to_string())


if __name__ == "__main__":
    main()
