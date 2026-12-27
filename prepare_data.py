"""Explicit opt-in download of the pinned upstream research dataset."""

import argparse
import sys
import urllib.request
from pathlib import Path

root = Path(__file__).resolve().parent
sys.path.insert(0, str(root / "src"))
from traces import canonical

revision = "2a04fcb21a58c1442b4668bf31dba6fd285fc9dd"
url = f"https://raw.githubusercontent.com/huaweicloud/VM-placement-dataset/{revision}/Huawei-East-1/data/Huawei-East-1.csv"
if __name__ == "__main__":
    p = argparse.ArgumentParser(
        description="Download Huawei-East-1, licensed separately under CC BY-NC 4.0. See DATA.md."
    )
    p.add_argument("--download", action="store_true", required=True)
    p.add_argument("--output", type=Path, default=root / "data/Huawei-East-1.csv")
    dest = p.parse_args().output
    if dest.exists():
        canonical(dest.read_bytes())
        print("Local copy verified.")
    else:
        with urllib.request.urlopen(url, timeout=60) as r:
            data = canonical(r.read())
        dest.parent.mkdir(parents=True, exist_ok=True)
        with dest.open("xb") as f:
            f.write(data)
        print(
            "Trace verified. CRLF normalized to LF. See DATA.md for attribution and use terms."
        )
