"""Restore only the 35 selected files, verifying the frozen SHA-256 for each."""

import argparse
import hashlib
import json
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--destination", type=Path, default=ROOT / "datasets/internet_eval_2026-12-12")
args = p.parse_args()
source = ROOT / "datasets/internet_eval_2026-12-12/sources.json"
rows = json.loads(source.read_text())
for row in rows:
    dest = args.destination / "images" / row["file"]
    if dest.exists():
        if hashlib.sha256(dest.read_bytes()).hexdigest() != row["sha256"]:
            raise SystemExit(f"Existing file differs from frozen bytes: {dest}")
        print(row["id"], "verified cached file", flush=True)
        continue
    req = urllib.request.Request(
        row["download_url"], headers={"User-Agent": "ProlazSeminar/1.0 (academic image evaluation)"}
    )
    data = urllib.request.urlopen(req, timeout=60).read()
    if hashlib.sha256(data).hexdigest() != row["sha256"]:
        raise SystemExit(
            f"Upstream file changed: {row['id']}; refusing to replace frozen test data."
        )
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(data)
    print(row["id"], "downloaded and verified", flush=True)
    time.sleep(2)
