"""Verify source disjointness between pilot train cohorts, dev cohorts and the held-out test split.

Checks, per pair of splits: shared uids, shared corrected source groups
(``backend.phase3.data.source_groups.source_group``), shared raw video identifiers (the uid stem with
segment/dictionary suffixes removed, independent of the grouping regex), and, for clips present in
the derived pose cache, byte-identical pose arrays under different uids. Identical normalized target
texts across splits are counted for information only (short common phrases recur legitimately).
The test manifest is read only for identifiers and text; no model touches it.

Usage:
    python -m scripts.phase3_pilot.verify_disjointness [--out runs/phase3/pilot_data/disjointness.json]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from backend.phase3.data.source_groups import source_group

DATA = Path("runs/phase3/pilot_data")
RAW_TEST = Path(r"D:\Isign data\extracted\manifests\manifest_test_clean.csv")
RAW_TRAIN = Path(r"D:\Isign data\extracted\manifests\manifest_train_clean.csv")
_STEM = re.compile(r"^(.+?)(?:-{1,2}\d+|_[a-z]\d*)$")


def video_stem(uid: str) -> str:
    m = _STEM.match(uid)
    return m.group(1) if m else uid


def array_hashes(cache_dir: Path, uids: list[str]) -> dict[str, str]:
    out = {}
    for u in uids:
        f = cache_dir / f"{u}.npz"
        if not f.exists():
            continue
        with np.load(f, allow_pickle=False) as z:
            h = hashlib.sha1()
            for k in sorted(z.files):
                h.update(k.encode())
                h.update(np.ascontiguousarray(z[k]).tobytes())
        out[u] = h.hexdigest()
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", default="C:/Users/Deep/signbridge_local/cache/pose_v1_d370157155c6")
    ap.add_argument("--out", default=str(DATA / "disjointness.json"))
    args = ap.parse_args()

    test = pd.read_csv(RAW_TEST, usecols=["uid", "text"])
    quarantined = set(pd.read_csv(DATA / "quarantine_test.csv")["uid"].astype(str))
    splits = {
        "train_full": pd.read_csv(RAW_TRAIN, usecols=["uid", "text"]),
        "train_confirm20k": pd.read_csv(DATA / "train_confirm20k.csv"),
        "train_screen5k": pd.read_csv(DATA / "train_screen5k.csv"),
        "dev1000": pd.read_csv(DATA / "dev1000.csv"),
        "dev_full": pd.read_csv(DATA / "dev_full.csv"),
        "test_clean_minus_quarantine": test[~test["uid"].astype(str).isin(quarantined)],
        "test_clean_including_quarantine": test,
    }
    info = {}
    for name, df in splits.items():
        uids = df["uid"].astype(str)
        info[name] = {
            "uids": set(uids),
            "groups": set(uids.map(source_group)),
            "stems": set(uids.map(video_stem)),
            "texts": set(df["text"].astype(str).str.strip().str.lower()),
        }

    pairs = [
        ("train_full", "dev_full"), ("train_full", "dev1000"),
        ("train_confirm20k", "dev1000"), ("train_confirm20k", "dev_full"), ("train_screen5k", "dev1000"),
        ("dev_full", "test_clean_minus_quarantine"), ("dev1000", "test_clean_minus_quarantine"),
        ("train_full", "test_clean_minus_quarantine"), ("train_full", "test_clean_including_quarantine"),
        ("dev_full", "test_clean_including_quarantine"),
    ]
    report = {"sizes": {k: {"clips": len(v["uids"]), "source_groups": len(v["groups"])} for k, v in info.items()}, "pairs": {}}
    for a, b in pairs:
        A, B = info[a], info[b]
        shared_groups = sorted(A["groups"] & B["groups"])
        report["pairs"][f"{a}__{b}"] = {
            "shared_uids": len(A["uids"] & B["uids"]),
            "shared_source_groups": len(shared_groups),
            "shared_source_groups_examples": shared_groups[:10],
            "shared_video_stems": len(A["stems"] & B["stems"]),
            "shared_normalized_texts_info_only": len(A["texts"] & B["texts"]),
        }

    cached = {k: array_hashes(Path(args.cache_dir), sorted(info[k]["uids"])) for k in ("train_confirm20k", "dev_full")}
    inv: dict[str, set] = {}
    for k, hashes in cached.items():
        for u, h in hashes.items():
            inv.setdefault(h, set()).add((k, u))
    cross = [sorted(v) for v in inv.values() if len({k for k, _ in v}) > 1]
    report["pose_content_duplicates_train_confirm20k_vs_dev_full"] = {
        "hashed": {k: len(v) for k, v in cached.items()},
        "cross_split_identical_arrays": len(cross),
        "examples": cross[:10],
    }
    must_be_zero = [
        (p, f) for p, r in report["pairs"].items() if "including_quarantine" not in p
        for f in ("shared_uids", "shared_source_groups", "shared_video_stems") if r[f]
    ]
    report["violations"] = must_be_zero + ([("pose_content", len(cross))] if cross else [])
    report["disjoint"] = not report["violations"]
    Path(args.out).write_text(json.dumps(report, indent=2, default=str))
    print(json.dumps({k: report[k] for k in ("pairs", "pose_content_duplicates_train_confirm20k_vs_dev_full", "violations", "disjoint")}, indent=1, default=str))


if __name__ == "__main__":
    main()
