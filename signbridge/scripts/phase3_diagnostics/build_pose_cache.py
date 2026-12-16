"""Build a derived, versioned cache of preprocessed pose tensors for a manifest.

Reads each .pose file once (read-only) and writes ``<uid>.npz`` with the exact
``PosePreprocessor`` outputs to a local SSD directory keyed by a hash of the
preprocessing code and constants. Records processed length versus the manifest's
``src_length`` so the data contract can be checked. The source dataset is never written.

Usage:
    python scripts/phase3_diagnostics/build_pose_cache.py --manifest <csv> \
        [--cache-root C:/Users/Deep/signbridge_local/cache] [--workers 4]
"""

from __future__ import annotations

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

SIGNBRIDGE = Path(__file__).resolve().parents[2]
SCHEMA_FILES = (
    SIGNBRIDGE / "backend" / "phase3" / "data" / "preprocessor.py",
    SIGNBRIDGE / "backend" / "phase3" / "constants.py",
)
ARRAYS = ("body", "body_valid", "hands", "hands_valid", "face", "face_valid")


def schema_hash() -> str:
    h = hashlib.sha256()
    for f in SCHEMA_FILES:
        h.update(f.read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()[:12]


def cache_dir(cache_root: Path) -> Path:
    return Path(cache_root) / f"pose_v1_{schema_hash()}"


def _process(args: tuple[str, str, str]) -> dict:
    uid, pose_path, out_dir = args
    from pose_format import Pose

    from backend.phase3.data.preprocessor import PosePreprocessor

    target = Path(out_dir) / f"{uid}.npz"
    if target.exists():
        with np.load(target) as z:
            return {"uid": uid, "length": int(z["body"].shape[0]), "cached": True}
    with open(pose_path, "rb") as f:
        pose = Pose.read(f.read())
    s = PosePreprocessor().process(pose)
    tmp = target.with_suffix(".partial.npz")
    np.savez(tmp, **{k: getattr(s, k) for k in ARRAYS})
    tmp.replace(target)
    return {
        "uid": uid,
        "length": s.length,
        "source_fps": s.source_fps,
        "source_num_frames": s.source_num_frames,
        "n_warnings": len(s.warnings),
        "warnings": " | ".join(s.warnings),
        "cached": False,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--cache-root", default="C:/Users/Deep/signbridge_local/cache")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    out = cache_dir(Path(args.cache_root))
    out.mkdir(parents=True, exist_ok=True)
    (out / "schema.json").write_text(
        json.dumps(
            {
                "schema_hash": schema_hash(),
                "files": [str(f.relative_to(SIGNBRIDGE)) for f in SCHEMA_FILES],
                "arrays": list(ARRAYS),
                "dtype": "float32",
            },
            indent=2,
        )
    )
    man = pd.read_csv(args.manifest)
    jobs = [(str(u), str(p), str(out)) for u, p in zip(man["uid"], man["pose_path"])]
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        rows = list(ex.map(_process, jobs, chunksize=4))
    res = pd.DataFrame(rows).merge(man[["uid", "src_length"]], on="uid")
    res["length_matches_manifest"] = res["length"] == res["src_length"]
    index_name = Path(args.manifest).stem + "_index.csv"
    res.to_csv(out / index_name, index=False)
    print(
        f"cache={out} n={len(res)} length_match_rate={res['length_matches_manifest'].mean():.4f}"
    )


if __name__ == "__main__":
    main()
