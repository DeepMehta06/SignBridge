"""Dataset over a pilot manifest backed by the derived preprocessed-pose cache.

Items match ``IsignDataset`` (so ``Phase3Collator`` and the batch sampler work unchanged) plus
``index``, the row position used to look up precomputed per-sample tensors such as frozen text
embeddings. Cache files are ``<uid>.npz`` written by ``scripts/phase3_diagnostics/build_pose_cache.py``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from backend.phase3.data.tokenizer import Phase3Tokenizer

ARRAYS = ("body", "body_valid", "hands", "hands_valid", "face", "face_valid")


class CachedPoseDataset(Dataset):
    def __init__(self, manifest_csv: str | Path, cache_dir: str | Path, tokenizer: Phase3Tokenizer):
        self.df = pd.read_csv(manifest_csv)
        self.cache_dir = Path(cache_dir)
        missing = [u for u in self.df["uid"] if not (self.cache_dir / f"{u}.npz").exists()]
        if missing:
            raise FileNotFoundError(
                f"{len(missing)} uids of {Path(manifest_csv).name} are not cached in {self.cache_dir}, e.g. {missing[:3]}"
            )
        self.targets = [tokenizer.encode(str(t)).input_ids for t in self.df["text"]]

    def __len__(self) -> int:
        return len(self.df)

    @property
    def lengths(self) -> list[int]:
        return self.df["src_length"].astype(int).tolist()

    def __getitem__(self, idx: int) -> dict:
        uid = str(self.df["uid"].iat[idx])
        with np.load(self.cache_dir / f"{uid}.npz") as z:
            arrays = {k: torch.from_numpy(z[k].astype(np.float32)) for k in ARRAYS}
        target = self.targets[idx]
        return {
            "uid": uid,
            "index": idx,
            **arrays,
            "src_length": int(arrays["body"].shape[0]),
            "target_ids": torch.tensor(target, dtype=torch.long),
            "target_length": len(target),
        }
