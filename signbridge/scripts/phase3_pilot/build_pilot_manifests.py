"""Build nested, stratified pilot training manifests and a source-disjoint dev cohort.

Train cohorts (nested, each drawn from the previous by the same stratification):
    confirm (default 20,000) ⊃ screen (5,000) ⊃ tiny (128)
Strata: train-fitted src_length deciles x target-token terciles x hand-validity (<0.8 / >=0.8),
proportional allocation (largest remainder), seeded random draw inside each stratum.

Evaluation:
    dev_full : val clips whose corrected source group never occurs in train
    dev1000  : stratified 1,000-clip subset of dev_full (model selection cohort)
    quarantine_val.csv / quarantine_test.csv : evaluation clips whose corrected source group
        also occurs in train. The original manifests and the test split are not modified.

Writes CSVs (uid, text, pose_path, src_length, source_group, n_target_tokens, hands_valid_frac,
degenerate_target) plus provenance.json with seeds, hashes and coverage statistics.

Usage:
    python scripts/phase3_pilot/build_pilot_manifests.py --out runs/phase3/pilot_data
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from backend.phase3.data.source_groups import source_group
from backend.phase3.data.tokenizer import Phase3Tokenizer

MANIFESTS = Path("D:/Isign data/extracted/manifests")
COLUMNS = [
    "uid", "text", "pose_path", "src_length", "source_group",
    "n_target_tokens", "hands_valid_frac", "degenerate_target",
]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def is_degenerate(text: str) -> bool:
    t = str(text).strip()
    return len(t.split()) <= 1 or bool(re.fullmatch(r"[\d\W_]+", t))


def annotate(df: pd.DataFrame, tok: Phase3Tokenizer, stats: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["source_group"] = df["uid"].astype(str).map(source_group)
    df["n_target_tokens"] = [len(tok.encode(str(t)).input_ids) for t in df["text"]]
    df = df.merge(stats[["uid", "hands_valid_frac"]], on="uid", how="left", validate="one_to_one")
    df["degenerate_target"] = df["text"].map(is_degenerate)
    return df


def stratify(df: pd.DataFrame, len_edges: np.ndarray, tok_edges: np.ndarray) -> pd.Series:
    lb = np.clip(np.searchsorted(len_edges, df["src_length"], side="right") - 1, 0, len(len_edges) - 2)
    tb = np.clip(np.searchsorted(tok_edges, df["n_target_tokens"], side="right") - 1, 0, len(tok_edges) - 2)
    hb = (df["hands_valid_frac"].fillna(0) >= 0.8).astype(int)
    return pd.Series(lb * 100 + tb * 10 + hb.to_numpy(), index=df.index)


def stratified_sample(df: pd.DataFrame, strata: pd.Series, n: int, seed: int) -> pd.DataFrame:
    counts = strata.value_counts().sort_index()
    quota = counts / counts.sum() * n
    alloc = np.floor(quota).astype(int)
    remainder = n - alloc.sum()
    alloc[(quota - alloc).sort_values(ascending=False).index[:remainder]] += 1
    parts = []
    for s, k in alloc.items():
        if k:
            parts.append(df[strata == s].sample(int(k), random_state=seed))
    return pd.concat(parts).sort_values("uid")


def describe(df: pd.DataFrame, ref_vocab: set[str] | None = None) -> dict:
    words = set(w for t in df["text"].astype(str).str.lower() for w in re.findall(r"[a-z']+", t))
    out = {
        "n": len(df),
        "n_source_groups": int(df["source_group"].nunique()),
        "src_length_q": [float(x) for x in df["src_length"].quantile([0.05, 0.25, 0.5, 0.75, 0.95])],
        "target_tokens_q": [float(x) for x in df["n_target_tokens"].quantile([0.05, 0.25, 0.5, 0.75, 0.95])],
        "hands_valid_frac_q": [float(x) for x in df["hands_valid_frac"].quantile([0.05, 0.5, 0.95])],
        "degenerate_target_frac": float(df["degenerate_target"].mean()),
        "truncated_target_frac": float((df["n_target_tokens"] > 64).mean()),
        "dictionary_family_frac": float(df["uid"].str.contains(r"_[a-z]\d*$").mean()),
        "vocab_size_words": len(words),
    }
    if ref_vocab is not None:
        out["dev_word_type_coverage"] = len(words & ref_vocab) / max(len(ref_vocab), 1)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--confirm", type=int, default=20000)
    ap.add_argument("--screen", type=int, default=5000)
    ap.add_argument("--tiny", type=int, default=128)
    ap.add_argument("--dev", type=int, default=1000)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tok = Phase3Tokenizer()
    stats = pd.read_csv(MANIFESTS / "file_stats.csv")
    src = {s: MANIFESTS / f"manifest_{s}_clean.csv" for s in ("train", "val", "test")}
    train = annotate(pd.read_csv(src["train"]), tok, stats)
    val = annotate(pd.read_csv(src["val"]), tok, stats)
    test = pd.read_csv(src["test"])
    test["source_group"] = test["uid"].astype(str).map(source_group)

    train_groups = set(train["source_group"])
    dev_full = val[~val["source_group"].isin(train_groups)].sort_values("uid")
    quarantine_val = val[val["source_group"].isin(train_groups)].sort_values("uid")
    quarantine_test = test[test["source_group"].isin(train_groups)].sort_values("uid")

    len_edges = np.quantile(train["src_length"], np.linspace(0, 1, 11))
    tok_edges = np.quantile(train["n_target_tokens"], [0, 1 / 3, 2 / 3, 1])
    confirm = stratified_sample(train, stratify(train, len_edges, tok_edges), args.confirm, args.seed)
    screen = stratified_sample(confirm, stratify(confirm, len_edges, tok_edges), args.screen, args.seed)
    tiny = stratified_sample(screen, stratify(screen, len_edges, tok_edges), args.tiny, args.seed)
    dev_strata = stratify(dev_full, len_edges, tok_edges) // 10
    dev1000 = stratified_sample(dev_full, dev_strata, args.dev, args.seed)

    assert set(tiny["uid"]) <= set(screen["uid"]) <= set(confirm["uid"]) <= set(train["uid"])
    assert not (set(dev_full["source_group"]) & train_groups)

    files = {
        "train_confirm20k.csv": confirm,
        "train_screen5k.csv": screen,
        "train_tiny128.csv": tiny,
        "dev_full.csv": dev_full,
        "dev1000.csv": dev1000,
        "quarantine_val.csv": quarantine_val,
    }
    for name, df in files.items():
        df[COLUMNS].to_csv(out / name, index=False)
    quarantine_test[["uid", "source_group"]].to_csv(out / "quarantine_test.csv", index=False)

    dev_vocab = set(w for t in dev1000["text"].astype(str).str.lower() for w in re.findall(r"[a-z']+", t))
    old_cohort = pd.read_csv(Path("runs/phase3/phase3_dev_prep/val_subset_manifest.csv"))
    provenance = {
        "seed": args.seed,
        "source_manifests": {k: {"path": str(v), "sha256": sha256(v)} for k, v in src.items()},
        "grouping": "backend.phase3.data.source_groups.source_group",
        "stratification": "train-fitted src_length deciles x target-token terciles x hands_valid_frac>=0.8; dev omits the hand factor",
        "len_edges": [float(x) for x in len_edges],
        "target_token_edges": [float(x) for x in tok_edges],
        "outputs": {name: {"sha256": sha256(out / name), "rows": len(df)} for name, df in files.items()},
        "quarantine": {
            "val_clips": len(quarantine_val),
            "test_clips": len(quarantine_test),
            "train_groups_shared_with_val": int(quarantine_val["source_group"].nunique()),
        },
        "old_1000_cohort": {
            "clips_quarantined": int(old_cohort["uid"].isin(quarantine_val["uid"]).sum()),
            "overlap_with_dev1000": int(old_cohort["uid"].isin(dev1000["uid"]).sum()),
        },
        "coverage": {
            "train_full": describe(train, dev_vocab),
            "confirm": describe(confirm, dev_vocab),
            "screen": describe(screen, dev_vocab),
            "tiny": describe(tiny, dev_vocab),
            "dev1000": describe(dev1000),
            "dev_full": describe(dev_full),
        },
    }
    (out / "provenance.json").write_text(json.dumps(provenance, indent=2))
    print(json.dumps({k: provenance[k] for k in ("quarantine", "old_1000_cohort")}, indent=2))
    for k, v in provenance["coverage"].items():
        print(k, json.dumps(v))


if __name__ == "__main__":
    main()
