"""Source-aware hard-negative texts for each clip of a training cohort.

For every anchor clip, candidates are references of other clips in the full training split that
share its corrected source group and have a similar processed length (|dL| <= max(3, 15% of L)),
excluding references that are identical after normalisation or whose frozen MiniLM cosine to the
anchor's reference exceeds ``--max-sim`` (duplicates and close paraphrases). Only text is used; no
pose of a non-cohort clip enters training. Output JSON maps anchor uid -> candidate texts, plus a
coverage summary.

Usage:
    python -m scripts.phase3_pilot.build_hard_negatives --cohort runs/phase3/pilot_data/train_screen5k.csv \
        --out runs/phase3/pilot_data/hard_negatives_screen5k.json
"""

from __future__ import annotations

import argparse
import json
import re

import numpy as np
import pandas as pd

from backend.phase3.data.source_groups import source_group

TRAIN = "D:/Isign data/extracted/manifests/manifest_train_clean.csv"
EMB = "C:/Users/Deep/signbridge_local/text_emb/minilm_l6_train_full.npz"


def norm(t: str) -> str:
    return re.sub(r"[^\w\s]", "", str(t).lower()).strip()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-sim", type=float, default=0.8)
    ap.add_argument("--max-per-anchor", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    train = pd.read_csv(TRAIN)
    train["group"] = train["uid"].map(source_group)
    train["norm"] = train["text"].map(norm)
    z = np.load(EMB)
    pos = {u: i for i, u in enumerate(z["uids"].tolist())}
    emb = z["emb"]
    by_group = {g: d for g, d in train.groupby("group")}
    cohort = pd.read_csv(args.cohort)
    rng = np.random.default_rng(args.seed)

    out, counts, sims = {}, [], []
    for uid, text, length, group in zip(cohort["uid"], cohort["text"], cohort["src_length"], cohort["source_group"]):
        g = by_group.get(group)
        cands = []
        if g is not None:
            tol = max(3, int(0.15 * length))
            c = g[(g["uid"] != uid) & ((g["src_length"] - length).abs() <= tol) & (g["norm"] != norm(text))]
            if len(c):
                s = emb[[pos[u] for u in c["uid"]]] @ emb[pos[uid]]
                keep = s <= args.max_sim
                c, s = c[keep], s[keep]
                if len(c) > args.max_per_anchor:
                    pick = rng.choice(len(c), args.max_per_anchor, replace=False)
                    c, s = c.iloc[pick], s[pick]
                cands = c["text"].astype(str).tolist()
                sims.extend(s.tolist())
        out[uid] = cands
        counts.append(len(cands))
    counts = np.array(counts)
    summary = {
        "cohort": args.cohort,
        "max_sim": args.max_sim,
        "length_tolerance": "max(3, 15%)",
        "anchors": len(counts),
        "anchors_with_candidates": float((counts > 0).mean()),
        "candidates_per_anchor_mean": float(counts.mean()),
        "candidate_minilm_cosine_quantiles": [float(x) for x in np.quantile(sims, [0.1, 0.5, 0.9])] if sims else None,
    }
    json.dump({"summary": summary, "negatives": out}, open(args.out, "w", encoding="utf-8"))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
