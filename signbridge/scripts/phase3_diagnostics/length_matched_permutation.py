"""A1: length-matched re-pairing test on saved generated predictions (CPU only).

Re-pairs each prediction with the reference of another clip of near-identical processed
length (rank bins over ``src_length``), excluding self-pairs and, where possible, clips from
the same source video. Compares matched corpus BLEU-1/4, chrF and mean ROUGE-L against this
conditional null and against an unrestricted re-pairing null. Effect CIs use a cluster
bootstrap over source videos with an analytic within-bin expected null per clip.

Usage:
    python scripts/phase3_diagnostics/length_matched_permutation.py \
        --predictions <predictions.csv> --manifest <val_subset_manifest.csv> --out <dir>
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from rouge_score import rouge_scorer
from sacrebleu.metrics import BLEU, CHRF

UID_GROUP_RE = re.compile(r"^(.*?)-{1,2}(\d+)$")


def uid_group(uid: str) -> str:
    m = UID_GROUP_RE.match(uid)
    return m.group(1) if m else uid


class PairStats:
    """Lazily cached sufficient statistics for (reference i, hypothesis j) pairs."""

    def __init__(self, refs: list[str], hyps: list[str]):
        self.refs, self.hyps = refs, hyps
        self.bleu1, self.bleu4, self.chrf = (
            BLEU(max_ngram_order=1),
            BLEU(max_ngram_order=4),
            CHRF(),
        )
        self.rouge = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
        self.cache: dict[tuple[int, int], tuple] = {}

    def get(self, i: int, j: int) -> tuple:
        key = (i, j)
        if key not in self.cache:
            h, r = [self.hyps[j]], [[self.refs[i]]]
            self.cache[key] = (
                np.asarray(self.bleu1._extract_corpus_statistics(h, r)[0], dtype=float),
                np.asarray(self.bleu4._extract_corpus_statistics(h, r)[0], dtype=float),
                np.asarray(self.chrf._extract_corpus_statistics(h, r)[0], dtype=float),
                self.rouge.score(self.refs[i], self.hyps[j])["rougeL"].fmeasure,
            )
        return self.cache[key]

    def corpus(self, pairs: list[tuple[int, int]], weights=None) -> dict:
        w = np.ones(len(pairs)) if weights is None else np.asarray(weights, float)
        acc = [0.0, 0.0, 0.0, 0.0]
        for wk, (i, j) in zip(w, pairs):
            s = self.get(i, j)
            for k in range(4):
                acc[k] = acc[k] + wk * s[k]
        return {
            "bleu1": self.bleu1._compute_score_from_stats(list(acc[0])).score,
            "bleu4": self.bleu4._compute_score_from_stats(list(acc[1])).score,
            "chrf": self.chrf._compute_score_from_stats(list(acc[2])).score,
            "rouge_l": float(acc[3] / w.sum()),
        }

    def expected(self, i: int, partners: list[int]) -> tuple:
        stats = [self.get(i, j) for j in partners]
        return tuple(np.mean([s[k] for s in stats], axis=0) for k in range(4))


def make_bins(lengths: np.ndarray, bin_size: int) -> list[np.ndarray]:
    order = np.argsort(lengths, kind="stable")
    n_bins = max(1, len(order) // bin_size)
    return [b for b in np.array_split(order, n_bins)]


def constrained_derangement(
    idx: np.ndarray, groups: np.ndarray, rng: np.random.Generator, tries: int = 200
) -> tuple[np.ndarray, int]:
    """Permutation of ``idx`` with no fixed points; avoids same-group pairs when feasible."""
    best, best_bad = None, None
    for _ in range(tries):
        perm = rng.permutation(idx)
        if np.any(perm == idx):
            continue
        bad = int(np.sum(groups[perm] == groups[idx]))
        if bad == 0:
            return perm, 0
        if best_bad is None or bad < best_bad:
            best, best_bad = perm, bad
    if best is None:
        perm = np.roll(idx, 1)
        return perm, int(np.sum(groups[perm] == groups[idx]))
    return best, best_bad


def summarise(observed: float, null: list[float]) -> dict:
    arr = np.asarray(null)
    return {
        "observed": observed,
        "null_mean": float(arr.mean()),
        "null_sd": float(arr.std(ddof=1)),
        "null_95": [float(np.quantile(arr, 0.025)), float(np.quantile(arr, 0.975))],
        "effect": float(observed - arr.mean()),
        "z": float((observed - arr.mean()) / max(arr.std(ddof=1), 1e-12)),
        "p_one_sided": float((1 + np.sum(arr >= observed)) / (1 + len(arr))),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--predictions", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-perm", type=int, default=1000)
    ap.add_argument("--n-perm-unrestricted", type=int, default=200)
    ap.add_argument("--bin-size", type=int, default=10)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    preds = pd.read_csv(args.predictions).fillna("")
    man = pd.read_csv(args.manifest)[["uid", "src_length"]]
    df = preds.merge(man, on="uid", how="left", validate="one_to_one")
    if df["src_length"].isna().any():
        raise ValueError("predictions contain uids missing from the manifest")
    df = df.sort_values("uid").reset_index(drop=True)
    n = len(df)
    refs, hyps = df["reference"].tolist(), df["prediction"].tolist()
    lengths = df["src_length"].to_numpy(int)
    groups = df["uid"].map(uid_group).to_numpy()
    ps = PairStats(refs, hyps)
    rng = np.random.default_rng(args.seed)

    matched = ps.corpus([(i, i) for i in range(n)])
    bins = make_bins(lengths, args.bin_size)
    bin_of = np.empty(n, int)
    for b, members in enumerate(bins):
        bin_of[members] = b

    lm_null = {k: [] for k in matched}
    len_diffs, same_group = [], 0
    for _ in range(args.n_perm):
        partner = np.empty(n, int)
        for members in bins:
            perm, bad = constrained_derangement(members, groups, rng)
            partner[members] = perm
            same_group += bad
        len_diffs.append(np.abs(lengths[partner] - lengths))
        scores = ps.corpus([(i, int(partner[i])) for i in range(n)])
        for k, v in scores.items():
            lm_null[k].append(v)

    un_null = {k: [] for k in matched}
    for _ in range(args.n_perm_unrestricted):
        partner, _ = constrained_derangement(np.arange(n), groups, rng)
        scores = ps.corpus([(i, int(partner[i])) for i in range(n)])
        for k, v in scores.items():
            un_null[k].append(v)

    exp_null = []
    for i in range(n):
        partners = [j for j in bins[bin_of[i]] if j != i and groups[j] != groups[i]]
        if not partners:
            partners = [j for j in bins[bin_of[i]] if j != i]
        exp_null.append(ps.expected(i, partners))

    uniq = np.unique(groups)
    members_of = {g: np.flatnonzero(groups == g) for g in uniq}
    keys = ["bleu1", "bleu4", "chrf", "rouge_l"]
    boot = {k: [] for k in keys}
    for _ in range(args.n_boot):
        sample = np.concatenate([members_of[g] for g in rng.choice(uniq, len(uniq))])
        m = ps.corpus([(i, i) for i in sample])
        acc = [sum(exp_null[i][k] for i in sample) for k in range(4)]
        e = {
            "bleu1": ps.bleu1._compute_score_from_stats(list(acc[0])).score,
            "bleu4": ps.bleu4._compute_score_from_stats(list(acc[1])).score,
            "chrf": ps.chrf._compute_score_from_stats(list(acc[2])).score,
            "rouge_l": float(acc[3] / len(sample)),
        }
        for k in keys:
            boot[k].append(m[k] - e[k])

    same_src = []
    for i in range(n):
        cands = [j for j in members_of[groups[i]] if j != i]
        tol = max(3, int(0.15 * lengths[i]))
        close = [j for j in cands if abs(lengths[j] - lengths[i]) <= tol]
        if close:
            same_src.append((i, close))
    ss_idx = [i for i, _ in same_src]
    ss_matched = ps.corpus([(i, i) for i in ss_idx])
    ss_cross = []
    for i, _ in same_src:
        partners = [j for j in bins[bin_of[i]] if j != i and groups[j] != groups[i]]
        ss_cross.append(ps.expected(i, partners or [j for j in bins[bin_of[i]] if j != i]))
    ss_within = [ps.expected(i, close) for i, close in same_src]

    def from_expected(rows):
        acc = [sum(r[k] for r in rows) for k in range(4)]
        return {
            "bleu1": ps.bleu1._compute_score_from_stats(list(acc[0])).score,
            "bleu4": ps.bleu4._compute_score_from_stats(list(acc[1])).score,
            "chrf": ps.chrf._compute_score_from_stats(list(acc[2])).score,
            "rouge_l": float(acc[3] / len(rows)),
        }

    ld = np.concatenate(len_diffs)
    report = {
        "n_clips": n,
        "n_source_groups": int(len(uniq)),
        "n_perm": args.n_perm,
        "n_perm_unrestricted": args.n_perm_unrestricted,
        "bin_size": args.bin_size,
        "n_bins": len(bins),
        "length_key": "src_length (manifest, downsampled frames)",
        "pair_length_abs_diff": {
            "mean": float(ld.mean()),
            "p95": float(np.quantile(ld, 0.95)),
            "max": int(ld.max()),
        },
        "bin_length_ranges": [
            [int(lengths[b].min()), int(lengths[b].max())] for b in bins
        ],
        "same_source_pairs_rate": same_group / (args.n_perm * n),
        "signatures": {
            "bleu1": ps.bleu1.get_signature().format(),
            "bleu4": ps.bleu4.get_signature().format(),
            "chrf": ps.chrf.get_signature().format(),
            "rouge_l": "rouge_score RougeScorer(rougeL, use_stemmer=True), mean F1, 0-1 scale",
        },
        "matched": matched,
        "length_matched_null": {k: summarise(matched[k], lm_null[k]) for k in keys},
        "unrestricted_null": {k: summarise(matched[k], un_null[k]) for k in keys},
        "cluster_bootstrap_effect_vs_length_matched": {
            k: {
                "mean": float(np.mean(boot[k])),
                "ci95": [
                    float(np.quantile(boot[k], 0.025)),
                    float(np.quantile(boot[k], 0.975)),
                ],
            }
            for k in keys
        },
    }
    report["same_source_control"] = {
        "description": "clips with >=1 other clip of the same source video within max(3,15%) length; "
        "expected-null scores averaged over those partners vs. length-bin partners from other sources",
        "n_clips": len(ss_idx),
        "matched": ss_matched,
        "expected_same_source_length_close": from_expected(ss_within),
        "expected_other_source_length_matched": from_expected(ss_cross),
    }
    (out / "length_matched_permutation.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report.items() if k != "bin_length_ranges"}, indent=2))


if __name__ == "__main__":
    main()
