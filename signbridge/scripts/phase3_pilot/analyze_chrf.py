"""Decompose a chrF difference between two evaluated checkpoints on the same dev clips.

For system A (reference arm) and B, using the beam predictions in each ``predictions.csv``:
- corpus chrF (beta=2, sacreBLEU) and chrF beta=1, plus character n-gram precision and recall
  (n=1..6, whitespace removed, corpus-pooled, averaged over n as in chrF);
- word unigram precision/recall, mean output words, length ratio overall and by reference-length tercile;
- genericness: share of outputs among the system's 10 most frequent strings, share of output tokens
  that are function words, distinct outputs;
- length intervention: A's hypotheses truncated to B's word count on the same clip (where B is
  shorter), to test whether output length alone reproduces B's chrF;
- source-clustered paired bootstrap CI for chrF(B) - chrF(A) and for the precision/recall deltas;
- qualitative side-by-side table on identical clips: 40 fixed random clips plus the 15 largest
  sentence-chrF wins for each side.

Usage:
    python -m scripts.phase3_pilot.analyze_chrf --a <eval_dir_A> --b <eval_dir_B> --out <dir>
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sacrebleu.metrics import CHRF

FUNCTION_WORDS = frozenset(
    "the a an is are was were be been to of and in on at for with by from that this it its he she they "
    "we you i his her their our your my as or but not no so do does did has have had will would can could "
    "there here what which who whom when where how all also".split()
)


def char_stats(hyp: str, ref: str, n_max: int = 6) -> np.ndarray:
    h, r = hyp.replace(" ", ""), ref.replace(" ", "")
    out = np.zeros((n_max, 3))
    for n in range(1, n_max + 1):
        hc = Counter(h[i : i + n] for i in range(len(h) - n + 1))
        rc = Counter(r[i : i + n] for i in range(len(r) - n + 1))
        out[n - 1] = (sum((hc & rc).values()), sum(hc.values()), sum(rc.values()))
    return out


def word_stats(hyp: str, ref: str) -> np.ndarray:
    hc, rc = Counter(hyp.lower().split()), Counter(ref.lower().split())
    return np.array([sum((hc & rc).values()), sum(hc.values()), sum(rc.values())], dtype=float)


def pr_from(stats: np.ndarray) -> tuple[float, float]:
    match, hyp, ref = stats[..., 0], stats[..., 1], stats[..., 2]
    p = np.where(hyp > 0, match / np.maximum(hyp, 1), 0.0)
    r = np.where(ref > 0, match / np.maximum(ref, 1), 0.0)
    return float(np.mean(p)) * 100, float(np.mean(r)) * 100


def fscore(p: float, r: float, beta: float) -> float:
    return 0.0 if p + r == 0 else (1 + beta**2) * p * r / (beta**2 * p + r)


def summarize(hyps: list[str], refs: list[str], cstats: np.ndarray, wstats: np.ndarray, ref_tercile: np.ndarray) -> dict:
    cp, cr = pr_from(cstats.sum(0))
    wp, wr = pr_from(wstats.sum(0))
    top10 = {s for s, _ in Counter(hyps).most_common(10)}
    toks = [t for h in hyps for t in h.lower().split()]
    hl = np.array([len(h.split()) for h in hyps])
    rl = np.array([len(r.split()) for r in refs])
    return {
        "chrf_beta2_sacrebleu": CHRF().corpus_score(hyps, [refs]).score,
        "chrf_beta1_sacrebleu": CHRF(beta=1).corpus_score(hyps, [refs]).score,
        "char_precision": cp, "char_recall": cr,
        "char_f2_recomputed": fscore(cp, cr, 2), "char_f1_recomputed": fscore(cp, cr, 1),
        "word_unigram_precision": wp, "word_unigram_recall": wr,
        "mean_words": float(hl.mean()), "length_ratio": float(hl.sum() / rl.sum()),
        "length_ratio_by_ref_tercile": {int(t): float(hl[ref_tercile == t].sum() / rl[ref_tercile == t].sum()) for t in np.unique(ref_tercile)},
        "top10_output_share": float(np.mean([h in top10 for h in hyps])),
        "function_word_token_share": float(np.mean([t in FUNCTION_WORDS for t in toks])) if toks else 0.0,
        "distinct_outputs": len(set(hyps)),
    }


def corpus_from_stats(cstats: np.ndarray, beta: float = 2.0) -> float:
    return fscore(*pr_from(cstats.sum(0)), beta)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-boot", type=int, default=2000)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    A = pd.read_csv(Path(args.a) / "predictions.csv").fillna("").set_index("uid")
    B = pd.read_csv(Path(args.b) / "predictions.csv").fillna("").set_index("uid").loc[A.index]
    refs = A["reference"].tolist()
    ha, hb = A["prediction"].tolist(), B["prediction"].tolist()
    groups = A["source_group"].astype(str).to_numpy()
    rl = np.array([len(r.split()) for r in refs])
    tercile = np.digitize(rl, np.quantile(rl, [1 / 3, 2 / 3]))

    trunc = [" ".join(a.split()[: len(b.split())]) if len(b.split()) < len(a.split()) else a for a, b in zip(ha, hb)]
    stats = {}
    for name, hyps in (("A", ha), ("B", hb), ("A_truncated_to_B_length", trunc)):
        stats[name] = (np.stack([char_stats(h, r) for h, r in zip(hyps, refs)]), np.stack([word_stats(h, r) for h, r in zip(hyps, refs)]))
    report = {"a": args.a, "b": args.b, "n_clips": len(refs), "n_sources": int(len(np.unique(groups)))}
    for name, hyps in (("A", ha), ("B", hb), ("A_truncated_to_B_length", trunc)):
        report[name] = summarize(hyps, refs, *stats[name], tercile)

    uniq = np.unique(groups)
    members = [np.flatnonzero(groups == g) for g in uniq]
    rng = np.random.default_rng(0)
    deltas = {"chrf": [], "char_precision": [], "char_recall": []}
    ca, cb = stats["A"][0], stats["B"][0]
    for _ in range(args.n_boot):
        idx = np.concatenate([members[i] for i in rng.integers(0, len(uniq), len(uniq))])
        pa, ra = pr_from(ca[idx].sum(0))
        pb, rb = pr_from(cb[idx].sum(0))
        deltas["chrf"].append(fscore(pb, rb, 2) - fscore(pa, ra, 2))
        deltas["char_precision"].append(pb - pa)
        deltas["char_recall"].append(rb - ra)
    report["delta_B_minus_A"] = {
        k: {"point": float(np.mean(v)), "ci95": [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]}
        for k, v in deltas.items()
    }
    report["delta_B_minus_A"]["chrf"]["point_full_sample"] = corpus_from_stats(cb) - corpus_from_stats(ca)

    sent = CHRF()
    sa = np.array([sent.sentence_score(h, [r]).score for h, r in zip(ha, refs)])
    sb = np.array([sent.sentence_score(h, [r]).score for h, r in zip(hb, refs)])
    report["sentence_chrf"] = {"A_mean": float(sa.mean()), "B_mean": float(sb.mean()), "B_better_frac": float(np.mean(sb > sa)), "tie_frac": float(np.mean(sb == sa))}
    side = pd.DataFrame({
        "uid": A.index, "source_group": groups, "n_frames": A["n_frames"].to_numpy(), "reference": refs,
        "A_prediction": ha, "B_prediction": hb, "A_sentence_chrf": sa.round(1), "B_sentence_chrf": sb.round(1),
    })
    rand = side.sample(40, random_state=0).assign(selection="random_fixed_seed0")
    d = sb - sa
    wins_b = side.iloc[np.argsort(-d)[:15]].assign(selection="largest_B_gain")
    wins_a = side.iloc[np.argsort(d)[:15]].assign(selection="largest_A_gain")
    pd.concat([rand, wins_b, wins_a]).to_csv(out / "qualitative_same_clips.csv", index=False)
    (out / "chrf_decomposition.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({k: report[k] for k in ("A", "B", "A_truncated_to_B_length", "delta_B_minus_A", "sentence_chrf")}, indent=1))


if __name__ == "__main__":
    main()
