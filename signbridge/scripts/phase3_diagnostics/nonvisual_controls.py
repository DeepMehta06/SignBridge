"""A3: input-independent English controls scored on the same validation cohort.

All controls are fitted on the training manifest only: the single most frequent training
reference, the most frequent multi-word training reference, random training references
(repeated over seeds) and random training references drawn from the clip's own src_length
decile (bins fitted on train). Scored with the same metric stack as the model predictions.

Usage:
    python scripts/phase3_diagnostics/nonvisual_controls.py --train <csv> --cohort <csv> \
        --predictions <model predictions.csv> --out <dir>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from rouge_score import rouge_scorer
from sacrebleu.metrics import BLEU, CHRF


def metrics(hyps: list[str], refs: list[str]) -> dict:
    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    return {
        "bleu1": BLEU(max_ngram_order=1).corpus_score(hyps, [refs]).score,
        "bleu4": BLEU(max_ngram_order=4).corpus_score(hyps, [refs]).score,
        "chrf": CHRF().corpus_score(hyps, [refs]).score,
        "rouge_l": float(np.mean([scorer.score(r, h)["rougeL"].fmeasure for r, h in zip(refs, hyps)])),
        "distinct": len(set(hyps)),
        "mean_words": float(np.mean([len(h.split()) for h in hyps])),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--cohort", required=True)
    ap.add_argument("--predictions", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", type=int, default=10)
    args = ap.parse_args()

    train = pd.read_csv(args.train)
    train["text"] = train["text"].astype(str)
    cohort = pd.read_csv(args.cohort).sort_values("uid").reset_index(drop=True)
    preds = pd.read_csv(args.predictions).fillna("").set_index("uid").loc[cohort["uid"]]
    refs = preds["reference"].tolist()

    counts = train["text"].value_counts()
    top1 = counts.index[0]
    multi = counts[[len(t.split()) >= 3 for t in counts.index]].index[0]
    rows = {
        "model_matched_beam4": metrics(preds["prediction"].tolist(), refs),
        f"constant_most_frequent[{top1}]": metrics([top1] * len(refs), refs),
        f"constant_most_frequent_multiword[{multi}]": metrics([multi] * len(refs), refs),
    }

    rand = [metrics(train["text"].sample(len(refs), random_state=s).tolist(), refs) for s in range(args.seeds)]
    edges = np.quantile(train["src_length"], np.linspace(0, 1, 11))
    tbin = np.clip(np.searchsorted(edges, train["src_length"], side="right") - 1, 0, 9)
    cbin = np.clip(np.searchsorted(edges, cohort["src_length"], side="right") - 1, 0, 9)
    by_bin = {b: train["text"][tbin == b].tolist() for b in range(10)}
    lenrand = []
    for s in range(args.seeds):
        rng = np.random.default_rng(s)
        lenrand.append(metrics([by_bin[b][rng.integers(len(by_bin[b]))] for b in cbin], refs))
    bin_mode = [pd.Series(by_bin[b]).value_counts().index[0] for b in cbin]

    def agg(lst):
        return {k: {"mean": float(np.mean([d[k] for d in lst])), "sd": float(np.std([d[k] for d in lst], ddof=1))} for k in lst[0]}

    rows[f"random_train_reference_x{args.seeds}"] = agg(rand)
    rows[f"random_train_reference_same_length_decile_x{args.seeds}"] = agg(lenrand)
    rows["most_frequent_reference_per_length_decile"] = metrics(bin_mode, refs)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "nonvisual_controls.json").write_text(json.dumps(rows, indent=2))
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
