"""Compact comparison table across evaluate_pilot reports (markdown to stdout and a CSV).

Usage:
    python -m scripts.phase3_pilot.summarize runs/phase3/pilot/eval_*/report.json --csv out.csv
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def row(path: Path) -> dict:
    r = json.loads(path.read_text())
    p, ret = r["nll_panel"], r["retrieval"]
    d = lambda k: p[k]["delta_micro"]
    ci = lambda k: "[{:.3f}, {:.3f}]".format(*p[k]["delta_micro_ci95"])
    out = {
        "run": path.parent.name,
        "step": r.get("global_step"),
        "nll": p["D0_matched"]["nll_micro"],
        "d_len_matched": sum(d(f"D2_wrong_length_matched_s{s}") for s in range(3)) / 3,
        "d_len_matched_ci_s0": ci("D2_wrong_length_matched_s0"),
        "d_same_source": d("D2s_same_source_length_close"),
        "d_same_source_ci": ci("D2s_same_source_length_close"),
        "d_time_perm": d("D5_time_permuted"),
        "d_time_rev": d("D5r_time_reversed"),
        "d_hands_emb": d("D6_hands_dropped_embedding"),
        "d_face_emb": d("D7_face_dropped_embedding"),
        "d_body_emb": d("D8_body_dropped_embedding"),
        "d_constant": d("D9_constant_representation"),
        "pmi_r1": ret["likelihood_pmi"]["all_pool"]["r1"],
        "pmi_r10": ret["likelihood_pmi"]["all_pool"]["r10"],
        "pmi_mrr": ret["likelihood_pmi"]["all_pool"]["mrr"],
        "pmi_ss_mrr": ret["likelihood_pmi"]["same_source_length_controlled"]["mrr"],
        "pmi_ss_chance_mrr": ret["likelihood_pmi"]["same_source_length_controlled"]["chance_mrr"],
        "emb_r10": ret["shared_t5_embedding"]["all_pool"]["r10"],
        "emb_mrr": ret["shared_t5_embedding"]["all_pool"]["mrr"],
        "emb_ss_mrr": ret["shared_t5_embedding"]["same_source_length_controlled"]["mrr"],
        "chance_mrr_pool": ret["likelihood_pmi"]["all_pool"]["chance_mrr"],
    }
    g = r.get("generation")
    if g:
        b, gr = g["beam4"], g["greedy"]
        out |= {
            "bleu1": b["bleu1"], "bleu4": b["bleu4"], "chrf": b["chrf"], "rougeL": b["rouge_l"],
            "distinct": b["distinct"], "len_ratio": b["length_ratio_words"],
            "beam_rep3": b["repeated_trigram_rate"], "greedy_rep3": gr["repeated_trigram_rate"],
            "greedy_cap": gr["cap_hit_rate"], "greedy_chrf": gr["chrf"],
        }
        lm = r["length_matched_generation"]["cluster_bootstrap_effect_vs_length_matched"]
        out |= {f"gen_lm_effect_{k}": v["mean"] for k, v in lm.items() if k in ("bleu1", "chrf")}
        out["gen_lm_effect_chrf_ci"] = "[{:.2f}, {:.2f}]".format(*lm["chrf"]["ci95"])
        ctl = r["input_independent_controls"]
        key = next(k for k in ctl if k.startswith("random_train_reference_same_length"))
        out["control_lenrand_chrf"] = ctl[key]["chrf"]["mean"]
        out["control_lenrand_bleu1"] = ctl[key]["bleu1"]["mean"]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("reports", nargs="+")
    ap.add_argument("--csv")
    args = ap.parse_args()
    df = pd.DataFrame([row(Path(p)) for p in args.reports])
    if args.csv:
        df.to_csv(args.csv, index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 60):
        print(df.set_index("run").T.to_string(float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()
