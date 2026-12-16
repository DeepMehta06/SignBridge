"""Full screening evaluation of one checkpoint on the fixed dev cohort.

1. Teacher-forced unsmoothed NLL panel (D0-D9 interventions, cluster-bootstrap CIs over sources).
2. Beam-4 and greedy generation: BLEU-1/4, chrF, ROUGE-L, distinct outputs, repeated-3-gram rate,
   generated/reference length ratio, EOS and length-cap rates, most frequent outputs.
3. Length-matched re-pairing test on the beam predictions and input-independent controls
   (delegated to scripts/phase3_diagnostics).
4. Retrieval on a fixed pool (30 sources x 10 clips from the cohort):
   - likelihood PMI: log P(y_j|x_i) minus the cohort-marginal log P(y_j); objective-agnostic;
   - shared-T5 embedding cosine (masked-mean T5 encoder states for clip and text);
   each over all pool candidates and over same-source, length-controlled candidates.

Usage:
    python -m scripts.phase3_pilot.evaluate_pilot --checkpoint <pt> --out <dir> \
        [--dev runs/phase3/pilot_data/dev1000.csv] [--train runs/phase3/pilot_data/train_screen5k.csv]
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from backend.phase3.data.tokenizer import Phase3Tokenizer
from backend.phase3.evaluation import grounding as G
from backend.phase3.evaluation.beam_search import beam_search_generate
from backend.phase3.models.translator import ModelVariant, Phase3Translator
from scripts.phase3_diagnostics.nonvisual_controls import metrics as text_metrics

SIGNBRIDGE = Path(__file__).resolve().parents[2]


def load_model(checkpoint: str, device: str) -> tuple[Phase3Translator, dict]:
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model = Phase3Translator.from_pretrained(variant=ModelVariant(**state.get("variant", {})))
    model.load_state_dict(state["model_state_dict"])
    return model.to(device).eval(), state


def repeated_trigram(tokens: list[str]) -> bool:
    grams = [tuple(tokens[i : i + 3]) for i in range(len(tokens) - 2)]
    return len(grams) != len(set(grams))


def generation_health(texts: list[str], seqs: list[list[int]], refs: list[str], eos: int, cap: int) -> dict:
    words = [t.split() for t in texts]
    return text_metrics(texts, refs) | {
        "distinct_frac": len(set(texts)) / len(texts),
        "repeated_trigram_rate": float(np.mean([repeated_trigram(w) for w in words])),
        "length_ratio_words": float(sum(map(len, words)) / max(sum(len(r.split()) for r in refs), 1)),
        "eos_rate": float(np.mean([eos in s for s in seqs])),
        "cap_hit_rate": float(np.mean([len(s) >= cap - 1 for s in seqs])),
        "top_outputs": pd.Series(texts).value_counts().head(8).to_dict(),
    }


def strip(ids, eos, pad):
    ids = [i for i in ids if i != pad]
    return ids[: ids.index(eos) + 1] if eos in ids else ids


@torch.no_grad()
def generate(model, samples, tok, device, batch_size=16, max_length=64):
    order = np.argsort([s["body"].shape[0] for s in samples], kind="stable")
    beam, greedy = [None] * len(samples), [None] * len(samples)
    for s in range(0, len(samples), batch_size):
        idx = order[s : s + batch_size]
        b = G.collate([samples[i] for i in idx], device)
        x = (b["body"], b["body_valid"], b["hands"], b["hands_valid"], b["face"], b["face_valid"], b["src_pad"])
        for i, seq in zip(idx, beam_search_generate(model, *x, max_length=max_length)):
            beam[i] = strip(seq, tok.eos_token_id, tok.pad_token_id)
        for i, seq in zip(idx, model.generate_greedy(*x, max_length=max_length).tolist()):
            greedy[i] = strip(seq, tok.eos_token_id, tok.pad_token_id)
    return beam, greedy


def retrieval_pool(dev: pd.DataFrame, n_sources=30, per_source=10, seed=0) -> np.ndarray:
    counts = dev["source_group"].value_counts()
    eligible = counts[counts >= per_source].index.to_numpy()
    rng = np.random.default_rng(seed)
    chosen = rng.choice(np.sort(eligible), min(n_sources, len(eligible)), replace=False)
    idx = [rng.choice(np.flatnonzero(dev["source_group"].to_numpy() == g), per_source, replace=False) for g in chosen]
    return np.sort(np.concatenate(idx))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dev", default="runs/phase3/pilot_data/dev1000.csv")
    ap.add_argument("--train", default="runs/phase3/pilot_data/train_screen5k.csv")
    ap.add_argument("--cache-dir", default="C:/Users/Deep/signbridge_local/cache/pose_v1_d370157155c6")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--skip-generation", action="store_true")
    args = ap.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = "cuda"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    tok = Phase3Tokenizer()
    model, state = load_model(args.checkpoint, device)
    dev = pd.read_csv(args.dev)
    uids = dev["uid"].astype(str).tolist()
    groups = dev["source_group"].astype(str).to_numpy()
    samples = G.load_cached(args.cache_dir, uids)
    targets = [tok.encode(str(t)).input_ids for t in dev["text"]]
    refs = [tok.decode(t) for t in targets]
    lengths = np.array([s["body"].shape[0] for s in samples])
    pad = tok.pad_token_id
    n = len(uids)

    run = lambda inputs, **kw: G.score_nll(model, inputs, targets, pad, device, **kw)[0]
    base, ntok = G.score_nll(model, samples, targets, pad, device)
    conds = {}
    for seed in (0, 1, 2):
        perm = G.derangement(np.arange(n), groups, np.random.default_rng(100 + seed))
        conds[f"D1_wrong_unrestricted_s{seed}"] = run([samples[j] for j in perm])
        lm = G.length_matched_partner(lengths, groups, seed)
        conds[f"D2_wrong_length_matched_s{seed}"] = run([samples[j] for j in lm])
    ss = G.same_source_partner(lengths, groups, seed=7)
    has_ss = ss >= 0
    conds["D2s_same_source_length_close"] = run([samples[j] if j >= 0 else samples[i] for i, j in enumerate(ss)])
    conds["D3_zero_coords_keep_validity"] = run([G.zero_coords(s) for s in samples])
    conds["D4_constant_pose"] = run([G.constant_pose(s, s["body"].shape[0]) for s in samples])
    rng = np.random.default_rng(0)
    conds["D5_time_permuted"] = run([G.permute_time(s, rng) for s in samples])
    conds["D5r_time_reversed"] = run([G.reverse_time(s) for s in samples])
    for m, tag in (("hands", "D6"), ("face", "D7"), ("body", "D8")):
        conds[f"{tag}_{m}_absent_input"] = run([G.drop_modality_input(s, m) for s in samples])
        conds[f"{tag}_{m}_dropped_embedding"] = run(samples, zero_modality=m)
    const = G.mean_adapter_output(model, samples, device)
    conds["D9_constant_representation"] = run(samples, adapter_const=const)

    brng = np.random.default_rng(99)
    panel = {"D0_matched": {"nll_micro": float(base.sum() / ntok.sum()), "nll_macro": float((base / ntok).mean()), "n": n}}
    for k, v in conds.items():
        mask = has_ss if k.startswith("D2s") else np.ones(n, bool)
        panel[k] = G.summarise_condition(v, base, ntok, groups, mask, brng, args.n_boot)
    per_sample = pd.DataFrame({"uid": uids, "group": groups, "src_length": lengths, "n_tokens": ntok, "nll_D0": base / ntok} | {f"nll_{k}": v / ntok for k, v in conds.items()})
    per_sample.to_csv(out / "per_sample_nll.csv", index=False)

    pool = retrieval_pool(dev)
    p_samples, p_targets = [samples[i] for i in pool], [targets[i] for i in pool]
    p_groups, p_len = groups[pool], lengths[pool]
    same = p_groups[:, None] == p_groups[None, :]
    close = np.abs(p_len[:, None] - p_len[None, :]) <= np.maximum(5, 0.3 * p_len[:, None])
    L = G.likelihood_matrix(model, p_samples, p_targets, pad, device)
    E = G.embedding_matrix(model, p_samples, p_targets, pad, device)
    np.savez_compressed(out / "retrieval_matrices.npz", L=L, E=E, pool=pool)
    retrieval = {}
    for name, score in (("likelihood_pmi", G.pmi(L)), ("likelihood_raw", L), ("shared_t5_embedding", E)):
        retrieval[name] = {
            "all_pool": G.retrieval_metrics(score),
            "same_source": G.retrieval_metrics(score, same),
            "same_source_length_controlled": G.retrieval_metrics(score, same & close),
        }

    report = {
        "checkpoint": args.checkpoint,
        "variant": state.get("variant", {}),
        "global_step": state.get("global_step"),
        "dev_manifest": args.dev,
        "n_clips": n,
        "n_sources": int(len(np.unique(groups))),
        "nll_panel": panel,
        "retrieval": retrieval | {"pool_size": int(len(pool)), "pool_sources": int(len(np.unique(p_groups)))},
    }

    if not args.skip_generation:
        beam, greedy = generate(model, samples, tok, device)
        beam_txt, greedy_txt = [tok.decode(s) for s in beam], [tok.decode(s) for s in greedy]
        report["generation"] = {
            "beam4": generation_health(beam_txt, beam, refs, tok.eos_token_id, 64),
            "greedy": generation_health(greedy_txt, greedy, refs, tok.eos_token_id, 64),
        }
        preds = pd.DataFrame({"uid": uids, "reference": refs, "prediction": beam_txt, "greedy": greedy_txt, "source_group": groups, "n_frames": lengths})
        preds.to_csv(out / "predictions.csv", index=False)
        preds.sample(40, random_state=0).sort_values("uid").to_csv(out / "qualitative_40.csv", index=False)
        py = sys.executable
        man = out / "cohort_manifest.csv"
        dev[["uid", "src_length"]].to_csv(man, index=False)
        subprocess.run([py, str(SIGNBRIDGE / "scripts/phase3_diagnostics/length_matched_permutation.py"), "--predictions", str(out / "predictions.csv"), "--manifest", str(man), "--out", str(out / "length_matched"), "--n-perm", "1000"], check=True, capture_output=True)
        subprocess.run([py, str(SIGNBRIDGE / "scripts/phase3_diagnostics/nonvisual_controls.py"), "--train", args.train, "--cohort", args.dev, "--predictions", str(out / "predictions.csv"), "--out", str(out / "controls")], check=True, capture_output=True)
        lmj = json.loads((out / "length_matched/length_matched_permutation.json").read_text())
        report["length_matched_generation"] = {
            k: lmj[k] for k in ("length_matched_null", "cluster_bootstrap_effect_vs_length_matched", "same_source_control", "pair_length_abs_diff")
        }
        report["input_independent_controls"] = json.loads((out / "controls/nonvisual_controls.json").read_text())
    report["eval_wall_s"] = time.time() - t_start
    (out / "report.json").write_text(json.dumps(report, indent=2, default=str))
    print(json.dumps({k: report[k] for k in ("nll_panel", "retrieval")}, indent=1, default=str)[:6000])


if __name__ == "__main__":
    main()
