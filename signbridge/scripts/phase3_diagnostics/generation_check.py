"""A4: decoding correctness — custom greedy/beam versus Hugging Face generate on identical encoder outputs.

Encodes each clip once, then decodes with (a) Phase3Translator.generate_greedy, (b) the custom
beam search, (c) HF greedy and (d) HF beam (num_beams=4, length_penalty=1.0) fed the same
encoder outputs and attention mask. Reports exact-agreement rates, EOS/cap-hit rates, lengths,
distinct outputs, and metrics against references.

Usage:
    python scripts/phase3_diagnostics/generation_check.py --checkpoint <pt> --manifest <csv> \
        --cache-dir <dir> --out <dir> [--limit 100]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers.modeling_outputs import BaseModelOutput

from backend.phase3.data.tokenizer import Phase3Tokenizer
from backend.phase3.evaluation.beam_search import beam_search_generate
from backend.phase3.models.translator import Phase3Translator
from scripts.phase3_diagnostics.conditional_nll import collate, load_cache
from scripts.phase3_diagnostics.nonvisual_controls import metrics


def strip(ids: list[int], eos: int, pad: int) -> list[int]:
    ids = [i for i in ids if i != pad]
    return ids[: ids.index(eos) + 1] if eos in ids else ids


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=100)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-length", type=int, default=64)
    args = ap.parse_args()

    device = "cuda"
    tok = Phase3Tokenizer()
    model = Phase3Translator.from_pretrained()
    model.load_state_dict(torch.load(args.checkpoint, map_location="cpu", weights_only=False)["model_state_dict"])
    model = model.to(device).eval()
    man = pd.read_csv(args.manifest).head(args.limit)
    samples = load_cache(Path(args.cache_dir), man["uid"].astype(str).tolist())
    eos, pad = tok.eos_token_id, tok.pad_token_id

    outs = {k: [] for k in ("custom_greedy", "custom_beam4", "hf_greedy", "hf_beam4")}
    for s in range(0, len(samples), args.batch_size):
        b = collate(samples[s : s + args.batch_size], device)
        x = (b["body"], b["body_valid"], b["hands"], b["hands_valid"], b["face"], b["face_valid"], b["src_pad"])
        outs["custom_greedy"] += [strip(r, eos, pad) for r in model.generate_greedy(*x, max_length=args.max_length).tolist()]
        outs["custom_beam4"] += [strip(r, eos, pad) for r in beam_search_generate(model, *x, max_length=args.max_length)]
        mem = model.encode(*x)
        enc = BaseModelOutput(last_hidden_state=mem)
        mask = (~b["src_pad"]).long()
        common = dict(
            encoder_outputs=enc, attention_mask=mask, max_length=args.max_length,
            decoder_start_token_id=model.bos_token_id, eos_token_id=eos, pad_token_id=pad,
        )
        g = model.t5.generate(**common, num_beams=1, do_sample=False)
        outs["hf_greedy"] += [strip(r[1:], eos, pad) for r in g.tolist()]
        g = model.t5.generate(**common, num_beams=4, length_penalty=1.0, early_stopping=True, do_sample=False)
        outs["hf_beam4"] += [strip(r[1:], eos, pad) for r in g.tolist()]

    refs = man["text"].astype(str).tolist()
    report = {"n": len(refs), "max_length": args.max_length}
    for k, seqs in outs.items():
        texts = [tok.decode(q) for q in seqs]
        report[k] = metrics(texts, refs) | {
            "eos_rate": float(np.mean([eos in q for q in seqs])),
            "cap_hit_rate": float(np.mean([len(q) >= args.max_length - 1 for q in seqs])),
            "mean_tokens": float(np.mean([len(q) for q in seqs])),
            "top_outputs": pd.Series(texts).value_counts().head(5).to_dict(),
        }
        outs[k] = texts
    for a, b_ in (("custom_greedy", "hf_greedy"), ("custom_beam4", "hf_beam4"), ("custom_greedy", "custom_beam4")):
        report[f"agree_{a}_vs_{b_}"] = float(np.mean([x == y for x, y in zip(outs[a], outs[b_])]))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"uid": man["uid"], "reference": refs} | outs).to_csv(out / "generations.csv", index=False)
    (out / "generation_check.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
