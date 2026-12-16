"""B4: activation scale, cross-clip representation similarity and gradient norms per stage.

On real validation clips (model in eval mode) it records per-frame RMS/norm at each modality
encoder, fusion, adapter and T5 encoder output, compares adapter norms with T5 token-embedding
norms, and measures mean pairwise cosine similarity of masked-mean-pooled clip vectors at each
stage (near 1 = clips collapse to the same representation). One backward pass on a fresh copy of
the weights (no optimizer step) gives gradient norms per parameter group. Coordinate versus
validity contribution is measured as the norm of each projection's output.

Usage:
    python scripts/phase3_diagnostics/interface_stats.py --checkpoint <pt> --manifest <csv> \
        --cache-dir <dir> --out <dir> [--limit 256]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from backend.phase3.data.tokenizer import Phase3Tokenizer
from backend.phase3.models.translator import Phase3Translator
from scripts.phase3_diagnostics.conditional_nll import collate, collate_targets, load_cache


def pooled(x: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    return (x * valid).sum(1) / valid.sum(1).clamp(min=1)


def mean_offdiag_cos(v: torch.Tensor) -> float:
    z = F.normalize(v.float(), dim=-1)
    s = z @ z.T
    n = s.shape[0]
    return float((s.sum() - s.diag().sum()) / (n * (n - 1)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=256)
    ap.add_argument("--batch-size", type=int, default=16)
    args = ap.parse_args()

    device = "cuda"
    tok = Phase3Tokenizer()
    model = Phase3Translator.from_pretrained()
    model.load_state_dict(torch.load(args.checkpoint, map_location="cpu", weights_only=False)["model_state_dict"])
    model = model.to(device).eval()
    man = pd.read_csv(args.manifest).head(args.limit)
    samples = load_cache(Path(args.cache_dir), man["uid"].astype(str).tolist())
    targets = [tok.encode(str(t)).input_ids for t in man["text"]]

    stage_names = ["body_encoder", "hands_encoder", "face_encoder", "fusion", "adapter", "t5_encoder"]
    cap: dict[str, torch.Tensor] = {}
    mods = {
        "body_encoder": model.pose_encoder_stack.body_encoder,
        "hands_encoder": model.pose_encoder_stack.hands_encoder,
        "face_encoder": model.pose_encoder_stack.face_encoder,
        "fusion": model.pose_encoder_stack.fusion,
        "adapter": model.adapter,
    }
    proj = {}
    for m in ("body", "hands", "face"):
        enc = getattr(model.pose_encoder_stack, f"{m}_encoder")
        proj[f"{m}_coord"] = enc.coord_proj
        proj[f"{m}_valid"] = enc.valid_proj
    handles = [mod.register_forward_hook(lambda _m, _i, o, k=k: cap.__setitem__(k, o)) for k, mod in {**mods, **proj}.items()]

    pools = {k: [] for k in stage_names + list(proj)}
    norms = {k: [] for k in stage_names + list(proj)}
    with torch.no_grad():
        for s in range(0, len(samples), args.batch_size):
            b = collate(samples[s : s + args.batch_size], device)
            mem = model.encode(b["body"], b["body_valid"], b["hands"], b["hands_valid"], b["face"], b["face_valid"], b["src_pad"])
            cap["t5_encoder"] = mem
            valid = (~b["src_pad"]).float().unsqueeze(-1)
            for k in pools:
                o = cap[k].float()
                pools[k].append(pooled(o, valid).cpu())
                norms[k].append(o.norm(dim=-1)[valid.squeeze(-1) > 0].cpu())
    for h in handles:
        h.remove()

    emb = model.t5.get_input_embeddings().weight.detach().float()
    common = emb[3:32100].norm(dim=-1)
    report = {
        "n_clips": len(samples),
        "t5_token_embedding_norm": {"median": float(common.median()), "p10": float(common.quantile(0.1)), "p90": float(common.quantile(0.9))},
        "stages": {},
    }
    for k in pools:
        v = torch.cat(pools[k])
        nm = torch.cat(norms[k])
        centered = v - v.mean(0, keepdim=True)
        report["stages"][k] = {
            "frame_norm_median": float(nm.median()),
            "pooled_mean_pairwise_cosine": mean_offdiag_cos(v),
            "pooled_centered_mean_pairwise_cosine": mean_offdiag_cos(centered),
            "between_clip_var_over_total_var": float(v.var(0).sum() / max(float(torch.cat(norms[k]).pow(2).mean()), 1e-12)),
        }

    model.train()
    for mod in model.modules():
        if isinstance(mod, torch.nn.Dropout):
            mod.p = 0.0
    model.pose_encoder_stack.modality_dropout.p = 0.0
    b = collate(samples[: args.batch_size], device)
    ids, tpad = collate_targets(targets[: args.batch_size], tok.pad_token_id, device)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits = model(b["body"], b["body_valid"], b["hands"], b["hands_valid"], b["face"], b["face_valid"], b["src_pad"], ids[:, :-1], tpad[:, :-1])
    loss = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), ids[:, 1:].reshape(-1), ignore_index=tok.pad_token_id)
    loss.backward()
    groups = {
        "coord_proj": [p for m in ("body", "hands", "face") for p in getattr(model.pose_encoder_stack, f"{m}_encoder").coord_proj.parameters()],
        "valid_proj": [p for m in ("body", "hands", "face") for p in getattr(model.pose_encoder_stack, f"{m}_encoder").valid_proj.parameters()],
        "fusion": list(model.pose_encoder_stack.fusion.parameters()),
        "adapter": list(model.adapter.parameters()),
        "t5_encoder_blocks": list(model.t5.encoder.block.parameters()),
        "t5_decoder_blocks": list(model.t5.decoder.block.parameters()),
        "t5_shared_embedding": [model.t5.shared.weight],
    }
    gn = {}
    for k, ps in groups.items():
        g = [p.grad for p in ps if p.grad is not None]
        w = torch.sqrt(sum((p.detach().float() ** 2).sum() for p in ps))
        gnorm = torch.sqrt(sum((x.float() ** 2).sum() for x in g)) if g else torch.tensor(0.0)
        gn[k] = {"grad_norm": float(gnorm), "weight_norm": float(w), "grad_over_weight": float(gnorm / w), "n_params": int(sum(p.numel() for p in ps)), "n_none_grad": sum(p.grad is None for p in ps)}
    report["gradients_one_batch_unsmoothed_ce"] = {"loss": float(loss), "batch": args.batch_size, "groups": gn}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "interface_stats.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
