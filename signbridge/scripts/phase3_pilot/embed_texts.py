"""Precompute frozen sentence embeddings for manifest texts (training targets only feed the loss).

Model: sentence-transformers/all-MiniLM-L6-v2 (Apache-2.0) loaded through ``transformers``;
masked mean pooling over the last hidden state then L2 normalisation, as recommended on its
model card. Text is used exactly as in the manifest (no extra normalisation). Output npz holds
``uids``, ``emb`` (float32) and the model revision; the cache key is the file name plus revision.

Usage:
    python -m scripts.phase3_pilot.embed_texts --manifests a.csv b.csv --out <npz> [--device cpu]
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

MODEL = "sentence-transformers/all-MiniLM-L6-v2"


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifests", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--batch-size", type=int, default=256)
    args = ap.parse_args()

    df = pd.concat([pd.read_csv(m)[["uid", "text"]] for m in args.manifests]).drop_duplicates("uid")
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModel.from_pretrained(MODEL).to(args.device).eval()
    texts = df["text"].astype(str).tolist()
    embs = []
    for s in range(0, len(texts), args.batch_size):
        enc = tok(texts[s : s + args.batch_size], padding=True, truncation=True, max_length=128, return_tensors="pt").to(args.device)
        h = model(**enc).last_hidden_state
        m = enc["attention_mask"].unsqueeze(-1).float()
        embs.append(F.normalize((h * m).sum(1) / m.sum(1).clamp(min=1e-9), dim=-1).cpu())
    emb = torch.cat(embs).numpy().astype(np.float32)
    revision = getattr(model.config, "_commit_hash", None)
    np.savez(args.out, uids=np.array(df["uid"].astype(str).tolist()), emb=emb, model=MODEL, revision=str(revision))
    print(json.dumps({"n": len(df), "dim": emb.shape[1], "model": MODEL, "revision": revision}))


if __name__ == "__main__":
    main()
