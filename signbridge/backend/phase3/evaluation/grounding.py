"""Grounding diagnostics shared by the pilot trainer, evaluator and diagnostic scripts.

Teacher-forced unsmoothed NLL of fixed references under input interventions (wrong clip,
length-matched wrong clip, same-source wrong clip, time permutation/reversal, modality removal,
constant representation), likelihood-ranking retrieval with a cohort-marginal PMI score, and
shared-T5 embedding retrieval. Samples are dicts of the six preprocessed arrays (numpy).
"""

from __future__ import annotations

from contextlib import contextmanager

import numpy as np
import torch
import torch.nn.functional as F

from backend.phase3.models.translator import Phase3Translator

ARRAYS = ("body", "body_valid", "hands", "hands_valid", "face", "face_valid")


def load_cached(cache_dir, uids) -> list[dict]:
    out = []
    for u in uids:
        with np.load(f"{cache_dir}/{u}.npz") as z:
            out.append({k: z[k].astype(np.float32) for k in ARRAYS})
    return out


def derangement(idx, groups, rng, tries=500):
    for _ in range(tries):
        perm = rng.permutation(idx)
        if np.all(perm != idx) and np.all(groups[perm] != groups[idx]):
            return perm
    for _ in range(tries):
        perm = rng.permutation(idx)
        if np.all(perm != idx):
            return perm
    return np.roll(idx, 1)


def length_bins(lengths, bin_size):
    order = np.argsort(lengths, kind="stable")
    return np.array_split(order, max(1, len(order) // bin_size))


def length_matched_partner(lengths, groups, seed, bin_size=10) -> np.ndarray:
    rng = np.random.default_rng(seed)
    partner = np.empty(len(lengths), int)
    for members in length_bins(lengths, bin_size):
        partner[members] = derangement(members, groups, rng)
    return partner


def same_source_partner(lengths, groups, seed) -> np.ndarray:
    """Another clip of the same source within max(3, 15%) length, or -1."""
    rng = np.random.default_rng(seed)
    partner = np.full(len(lengths), -1)
    for i in range(len(lengths)):
        cands = [
            j for j in np.flatnonzero(groups == groups[i])
            if j != i and abs(lengths[j] - lengths[i]) <= max(3, int(0.15 * lengths[i]))
        ]
        if cands:
            partner[i] = rng.choice(cands)
    return partner


def best_frame(sample: dict) -> int:
    score = sample["body_valid"].sum(1) + sample["hands_valid"].sum(1) + sample["face_valid"].sum(1)
    return int(np.argmax(score))


def constant_pose(sample: dict, length: int) -> dict:
    t = best_frame(sample)
    return {k: np.repeat(sample[k][t : t + 1], length, axis=0) for k in ARRAYS}


def zero_coords(sample: dict) -> dict:
    out = dict(sample)
    for k in ("body", "hands", "face"):
        out[k] = np.zeros_like(sample[k])
    return out


def drop_modality_input(sample: dict, modality: str) -> dict:
    out = dict(sample)
    out[modality] = np.zeros_like(sample[modality])
    out[f"{modality}_valid"] = np.zeros_like(sample[f"{modality}_valid"])
    return out


def permute_time(sample: dict, rng) -> dict:
    perm = rng.permutation(sample["body"].shape[0])
    return {k: sample[k][perm] for k in ARRAYS}


def reverse_time(sample: dict) -> dict:
    return {k: sample[k][::-1].copy() for k in ARRAYS}


def collate(samples: list[dict], device) -> dict:
    lens = [s["body"].shape[0] for s in samples]
    t = max(lens)
    batch = {}
    for k in ARRAYS:
        arr = np.zeros((len(samples), t, samples[0][k].shape[1]), np.float32)
        for i, s in enumerate(samples):
            arr[i, : lens[i]] = s[k]
        batch[k] = torch.from_numpy(arr).to(device)
    pad = torch.ones(len(samples), t, dtype=torch.bool)
    for i, n in enumerate(lens):
        pad[i, :n] = False
    batch["src_pad"] = pad.to(device)
    return batch


def collate_targets(targets: list[list[int]], pad_id: int, device):
    s = max(len(x) for x in targets)
    ids = torch.full((len(targets), s), pad_id, dtype=torch.long)
    tpad = torch.ones(len(targets), s, dtype=torch.bool)
    for i, x in enumerate(targets):
        ids[i, : len(x)] = torch.tensor(x)
        tpad[i, : len(x)] = False
    return ids.to(device), tpad.to(device)


def encode_batch(model: Phase3Translator, b: dict) -> torch.Tensor:
    return model.encode(
        b["body"], b["body_valid"], b["hands"], b["hands_valid"], b["face"], b["face_valid"], b["src_pad"]
    )


@contextmanager
def hooks(model: Phase3Translator, zero_modality: str | None, adapter_const: torch.Tensor | None):
    handles = []
    if zero_modality is not None:
        enc = getattr(model.pose_encoder_stack, f"{zero_modality}_encoder")
        handles.append(enc.register_forward_hook(lambda m, i, o: torch.zeros_like(o)))
    if adapter_const is not None:
        handles.append(
            model.adapter.register_forward_hook(
                lambda m, i, o: adapter_const.to(o.dtype).expand_as(o).clone()
            )
        )
    try:
        yield
    finally:
        for h in handles:
            h.remove()


def token_nll(model, memory, src_pad, ids, tpad) -> tuple[torch.Tensor, torch.Tensor]:
    labels, label_mask = ids[:, 1:], ~tpad[:, 1:]
    logits = model.decode(ids[:, :-1], memory, src_pad, tpad[:, :-1])
    logp = F.log_softmax(logits.float(), dim=-1)
    tok = -logp.gather(-1, labels.unsqueeze(-1)).squeeze(-1) * label_mask
    return tok.sum(1), label_mask.sum(1)


@torch.no_grad()
def score_nll(model, inputs, targets, pad_id, device, batch_size=16, zero_modality=None, adapter_const=None):
    """Summed unsmoothed NLL and token count per sample (labels include EOS, exclude pad)."""
    n = len(inputs)
    order = np.argsort([x["body"].shape[0] for x in inputs], kind="stable")
    nll_sum, n_tok = np.zeros(n), np.zeros(n, dtype=int)
    with hooks(model, zero_modality, adapter_const):
        for start in range(0, n, batch_size):
            idx = order[start : start + batch_size]
            b = collate([inputs[i] for i in idx], device)
            ids, tpad = collate_targets([targets[i] for i in idx], pad_id, device)
            s, c = token_nll(model, encode_batch(model, b), b["src_pad"], ids, tpad)
            nll_sum[idx], n_tok[idx] = s.cpu().numpy(), c.cpu().numpy()
    return nll_sum, n_tok


@torch.no_grad()
def mean_adapter_output(model, inputs, device, batch_size=16) -> torch.Tensor:
    total, count, captured = None, 0, {}
    h = model.adapter.register_forward_hook(lambda m, i, o: captured.__setitem__("o", o))
    try:
        for start in range(0, len(inputs), batch_size):
            b = collate(inputs[start : start + batch_size], device)
            encode_batch(model, b)
            o, valid = captured["o"].float(), (~b["src_pad"]).float().unsqueeze(-1)
            s = (o * valid).sum((0, 1))
            total = s if total is None else total + s
            count += valid.sum().item()
    finally:
        h.remove()
    return (total / count).view(1, 1, -1)


def cluster_bootstrap(delta_sum, ntok, groups, rng, n_boot):
    uniq = np.unique(groups)
    members = {g: np.flatnonzero(groups == g) for g in uniq}
    macro_d = delta_sum / ntok
    macro, micro = [], []
    for _ in range(n_boot):
        s = np.concatenate([members[g] for g in rng.choice(uniq, len(uniq))])
        macro.append(macro_d[s].mean())
        micro.append(delta_sum[s].sum() / ntok[s].sum())
    q = lambda a: [float(np.quantile(a, 0.025)), float(np.quantile(a, 0.975))]
    return q(macro), q(micro)


def summarise_condition(cond_sum, base_sum, ntok, groups, mask, rng, n_boot) -> dict:
    d = cond_sum[mask] - base_sum[mask]
    ci_macro, ci_micro = cluster_bootstrap(d, ntok[mask], groups[mask], rng, n_boot)
    return {
        "n": int(mask.sum()),
        "nll_macro": float((cond_sum[mask] / ntok[mask]).mean()),
        "nll_micro": float(cond_sum[mask].sum() / ntok[mask].sum()),
        "delta_macro": float((d / ntok[mask]).mean()),
        "delta_micro": float(d.sum() / ntok[mask].sum()),
        "delta_macro_ci95": ci_macro,
        "delta_micro_ci95": ci_micro,
        "frac_true_input_better": float(np.mean(d > 0)),
    }


@torch.no_grad()
def likelihood_matrix(model, samples, targets, pad_id, device, cand_batch=128) -> np.ndarray:
    """L[i, j] = log P(target_j | clip_i), summed over tokens (teacher forced)."""
    n = len(samples)
    ids_all, tpad_all = collate_targets(targets, pad_id, device)
    L = np.zeros((n, n))
    for i in range(n):
        b = collate([samples[i]], device)
        mem = encode_batch(model, b)
        for s in range(0, n, cand_batch):
            ids, tpad = ids_all[s : s + cand_batch], tpad_all[s : s + cand_batch]
            k = ids.shape[0]
            nll, _ = token_nll(model, mem.expand(k, -1, -1), b["src_pad"].expand(k, -1), ids, tpad)
            L[i, s : s + k] = -nll.cpu().numpy()
    return L


def retrieval_metrics(score: np.ndarray, candidate_mask: np.ndarray | None = None) -> dict:
    """Rank of the diagonal among allowed candidates per row (higher score = better)."""
    n = score.shape[0]
    s = score.copy()
    if candidate_mask is not None:
        s = np.where(candidate_mask, s, -np.inf)
    diag = s[np.arange(n), np.arange(n)][:, None]
    ranks = 1 + (s > diag).sum(1)
    n_cand = (np.isfinite(s)).sum(1)
    return {
        "n_queries": int(n),
        "mean_candidates": float(n_cand.mean()),
        "r1": float(np.mean(ranks <= 1)),
        "r5": float(np.mean(ranks <= 5)),
        "r10": float(np.mean(ranks <= 10)),
        "mrr": float(np.mean(1.0 / ranks)),
        "median_rank": float(np.median(ranks)),
        "chance_r1": float(np.mean(1.0 / n_cand)),
        "chance_mrr": float(np.mean([np.mean(1.0 / np.arange(1, c + 1)) for c in n_cand])),
    }


def pmi(L: np.ndarray) -> np.ndarray:
    """log P(y_j|x_i) - log mean_k P(y_j|x_k): removes each sentence's prior probability."""
    m = L.max(0, keepdims=True)
    marginal = m + np.log(np.exp(L - m).mean(0, keepdims=True))
    return L - marginal


@torch.no_grad()
def embedding_matrix(model, samples, targets, pad_id, device, batch_size=32) -> np.ndarray:
    """Cosine of model.pose_embedding(clip_i) and shared-T5 text_embedding(target_j)."""
    zp, zt = [], []
    for s in range(0, len(samples), batch_size):
        b = collate(samples[s : s + batch_size], device)
        zp.append(model_pose_shared(model, b))
        ids, tpad = collate_targets(targets[s : s + batch_size], pad_id, device)
        zt.append(model.text_embedding(ids[:, 1:], tpad[:, 1:]))
    return (torch.cat(zp) @ torch.cat(zt).T).cpu().numpy()


def model_pose_shared(model, b) -> torch.Tensor:
    from backend.phase3.models.alignment import masked_mean_pool

    mem = encode_batch(model, b)
    return F.normalize(masked_mean_pool(mem, b["src_pad"]).float(), dim=-1)
