"""A2: teacher-forced conditional NLL under input interventions (D0-D10).

For every clip the reference tokens, decoder prefixes and label mask stay fixed; only the
encoder input changes. Reports unsmoothed per-sample (macro) and per-token (micro) NLL,
paired deltas versus the matched input, fraction of clips where the true pose helps, and
cluster-bootstrap CIs over source videos. Positive delta = the true input helps.

Usage:
    python scripts/phase3_diagnostics/conditional_nll.py --checkpoint <pt> \
        --manifest <csv> --cache-dir <dir> --out <dir> [--limit 64]
"""

from __future__ import annotations

import argparse
import json
import re
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from backend.phase3.data.tokenizer import Phase3Tokenizer
from backend.phase3.models.translator import Phase3Translator

ARRAYS = ("body", "body_valid", "hands", "hands_valid", "face", "face_valid")
UID_GROUP_RE = re.compile(r"^(.*?)-{1,2}(\d+)$")


def uid_group(uid: str) -> str:
    m = UID_GROUP_RE.match(uid)
    return m.group(1) if m else uid


def load_cache(cache_dir: Path, uids: list[str]) -> list[dict]:
    out = []
    for u in uids:
        with np.load(cache_dir / f"{u}.npz") as z:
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


@torch.no_grad()
def score(
    model,
    inputs: list[dict],
    targets: list[list[int]],
    pad_id: int,
    device,
    batch_size: int,
    zero_modality=None,
    adapter_const=None,
) -> tuple[np.ndarray, np.ndarray]:
    n = len(inputs)
    order = np.argsort([x["body"].shape[0] for x in inputs], kind="stable")
    nll_sum = np.zeros(n)
    n_tok = np.zeros(n, dtype=int)
    with hooks(model, zero_modality, adapter_const):
        for start in range(0, n, batch_size):
            idx = order[start : start + batch_size]
            b = collate([inputs[i] for i in idx], device)
            ids, tpad = collate_targets([targets[i] for i in idx], pad_id, device)
            dec_in, labels, dec_pad = ids[:, :-1], ids[:, 1:], tpad[:, :-1]
            label_mask = ~tpad[:, 1:]
            logits = model(
                b["body"], b["body_valid"], b["hands"], b["hands_valid"],
                b["face"], b["face_valid"], b["src_pad"], dec_in, dec_pad,
            )
            logp = F.log_softmax(logits.float(), dim=-1)
            tok = -logp.gather(-1, labels.unsqueeze(-1)).squeeze(-1) * label_mask
            nll_sum[idx] = tok.sum(1).cpu().numpy()
            n_tok[idx] = label_mask.sum(1).cpu().numpy()
    return nll_sum, n_tok


@torch.no_grad()
def mean_adapter_output(model, inputs, device, batch_size) -> torch.Tensor:
    total, count = None, 0
    captured = {}
    h = model.adapter.register_forward_hook(lambda m, i, o: captured.__setitem__("o", o))
    try:
        for start in range(0, len(inputs), batch_size):
            b = collate(inputs[start : start + batch_size], device)
            model.encode(
                b["body"], b["body_valid"], b["hands"], b["hands_valid"],
                b["face"], b["face_valid"], b["src_pad"],
            )
            o, valid = captured["o"].float(), (~b["src_pad"]).float().unsqueeze(-1)
            s = (o * valid).sum((0, 1))
            total = s if total is None else total + s
            count += valid.sum().item()
    finally:
        h.remove()
    return (total / count).view(1, 1, -1)


def cluster_bootstrap(delta_sum, ntok, base_sum, groups, rng, n_boot):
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--bin-size", type=int, default=10)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--fixed-length", type=int, default=0)
    args = ap.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    tok = Phase3Tokenizer()
    model = Phase3Translator.from_pretrained()
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict(state["model_state_dict"])
    model = model.to(device).eval()

    man = pd.read_csv(args.manifest)
    if args.limit:
        man = man.head(args.limit)
    uids = man["uid"].astype(str).tolist()
    groups = np.array([uid_group(u) for u in uids])
    samples = load_cache(Path(args.cache_dir), uids)
    lengths = np.array([s["body"].shape[0] for s in samples])
    targets = [tok.encode(str(t)).input_ids for t in man["text"]]
    n = len(uids)
    fixed_len = args.fixed_length or int(np.median(lengths))

    def run(name, inputs, **kw):
        t0 = time.time()
        s, c = score(model, inputs, targets, tok.pad_token_id, device, args.batch_size, **kw)
        print(f"{name}: micro={s.sum() / c.sum():.4f} ({time.time() - t0:.1f}s)", flush=True)
        return s, c

    results: dict[str, np.ndarray] = {}
    base_sum, ntok = run("D0_matched", samples)
    results["D0_matched"] = base_sum

    check = list(range(min(16, n)))
    single = np.array(
        [score(model, [samples[i]], [targets[i]], tok.pad_token_id, device, 1)[0][0] for i in check]
    )
    padding_max_abs = float(np.max(np.abs(single - base_sum[check])))

    bins = length_bins(lengths, args.bin_size)
    for seed in args.seeds:
        rng = np.random.default_rng(seed)
        perm = derangement(np.arange(n), groups, rng)
        results[f"D1_wrong_pose_unrestricted_s{seed}"] = run(
            f"D1 s{seed}", [samples[j] for j in perm]
        )[0]
        partner = np.empty(n, int)
        for members in bins:
            partner[members] = derangement(members, groups, rng)
        results[f"D2_wrong_pose_length_matched_s{seed}"] = run(
            f"D2 s{seed}", [samples[j] for j in partner]
        )[0]
        results[f"D5_time_permuted_s{seed}"] = run(
            f"D5 s{seed}", [permute_time(s, rng) for s in samples]
        )[0]

    ss_partner = np.full(n, -1)
    rng = np.random.default_rng(7)
    for i in range(n):
        cands = [
            j for j in np.flatnonzero(groups == groups[i])
            if j != i and abs(lengths[j] - lengths[i]) <= max(3, int(0.15 * lengths[i]))
        ]
        if cands:
            ss_partner[i] = rng.choice(cands)
    has_ss = ss_partner >= 0
    ss_inputs = [samples[ss_partner[i]] if has_ss[i] else samples[i] for i in range(n)]
    results["D2s_same_source_length_close"] = run("D2s", ss_inputs)[0]

    results["D3_zero_coords_keep_validity"] = run("D3", [zero_coords(s) for s in samples])[0]
    results["D4_constant_pose_repeated"] = run(
        "D4", [constant_pose(s, s["body"].shape[0]) for s in samples]
    )[0]
    results["D5r_time_reversed"] = run("D5r", [reverse_time(s) for s in samples])[0]
    for m, tag in (("hands", "D6"), ("face", "D7"), ("body", "D8")):
        results[f"{tag}_{m}_absent_input"] = run(
            f"{tag} input", [drop_modality_input(s, m) for s in samples]
        )[0]
        results[f"{tag}_{m}_dropped_embedding"] = run(
            f"{tag} emb", samples, zero_modality=m
        )[0]
    const = mean_adapter_output(model, samples, device, args.batch_size)
    results["D9_constant_representation_same_length"] = run(
        "D9", samples, adapter_const=const
    )[0]
    fixed = [{k: v[:1].repeat(fixed_len, 0) for k, v in samples[0].items()}] * n
    results["D10_constant_representation_fixed_length"] = run(
        "D10", fixed, adapter_const=const
    )[0]

    rng = np.random.default_rng(99)
    summary = {}
    for name, s in results.items():
        mask = has_ss if name.startswith("D2s") else np.ones(n, bool)
        d = s[mask] - base_sum[mask]
        ci_macro, ci_micro = cluster_bootstrap(
            d, ntok[mask], base_sum[mask], groups[mask], rng, args.n_boot
        )
        summary[name] = {
            "n": int(mask.sum()),
            "nll_macro": float((s[mask] / ntok[mask]).mean()),
            "nll_micro": float(s[mask].sum() / ntok[mask].sum()),
            "delta_macro": float((d / ntok[mask]).mean()),
            "delta_micro": float(d.sum() / ntok[mask].sum()),
            "delta_macro_ci95": ci_macro,
            "delta_micro_ci95": ci_micro,
            "frac_true_input_better": float(np.mean(d > 0)),
        }

    per_sample = pd.DataFrame(
        {"uid": uids, "group": groups, "src_length": lengths, "n_tokens": ntok}
        | {f"nll_{k}": v / ntok for k, v in results.items()}
    )
    per_sample["same_source_partner_available"] = has_ss
    per_sample.to_csv(out / "per_sample_nll.csv", index=False)
    meta = {
        "checkpoint": str(args.checkpoint),
        "checkpoint_epoch": state.get("epoch"),
        "checkpoint_global_step": state.get("global_step"),
        "n_clips": n,
        "n_source_groups": int(len(np.unique(groups))),
        "precision": "fp32, tf32 disabled, model.eval()",
        "nll": "unsmoothed token NLL over labels target_ids[:,1:] (EOS included, pad excluded)",
        "fixed_length_for_D10": fixed_len,
        "padding_invariance_max_abs_nll_sum_diff_batch_vs_single": padding_max_abs,
        "conditions": summary,
    }
    (out / "conditional_nll.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
