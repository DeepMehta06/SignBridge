"""Controlled pilot training on cached cohorts with a fixed optimizer-step budget.

Differences from the full-run ``Trainer`` are deliberate and limited to experiment control:
reads the derived pose cache, trains for a fixed number of optimizer steps with a budget-scaled
warmup (same warmup + inverse-sqrt family and the same pose/T5 peak LRs, AdamW settings, bf16,
gradient checkpointing, clipping and label smoothing), seeds every RNG, optionally adds a
pose-text alignment loss, and evaluates unsmoothed dev NLL under grounding interventions on a
fixed schedule. Accumulation groups may span epoch boundaries so every optimizer step sees exactly
``grad_accum`` micro-batches. Checkpoints go to ``ckpt_dir`` (outside OneDrive); logs to ``out_dir``.
``save_steps`` writes model-only snapshots at intermediate steps; ``step_sleep_s`` idles the GPU after
every optimizer step and ``cpu_threads`` caps intra-op CPU threads, trading wall time for lower
sustained thermal load without changing the optimization trajectory.
"""

from __future__ import annotations

import json
import math
import random
import subprocess
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.optim import AdamW
from torch.utils.data import DataLoader

from backend.core.logger import get_logger
from backend.phase3.constants import (
    ADAM_BETAS,
    ADAM_EPS,
    GRADIENT_CLIP_NORM,
    LABEL_SMOOTHING,
    POSE_PEAK_LR,
    T5_MODEL_NAME,
    T5_PEAK_LR,
    WEIGHT_DECAY,
)
from backend.phase3.data.batch_sampler import LengthBucketBatchSampler
from backend.phase3.data.cached_dataset import CachedPoseDataset
from backend.phase3.data.collator import Phase3Collator
from backend.phase3.data.tokenizer import Phase3Tokenizer
from backend.phase3.evaluation import grounding as G
from backend.phase3.models.alignment import info_nce
from backend.phase3.models.translator import ModelVariant, Phase3Translator
from backend.phase3.training.scheduler import WarmupInverseSqrtScheduler

logger = get_logger(__name__)


@dataclass
class PilotConfig:
    exp_id: str
    train_manifest: str
    dev_manifest: str
    cache_dir: str
    out_dir: str
    ckpt_dir: str
    variant: dict = field(default_factory=dict)
    seed: int = 42
    max_steps: int = 1000
    batch_size: int = 8
    grad_accum: int = 4
    warmup_frac: float = 0.06
    pose_lr: float = POSE_PEAK_LR
    t5_lr: float = T5_PEAK_LR
    label_smoothing: float = LABEL_SMOOTHING
    align_lambda: float = 0.5
    align_temperature: float = 0.07
    text_bank: str | None = None
    duplicate_threshold: float = 0.9
    hard_negatives: str | None = None
    hard_negatives_k: int = 4
    eval_every: int = 100
    eval_clips: int = 1000
    log_every: int = 25
    num_workers: int = 2
    gradient_checkpointing: bool = True
    save_steps: list[int] = field(default_factory=list)
    step_sleep_s: float = 0.0
    cpu_threads: int | None = None

    @property
    def warmup_steps(self) -> int:
        return max(1, round(self.warmup_frac * self.max_steps))


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _git_state(repo: Path) -> dict:
    def run(*args):
        try:
            return subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True, timeout=30).stdout.strip()
        except Exception as e:
            return f"unavailable: {e}"

    return {"head": run("rev-parse", "HEAD"), "dirty": run("status", "--porcelain").splitlines()}


class _IndexCollator(Phase3Collator):
    def __call__(self, batch):
        out = super().__call__(batch)
        out["index"] = torch.tensor([b["index"] for b in batch], dtype=torch.long)
        return out


class PilotTrainer:
    def __init__(self, cfg: PilotConfig, device: str = "cuda"):
        if device != "cuda" or not torch.cuda.is_available():
            raise RuntimeError("Pilot training requires CUDA.")
        self.cfg, self.device = cfg, device
        self.variant = ModelVariant(**cfg.variant)
        self.out_dir, self.ckpt_dir = Path(cfg.out_dir), Path(cfg.ckpt_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)

        if cfg.cpu_threads:
            torch.set_num_threads(cfg.cpu_threads)
        seed_everything(cfg.seed)
        self.tok = Phase3Tokenizer()
        self.model = Phase3Translator.from_pretrained(T5_MODEL_NAME, self.variant).to(device)
        self.model.set_gradient_checkpointing(cfg.gradient_checkpointing)

        self.train_ds = CachedPoseDataset(cfg.train_manifest, cfg.cache_dir, self.tok)
        self.sampler = LengthBucketBatchSampler(self.train_ds.lengths, cfg.batch_size, shuffle=True, seed=cfg.seed)
        self.loader = DataLoader(
            self.train_ds,
            batch_sampler=self.sampler,
            collate_fn=_IndexCollator(self.tok.pad_token_id),
            num_workers=cfg.num_workers,
            pin_memory=True,
            persistent_workers=cfg.num_workers > 0,
        )

        self.optimizer = AdamW(
            [
                {"params": self.model.pose_parameters(), "lr_scale": 1.0},
                {"params": self.model.t5_parameters(), "lr_scale": cfg.t5_lr / cfg.pose_lr},
            ],
            lr=cfg.pose_lr, betas=ADAM_BETAS, eps=ADAM_EPS, weight_decay=WEIGHT_DECAY,
        )
        self.scheduler = WarmupInverseSqrtScheduler(self.optimizer, peak_lr=cfg.pose_lr, warmup_steps=cfg.warmup_steps)

        self.bank = self.bank_dup = None
        if self.variant.align_mode == "frozen_text":
            self._load_text_bank()
        self.norm_texts = self.train_ds.df["text"].astype(str).str.strip().str.lower().to_numpy()
        self.hard = None
        if cfg.hard_negatives:
            if self.variant.align_mode != "shared_t5":
                raise ValueError("hard_negatives is implemented for align_mode='shared_t5' only")
            table = json.loads(Path(cfg.hard_negatives).read_text(encoding="utf-8"))["negatives"]
            self.hard = [table.get(str(u), []) for u in self.train_ds.df["uid"]]
            self.hard_rng = random.Random(cfg.seed)
        self._prepare_dev()

    def _load_text_bank(self) -> None:
        z = np.load(self.cfg.text_bank, allow_pickle=False)
        emb = dict(zip(z["uids"].tolist(), z["emb"]))
        rows = np.stack([emb[u] for u in self.train_ds.df["uid"]]).astype(np.float32)
        self.bank = F.normalize(torch.from_numpy(rows).to(self.device), dim=-1)
        if self.bank.shape[1] != self.variant.align_text_dim:
            raise ValueError(f"text bank dim {self.bank.shape[1]} != align_text_dim {self.variant.align_text_dim}")
        norm_text = self.train_ds.df["text"].astype(str).str.strip().str.lower().to_numpy()
        _, self.text_id = np.unique(norm_text, return_inverse=True)
        self.text_id = torch.from_numpy(self.text_id).to(self.device)

    def _prepare_dev(self) -> None:
        dev = pd.read_csv(self.cfg.dev_manifest).head(self.cfg.eval_clips)
        self.dev_uids = dev["uid"].astype(str).tolist()
        self.dev_groups = dev["source_group"].astype(str).to_numpy()
        self.dev_samples = G.load_cached(self.cfg.cache_dir, self.dev_uids)
        self.dev_targets = [self.tok.encode(str(t)).input_ids for t in dev["text"]]
        lengths = np.array([s["body"].shape[0] for s in self.dev_samples])
        self.dev_lm = G.length_matched_partner(lengths, self.dev_groups, seed=0)
        self.dev_ss = G.same_source_partner(lengths, self.dev_groups, seed=7)

    def _align_loss(self, memory, src_pad, batch) -> torch.Tensor:
        z = self.model.pose_embedding(memory, src_pad)
        idx = batch["index"].to(self.device)
        if self.variant.align_mode == "frozen_text":
            sim = self.bank[idx] @ self.bank.T
            ignore = (sim > self.cfg.duplicate_threshold) | (self.text_id[idx][:, None] == self.text_id[None, :])
            return info_nce(z, self.bank, idx, self.cfg.align_temperature, ignore)
        ids = batch["target_ids"].to(self.device)
        tpad = batch["target_key_padding_mask"].to(self.device)
        zt = self.model.text_embedding(ids[:, 1:], tpad[:, 1:])
        texts = self.norm_texts[batch["index"].numpy()]
        cand_texts = list(texts)
        if self.hard is not None:
            extra = []
            for i in batch["index"].tolist():
                pool = self.hard[i]
                extra += self.hard_rng.sample(pool, min(self.cfg.hard_negatives_k, len(pool)))
            if extra:
                enc = [self.tok.encode(t).input_ids[1:] for t in extra]
                h_ids, h_pad = G.collate_targets(enc, self.tok.pad_token_id, self.device)
                zt = torch.cat([zt, self.model.text_embedding(h_ids, h_pad)])
                cand_texts += [t.strip().lower() for t in extra]
        cand = np.array(cand_texts, dtype=object)
        same = torch.from_numpy(texts[:, None] == cand[None, :]).to(self.device)
        if zt.shape[0] < 2:
            return z.sum() * 0.0
        return info_nce(z, zt, torch.arange(z.shape[0], device=self.device), self.cfg.align_temperature, same)

    def _micro_step(self, batch, measure_grads: bool) -> dict:
        b = {k: v.to(self.device, non_blocking=True) for k, v in batch.items() if torch.is_tensor(v)}
        ids, tpad = b["target_ids"], b["target_key_padding_mask"]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            memory = self.model.encode(b["body"], b["body_valid"], b["hands"], b["hands_valid"], b["face"], b["face_valid"], b["src_key_padding_mask"])
            logits = self.model.decode(ids[:, :-1], memory, b["src_key_padding_mask"], tpad[:, :-1])
            ce = F.cross_entropy(
                logits.float().reshape(-1, logits.shape[-1]), ids[:, 1:].reshape(-1),
                ignore_index=self.tok.pad_token_id, label_smoothing=self.cfg.label_smoothing,
            )
            align = self._align_loss(memory, b["src_key_padding_mask"], batch) if self.variant.align_mode != "none" else None
        total = ce if align is None else ce + self.cfg.align_lambda * align
        stats = {"ce": float(ce), "align": None if align is None else float(align)}
        if measure_grads:
            g_ce = torch.autograd.grad(ce, memory, retain_graph=True)[0]
            stats["grad_memory_ce"] = float(g_ce.float().norm())
            if align is not None:
                g_al = torch.autograd.grad(self.cfg.align_lambda * align, memory, retain_graph=True)[0]
                stats["grad_memory_align"] = float(g_al.float().norm())
        (total / self.cfg.grad_accum).backward()
        stats["frames"] = int((~batch["src_key_padding_mask"]).sum())
        stats["tokens"] = int((~batch["target_key_padding_mask"][:, 1:]).sum())
        stats["samples"] = len(batch["uid"])
        return stats

    @torch.no_grad()
    def evaluate_dev(self) -> dict:
        self.model.eval()
        pad = self.tok.pad_token_id
        base, ntok = G.score_nll(self.model, self.dev_samples, self.dev_targets, pad, self.device)
        lm, _ = G.score_nll(self.model, [self.dev_samples[j] for j in self.dev_lm], self.dev_targets, pad, self.device)
        has = self.dev_ss >= 0
        ss, _ = G.score_nll(self.model, [self.dev_samples[j] if j >= 0 else self.dev_samples[i] for i, j in enumerate(self.dev_ss)], self.dev_targets, pad, self.device)
        rev, _ = G.score_nll(self.model, [G.reverse_time(s) for s in self.dev_samples], self.dev_targets, pad, self.device)
        self.model.train()
        micro = lambda s, m=slice(None): float(s[m].sum() / ntok[m].sum())
        return {
            "dev_nll": micro(base),
            "dev_delta_length_matched": micro(lm) - micro(base),
            "dev_delta_same_source": micro(ss, has) - micro(base, has),
            "dev_delta_time_reversed": micro(rev) - micro(base),
            "dev_n_same_source": int(has.sum()),
        }

    def save(self, path: Path, step: int, extra: dict | None = None, model_only: bool = False) -> None:
        state = {
            "model_state_dict": self.model.state_dict(),
            **({} if model_only else {
                "optimizer_state_dict": self.optimizer.state_dict(),
                "scheduler_state_dict": self.scheduler.state_dict(),
            }),
            "global_step": step,
            "variant": self.variant.to_dict(),
            "pilot_config": asdict(self.cfg),
            "architecture": {
                "vocab_size": self.model.vocab_size, "t5_model": T5_MODEL_NAME,
                "hidden_dim": self.model.hidden_dim, "pad_token_id": self.model.pad_token_id,
                "bos_token_id": self.model.bos_token_id, "eos_token_id": self.model.eos_token_id,
            },
            **(extra or {}),
        }
        tmp = path.with_suffix(".pt.partial")
        torch.save(state, tmp)
        tmp.replace(path)

    def _write_manifest(self, status: str, extra: dict) -> None:
        repo = Path(__file__).resolve().parents[3]
        n_params = sum(p.numel() for p in self.model.parameters())
        manifest = {
            "exp_id": self.cfg.exp_id,
            "status": status,
            "config": asdict(self.cfg),
            "warmup_steps": self.cfg.warmup_steps,
            "variant": self.variant.to_dict(),
            "git": _git_state(repo),
            "params_total": n_params,
            "params_pose_side": sum(p.numel() for p in self.model.pose_parameters()),
            "versions": {"torch": torch.__version__, "cuda": torch.version.cuda},
            "gpu": torch.cuda.get_device_name(0),
            "cache_schema": json.loads((Path(self.cfg.cache_dir) / "schema.json").read_text()),
            **extra,
        }
        (self.out_dir / "experiment.json").write_text(json.dumps(manifest, indent=2, default=str))

    def train(self) -> dict:
        cfg = self.cfg
        self._write_manifest("running", {})
        self.model.train()
        curve, log_rows = [], []
        totals = {"samples": 0, "frames": 0, "tokens": 0}
        step, micro, epoch = 0, 0, 0
        t0 = time.time()
        torch.cuda.reset_peak_memory_stats()
        window = []
        slept = 0.0
        ev = self.evaluate_dev()
        curve.append({"step": 0, "epoch": 0.0, "wall_s": 0.0, **totals, **ev})
        logger.info(f"[{cfg.exp_id}] step 0 {ev}")
        self.optimizer.zero_grad(set_to_none=True)
        while step < cfg.max_steps:
            self.sampler.set_epoch(epoch)
            for batch in self.loader:
                measure = (micro % cfg.grad_accum == 0) and ((step + 1) % cfg.log_every == 0)
                st = self._micro_step(batch, measure)
                for k in totals:
                    totals[k] += st[k]
                window.append(st)
                micro += 1
                if micro % cfg.grad_accum:
                    continue
                gn = torch.nn.utils.clip_grad_norm_(self.model.parameters(), GRADIENT_CLIP_NORM)
                self.optimizer.step()
                self.optimizer.zero_grad(set_to_none=True)
                self.scheduler.step()
                step += 1
                if step in cfg.save_steps:
                    self.save(self.ckpt_dir / f"step_{step:05d}.pt", step,
                              {"epoch": totals["samples"] / len(self.train_ds), "processed": dict(totals)}, model_only=True)
                if cfg.step_sleep_s > 0:
                    time.sleep(cfg.step_sleep_s)
                    slept += cfg.step_sleep_s
                if step % cfg.log_every == 0:
                    row = {
                        "step": step,
                        "epoch": totals["samples"] / len(self.train_ds),
                        "train_ce_smoothed": float(np.mean([w["ce"] for w in window])),
                        "train_align": None if window[0]["align"] is None else float(np.mean([w["align"] for w in window])),
                        "grad_norm_preclip": float(gn),
                        "lr_pose": self.scheduler.get_last_lr()[0],
                        "wall_s": time.time() - t0,
                        "peak_vram_gb": torch.cuda.max_memory_allocated() / 1e9,
                        **{k: v for w in window for k, v in w.items() if k.startswith("grad_memory")},
                    }
                    log_rows.append(row)
                    window = []
                    logger.info(f"[{cfg.exp_id}] {row}")
                if step % cfg.eval_every == 0 or step == cfg.max_steps:
                    ev = self.evaluate_dev()
                    curve.append({"step": step, "epoch": totals["samples"] / len(self.train_ds), "wall_s": time.time() - t0, **totals, **ev})
                    logger.info(f"[{cfg.exp_id}] eval step {step} {ev}")
                    pd.DataFrame(curve).to_csv(self.out_dir / "dev_curve.csv", index=False)
                    pd.DataFrame(log_rows).to_csv(self.out_dir / "train_log.csv", index=False)
                if step >= cfg.max_steps:
                    break
            epoch += 1
        wall = time.time() - t0
        self.save(self.ckpt_dir / "final.pt", step)
        summary = {
            "optimizer_steps": step,
            "micro_batches": micro,
            "epochs": totals["samples"] / len(self.train_ds),
            **{f"processed_{k}": v for k, v in totals.items()},
            "wall_clock_s": wall,
            "throttle_sleep_s": slept,
            "wall_clock_minus_throttle_s": wall - slept,
            "peak_vram_allocated_gb": torch.cuda.max_memory_allocated() / 1e9,
            "peak_vram_reserved_gb": torch.cuda.max_memory_reserved() / 1e9,
            "final_dev": curve[-1],
            "checkpoint": str(self.ckpt_dir / "final.pt"),
            "checkpoint_policy": "final step of the fixed budget",
            "snapshots": [str(self.ckpt_dir / f"step_{s:05d}.pt") for s in sorted(cfg.save_steps) if s <= step],
        }
        pd.DataFrame(curve).to_csv(self.out_dir / "dev_curve.csv", index=False)
        pd.DataFrame(log_rows).to_csv(self.out_dir / "train_log.csv", index=False)
        self._write_manifest("completed", {"summary": summary})
        return summary
