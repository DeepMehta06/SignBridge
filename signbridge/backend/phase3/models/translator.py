"""Phase 3 model: pose encoder stack -> adapter -> pretrained T5 -> vocab logits.

The pose stack (three modality encoders + fusion, 384-d per frame) is trained
from scratch. The adapter maps those frames into T5's embedding space and
they enter T5's encoder as ``inputs_embeds``; T5's own decoder then writes the
English text. Nothing in T5 is frozen: the trainer gives the pose side a
higher learning rate than T5 (see ``pose_parameters`` / ``t5_parameters``).

``ModelVariant`` switches on optional components; the default reproduces the baseline module
tree exactly, so baseline checkpoints keep loading. ``temporal_blocks`` inserts mask-aware
residual Conv1D blocks between fusion and the adapter. ``align_mode`` adds a training-only
pose-text alignment branch on the masked-mean-pooled T5 encoder states: ``shared_t5`` encodes the
target text with the same T5 encoder (Shrestha & Zhang, WSLP 2026); ``frozen_text`` projects pose
states into a precomputed frozen sentence-embedding space. Inference never needs target text.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import T5Config, T5ForConditionalGeneration

from backend.phase3.constants import DROPOUT, FUSION_DIM, T5_MODEL_NAME
from backend.phase3.models.alignment import AlignmentHead, masked_mean_pool
from backend.phase3.models.pose_encoder import PoseEncoderStack
from backend.phase3.models.temporal import TemporalEncoder

ALIGN_MODES = ("none", "shared_t5", "frozen_text")


@dataclass(frozen=True)
class ModelVariant:
    temporal_blocks: int = 0
    temporal_kernel: int = 5
    temporal_dropout: float = DROPOUT
    align_mode: str = "none"
    align_text_dim: int = 384

    def __post_init__(self):
        if self.align_mode not in ALIGN_MODES:
            raise ValueError(f"align_mode must be one of {ALIGN_MODES}, got {self.align_mode!r}")
        if self.temporal_blocks < 0:
            raise ValueError("temporal_blocks must be >= 0")

    def to_dict(self) -> dict:
        return asdict(self)


class PoseAdapter(nn.Module):
    """Linear projection into T5's hidden size, scaled to match T5's embeddings.

    T5 embeddings are far larger than unit-variance activations. The LayerNorm
    gain starts at the embedding std so the pose frames arrive on the same
    scale the pretrained encoder was trained on.
    """

    def __init__(self, hidden_dim: int, init_scale: float, dropout: float = DROPOUT):
        super().__init__()
        self.proj = nn.Linear(FUSION_DIM, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)
        nn.init.constant_(self.norm.weight, init_scale)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.norm(self.proj(x)))


class Phase3Translator(nn.Module):
    def __init__(self, t5: T5ForConditionalGeneration, variant: ModelVariant | None = None):
        super().__init__()
        self.variant = variant or ModelVariant()
        self.t5 = t5
        cfg = t5.config
        self.vocab_size = cfg.vocab_size
        self.pad_token_id = cfg.pad_token_id
        self.bos_token_id = cfg.decoder_start_token_id
        self.eos_token_id = cfg.eos_token_id
        self.hidden_dim = cfg.d_model

        self.pose_encoder_stack = PoseEncoderStack()
        embed_std = float(t5.get_input_embeddings().weight.detach().float().std())
        self.adapter = PoseAdapter(cfg.d_model, init_scale=embed_std)
        v = self.variant
        self.temporal = (
            TemporalEncoder(FUSION_DIM, v.temporal_blocks, v.temporal_kernel, v.temporal_dropout)
            if v.temporal_blocks
            else None
        )
        self.align_head = (
            AlignmentHead(cfg.d_model, v.align_text_dim) if v.align_mode == "frozen_text" else None
        )
        self._gradient_checkpointing = False

    @classmethod
    def from_pretrained(
        cls, name: str = T5_MODEL_NAME, variant: ModelVariant | None = None
    ) -> "Phase3Translator":
        return cls(T5ForConditionalGeneration.from_pretrained(name), variant)

    @classmethod
    def from_config(
        cls, config: T5Config, variant: ModelVariant | None = None
    ) -> "Phase3Translator":
        return cls(T5ForConditionalGeneration(config), variant)

    def pose_parameters(self):
        extra = [
            *(self.temporal.parameters() if self.temporal is not None else []),
            *(self.align_head.parameters() if self.align_head is not None else []),
        ]
        return [*self.pose_encoder_stack.parameters(), *extra, *self.adapter.parameters()]

    def t5_parameters(self):
        return list(self.t5.parameters())

    def set_gradient_checkpointing(self, enabled: bool) -> None:
        self._gradient_checkpointing = enabled
        if enabled:
            self.t5.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
        else:
            self.t5.gradient_checkpointing_disable()

    def encode(
        self,
        body: torch.Tensor,
        body_valid: torch.Tensor,
        hands: torch.Tensor,
        hands_valid: torch.Tensor,
        face: torch.Tensor,
        face_valid: torch.Tensor,
        src_key_padding_mask: torch.Tensor,
    ) -> torch.Tensor:
        x = self.pose_encoder_stack(
            body, body_valid, hands, hands_valid, face, face_valid
        )
        if self.temporal is not None:
            x = self.temporal(x, src_key_padding_mask)
        x = self.adapter(x)
        out = self.t5.encoder(
            inputs_embeds=x,
            attention_mask=(~src_key_padding_mask).long(),
            use_cache=False,
        )
        return out.last_hidden_state

    def pose_embedding(
        self, memory: torch.Tensor, src_key_padding_mask: torch.Tensor
    ) -> torch.Tensor:
        """Pooled, L2-normalised pose representation in the alignment space."""
        pooled = masked_mean_pool(memory, src_key_padding_mask)
        if self.align_head is not None:
            return self.align_head(pooled)
        return F.normalize(pooled.float(), dim=-1, eps=1e-6)

    def text_embedding(
        self, input_ids: torch.Tensor, text_key_padding_mask: torch.Tensor
    ) -> torch.Tensor:
        """Shared-T5-encoder text representation (training and evaluation probes only)."""
        out = self.t5.encoder(
            input_ids=input_ids,
            attention_mask=(~text_key_padding_mask).long(),
            use_cache=False,
        )
        pooled = masked_mean_pool(out.last_hidden_state, text_key_padding_mask)
        return F.normalize(pooled.float(), dim=-1, eps=1e-6)

    def decode(
        self,
        target_ids: torch.Tensor,
        memory: torch.Tensor,
        memory_key_padding_mask: torch.Tensor,
        target_key_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        out = self.t5.decoder(
            input_ids=target_ids,
            attention_mask=(
                None
                if target_key_padding_mask is None
                else (~target_key_padding_mask).long()
            ),
            encoder_hidden_states=memory,
            encoder_attention_mask=(~memory_key_padding_mask).long(),
            use_cache=False,
        )
        hidden = out.last_hidden_state
        if self.t5.config.tie_word_embeddings:
            hidden = hidden * (self.hidden_dim**-0.5)
        return self.t5.lm_head(hidden)

    def forward(
        self,
        body: torch.Tensor,
        body_valid: torch.Tensor,
        hands: torch.Tensor,
        hands_valid: torch.Tensor,
        face: torch.Tensor,
        face_valid: torch.Tensor,
        src_key_padding_mask: torch.Tensor,
        decoder_input_ids: torch.Tensor,
        target_key_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Teacher-forced training forward. Returns logits (B, S, vocab_size)."""
        memory = self.encode(
            body, body_valid, hands, hands_valid, face, face_valid, src_key_padding_mask
        )
        return self.decode(
            decoder_input_ids, memory, src_key_padding_mask, target_key_padding_mask
        )

    @torch.no_grad()
    def generate_greedy(
        self,
        body: torch.Tensor,
        body_valid: torch.Tensor,
        hands: torch.Tensor,
        hands_valid: torch.Tensor,
        face: torch.Tensor,
        face_valid: torch.Tensor,
        src_key_padding_mask: torch.Tensor,
        max_length: int,
    ) -> torch.Tensor:
        self.eval()
        memory = self.encode(
            body, body_valid, hands, hands_valid, face, face_valid, src_key_padding_mask
        )
        bsz = body.shape[0]
        device = body.device
        ids = torch.full((bsz, 1), self.bos_token_id, dtype=torch.long, device=device)
        finished = torch.zeros(bsz, dtype=torch.bool, device=device)
        for _ in range(max_length - 1):
            logits = self.decode(ids, memory, src_key_padding_mask)
            next_ids = logits[:, -1, :].argmax(dim=-1, keepdim=True)
            next_ids = torch.where(
                finished.unsqueeze(1),
                torch.full_like(next_ids, self.pad_token_id),
                next_ids,
            )
            ids = torch.cat([ids, next_ids], dim=1)
            finished = finished | (next_ids.squeeze(1) == self.eos_token_id)
            if finished.all():
                break
        return ids
