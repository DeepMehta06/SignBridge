import pytest
import torch

from backend.phase3.models.alignment import info_nce, masked_mean_pool
from backend.phase3.models.temporal import TemporalEncoder
from backend.phase3.models.translator import ModelVariant, Phase3Translator
from backend.phase3.tests.test_model_forward import make_batch, tiny_t5_config

DIM = 384


def encoder(blocks=2, kernel=5):
    torch.manual_seed(0)
    return TemporalEncoder(DIM, blocks, kernel, dropout=0.0).eval()


def pad_mask(lengths, t):
    return torch.arange(t)[None, :] >= torch.tensor(lengths)[:, None]


class TestTemporalEncoder:
    def test_shape_and_padded_frames_zero(self):
        enc = encoder()
        x = torch.randn(3, 9, DIM)
        pad = pad_mask([9, 4, 1], 9)
        y = enc(x, pad)
        assert y.shape == x.shape
        assert torch.all(y[pad] == 0)
        assert torch.isfinite(y).all()

    def test_valid_output_invariant_to_extra_padding_and_garbage(self):
        enc = encoder()
        x = torch.randn(1, 6, DIM)
        alone = enc(x, pad_mask([6], 6))
        padded = torch.cat([x, 1e3 * torch.randn(1, 10, DIM)], dim=1)
        batched = enc(padded, pad_mask([6], 16))
        torch.testing.assert_close(batched[:, :6], alone, atol=1e-5, rtol=1e-5)

    def test_invariant_to_other_sample_in_batch(self):
        enc = encoder()
        a = torch.randn(1, 5, DIM)
        other = torch.randn(1, 12, DIM)
        a_pad = torch.cat([a, torch.zeros(1, 7, DIM)], dim=1)
        y = enc(torch.cat([a_pad, other]), pad_mask([5, 12], 12))
        torch.testing.assert_close(y[0, :5], enc(a, pad_mask([5], 5))[0], atol=1e-5, rtol=1e-5)

    def test_length_one_clip(self):
        y = encoder()(torch.randn(2, 1, DIM), pad_mask([1, 1], 1))
        assert y.shape == (2, 1, DIM) and torch.isfinite(y).all()

    def test_order_sensitive_unlike_pointwise_map(self):
        enc = encoder()
        x = torch.randn(1, 11, DIM)
        pad = pad_mask([11], 11)
        rev = enc(x.flip(1), pad).flip(1)
        assert not torch.allclose(enc(x, pad), rev, atol=1e-4)

    def test_receptive_field(self):
        assert encoder(2, 5).receptive_field == 9
        assert encoder(3, 3).receptive_field == 7

    def test_even_kernel_rejected(self):
        with pytest.raises(ValueError):
            TemporalEncoder(DIM, 1, 4)


class TestAlignment:
    def test_masked_mean_pool_ignores_padding(self):
        x = torch.tensor([[[1.0], [3.0], [100.0]]])
        assert masked_mean_pool(x, pad_mask([2], 3)).item() == pytest.approx(2.0)

    def test_info_nce_prefers_true_pairs(self):
        z = torch.eye(4)
        good = info_nce(z, z, torch.arange(4), 0.07)
        bad = info_nce(z, z.roll(1, 0), torch.arange(4), 0.07)
        assert good < 0.01 < bad

    def test_ignored_duplicates_are_not_negatives(self):
        pose = torch.tensor([[1.0, 0.0], [1.0, 0.0]])
        text = torch.tensor([[1.0, 0.0], [1.0, 0.0]])
        ignore = torch.ones(2, 2, dtype=torch.bool)
        assert info_nce(pose, text, torch.arange(2), 0.07, ignore).item() == pytest.approx(0.0, abs=1e-6)
        assert info_nce(pose, text, torch.arange(2), 0.07).item() == pytest.approx(0.6931, abs=1e-3)

    def test_single_candidate_rejected(self):
        with pytest.raises(ValueError):
            info_nce(torch.randn(1, 4), torch.randn(1, 4), torch.zeros(1, dtype=torch.long), 0.07)

    def test_gradients_finite_and_text_can_be_frozen(self):
        pose = torch.randn(4, 8, requires_grad=True)
        text = torch.randn(10, 8)
        info_nce(pose, text, torch.tensor([0, 3, 5, 9]), 0.07).backward()
        assert torch.isfinite(pose.grad).all() and pose.grad.abs().sum() > 0


def variant_model(**kw):
    torch.manual_seed(0)
    return Phase3Translator.from_config(tiny_t5_config(), ModelVariant(**kw))


class TestTranslatorVariants:
    def test_default_variant_keeps_baseline_state_dict(self):
        base = Phase3Translator.from_config(tiny_t5_config())
        assert set(variant_model().state_dict()) == set(base.state_dict())

    def test_pose_init_identical_across_variants(self):
        a, b = variant_model(), variant_model(temporal_blocks=2, align_mode="frozen_text")
        for k, v in a.pose_encoder_stack.state_dict().items():
            torch.testing.assert_close(v, b.pose_encoder_stack.state_dict()[k])
        torch.testing.assert_close(a.adapter.proj.weight, b.adapter.proj.weight)

    @pytest.mark.parametrize("kw", [{"temporal_blocks": 2}, {"align_mode": "shared_t5"}, {"temporal_blocks": 2, "align_mode": "frozen_text", "align_text_dim": 16}])
    def test_forward_backward_reaches_new_parts(self, kw):
        m = variant_model(**kw).train()
        b = make_batch(bsz=3, t=7, s=5)
        b["src_pad"][1, 4:] = True
        logits = m(b["body"], b["body_valid"], b["hands"], b["hands_valid"], b["face"], b["face_valid"], b["src_pad"], b["target_ids"][:, :-1])
        loss = logits.float().logsumexp(-1).mean()
        memory = m.encode(b["body"], b["body_valid"], b["hands"], b["hands_valid"], b["face"], b["face_valid"], b["src_pad"])
        z = m.pose_embedding(memory, b["src_pad"])
        if kw.get("align_mode") == "shared_t5":
            t = m.text_embedding(b["target_ids"], b["target_pad"])
        else:
            t = torch.randn(3, z.shape[1])
        (loss + info_nce(z, t, torch.arange(3), 0.07)).backward()
        parts = [m.pose_encoder_stack, m.adapter] + [x for x in (m.temporal, m.align_head) if x is not None]
        for part in parts:
            grads = [p.grad for p in part.parameters()]
            assert all(g is not None and torch.isfinite(g).all() for g in grads)
            assert sum(g.abs().sum() for g in grads) > 0
        assert set(map(id, m.pose_parameters())) | set(map(id, m.t5_parameters())) == set(map(id, m.parameters()))

    def test_missing_modality_no_nan(self):
        m = variant_model(temporal_blocks=2).eval()
        b = make_batch(bsz=2, t=6, s=4)
        b["hands"].zero_(); b["hands_valid"].zero_(); b["face_valid"].zero_(); b["face"].zero_()
        memory = m.encode(b["body"], b["body_valid"], b["hands"], b["hands_valid"], b["face"], b["face_valid"], b["src_pad"])
        assert torch.isfinite(memory).all()

    def test_unknown_align_mode_rejected(self):
        with pytest.raises(ValueError):
            ModelVariant(align_mode="bogus")
