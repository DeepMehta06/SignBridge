import numpy as np
import pytest

from backend.phase3.data.preprocessor import (
    PosePreprocessor,
    _fill_invalid_refs,
    _pool_pair,
    _resample_fps,
    _temporal_downsample,
)


class TestRealSample:
    def test_output_shapes(self, sample_pose):
        out = PosePreprocessor().process(sample_pose)
        assert out.body.shape[1] == 198
        assert out.body_valid.shape[1] == 66
        assert out.hands.shape[1] == 126
        assert out.hands_valid.shape[1] == 42
        assert out.face.shape[1] == 204
        assert out.face_valid.shape[1] == 68
        assert (
            out.body.shape[0] == out.length == out.hands.shape[0] == out.face.shape[0]
        )

    def test_no_nan_or_inf(self, sample_pose):
        out = PosePreprocessor().process(sample_pose)
        for arr in (out.body, out.hands, out.face):
            assert not np.isnan(arr).any()
            assert not np.isinf(arr).any()

    def test_validity_is_binary(self, sample_pose):
        out = PosePreprocessor().process(sample_pose)
        for arr in (out.body_valid, out.hands_valid, out.face_valid):
            assert set(np.unique(arr).tolist()) <= {0.0, 1.0}

    def test_downsample_length_matches_source(self, sample_pose):
        source_frames = sample_pose.body.data.shape[0]
        out = PosePreprocessor().process(sample_pose)
        # fps is already 25 for this fixture, so only temporal downsampling (factor 2) applies
        expected = source_frames // 2 + source_frames % 2
        assert out.length == expected


class TestFpsResample:
    def test_identity_when_same_fps(self):
        coords = np.random.rand(10, 5, 3).astype(np.float32)
        conf = np.random.rand(10, 5).astype(np.float32)
        new_coords, new_conf = _resample_fps(coords, conf, 25.0, 25.0)
        np.testing.assert_array_equal(coords, new_coords)
        np.testing.assert_array_equal(conf, new_conf)

    def test_resamples_to_target_length(self):
        coords = (
            np.linspace(0, 1, 30).reshape(30, 1, 1).repeat(3, axis=2).astype(np.float32)
        )
        conf = np.ones((30, 1), dtype=np.float32)
        new_coords, new_conf = _resample_fps(coords, conf, 30.0, 25.0)
        assert new_coords.shape[0] == 25
        assert new_conf.shape[0] == 25

    def test_interpolated_values_are_monotonic(self):
        coords = (
            np.linspace(0, 1, 30).reshape(30, 1, 1).repeat(3, axis=2).astype(np.float32)
        )
        conf = np.ones((30, 1), dtype=np.float32)
        new_coords, _ = _resample_fps(coords, conf, 30.0, 25.0)
        vals = new_coords[:, 0, 0]
        assert np.all(np.diff(vals) >= -1e-6)

    def test_matches_plain_interpolation_when_all_valid(self):
        rng = np.random.default_rng(0)
        coords = rng.random((29, 4, 3)).astype(np.float32)
        conf = np.ones((29, 4), dtype=np.float32)
        new_coords, new_conf = _resample_fps(coords, conf, 29.0, 25.0)
        src_t, dst_t = np.arange(29) / 29.0, np.arange(new_coords.shape[0]) / 25.0
        expected = np.interp(dst_t, src_t, coords[:, 2, 1])
        np.testing.assert_allclose(new_coords[:, 2, 1], expected, atol=1e-6)
        np.testing.assert_array_equal(new_conf, 1.0)

    def test_never_blends_with_undetected_zero_filled_points(self):
        t = 29
        coords = np.full((t, 1, 3), 100.0, dtype=np.float32)
        conf = np.ones((t, 1), dtype=np.float32)
        coords[10:15] = 0.0
        conf[10:15] = 0.0
        new_coords, new_conf = _resample_fps(coords, conf, 29.0, 25.0)
        valid = new_conf[:, 0] >= 0.5
        assert valid.any() and (~valid).any()
        np.testing.assert_allclose(new_coords[valid, 0, :], 100.0)
        np.testing.assert_array_equal(new_coords[~valid], 0.0)
        np.testing.assert_array_equal(new_conf[~valid], 0.0)

    def test_nearest_valid_frame_is_kept_at_a_gap_edge(self):
        coords = np.array([[[1.0, 1.0, 1.0]], [[0.0, 0.0, 0.0]]], dtype=np.float32)
        coords = np.repeat(coords, [10, 10], axis=0)
        conf = np.repeat(np.array([[1.0], [0.0]], dtype=np.float32), [10, 10], axis=0)
        new_coords, new_conf = _resample_fps(coords, conf, 30.0, 25.0)
        src_t = np.arange(20) / 30.0
        dst_t = np.arange(new_coords.shape[0]) / 25.0
        nearest_valid = np.array([src_t[np.argmin(np.abs(src_t - d))] < 10 / 30.0 for d in dst_t])
        assert np.all(new_conf[nearest_valid & (dst_t < 9 / 30.0), 0] == 1.0)
        np.testing.assert_allclose(new_coords[new_conf[:, 0] >= 0.5, 0], 1.0)


class TestFillInvalidRefs:
    def test_forward_fill(self):
        ref = np.array([[1.0], [0.0], [0.0], [5.0]])
        valid = np.array([True, False, False, True])
        out = _fill_invalid_refs(ref, valid)
        np.testing.assert_array_equal(out, np.array([[1.0], [1.0], [1.0], [5.0]]))

    def test_back_fill_leading_invalid(self):
        ref = np.array([[0.0], [0.0], [3.0]])
        valid = np.array([False, False, True])
        out = _fill_invalid_refs(ref, valid)
        np.testing.assert_array_equal(out, np.array([[3.0], [3.0], [3.0]]))

    def test_all_valid_unchanged(self):
        ref = np.array([[1.0], [2.0], [3.0]])
        valid = np.array([True, True, True])
        out = _fill_invalid_refs(ref, valid)
        np.testing.assert_array_equal(out, ref)


class TestPoolPair:
    def test_both_valid_averages(self):
        a = np.array([2.0])
        b = np.array([4.0])
        pooled, mask = _pool_pair(a, np.array([1.0]), b, np.array([1.0]))
        assert pooled[0] == pytest.approx(3.0)
        assert mask[0] == 1.0

    def test_only_a_valid_uses_a(self):
        a = np.array([2.0])
        b = np.array([99.0])
        pooled, mask = _pool_pair(a, np.array([1.0]), b, np.array([0.0]))
        assert pooled[0] == pytest.approx(2.0)
        assert mask[0] == 1.0

    def test_neither_valid_is_zero(self):
        a = np.array([2.0])
        b = np.array([4.0])
        pooled, mask = _pool_pair(a, np.array([0.0]), b, np.array([0.0]))
        assert pooled[0] == pytest.approx(0.0)
        assert mask[0] == 0.0

    def test_none_partner_preserves_last_frame(self):
        a = np.array([7.0])
        pooled, mask = _pool_pair(a, np.array([1.0]), None, None)
        assert pooled[0] == pytest.approx(7.0)
        assert mask[0] == 1.0


class TestTemporalDownsample:
    def test_even_length(self):
        t, p = 100, 2
        coords = np.random.rand(t, p * 3).astype(np.float32)
        valid = np.ones((t, p), dtype=np.float32)
        out_coords, out_valid = _temporal_downsample(coords, valid, p, 2)
        assert out_coords.shape[0] == 50
        assert out_valid.shape[0] == 50

    def test_odd_length_preserves_last_frame(self):
        t, p = 101, 1
        coords = np.zeros((t, p * 3), dtype=np.float32)
        coords[-1] = [9.0, 9.0, 9.0]
        valid = np.ones((t, p), dtype=np.float32)
        out_coords, out_valid = _temporal_downsample(coords, valid, p, 2)
        assert out_coords.shape[0] == 51
        np.testing.assert_array_equal(out_coords[-1], [9.0, 9.0, 9.0])
        assert out_valid[-1, 0] == 1.0

    def test_mask_never_averaged_with_artificial_zero(self):
        # last real frame is valid but non-zero; must not be diluted by a phantom zero frame
        t, p = 5, 1
        coords = np.array(
            [[1, 1, 1], [1, 1, 1], [1, 1, 1], [1, 1, 1], [10, 10, 10]], dtype=np.float32
        )
        valid = np.ones((t, p), dtype=np.float32)
        out_coords, _ = _temporal_downsample(coords, valid, p, 2)
        assert out_coords[-1, 0] == pytest.approx(10.0)
