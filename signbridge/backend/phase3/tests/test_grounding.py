import numpy as np
import pytest

from backend.phase3.evaluation import grounding as G


def test_retrieval_perfect_and_chance_values():
    s = np.eye(5)
    r = G.retrieval_metrics(s)
    assert r["r1"] == 1.0 and r["mrr"] == 1.0 and r["chance_r1"] == pytest.approx(0.2)


def test_retrieval_respects_candidate_mask():
    s = np.array([[0.5, 0.9, 0.1], [0.0, 0.2, 0.9], [0.9, 0.0, 0.3]])
    assert G.retrieval_metrics(s)["r1"] == 0.0
    mask = np.eye(3, dtype=bool) | np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]], dtype=bool)
    r = G.retrieval_metrics(s, mask)
    assert r["mean_candidates"] == 2 and r["r1"] == 1.0


def test_pmi_removes_sentence_prior():
    prior = np.array([0.0, -10.0, -20.0])
    L = prior[None, :] + 3.0 * np.eye(3)
    assert G.retrieval_metrics(L)["r1"] < 1.0
    assert G.retrieval_metrics(G.pmi(L))["r1"] == 1.0


def test_length_matched_partner_excludes_self_and_same_group():
    lengths = np.arange(40)
    groups = np.array([f"g{i % 7}" for i in range(40)])
    p = G.length_matched_partner(lengths, groups, seed=0, bin_size=10)
    assert np.all(p != np.arange(40))
    assert np.all(groups[p] != groups)
    assert np.max(np.abs(lengths[p] - lengths)) < 10


def test_same_source_partner_within_length_tolerance():
    lengths = np.array([10, 11, 50, 12, 100])
    groups = np.array(["a", "a", "a", "b", "b"])
    p = G.same_source_partner(lengths, groups, seed=0)
    assert p[0] == 1 and p[1] == 0 and p[2] == -1 and p[3] == -1


def test_interventions_preserve_shapes():
    rng = np.random.default_rng(0)
    s = {k: rng.random((6, d)).astype(np.float32) for k, d in zip(G.ARRAYS, (198, 66, 126, 42, 204, 68))}
    for out in (G.reverse_time(s), G.permute_time(s, rng), G.zero_coords(s), G.constant_pose(s, 6), G.drop_modality_input(s, "hands")):
        assert all(out[k].shape == s[k].shape for k in G.ARRAYS)
    np.testing.assert_array_equal(G.reverse_time(s)["hands"][0], s["hands"][-1])
