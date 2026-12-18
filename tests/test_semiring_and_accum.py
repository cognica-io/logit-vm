#
# Logit Virtual Machine
#
# Copyright (c) 2023-2026 Cognica, Inc.
#

"""Tests for log semirings, typed relations, calibration, and baseline-shifted ACCUM."""

from __future__ import annotations

import math

import numpy as np
import pytest

from logit_vm import (
    NEG_INF,
    EvaluatorKind,
    LogitRelation,
    LVMTypeError,
    RelationKind,
    SemiringMode,
    accum_canonical_vector,
    accum_sparse,
    calibrate_bool,
    canonical_projection,
    fit_exponential_tilt_llr,
    pool_evidence,
    relation_difference,
    relation_filter,
    relation_intersect,
    relation_join,
    relation_project,
    relation_traverse,
    relation_union,
    score_vector_tail_llr,
    stable_softmax,
)


def test_max_plus_exact_boolean_embedding_theorem_7_2_1() -> None:
    b = LogitRelation.boolean_embedding(["a", "b"])
    c = LogitRelation.boolean_embedding(["b", "c"])

    # Exact values (not just support!) preserved under Max-Plus
    u = relation_union(b, c)
    assert u == LogitRelation.boolean_embedding(["a", "b", "c"])
    assert u.get("b") == 0.0  # idempotent: 0 (+) 0 = 0 (not log 2!)

    inter = relation_intersect(b, c)
    assert inter == LogitRelation.boolean_embedding(["b"])

    diff = relation_difference(b, c)
    assert diff == LogitRelation.boolean_embedding(["a"])

    # DISJOINT_LSE forbidden on BOOL relations
    with pytest.raises(LVMTypeError):
        relation_union(b, c, mode=SemiringMode.DISJOINT_LSE)


def test_max_plus_prevents_multiplicity_and_negative_inversion_prop_2_2_3() -> None:
    # 1 authoritative doc (+6.6) vs 50 noisy docs each with negative LLR (-0.61)
    weights = {"auth_0": 6.6, **{f"noise_{i}": -0.61 for i in range(50)}}
    rel = LogitRelation.from_evidence(weights, e_null=-2.28)
    def proj(doc: str) -> str:
        return "Meta" if doc.startswith("auth_") else "PhotoCorp"

    # Max-Plus preserves negative sign of 50 unanimous negative docs
    p_max = relation_project(rel, proj, mode=SemiringMode.MAX_PLUS)
    assert p_max.get("Meta") == pytest.approx(6.6)
    assert p_max.get("PhotoCorp") == pytest.approx(-0.61)
    assert p_max.get("PhotoCorp") < 0.0

    # Contrast with explicit DISJOINT_LSE (which inflates by +log(50) and flips sign!)
    p_lse = relation_project(rel, proj, mode=SemiringMode.DISJOINT_LSE)
    assert p_lse.get("PhotoCorp") == pytest.approx(-0.61 + math.log(50))
    assert p_lse.get("PhotoCorp") > 0.0


def test_max_plus_cyclic_graph_traversal_does_not_explode() -> None:
    # 2-node cycle A <-> B with unweighted edges
    frontier = LogitRelation.from_evidence({"A": 3.5}, e_null=-1.0)
    edges = {("A", "B"): 0.0, ("B", "A"): 0.0, ("A", "A"): 0.0}
    res = relation_traverse(frontier, edges, hops=6, mode=SemiringMode.MAX_PLUS)
    assert res.get("A") == pytest.approx(3.5)
    assert res.get("B") == pytest.approx(3.5)


def test_typing_rule_2_3_1_blocks_raw_bool_in_accum_and_calibrate_bool_fixes_it() -> None:
    bool_rel = LogitRelation.boolean_embedding(["Mark Zuckerberg"])
    vocab = ["Mark Zuckerberg", "Elon Musk"]

    with pytest.raises(LVMTypeError, match="Typing Rule 2.2.1"):
        accum_sparse(bool_rel, canonical_projection, vocab)

    cal_rel = calibrate_bool(bool_rel, gamma=4.0)
    assert cal_rel.kind is RelationKind.EVIDENCE
    omega = accum_sparse(cal_rel, canonical_projection, vocab)
    assert omega["Mark Zuckerberg"] == pytest.approx(4.0)
    assert omega["Elon Musk"] == 0.0


def test_theorem_2_5_1_softmax_exact_sparse_baseline_shift() -> None:
    # Count-constrained exponential-tilt calibration
    matched = {"Meta": 3.2, "PhotoCorp": 0.6}
    cal, llrs = fit_exponential_tilt_llr(matched, corpus_size=200, expected_relevant=1.0)
    assert cal.e_null < 0.0
    # Verify count constraint sum P = R_q = 1.0
    rel = LogitRelation.from_evidence(llrs, e_null=cal.e_null)

    vocab = ["Meta", "PhotoCorp", "UnmatchedA", "UnmatchedB"]
    base = np.array([0.2, -0.3, 0.7, -0.1])

    # Dense unshifted tilde_omega assigns e_null outside support
    tilde_omega = np.array([llrs.get(y, cal.e_null) for y in vocab])
    sparse_dict = accum_sparse(rel, canonical_projection, vocab)
    sparse_vec = np.array([sparse_dict[y] for y in vocab])

    # 1. Exact softmax equivalence
    p_dense = stable_softmax(base + tilde_omega)
    p_sparse = stable_softmax(base + sparse_vec)
    assert np.max(np.abs(p_dense - p_sparse)) < 1e-14

    # 2. Exact sparsity outside support
    assert sparse_dict["UnmatchedA"] == 0.0
    assert sparse_dict["UnmatchedB"] == 0.0

    # 3. Monotone non-negative for positive matched scores (no sign-inversion!)
    assert sparse_dict["Meta"] > sparse_dict["PhotoCorp"] > 0.0

    # 4. Vectorized canonical helper matches sparse_dict exactly
    vec_fast = accum_canonical_vector(rel, {y: i for i, y in enumerate(vocab)}, len(vocab))
    np.testing.assert_allclose(vec_fast, sparse_vec, atol=1e-15)


def test_typing_constraint_4_3_1_blocks_approx_difference_subtrahend() -> None:
    exact_r = LogitRelation.boolean_embedding([1, 2, 3], evaluator=EvaluatorKind.EXACT)
    approx_s = LogitRelation.boolean_embedding([2], evaluator=EvaluatorKind.EPS_APPROX)

    with pytest.raises(LVMTypeError, match="§4.1 exact-support constraint"):
        relation_difference(exact_r, approx_s)

    # Explicit opt-in succeeds and propagates EPS_APPROX
    opt_diff = relation_difference(exact_r, approx_s, allow_approximate_subtrahend=True)
    assert opt_diff.support() == frozenset({1, 3})
    assert opt_diff.evaluator is EvaluatorKind.EPS_APPROX


def test_pool_evidence_correlation_attenuation_and_nonmatch_baseline() -> None:
    r1 = LogitRelation.from_evidence({"d1": 4.0, "d2": 1.0}, e_null=-2.0)
    r2 = LogitRelation.from_evidence({"d1": 4.0}, e_null=-1.0)

    # Independent (r = 0): exact sum; d2 missing in r2 receives r2.e_null = -1.0
    p0 = pool_evidence([r1, r2], correlation=0.0)
    assert p0.get("d1") == pytest.approx(8.0)
    assert p0.get("d2") == pytest.approx(1.0 + (-1.0))
    assert p0.e_null == pytest.approx(-3.0)

    # Correlated (r = 0.5): scale = 1 / 1.5 = 2/3
    p5 = pool_evidence([r1, r2], correlation=0.5)
    assert p5.get("d1") == pytest.approx(8.0 / 1.5)
    assert p5.e_null == pytest.approx(-3.0 / 1.5)


def test_filter_and_join_preserve_evidence_kind() -> None:
    ev = LogitRelation.from_evidence({1: 5.0, 2: 2.0}, e_null=-1.5)
    lookup = LogitRelation.boolean_embedding([(1, "Meta"), (2, "Other")])

    filtered = relation_filter(ev, lambda x: x == 1)
    assert filtered.support() == frozenset({1})
    assert filtered.e_null == -1.5

    joined = relation_join(filtered, lookup, lambda d, pair: d == pair[0])
    assert joined.kind is RelationKind.EVIDENCE
    assert joined.get((1, (1, "Meta"))) == pytest.approx(5.0)
    assert joined.get((2, (2, "Other"))) == NEG_INF


def test_scale_equivariant_robust_llr_prevents_constant_match_e_null_explosion() -> None:
    # 30 near-identical noisy distractors out of 100 docs (tiny std_pos ~ 0.005)
    scores = {i: 0.90 + (0.001 if i % 2 == 0 else -0.001) for i in range(1, 31)}
    cal1, llr1 = fit_exponential_tilt_llr(scores, corpus_size=100, expected_relevant=1.0, kappa=2.0)

    # e_null must stay cleanly bounded (never exploding to -90!) and max_posterior <= ~1/30
    assert -10.0 < cal1.e_null < 0.0
    assert cal1.max_posterior < 0.06

    # Exact Jeong (2026, Prop. 2.8) scale equivariance under s' = 7.3 * s
    scaled_scores = {k: 7.3 * v for k, v in scores.items()}
    cal2, llr2 = fit_exponential_tilt_llr(
        scaled_scores, corpus_size=100, expected_relevant=1.0, kappa=2.0
    )
    assert cal2.e_null == pytest.approx(cal1.e_null, rel=1e-6)
    assert cal2.max_posterior == pytest.approx(cal1.max_posterior, rel=1e-6)
    for k in scores:
        assert llr2[k] == pytest.approx(llr1[k], rel=1e-6)


def test_affine_invariant_vector_tail_llr_for_anisotropic_llm_embeddings() -> None:
    # Anisotropic LLM embeddings clustered in [0.88, 0.95]
    rel_bool = LogitRelation.boolean_embedding([1, 2, 3, 4, 5])
    cos_a = {1: 0.95, 2: 0.905, 3: 0.90, 4: 0.89, 5: 0.88}
    ev_a = score_vector_tail_llr(rel_bool, cos_a)

    # Bounded e_null (never exploding to -100!)
    assert -10.0 < ev_a.e_null < 0.0
    assert ev_a.reliability == 1.0

    # Exact affine invariance under s' = 2.5 * s - 1.5
    cos_b = {k: 2.5 * v - 1.5 for k, v in cos_a.items()}
    ev_b = score_vector_tail_llr(rel_bool, cos_b)
    assert ev_b.e_null == pytest.approx(ev_a.e_null, rel=1e-6)
    for k in cos_a:
        assert ev_b.get(k) == pytest.approx(ev_a.get(k), rel=1e-6)
