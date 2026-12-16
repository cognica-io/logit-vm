#
# Logit Virtual Machine
#
# Copyright (c) 2023-2026 Cognica, Inc.
#

"""Tests for prior-subtracted correlation-tempered PoE fusion and sound signed pruning."""

from __future__ import annotations

import numpy as np
import pytest

from logit_vm import (
    answerability_coupled_gamma,
    answerability_coupled_params,
    answerability_deadzone_ramp,
    calibrate_deadzone_threshold,
    can_prune_top1_nonnegative,
    can_prune_top1_signed,
    can_prune_top1_symmetric,
    correlation_tempering,
    fuse_logits,
    fuse_logits_answerability_coupled,
    fuse_logits_tempered_poe,
    mixture_prior_tempered_log_probs,
    stable_argmax,
    stable_softmax,
)


def test_fuse_logits_neutral_zero_delta_returns_unchanged() -> None:
    lm = np.array([1.2, -0.5, 3.4])
    zero = np.zeros(3)
    fused = fuse_logits(lm, zero, correlation=0.7, log_prior=np.log([0.5, 0.3, 0.2]))
    np.testing.assert_allclose(fused, lm, atol=1e-15)


def test_theorem_7_5_1_prior_once_and_correlation_tempering() -> None:
    # Exact Gaussian LLR model with Zipfian prior and correlation r = 0.6
    rng = np.random.default_rng(7)
    v_size, d_dim, n_eval = 50, 12, 1500
    ranks = np.arange(1, v_size + 1, dtype=float)
    prior = (1.0 / (ranks**1.2))
    prior /= prior.sum()
    log_prior = np.log(prior)

    proto = rng.normal(0.0, 1.0, size=(v_size, d_dim))
    y_true = rng.choice(v_size, size=n_eval, p=prior)
    r = 0.6
    sigma = 1.1
    z_sh = rng.normal(0.0, 1.0, size=(n_eval, d_dim))
    z1 = rng.normal(0.0, 1.0, size=(n_eval, d_dim))
    z2 = rng.normal(0.0, 1.0, size=(n_eval, d_dim))
    obs_m = proto[y_true] + sigma * (np.sqrt(r) * z_sh + np.sqrt(1 - r) * z1)
    obs_d = proto[y_true] + sigma * (np.sqrt(r) * z_sh + np.sqrt(1 - r) * z2)

    ll_m = -0.5 * np.sum((obs_m[:, None, :] - proto[None, :, :]) ** 2, axis=-1) / (sigma**2)
    ll_d = -0.5 * np.sum((obs_d[:, None, :] - proto[None, :, :]) ** 2, axis=-1) / (sigma**2)
    post_m = log_prior[None, :] + ll_m
    post_d = log_prior[None, :] + ll_d

    # Compare naive v1 (post_m + post_d) vs v2 fuse_logits(post_m, ll_d, correlation=r, log_prior=log_prior)
    nll_v1, nll_v2 = 0.0, 0.0
    for i in range(n_eval):
        p1 = stable_softmax(post_m[i] + post_d[i])
        p2 = stable_softmax(fuse_logits(post_m[i], ll_d[i], correlation=r, log_prior=log_prior))
        nll_v1 -= float(np.log(max(p1[y_true[i]], 1e-12)))
        nll_v2 -= float(np.log(max(p2[y_true[i]], 1e-12)))
    nll_v1 /= n_eval
    nll_v2 /= n_eval

    assert correlation_tempering(r) == pytest.approx(1.0 / 1.6)
    assert nll_v2 < nll_v1 - 0.05


def test_theorem_9_5_1_sound_signed_pruning_zero_violations() -> None:
    rng = np.random.default_rng(42)
    u_comp, l_leader = 2.0, 3.0
    max_b = max(u_comp, l_leader)

    asym_pruned = 0
    sym_pruned = 0
    for _ in range(3000):
        cur = rng.normal(0.0, 2.5, size=15)
        rem = rng.uniform(-l_leader, u_comp, size=15)
        true_top1 = stable_argmax(cur + rem)

        d_asym = can_prune_top1_signed(cur, u_comp=u_comp, l_leader=l_leader)
        if d_asym.can_prune:
            asym_pruned += 1
            assert d_asym.top1_index == true_top1

        d_sym = can_prune_top1_symmetric(cur, max_abs_delta=max_b)
        if d_sym.can_prune:
            sym_pruned += 1
            assert d_sym.top1_index == true_top1

    assert asym_pruned > 0
    assert sym_pruned > 0


def test_corollary_9_5_3_nonnegative_baseline_shifted_pruning_high_skip_zero_violations() -> None:
    rng = np.random.default_rng(99)
    pruned = 0
    for _ in range(2000):
        cur = rng.normal(0.0, 1.5, size=20)
        cur[0] += rng.uniform(1.0, 6.0)
        u_rem = float(rng.uniform(0.5, 2.0))
        rem = np.where(rng.random(20) < 0.2, rng.uniform(0.0, u_rem, size=20), 0.0)

        dec = can_prune_top1_nonnegative(cur, u_comp=u_rem)
        if dec.can_prune:
            pruned += 1
            assert dec.top1_index == stable_argmax(cur + rem)

    # Achieves meaningful skip rate (> 15%) with strictly 0 violations
    assert pruned > 300


def test_proposition_7_5_2_mixture_prior_tempered_poe_and_abstention() -> None:
    # Extreme 262K-style logit tail: top1 at +15.0, unseen counterfactual subword at -80.0
    v_size = 10_000
    lm = np.full(v_size, -30.0)
    lm[0] = 15.0
    lm[1] = -80.0

    # 1. Exact shift invariance & strict rank preservation
    lp_a = mixture_prior_tempered_log_probs(lm, llm_temperature=4.0, ood_floor_eps=0.01)
    lp_b = mixture_prior_tempered_log_probs(lm + 42.5, llm_temperature=4.0, ood_floor_eps=0.01)
    np.testing.assert_allclose(lp_a, lp_b, atol=1e-12)
    assert stable_argmax(lp_a) == 0

    # 2. Exact finite open-world tail gap <= log(|V| / eps) even when raw gap is 95 nats!
    max_theoretical_gap = float(np.log(v_size / 0.01))
    assert float(lp_a[0] - lp_a[1]) <= max_theoretical_gap + 1e-9

    # 3. Neutral invariance (zero delta or zero reliability returns lm unchanged)
    db_delta = np.zeros(v_size)
    db_delta[1] = 15.0
    np.testing.assert_allclose(
        fuse_logits_tempered_poe(lm, np.zeros(v_size), llm_temperature=4.0, ood_floor_eps=0.01),
        lm,
        atol=1e-15,
    )
    np.testing.assert_allclose(
        fuse_logits_tempered_poe(
            lm, db_delta, llm_temperature=4.0, ood_floor_eps=0.01, reliability=0.0
        ),
        lm,
        atol=1e-15,
    )

    # 4. Authoritative match (reliability=0.95) overrides extreme tail; noisy tie (reliability=0.03) abstains!
    fused_auth = fuse_logits_tempered_poe(
        lm, db_delta, llm_temperature=4.0, ood_floor_eps=0.01, reliability=0.95
    )
    assert stable_argmax(fused_auth) == 1

    fused_noisy = fuse_logits_tempered_poe(
        lm, db_delta, llm_temperature=4.0, ood_floor_eps=0.01, reliability=0.03
    )
    assert stable_argmax(fused_noisy) == 0


def test_theorem_7_5_3_answerability_coupled_poe_superlinear_barrier() -> None:
    # 1. Exact coupled parameter law & 3.2x superlinear defense at pi_ans = 0.5, tau_llm = 4.0
    tau_0, eps_0, rho_0 = answerability_coupled_params(0.0, llm_temperature=4.0, ood_floor_eps=0.01)
    assert (tau_0, eps_0, rho_0) == (1.0, 0.0, 0.0)

    tau_half, eps_half, rho_half = answerability_coupled_params(
        0.5, llm_temperature=4.0, ood_floor_eps=0.01, omega_col=1.0, max_p_cond=1.0
    )
    assert tau_half == pytest.approx(2.5)
    assert eps_half == pytest.approx(0.005)
    assert rho_half == pytest.approx(0.5)
    # Effective base-margin vs DB-evidence advantage strengthens by (4.0 / 2.5) / 0.5 = 3.2x!
    assert (4.0 / tau_half) / rho_half == pytest.approx(3.2)

    # 2. Neutral invariance at pi_ans = 0 and exact Prop 7.5.2 equivalence at pi_ans = 1, omega_col = 1
    v_size = 500
    lm = np.full(v_size, -12.0)
    lm[0] = 10.0  # well-known base fact (margin = 10 over lm[1] = 0.0)
    lm[1] = 0.0
    db_delta = np.zeros(v_size)
    db_delta[1] = 12.0  # 1-doc adversarial collision with max_p_cond = 0.99!

    np.testing.assert_allclose(
        fuse_logits_answerability_coupled(
            lm, db_delta, pi_ans=0.0, llm_temperature=4.0, ood_floor_eps=0.01, max_p_cond=0.99
        ),
        lm,
        atol=1e-15,
    )
    np.testing.assert_allclose(
        fuse_logits_answerability_coupled(
            lm, db_delta, pi_ans=1.0, llm_temperature=4.0, ood_floor_eps=0.01, max_p_cond=0.99
        ),
        fuse_logits_tempered_poe(
            lm, db_delta, llm_temperature=4.0, ood_floor_eps=0.01, reliability=0.99
        ),
        atol=1e-12,
    )

    # 3. 1-doc collision hijacks LVM v2 (pi_ans=1.0) because tau_llm=4.0 crushes margin 10 -> 2.5 < 11.88,
    #    whereas LVM v3 (pi_ans=0.10) restores tau_eff=1.3 and collapses DB push to 1.19 -> preserves base fact!
    fused_v2 = fuse_logits_answerability_coupled(
        lm, db_delta, pi_ans=1.0, llm_temperature=4.0, ood_floor_eps=0.01, max_p_cond=0.99
    )
    fused_v3 = fuse_logits_answerability_coupled(
        lm, db_delta, pi_ans=0.10, llm_temperature=4.0, ood_floor_eps=0.01, max_p_cond=0.99
    )
    assert stable_argmax(fused_v2) == 1  # v2 hijacked!
    assert stable_argmax(fused_v3) == 0  # v3 preserves base fact!

    # 4. Continuous deadzone ramp pi_tilde = clip((pi_ans - eta_0) / (1 - eta_0), 0, 1)
    #    blocks low-confidence collisions EVEN when base margin Delta_base ~ 0 (unregistered private entities)!
    assert answerability_deadzone_ramp(0.45, deadzone_eta=0.50) == 0.0
    assert answerability_deadzone_ramp(0.75, deadzone_eta=0.50) == pytest.approx(0.50)
    assert answerability_deadzone_ramp(1.0, deadzone_eta=0.70) == 1.0
    eta_cal = calibrate_deadzone_threshold([0.94, 0.96, 0.10, 0.25], [1, 1, 0, 0], min_pos_gate=0.70)
    assert 0.70 <= eta_cal <= 0.85

    lm_weak = np.full(v_size, -5.0)
    lm_weak[0] = 0.2  # tiny base margin (Delta_base = 0.2, e.g. unregistered private entity!)
    lm_weak[1] = 0.0
    fused_deadzone = fuse_logits_answerability_coupled(
        lm_weak, db_delta, pi_ans=0.45, llm_temperature=4.0, ood_floor_eps=0.01, max_p_cond=0.99, deadzone_eta=0.50
    )
    np.testing.assert_allclose(fused_deadzone, lm_weak, atol=1e-15)
    assert stable_argmax(fused_deadzone) == 0  # exact zero DB leak even at Delta_base = 0.2!


def test_theorem_6_2_3_gated_outer_gamma_continuity_and_exact_base_recovery() -> None:
    """Verify revised Theorem 6.2.3 (eq. 6.3): gamma(u) = 1 / (1 + u * r) recovers base distribution continuously."""
    assert answerability_coupled_gamma(0.0, correlation=0.5) == pytest.approx(1.0)
    assert answerability_coupled_gamma(0.5, correlation=0.5) == pytest.approx(1.0 / 1.25)
    assert answerability_coupled_gamma(1.0, correlation=0.5) == pytest.approx(1.0 / 1.5)
    assert answerability_coupled_gamma(0.4, correlation=0.5, deadzone_eta=0.5) == pytest.approx(1.0)

    # Example from revised §6.2: base distribution (0.9, 0.1) at r = 0.5 must NOT jump to (0.8123, 0.1877)
    base_probs = np.array([0.9, 0.1], dtype=np.float64)
    lm = np.log(base_probs)
    db_delta = np.array([0.0, 2.0], dtype=np.float64)

    # Exact base recovery at u = 0
    fused_0 = fuse_logits_answerability_coupled(
        lm, db_delta, pi_ans=0.0, llm_temperature=4.0, ood_floor_eps=0.01, correlation=0.5
    )
    np.testing.assert_allclose(stable_softmax(fused_0), base_probs, atol=1e-12)

    # Strict continuity as u -> 0+ (no discontinuous jump from (0.9, 0.1) to (0.8123, 0.1877)!)
    fused_eps = fuse_logits_answerability_coupled(
        lm, db_delta, pi_ans=1e-6, llm_temperature=4.0, ood_floor_eps=0.01, correlation=0.5
    )
    np.testing.assert_allclose(stable_softmax(fused_eps), base_probs, atol=1e-4)

    # Exact match to Proposition 6.2.2 at u = 1 with full correlation r = 0.5
    fused_1 = fuse_logits_answerability_coupled(
        lm, db_delta, pi_ans=1.0, llm_temperature=4.0, ood_floor_eps=0.01, correlation=0.5
    )
    ref_1 = fuse_logits_tempered_poe(
        lm, db_delta, llm_temperature=4.0, ood_floor_eps=0.01, correlation=0.5, reliability=1.0
    )
    np.testing.assert_allclose(fused_1, ref_1, atol=1e-12)

    # All-zero db_delta bypasses temperature, floor, and outer correlation completely
    fused_zero_db = fuse_logits_answerability_coupled(
        lm, np.zeros_like(lm), pi_ans=1.0, llm_temperature=4.0, ood_floor_eps=0.01, correlation=0.5
    )
    np.testing.assert_allclose(stable_softmax(fused_zero_db), base_probs, atol=1e-12)
