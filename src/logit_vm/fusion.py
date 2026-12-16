#
# Logit Virtual Machine
#
# Copyright (c) 2023-2026 Cognica, Inc.
#

"""Prior-subtracted correlation-tempered PoE fusion (§6.4, Thm 7.5.1) and sound signed pruning (§9.5)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray


def correlation_tempering(correlation: float) -> float:
    """Effective evidence tempering gamma_eff = 1 / (1 + r) for 2-expert fusion (Thm 7.5.1)."""
    if not (0.0 <= correlation < 1.0):
        raise ValueError(f"correlation r must lie in [0, 1), got {correlation!r}")
    return 1.0 / (1.0 + correlation)


def fuse_logits(
    model_logits: ArrayLike,
    db_delta: ArrayLike,
    *,
    correlation: float = 0.0,
    log_prior: ArrayLike | None = None,
) -> NDArray[np.float64]:
    """Prior-subtracted, correlation-tempered logit fusion (§6.4, Theorem 7.5.1).

        l_final(y) = log P_0(y) + gamma_eff * ((l_model(y) - log P_0(y)) + omega_db(y))

    where gamma_eff = 1 / (1 + r) and omega_db is strictly prior-free and baseline-shifted.
    When db_delta is identically zero (no active DB episode), returns model_logits unchanged
    (Proposition 6.0.2).
    """
    lm = np.asarray(model_logits, dtype=np.float64)
    db = np.asarray(db_delta, dtype=np.float64)
    if lm.shape != db.shape:
        raise ValueError(f"Shape mismatch: model_logits {lm.shape} vs db_delta {db.shape}")
    if not np.all(np.isfinite(db)):
        raise ValueError("db_delta must contain strictly finite real values (omega: Y -> R)")

    if not np.any(db):
        res_copy: NDArray[np.float64] = lm.copy()
        return res_copy

    gamma_eff = correlation_tempering(correlation)
    if log_prior is None:
        if correlation == 0.0:
            res_add: NDArray[np.float64] = lm + db
            return res_add
        res_scaled: NDArray[np.float64] = gamma_eff * (lm + db)
        return res_scaled

    lp = np.asarray(log_prior, dtype=np.float64)
    if lp.shape != lm.shape:
        raise ValueError(f"Shape mismatch: log_prior {lp.shape} vs model_logits {lm.shape}")
    res_prior: NDArray[np.float64] = lp + gamma_eff * ((lm - lp) + db)
    return res_prior


def mixture_prior_tempered_log_probs(
    model_logits: ArrayLike,
    *,
    llm_temperature: float = 1.0,
    ood_floor_eps: float = 0.0,
) -> NDArray[np.float64]:
    """Mixture-Prior Tempered Log-Probabilities for open-world 262K-vocab LLMs (§7.5, §14.7).

        l_tilde(v) = log((1 - eps) * softmax(l_model / tau_llm)(v) + eps / |V|)

    Properties:
    - Exact shift invariance under l_model -> l_model + c * 1.
    - Strict rank preservation (argmax l_tilde == argmax l_model).
    - Exact finite worst-case open-world tail margin <= log(|V| / eps) regardless of
      how extreme raw pretrained LLM tail logits are (e.g. -25 to -35 nats on 262K vocab).
    """
    if not math.isfinite(llm_temperature) or llm_temperature <= 0.0:
        raise ValueError(f"llm_temperature must be finite and > 0, got {llm_temperature!r}")
    if not math.isfinite(ood_floor_eps) or not (0.0 <= ood_floor_eps < 1.0):
        raise ValueError(f"ood_floor_eps must lie in [0, 1), got {ood_floor_eps!r}")

    lm = np.asarray(model_logits, dtype=np.float64)
    if lm.ndim != 1 or lm.size == 0:
        raise ValueError(f"Expected non-empty 1D logit vector, got shape {lm.shape}")

    scaled = lm / llm_temperature
    m = float(np.max(scaled))
    log_z = m + float(np.log(np.sum(np.exp(scaled - m))))
    log_p: NDArray[np.float64] = scaled - log_z
    if ood_floor_eps == 0.0:
        return log_p

    log_main = log_p + math.log(1.0 - ood_floor_eps)
    log_floor = math.log(ood_floor_eps / float(lm.size))
    out: NDArray[np.float64] = np.logaddexp(log_main, log_floor)
    return out


def fuse_logits_tempered_poe(
    model_logits: ArrayLike,
    db_delta: ArrayLike,
    *,
    llm_temperature: float = 1.0,
    ood_floor_eps: float = 0.0,
    correlation: float = 0.0,
    reliability: float = 1.0,
) -> NDArray[np.float64]:
    """Open-world Mixture-Prior Tempered PoE fusion with H_0 reliability attenuation (§7.5, §14.7).

        l_final(v) = gamma_eff * (l_tilde_model(v) + reliability * omega_db(v))

    Returns `model_logits` unchanged when `db_delta` is identically zero or `reliability == 0`.
    """
    if not math.isfinite(reliability) or not (0.0 <= reliability <= 1.0):
        raise ValueError(f"reliability must lie in [0, 1], got {reliability!r}")
    lm = np.asarray(model_logits, dtype=np.float64)
    db = np.asarray(db_delta, dtype=np.float64)
    if lm.shape != db.shape:
        raise ValueError(f"Shape mismatch: model_logits {lm.shape} vs db_delta {db.shape}")
    if not np.all(np.isfinite(db)):
        raise ValueError("db_delta must contain strictly finite real values")
    if reliability == 0.0 or not np.any(db):
        res_copy: NDArray[np.float64] = lm.copy()
        return res_copy

    l_tilde = mixture_prior_tempered_log_probs(
        lm, llm_temperature=llm_temperature, ood_floor_eps=ood_floor_eps
    )
    gamma_eff = correlation_tempering(correlation)
    res: NDArray[np.float64] = gamma_eff * (l_tilde + reliability * db)
    return res


def answerability_deadzone_ramp(pi_ans: float, deadzone_eta: float = 0.0) -> float:
    """Continuous held-out calibrated deadzone ramp pi_tilde = clip((pi_ans - eta_0) / (1 - eta_0), 0, 1).

    Preserves raw calibrated probabilities `pi_ans` for probabilistic outputs while cutting low-confidence
    1-doc collision pressure strictly to 0.0 when `pi_ans <= eta_0` (even when base margin Delta_base ~ 0).
    """
    if not math.isfinite(pi_ans) or not (0.0 <= pi_ans <= 1.0):
        raise ValueError(f"pi_ans must lie in [0, 1], got {pi_ans!r}")
    if not math.isfinite(deadzone_eta) or not (0.0 <= deadzone_eta < 1.0):
        raise ValueError(f"deadzone_eta must lie in [0, 1), got {deadzone_eta!r}")
    if deadzone_eta == 0.0:
        return float(pi_ans)
    if pi_ans <= deadzone_eta:
        return 0.0
    return float(min(1.0, (pi_ans - deadzone_eta) / (1.0 - deadzone_eta)))


def answerability_coupled_params(
    pi_ans: float,
    *,
    llm_temperature: float = 4.0,
    ood_floor_eps: float = 0.01,
    omega_col: float = 1.0,
    max_p_cond: float = 1.0,
    deadzone_eta: float = 0.0,
) -> tuple[float, float, float]:
    """Compute answerability-coupled (tau_eff, eps_eff, rho_rel_v3) (Theorem 7.5.3).

        pi_tilde             = clip((pi_ans - eta_0) / (1 - eta_0), 0, 1)
        tau_eff(pi_tilde)    = 1 + pi_tilde * (tau_llm - 1)
        eps_eff(pi_tilde)    = pi_tilde * ood_floor_eps
        rho_rel_v3           = pi_tilde * omega_col * max_p_cond

    Creates a superlinear defense barrier against 1-doc adversarial false-positive collisions:
    for pi_ans <= eta_0, pi_tilde = 0 restores exact untempered base neutrality even when
    base margin Delta_base ~ 0; as pi_ans -> 1, recovers exact Proposition 7.5.2.
    """
    pi_gate = answerability_deadzone_ramp(pi_ans, deadzone_eta=deadzone_eta)
    if not math.isfinite(llm_temperature) or llm_temperature <= 0.0:
        raise ValueError(f"llm_temperature must be > 0, got {llm_temperature!r}")
    if not math.isfinite(ood_floor_eps) or not (0.0 <= ood_floor_eps < 1.0):
        raise ValueError(f"ood_floor_eps must lie in [0, 1), got {ood_floor_eps!r}")
    if not math.isfinite(omega_col) or not (0.0 < omega_col <= 1.0):
        raise ValueError(f"omega_col must lie in (0, 1], got {omega_col!r}")
    if not math.isfinite(max_p_cond) or not (0.0 <= max_p_cond <= 1.0):
        raise ValueError(f"max_p_cond must lie in [0, 1], got {max_p_cond!r}")

    tau_eff = 1.0 + pi_gate * (llm_temperature - 1.0)
    eps_eff = pi_gate * ood_floor_eps
    rho_rel_v3 = pi_gate * omega_col * max_p_cond
    return float(tau_eff), float(eps_eff), float(rho_rel_v3)


def answerability_coupled_gamma(
    pi_ans: float,
    *,
    correlation: float = 0.0,
    deadzone_eta: float = 0.0,
) -> float:
    """Compute gated outer correlation factor gamma(u) = 1 / (1 + u * r) (Theorem 6.2.3, eq. 6.3).

    Guarantees continuous recovery of gamma(0) = 1.0 as u -> 0+ so the base distribution
    is never distorted when the answerability gate closes, while recovering gamma(1) = 1 / (1 + r)
    at full gate activation.
    """
    if not math.isfinite(correlation) or not (0.0 <= correlation < 1.0):
        raise ValueError(f"correlation r must lie in [0, 1), got {correlation!r}")
    u = answerability_deadzone_ramp(pi_ans, deadzone_eta=deadzone_eta)
    return correlation_tempering(u * correlation)


def fuse_logits_answerability_coupled(
    model_logits: ArrayLike,
    db_delta: ArrayLike,
    *,
    pi_ans: float,
    llm_temperature: float = 4.0,
    ood_floor_eps: float = 0.01,
    omega_col: float = 1.0,
    max_p_cond: float = 1.0,
    deadzone_eta: float = 0.0,
    correlation: float = 0.0,
) -> NDArray[np.float64]:
    """Answerability-Coupled Tempered PoE fusion with gated outer factor gamma(u) (Thm 6.2.3, eq. 6.3).

        u        = clip((pi_ans - eta_0) / (1 - eta_0), 0, 1)
        tau(u)   = 1 + u * (tau_llm - 1)
        eps(u)   = u * eps_ood
        rho(u)   = u * omega_col * max_p_cond
        gamma(u) = 1 / (1 + u * r)
        l_u(v)   = gamma(u) * (a_{tau(u), eps(u)}(v) + rho(u) * omega_db(v))

    Exact base distribution recovery holds continuously as u -> 0+ and strictly whenever
    pi_ans <= deadzone_eta, max_p_cond == 0, or db_delta is identically zero.
    Reduces identically to Proposition 6.2.2 when u == 1 and omega_col == 1.
    """
    if not math.isfinite(correlation) or not (0.0 <= correlation < 1.0):
        raise ValueError(f"correlation r must lie in [0, 1), got {correlation!r}")
    u = answerability_deadzone_ramp(pi_ans, deadzone_eta=deadzone_eta)
    tau_eff, eps_eff, rho_v3 = answerability_coupled_params(
        pi_ans,
        llm_temperature=llm_temperature,
        ood_floor_eps=ood_floor_eps,
        omega_col=omega_col,
        max_p_cond=max_p_cond,
        deadzone_eta=deadzone_eta,
    )
    return fuse_logits_tempered_poe(
        model_logits,
        db_delta,
        llm_temperature=tau_eff,
        ood_floor_eps=eps_eff,
        correlation=u * correlation,
        reliability=rho_v3,
    )


def stable_softmax(logits: ArrayLike) -> NDArray[np.float64]:
    """Numerically stable softmax over the last axis."""
    arr = np.asarray(logits, dtype=np.float64)
    shifted = arr - np.max(arr, axis=-1, keepdims=True)
    ex = np.exp(shifted)
    out: NDArray[np.float64] = ex / np.sum(ex, axis=-1, keepdims=True)
    return out


def stable_argmax(logits: ArrayLike) -> int:
    """Deterministic stable argmax (earliest index breaks ties)."""
    arr = np.asarray(logits, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError(f"stable_argmax expects non-empty 1D array, got shape {arr.shape}")
    return int(np.argmax(arr))


# ---------------------------------------------------------------------------
# Sound Signed Top-1 Exact Pruning (Theorem 9.5.1, Corollaries 9.5.2 & 9.5.3)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PruningDecision:
    """Result of evaluating Theorem 9.5.1 top-1 exact pruning condition."""

    can_prune: bool
    top1_index: int
    top2_index: int
    margin: float
    required_margin: float


def top1_margin(logits: ArrayLike) -> tuple[int, int, float]:
    """Return (y1, y2, m = l(y1) - l(y2)) with deterministic tie-breaking."""
    arr = np.asarray(logits, dtype=np.float64)
    if arr.ndim != 1 or arr.size < 2:
        raise ValueError(f"top1_margin requires 1D array of length >= 2, got shape {arr.shape}")
    # Deterministic stable argsort descending (-val, idx)
    indices = sorted(range(int(arr.size)), key=lambda i: (-float(arr[i]), i))
    y1, y2 = indices[0], indices[1]
    return y1, y2, float(arr[y1] - arr[y2])


def can_prune_top1_signed(
    current_logits: ArrayLike,
    *,
    u_comp: float,
    l_leader: float,
) -> PruningDecision:
    """Sound asymmetric signed top-1 pruning check (Theorem 9.5.1).

    Requires:
      Delta l(y_1) >= -l_leader  and  Delta l(y_c) <= u_comp  for all c != y_1.
    Prunes strictly when m = l(y_1) - l(y_2) > u_comp + l_leader.
    """
    if u_comp < 0.0 or l_leader < 0.0 or not (math.isfinite(u_comp) and math.isfinite(l_leader)):
        raise ValueError(
            f"u_comp and l_leader must be finite and >= 0, got u_comp={u_comp}, l_leader={l_leader}"
        )
    y1, y2, m = top1_margin(current_logits)
    req = u_comp + l_leader
    return PruningDecision(
        can_prune=(m > req),
        top1_index=y1,
        top2_index=y2,
        margin=m,
        required_margin=req,
    )


def can_prune_top1_symmetric(
    current_logits: ArrayLike,
    *,
    max_abs_delta: float,
) -> PruningDecision:
    """Symmetric signed top-1 pruning check: m > 2 * B (Corollary 9.5.2 / Cor. 5.2.3)."""
    return can_prune_top1_signed(
        current_logits,
        u_comp=max_abs_delta,
        l_leader=max_abs_delta,
    )


def can_prune_top1_nonnegative(
    current_logits: ArrayLike,
    *,
    u_comp: float,
) -> PruningDecision:
    """One-sided pruning check (m > u_comp) valid ONLY when remaining deltas >= 0 (Corollary 9.5.3).

    Applies to baseline-shifted monotone positive scorers where Delta_omega(y) = alpha_q * s(y) >= 0,
    so l_leader = 0 holds identically.
    """
    return can_prune_top1_signed(
        current_logits,
        u_comp=u_comp,
        l_leader=0.0,
    )
