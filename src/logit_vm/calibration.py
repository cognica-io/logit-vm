#
# Logit Virtual Machine
#
# Copyright (c) 2023-2026 Cognica, Inc.
#

"""Calibration, epoch-versioned statistics T_tau, and correlated evidence pooling (§2.2, §4.1–4.2, §7.1)."""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, TypeVar

import numpy as np
from numpy.typing import NDArray
from scipy.special import expit, logit

from logit_vm.semiring import (
    DiagBundle,
    EvaluatorKind,
    LogitRelation,
    LVMTypeError,
    RelationKind,
    WitnessTrace,
    combine_evaluator_kinds,
    score_rank_key,
)

X = TypeVar("X")

_WORD_RE = re.compile(r"\w+", re.UNICODE)

_FUNCTION_STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "been", "being", "by", "did", "do",
        "does", "every", "find", "for", "from", "give", "how", "in", "into", "is", "list",
        "me", "name", "of", "on", "or", "tell", "that", "the", "these", "this", "those",
        "to", "was", "were", "what", "when", "where", "which", "who", "why", "with",
    }
)


def tokenize_lexical_terms(text: str) -> list[str]:
    """Deterministic Unicode word tokenizer for IDF coverage diagnostics."""
    return [m.group(0).lower() for m in _WORD_RE.finditer(text)]


class CountPriorMode(str, Enum):
    """Typed extensive/intensive count-prior interface decoupling SQL/ISA from LIMIT k (Jeong, 2026, Prop. 2.14(ii))."""

    AUTO = "auto"
    EXACT = "exact"
    RATE = "rate"
    COLLECTION_CAL = "collection_cal"
    CATALOG_FANOUT = "catalog_fanout"
    BUCKET = "bucket"
    PREVALENCE_BUCKET = "prevalence_bucket"


class PopulationScope(str, Enum):
    """Explicit population binding for count-constrained calibration (decoupled from LIMIT k)."""

    CORPUS = "corpus"
    FILTERED_SCOPE = "filtered_scope"


COUNT_PRIOR_POWER2_BUCKETS: tuple[float, ...] = (1.0, 2.0, 4.0, 8.0, 16.0, 32.0)
COUNT_PRIOR_PREVALENCE_BUCKETS: tuple[float, ...] = (1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2)


@dataclass(frozen=True)
class CountPrior:
    """Typed pre-execution count prior emitted by SET_COUNT_PRIOR and SQL query builders (§3, §4.2).

    Separates intensive query intent (`RATE`, `CATALOG_FANOUT`, `COLLECTION_CAL`, `PREVALENCE_BUCKET`)
    from extensive collection scale maintained in epoch stats `EpochStats` (`T_tau`), preventing
    silent calibration rot across COMMITs (Jeong, 2026, Prop. 2.14(ii)) and decoupling `R_q` from
    retrieval `LIMIT k`.
    """

    r_q_plus: float = 1.0
    kappa: float = 2.5
    omega_col: float = 1.0
    schema_pinned: bool = False
    mode: CountPriorMode = CountPriorMode.EXACT
    scope: PopulationScope = PopulationScope.CORPUS
    prevalence_rate: float | None = None
    r_ref: float | None = None
    n_ref: int | None = None
    relation_key: str | None = None
    fanout_mult: float = 1.0

    def __post_init__(self) -> None:
        if not math.isfinite(self.r_q_plus) or self.r_q_plus <= 0.0:
            raise ValueError(f"r_q_plus must be finite and > 0, got {self.r_q_plus!r}")
        if not math.isfinite(self.kappa) or self.kappa <= 0.0:
            raise ValueError(f"kappa must be finite and > 0, got {self.kappa!r}")
        if not math.isfinite(self.omega_col) or not (0.0 < self.omega_col <= 1.0):
            raise ValueError(f"omega_col must lie in (0, 1], got {self.omega_col!r}")
        if self.prevalence_rate is not None and not (0.0 < self.prevalence_rate < 1.0):
            raise ValueError(
                f"prevalence_rate must lie in (0, 1), got {self.prevalence_rate!r}"
            )
        if self.r_ref is not None and (not math.isfinite(self.r_ref) or self.r_ref <= 0.0):
            raise ValueError(f"r_ref must be finite and > 0, got {self.r_ref!r}")
        if self.n_ref is not None and self.n_ref <= 0:
            raise ValueError(f"n_ref must be positive, got {self.n_ref!r}")
        if not math.isfinite(self.fanout_mult) or self.fanout_mult <= 0.0:
            raise ValueError(f"fanout_mult must be finite and > 0, got {self.fanout_mult!r}")

    @classmethod
    def auto(
        cls,
        *,
        kappa: float = 2.5,
        omega_col: float = 1.0,
        scope: PopulationScope = PopulationScope.CORPUS,
    ) -> CountPrior:
        """Schema-first AUTO prior: PK/UNIQUE -> 1, else epoch catalog calibrated rate/count."""
        return cls(
            r_q_plus=1.0,
            kappa=kappa,
            omega_col=omega_col,
            schema_pinned=False,
            mode=CountPriorMode.AUTO,
            scope=scope,
        )

    @classmethod
    def exact(
        cls,
        r: float,
        *,
        kappa: float = 2.5,
        omega_col: float = 1.0,
        schema_pinned: bool = False,
        scope: PopulationScope = PopulationScope.CORPUS,
    ) -> CountPrior:
        """Fixed extensive count (invariant to table growth, e.g., entity keys or '3 co-founders')."""
        return cls(
            r_q_plus=float(r),
            kappa=kappa,
            omega_col=omega_col,
            schema_pinned=schema_pinned,
            mode=CountPriorMode.EXACT,
            scope=scope,
        )

    @classmethod
    def rate(
        cls,
        pi_q: float,
        *,
        kappa: float = 2.5,
        omega_col: float = 1.0,
        scope: PopulationScope = PopulationScope.CORPUS,
    ) -> CountPrior:
        """Intensive prevalence pi_q in (0, 1), resolved at epoch tau as R_q = pi_q * N_scope(tau)."""
        return cls(
            r_q_plus=1.0,
            kappa=kappa,
            omega_col=omega_col,
            schema_pinned=False,
            mode=CountPriorMode.RATE,
            scope=scope,
            prevalence_rate=float(pi_q),
        )

    @classmethod
    def collection_cal(
        cls,
        omega_col: float,
        r_ref: float,
        n_ref: int,
        *,
        kappa: float = 2.5,
        scope: PopulationScope = PopulationScope.CORPUS,
    ) -> CountPrior:
        """Linear Prop. 2.14(ii) rescaling (Jeong, 2026): R_q(tau) = r_ref * (N_scope(tau) / n_ref)."""
        return cls(
            r_q_plus=float(r_ref),
            kappa=kappa,
            omega_col=float(omega_col),
            schema_pinned=False,
            mode=CountPriorMode.COLLECTION_CAL,
            scope=scope,
            r_ref=float(r_ref),
            n_ref=int(n_ref),
        )

    @classmethod
    def catalog_fanout(
        cls,
        relation_key: str,
        *,
        mult: float = 1.0,
        kappa: float = 2.5,
        omega_col: float = 1.0,
        scope: PopulationScope = PopulationScope.CORPUS,
    ) -> CountPrior:
        """Intensive multiplier over epoch-maintained 1:N catalog fanout mult * d_bar_rel(T_tau)."""
        return cls(
            r_q_plus=1.0,
            kappa=kappa,
            omega_col=omega_col,
            schema_pinned=False,
            mode=CountPriorMode.CATALOG_FANOUT,
            scope=scope,
            relation_key=relation_key,
            fanout_mult=float(mult),
        )

    @classmethod
    def bucket(
        cls,
        power2_val: float,
        *,
        kappa: float = 2.5,
        omega_col: float = 1.0,
        scope: PopulationScope = PopulationScope.CORPUS,
    ) -> CountPrior:
        """Discrete log-spaced power-of-2 bucket inside finite A* grammar (<= sqrt(2)x error)."""
        return cls(
            r_q_plus=float(power2_val),
            kappa=kappa,
            omega_col=omega_col,
            schema_pinned=False,
            mode=CountPriorMode.BUCKET,
            scope=scope,
        )

    @classmethod
    def prevalence_bucket(
        cls,
        pi_b: float,
        *,
        kappa: float = 2.5,
        omega_col: float = 1.0,
        scope: PopulationScope = PopulationScope.CORPUS,
    ) -> CountPrior:
        """Discrete intensive prevalence bucket resolved dynamically against N_scope(T_tau)."""
        return cls(
            r_q_plus=1.0,
            kappa=kappa,
            omega_col=omega_col,
            schema_pinned=False,
            mode=CountPriorMode.PREVALENCE_BUCKET,
            scope=scope,
            prevalence_rate=float(pi_b),
        )

    def resolve(
        self,
        stats: EpochStats,
        table: str,
        *,
        scope_size: int | None = None,
        is_unique_key: bool = False,
    ) -> tuple[float, int]:
        """Resolve typed CountPrior against epoch stats T_tau and active population scope.

        Returns `(resolved_r_q_plus, population_n)` strictly bound to either `CORPUS` or
        `FILTERED_SCOPE` (never conflating retrieval `LIMIT k` with population size or `R_q`).
        """
        if self.scope is PopulationScope.FILTERED_SCOPE:
            if scope_size is None or scope_size < 0:
                raise ValueError(
                    "CountPrior with PopulationScope.FILTERED_SCOPE requires positive scope_size"
                )
            pop_n = int(scope_size)
        else:
            pop_n = int(
                scope_size
                if (scope_size is not None and scope_size >= 0)
                else stats.table_doc_counts.get(table, 0)
            )
        if pop_n <= 0:
            return 0.0, 0

        if self.schema_pinned or (self.mode is CountPriorMode.AUTO and is_unique_key):
            r_est = 1.0
        elif self.mode is CountPriorMode.AUTO:
            if table in stats.table_default_rates:
                r_est = stats.table_default_rates[table] * float(pop_n)
            elif table in stats.table_default_counts:
                r_est = stats.table_default_counts[table]
            else:
                r_est = 1.0
        elif self.mode in (CountPriorMode.EXACT, CountPriorMode.BUCKET):
            r_est = self.r_q_plus
        elif self.mode in (CountPriorMode.RATE, CountPriorMode.PREVALENCE_BUCKET):
            if self.prevalence_rate is None:
                raise ValueError(f"CountPrior mode {self.mode.value} requires prevalence_rate")
            r_est = self.prevalence_rate * float(pop_n)
        elif self.mode is CountPriorMode.COLLECTION_CAL:
            if self.r_ref is None or self.n_ref is None:
                raise ValueError("CountPrior COLLECTION_CAL requires r_ref and n_ref")
            r_est = self.r_ref * (float(pop_n) / float(self.n_ref))
        elif self.mode is CountPriorMode.CATALOG_FANOUT:
            if not self.relation_key:
                raise ValueError("CountPrior CATALOG_FANOUT requires relation_key")
            base_fanout = stats.relation_mean_fanouts.get(self.relation_key, 1.0)
            r_est = self.fanout_mult * base_fanout
        else:
            r_est = self.r_q_plus

        return float(r_est), pop_n


@dataclass(frozen=True)
class AnswerabilityVerdict:
    """Post-seek witness answerability verdict emitted by VERIFY_WITNESS (§3, §5.2, §6.2)."""

    pi_ans: float
    omega_col: float = 1.0
    raw_logit: float = 0.0
    witness_id: Any = None
    deadzone_eta: float = 0.0

    def __post_init__(self) -> None:
        if not math.isfinite(self.pi_ans) or not (0.0 <= self.pi_ans <= 1.0):
            raise ValueError(f"pi_ans must lie in [0, 1], got {self.pi_ans!r}")
        if not math.isfinite(self.omega_col) or not (0.0 < self.omega_col <= 1.0):
            raise ValueError(f"omega_col must lie in (0, 1], got {self.omega_col!r}")
        if not math.isfinite(self.deadzone_eta) or not (0.0 <= self.deadzone_eta < 1.0):
            raise ValueError(f"deadzone_eta must lie in [0, 1), got {self.deadzone_eta!r}")


def compute_idf_coverage(
    query_text: str,
    witness_text: str,
    term_doc_freqs: Mapping[str, int],
    corpus_size: int,
) -> float:
    """Weighted IDF coverage of witness d* over query terms: sum_{t in q cap d*} IDF(t) / sum_{t in q} IDF(t).

    High-IDF entity tokens carry dominant weight, so 1-doc collisions matching only generic
    low-IDF words ('founded', 'company', 'capital') yield sharply lower idf_cov than true hits.
    """
    raw_terms = list(dict.fromkeys(tokenize_lexical_terms(query_text)))
    if not raw_terms:
        return 1.0
    content_terms = [t for t in raw_terms if t not in _FUNCTION_STOPWORDS]
    q_terms = content_terms if content_terms else raw_terms
    w_terms = set(tokenize_lexical_terms(witness_text))
    n_docs = max(1, int(corpus_size))
    num = 0.0
    den = 0.0
    for t in q_terms:
        df = max(0, min(n_docs, int(term_doc_freqs.get(t, 0))))
        idf = math.log((n_docs - df + 0.5) / (df + 0.5) + 1.0)
        den += idf
        if t in w_terms:
            num += idf
    return float(num / den) if den > 0.0 else 1.0


def calibrate_collection_ceiling(
    labels: Sequence[int | float],
    cond_probs: Sequence[float],
    *,
    min_ceiling: float = 0.05,
) -> float:
    """Estimate collection upper ceiling omega_col in (0, 1] on confident docs (Jeong, 2026, Def. 2.11)."""
    y = np.asarray(labels, dtype=np.float64)
    p = np.asarray(cond_probs, dtype=np.float64)
    if y.size == 0 or float(np.sum(p)) <= 1e-12:
        return 1.0
    est = float(np.sum(y) / np.sum(p))
    return max(min_ceiling, min(1.0, est))


def calibrate_verifier_temperature(
    raw_logits: Sequence[float],
    labels: Sequence[int | float],
) -> float:
    """Fit scalar temperature T_ver > 0 minimizing Laplace-smoothed held-out NLL (§10.1, §11.3)."""
    lg = np.asarray(raw_logits, dtype=np.float64)
    y = np.asarray(labels, dtype=np.float64)
    if lg.size == 0:
        return 1.0
    n_pos = float(np.sum(y >= 0.5))
    n_neg = float(np.sum(y < 0.5))
    t_pos = (n_pos + 1.0) / (n_pos + 2.0)
    t_neg = 1.0 / (n_neg + 2.0)
    y_smooth = np.where(y >= 0.5, t_pos, t_neg)

    best_t = 1.0
    best_nll = float("inf")
    for t in np.geomspace(0.35, 16.0, 91):
        p = np.clip(expit(lg / float(t)), 1e-12, 1.0 - 1e-12)
        nll = float(-np.mean(y_smooth * np.log(p) + (1.0 - y_smooth) * np.log(1.0 - p)))
        if nll < best_nll:
            best_nll = nll
            best_t = float(t)
    return best_t


def calibrate_verifier_platt(
    raw_logits: Sequence[float],
    labels: Sequence[int | float],
) -> tuple[float, float]:
    """Fit 2-parameter held-out Platt calibration (T_ver, bias) minimizing binary NLL (§10.1, §11.3).

    Models P(A_q = 1 | z) = sigmoid((z + bias) / T_ver) on a strictly held-out calibration split,
    fixing any decision-threshold offset induced by class imbalance or execution-margin loss without
    altering the verifier's learned representations or ranking (AUROC).
    """
    lg = np.asarray(raw_logits, dtype=np.float64)
    y = np.asarray(labels, dtype=np.float64)
    if lg.size == 0:
        return 1.0, 0.0
    # Platt (1999) Bayes-MAP target smoothing prevents T_ver -> 0 collapse on linearly separable
    # held-out calibration splits (preserving well-calibrated probabilities out-of-domain!).
    n_pos = float(np.sum(y >= 0.5))
    n_neg = float(np.sum(y < 0.5))
    t_pos = (n_pos + 1.0) / (n_pos + 2.0)
    t_neg = 1.0 / (n_neg + 2.0)
    y_smooth = np.where(y >= 0.5, t_pos, t_neg)

    best_t = 1.0
    best_b = 0.0
    best_obj = float("inf")
    t_grid = np.geomspace(0.35, 12.0, 55)
    b_lo = float(np.min(-lg)) - 2.0
    b_hi = float(np.max(-lg)) + 2.0
    b_grid = np.linspace(max(-12.0, b_lo), min(12.0, b_hi), 61)
    for t in t_grid:
        tf = float(t)
        for b in b_grid:
            bf = float(b)
            p = np.clip(expit((lg + bf) / tf), 1e-12, 1.0 - 1e-12)
            nll = float(-np.mean(y_smooth * np.log(p) + (1.0 - y_smooth) * np.log(1.0 - p)))
            obj = nll + 1e-4 * (bf * bf) + 1e-4 * ((math.log(tf)) ** 2)
            if obj < best_obj:
                best_obj = obj
                best_t = tf
                best_b = bf
    return best_t, best_b


def calibrate_deadzone_threshold(
    cal_probs: Sequence[float],
    labels: Sequence[int | float],
    *,
    min_pos_gate: float = 0.70,
    max_eta: float = 0.85,
) -> float:
    """Fit held-out continuous deadzone threshold eta_0 in [0, max_eta] (held-out calibration, §10.1, §11.3).

    Chooses the largest deadzone cutoff eta_0 such that the 5th-percentile positive probability
    p_pos_05 on the held-out calibration split retains at least `min_pos_gate` after ramping:
        (p_pos_05 - eta_0) / (1 - eta_0) >= min_pos_gate  ==>  eta_0 = (p_pos_05 - min_pos_gate) / (1 - min_pos_gate),
    while staying at least above the calibration negatives' 95th percentile whenever separable.
    """
    p = np.asarray(cal_probs, dtype=np.float64)
    y = np.asarray(labels, dtype=np.float64)
    pos = p[y >= 0.5]
    if pos.size == 0:
        return 0.0
    p_pos_05 = float(np.quantile(pos, 0.05))
    eta = (p_pos_05 - float(min_pos_gate)) / max(1.0 - float(min_pos_gate), 1e-6)
    return float(max(0.0, min(float(max_eta), eta)))


def log_loss_skill(
    probs: Sequence[float],
    labels: Sequence[int | float],
    prevalence: float,
) -> float:
    """Normalized log-loss skill relative to constant-prevalence baseline (§11; Jeong, 2026, §5.1)."""
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-12, 1.0 - 1e-12)
    y = np.asarray(labels, dtype=np.float64)
    pi = min(max(float(prevalence), 1e-12), 1.0 - 1e-12)
    ll_model = float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))
    ll_base = float(-np.mean(y * math.log(pi) + (1.0 - y) * math.log(1.0 - pi)))
    if ll_base <= 1e-12:
        return 0.0
    return 1.0 - (ll_model / ll_base)


def _logit_scaled_sigmoid(x: float, omega_col: float) -> float:
    """Stable computation of logit(omega * sigmoid(x)) without IEEE-754 saturation (§4.2).

    Uses the exact identity:
        omega * sigmoid(x) / (1 - omega * sigmoid(x)) = omega / ((1 - omega) + exp(-x))
    =>  logit(omega * sigmoid(x)) = log(omega) - logaddexp(log(1 - omega), -x).
    Reduces identically to `x` when `omega == 1.0`, and approaches `logit(omega)` cleanly
    as `x -> +inf` without probability-clamping saturation.
    """
    if omega_col >= 1.0:
        return float(x)
    log_om = math.log(omega_col)
    log_1_minus_om = math.log1p(-omega_col)
    return float(log_om - float(np.logaddexp(log_1_minus_om, -float(x))))


@dataclass(frozen=True)
class ExponentialTiltCalibration:
    """Count-constrained exponential-tilt lexical LLR parameters (Jeong, 2026, Thm 2.4 & Cor 2.12).

    For `omega_col == 1.0`:
      LLR(d) = alpha_q * (s(d) - beta_q),  e_null = -alpha_q * beta_q.
    For `0 < omega_col < 1.0` (§4.2 & Jeong, 2026, §2.5):
      LLR(d) = logit(omega_col * sigmoid(alpha_q * s(d) - c_q)) - logit(R_q / N_scope),
      e_null = logit(omega_col * sigmoid(-c_q)) - logit(R_q / N_scope).
    """

    alpha_q: float
    beta_q: float
    e_null: float
    expected_relevant: float
    corpus_size: int
    epoch: int = 0
    max_posterior: float = 1.0
    c_q: float = 0.0
    variance_sum_vq: float = 1.0
    omega_col: float = 1.0

    def llr(self, score: float, ceiling: float | None = None) -> float:
        if self.omega_col >= 1.0:
            val = self.alpha_q * (score - self.beta_q)
        else:
            x = self.alpha_q * float(score) - self.c_q
            pi_rel = min(max(self.expected_relevant / float(max(1, self.corpus_size)), 1e-15), 1.0 - 1e-15)
            val = _logit_scaled_sigmoid(x, self.omega_col) - float(logit(pi_rel))
        if ceiling is not None:
            val = min(val, ceiling)
        return float(val)

    def cond_posterior(self, score: float) -> float:
        """Pre-ceiling conditional prominence q(s_d) = sigmoid(alpha_q * s_d - c_q)."""
        return float(expit(self.alpha_q * float(score) - self.c_q))

    def unconditional_posterior(
        self,
        score: float,
        *,
        pi_ans: float = 1.0,
        omega_col: float | None = None,
    ) -> float:
        """3-stage unconditional posterior P(R_d = 1 | s_d, q, d*) = pi_ans * omega_col * q(s_d)."""
        om = self.omega_col if omega_col is None else float(omega_col)
        return float(pi_ans * om * self.cond_posterior(score))


@dataclass
class EpochStats:
    """Epoch-versioned database statistics and calibration cache T_tau (§3, §7.1).

    Maintains extensive population counts `table_doc_counts`, 1:N catalog fanouts
    `relation_mean_fanouts` (`d_bar_rel(T_tau)`), and default collection rates so
    intensive `CountPrior` declarations survive COMMIT growth without calibration rot.
    """

    epoch: int = 0
    table_doc_counts: dict[str, int] = field(default_factory=dict)
    table_default_rates: dict[str, float] = field(default_factory=dict)
    table_default_counts: dict[str, float] = field(default_factory=dict)
    relation_mean_fanouts: dict[str, float] = field(default_factory=dict)
    scoring_params: dict[str, dict[str, float]] = field(default_factory=dict)
    query_calibrations: dict[tuple[str, str], ExponentialTiltCalibration] = field(
        default_factory=dict
    )

    def copy(self) -> EpochStats:
        """Return an independent shallow-to-dict copy for atomic rollback and speculative overlays."""
        return EpochStats(
            epoch=self.epoch,
            table_doc_counts=dict(self.table_doc_counts),
            table_default_rates=dict(self.table_default_rates),
            table_default_counts=dict(self.table_default_counts),
            relation_mean_fanouts=dict(self.relation_mean_fanouts),
            scoring_params={k: dict(v) for k, v in self.scoring_params.items()},
            query_calibrations=dict(self.query_calibrations),
        )

    def restore_from(self, other: EpochStats) -> None:
        """Copy all fields in-place from `other`, preserving this object's identity."""
        self.epoch = other.epoch
        self.table_doc_counts.clear()
        self.table_doc_counts.update(other.table_doc_counts)
        self.table_default_rates.clear()
        self.table_default_rates.update(other.table_default_rates)
        self.table_default_counts.clear()
        self.table_default_counts.update(other.table_default_counts)
        self.relation_mean_fanouts.clear()
        self.relation_mean_fanouts.update(other.relation_mean_fanouts)
        self.scoring_params.clear()
        self.scoring_params.update({k: dict(v) for k, v in other.scoring_params.items()})
        self.query_calibrations.clear()
        self.query_calibrations.update(other.query_calibrations)

    def advance_epoch(self, affected_tables: Sequence[str] | None = None) -> int:
        """Advance transaction epoch tau -> tau + 1 and invalidate drifted caches."""
        self.epoch += 1
        if affected_tables is None:
            self.query_calibrations.clear()
            self.scoring_params.clear()
        else:
            affected = set(affected_tables)
            for k in [k for k in self.query_calibrations if k[0] in affected]:
                del self.query_calibrations[k]
            for tbl in affected:
                self.scoring_params.pop(tbl, None)
        return self.epoch


def solve_count_constrained_newton(
    matched_scores: NDArray[np.float64] | Sequence[float],
    *,
    alpha_q: float,
    n_unmatched: int,
    expected_relevant: float,
    omega_col: float = 1.0,
    max_iter: int = 60,
    tol: float = 1e-12,
) -> tuple[float, float, float]:
    """Safeguarded Newton-Raphson solver for count-constrained tilt (§4.2; Jeong, 2026, §2.3, Thm 2.4).

    Solves:
        f(c) = sum_{d in matched} sigmoid(alpha_q * s_d - c) + n_unmatched * sigmoid(-c) - R_q / omega = 0
    and returns `(c_q, V_q, max_q)` where `V_q = -f'(c_q) = sum_d q_d(1 - q_d) + n_unmatched * q_0(1 - q_0)`
    is the exact negative derivative at the final Newton iterate for Implicit-Function-Theorem backprop.
    """
    vals = np.asarray(matched_scores, dtype=np.float64)
    n_matched = int(vals.size)
    n_unm = max(0, int(n_unmatched))
    n_total = n_matched + n_unm
    if n_total <= 0:
        raise ValueError("solve_count_constrained_newton requires positive population size n_total > 0")
    if not math.isfinite(omega_col) or not (0.0 < omega_col <= 1.0):
        raise ValueError(f"omega_col must lie in (0, 1], got {omega_col!r}")
    if (
        not math.isfinite(expected_relevant)
        or expected_relevant <= 0.0
        or expected_relevant >= float(omega_col) * float(n_total)
    ):
        raise ValueError(
            f"expected_relevant must lie strictly in (0, omega_col * n_total) = "
            f"(0, {omega_col * n_total}), got {expected_relevant!r}"
        )
    r_target = float(expected_relevant) / float(omega_col)

    s_min = min(float(np.min(vals)), 0.0) if n_matched > 0 else 0.0
    s_max = max(float(np.max(vals)), 0.0) if n_matched > 0 else 0.0
    lo = alpha_q * s_min - 50.0
    hi = alpha_q * s_max + 50.0

    def _eval(c_val: float) -> tuple[float, float, float]:
        if n_matched > 0:
            q_m = expit(alpha_q * vals - c_val)
            m_sum = float(np.sum(q_m))
            m_var = float(np.sum(q_m * (1.0 - q_m)))
            m_max = float(np.max(q_m))
        else:
            m_sum, m_var, m_max = 0.0, 0.0, 0.0
        if n_unm > 0:
            q0 = float(expit(-c_val))
            u_sum = float(n_unm) * q0
            u_var = float(n_unm) * q0 * (1.0 - q0)
        else:
            u_sum, u_var = 0.0, 0.0
        return (m_sum + u_sum) - r_target, m_var + u_var, m_max

    # Ensure valid sign-change bracket [lo, hi] with f(lo) >= 0 >= f(hi)
    while _eval(lo)[0] < 0.0:
        lo -= 50.0
    while _eval(hi)[0] > 0.0:
        hi += 50.0

    # Dilute warm-start clamped strictly inside (lo, hi)
    c_cur = max(lo + 1e-6, min(hi - 1e-6, alpha_q * s_max - math.log(max(r_target / float(n_total), 1e-12))))
    if not (lo < c_cur < hi):
        c_cur = 0.5 * (lo + hi)

    f_val, v_val, max_q = _eval(c_cur)
    for _ in range(max_iter):
        if f_val > 0.0:
            lo = c_cur
        else:
            hi = c_cur
        if abs(f_val) <= tol * max(1.0, r_target) or (hi - lo) <= 1e-13:
            break
        if v_val > 1e-15:
            c_prop = c_cur + (f_val / v_val)
            c_next = c_prop if (lo < c_prop < hi) else 0.5 * (lo + hi)
        else:
            c_next = 0.5 * (lo + hi)
        c_cur = c_next
        f_val, v_val, max_q = _eval(c_cur)

    return float(c_cur), float(v_val), max(0.0, min(1.0, float(max_q)))


def fit_exponential_tilt_llr(
    matched_scores: Mapping[X, float],
    corpus_size: int,
    *,
    expected_relevant: float = 1.0,
    kappa: float = 1.0,
    omega_col: float = 1.0,
    epoch: int = 0,
    max_iter: int = 60,
) -> tuple[ExponentialTiltCalibration, dict[X, float]]:
    """Solve count-constrained exponential-tilt calibration via Safeguarded Newton (§4.2; Jeong, 2026, Thm 2.4).

    Finds the unique `(beta_q, c_q)` and exact Newton variance sum `V_q = sum_j q_j(1 - q_j)` satisfying:
        sum_{d in D} sigmoid(alpha_q * s_d - c_q) = R_q / omega_col
    where `c_q = alpha_q * beta_q - logit(pi_q)` and unmatched documents (`N - |matched|`) carry score 0.0.
    Stays strictly in finite logit space (avoiding probability-clamping saturation).
    """
    if corpus_size <= 0:
        raise ValueError(f"corpus_size must be positive, got {corpus_size}")
    if not math.isfinite(omega_col) or not (0.0 < omega_col <= 1.0):
        raise ValueError(f"omega_col must lie in (0, 1], got {omega_col!r}")
    if (
        not math.isfinite(expected_relevant)
        or expected_relevant <= 0.0
        or expected_relevant >= float(omega_col) * float(corpus_size)
    ):
        raise ValueError(
            f"expected_relevant must lie strictly in (0, omega_col * corpus_size) = "
            f"(0, {omega_col * corpus_size}), got {expected_relevant!r}"
        )

    matched_vals = np.array([float(v) for v in matched_scores.values()], dtype=np.float64)
    n_matched = int(matched_vals.size)
    n_unmatched = max(0, corpus_size - n_matched)

    # Measure dispersion in relative units so the degeneracy threshold and
    # variance calculation are independent of the units of the input scores.
    scale = float(np.max(np.abs(matched_vals), initial=0.0)) or 1.0
    scaled = matched_vals / scale
    pos_vals = scaled[scaled > 0.0]
    if pos_vals.size >= 4:
        # Upper-half dispersion is strictly scale-equivariant (Jeong, 2026, Prop. 2.8) while remaining robust
        # to bimodal low-scoring single-term noise clusters in large inverted indexes (e.g. N=10,000).
        med_pos = float(np.median(pos_vals))
        upper_pos = pos_vals[pos_vals >= med_pos]
        std_pos = float(np.std(upper_pos)) if upper_pos.size > 1 else float(np.std(pos_vals))
    else:
        std_pos = float(np.std(pos_vals)) if pos_vals.size > 1 else 0.0
    # Scale-equivariant full-corpus dispersion (including n_unmatched zeros) prevents
    # degenerate alpha_q / e_null explosion when all matched docs share near-identical scores
    # (strictly preserving Jeong, 2026, Prop. 2.8 scale equivariance under s' = a * s).
    # Combine the matched population with a point mass at zero without
    # materializing a corpus-sized array for a sparse query.
    std_all = 0.0
    if n_matched:
        fraction = n_matched / (n_matched + n_unmatched)
        var_all = fraction * (float(np.var(scaled)) + (1.0 - fraction) * float(np.mean(scaled)) ** 2)
        std_all = math.sqrt(var_all)
    sigma_q = max(std_pos, std_all)
    if sigma_q <= 1e-9:
        sigma_q = float(np.mean(pos_vals)) if pos_vals.size > 0 else 1.0
    alpha_q = (kappa / sigma_q) / scale

    c_q, v_q, max_post = solve_count_constrained_newton(
        matched_vals,
        alpha_q=alpha_q,
        n_unmatched=n_unmatched,
        expected_relevant=expected_relevant,
        omega_col=omega_col,
        max_iter=max_iter,
    )
    r_prom_target = float(expected_relevant) / float(omega_col)
    pi_prom = min(max(r_prom_target / float(corpus_size), 1e-15), 1.0 - 1e-15)
    beta_q = (c_q + float(logit(pi_prom))) / alpha_q
    if omega_col >= 1.0:
        e_null = -alpha_q * beta_q
    else:
        pi_rel = min(max(float(expected_relevant) / float(corpus_size), 1e-15), 1.0 - 1e-15)
        e_null = _logit_scaled_sigmoid(-c_q, omega_col) - float(logit(pi_rel))

    cal = ExponentialTiltCalibration(
        alpha_q=float(alpha_q),
        beta_q=float(beta_q),
        e_null=float(e_null),
        expected_relevant=float(expected_relevant),
        corpus_size=corpus_size,
        epoch=epoch,
        max_posterior=max_post,
        c_q=float(c_q),
        variance_sum_vq=float(v_q),
        omega_col=float(omega_col),
    )
    llrs = {k: cal.llr(float(v)) for k, v in matched_scores.items()}
    return cal, llrs


def calibrate_bool(
    rel: LogitRelation[X],
    gamma: float,
) -> LogitRelation[X]:
    """CALIBRATE_BOOL(R, gamma): promote Rel_bool -> Rel_score with positive gain gamma > 0 (§2.2, §3).

    Eliminates Boolean erasure where raw {0, -inf} collides with neutral output delta 0.
    """
    if rel.kind is not RelationKind.BOOL:
        raise LVMTypeError(
            f"CALIBRATE_BOOL expects a BOOL relation, got {rel.kind.value}"
        )
    if not math.isfinite(gamma) or gamma <= 0.0:
        raise ValueError(f"CALIBRATE_BOOL gain gamma must be finite and > 0, got {gamma!r}")

    return LogitRelation(
        weights={k: float(gamma) for k in rel.weights},
        kind=RelationKind.EVIDENCE,
        evaluator=rel.evaluator,
        e_null=0.0,
        correlation_tag=rel.correlation_tag,
    )


def score_relation_llr(
    rel: LogitRelation[X],
    raw_scores: Mapping[X, float],
    corpus_size: int,
    *,
    expected_relevant: float = 1.0,
    kappa: float = 1.0,
    omega_col: float = 1.0,
    ceiling: float | None = None,
    epoch: int = 0,
    correlation_tag: str | None = None,
    idf_cov: float = 1.0,
    exact_key_hit: float = 0.0,
    is_unique_key: bool = False,
    witness_coverage: Callable[[X], float | None] | None = None,
) -> tuple[LogitRelation[X], ExponentialTiltCalibration]:
    """Score a candidate relation with count-constrained LLRs + DiagBundle (§4.2).

    `raw_scores` contains every match in the chosen population, including hits
    outside `rel`. Only the candidate support is emitted after fitting.

    Enforces §4.2 boundary contracts explicitly:
    - Empty scope (`corpus_size <= 0`) or non-positive count (`expected_relevant <= 0`):
      bypasses Newton solve and returns an empty suppressed relation with `boundary_status`.
    - Verified singleton (`corpus_size == 1`, `len(support_scores) == 1`, `expected_relevant == 1`,
      `omega_col == 1`): uses explicit positive score `kappa` without solving for an infinite intercept.
    - Infeasible count (`expected_relevant >= omega_col * corpus_size`): suppresses contribution
      and emits `boundary_status="infeasible_count"` instead of clamping to a bogus root.
    """
    if not math.isfinite(omega_col) or not (0.0 < omega_col <= 1.0):
        raise ValueError(f"omega_col must lie in (0, 1], got {omega_col!r}")
    support_scores = {k: float(raw_scores[k]) for k in rel.weights if k in raw_scores}

    def _suppressed_boundary(status: str) -> tuple[LogitRelation[X], ExponentialTiltCalibration]:
        cal_b = ExponentialTiltCalibration(
            alpha_q=0.0,
            beta_q=0.0,
            e_null=0.0,
            expected_relevant=max(0.0, float(expected_relevant)),
            corpus_size=max(0, int(corpus_size)),
            epoch=epoch,
            max_posterior=0.0,
            c_q=0.0,
            variance_sum_vq=0.0,
            omega_col=float(omega_col),
        )
        diag_b = DiagBundle(
            idf_cov=0.0,
            vec_abs_z=0.0,
            tail_ratio=0.0,
            xmodal_agree=0.5,
            margin_12=0.0,
            max_p_cond=0.0,
            exact_key_hit=float(exact_key_hit),
            top_witness_id=None,
            expected_count_prior=max(0.0, float(expected_relevant)),
            boundary_status=status,
        )
        ev_b: LogitRelation[X] = LogitRelation(
            weights={},
            kind=RelationKind.EVIDENCE,
            evaluator=rel.evaluator,
            e_null=0.0,
            correlation_tag=correlation_tag or rel.correlation_tag,
            reliability=0.0,
            diag=diag_b,
        )
        return ev_b, cal_b

    if corpus_size <= 0:
        return _suppressed_boundary("empty_scope")
    if not math.isfinite(expected_relevant) or expected_relevant <= 0.0:
        return _suppressed_boundary("zero_count")

    # Verified singleton EXACT(1): explicit scoring without solving for an infinite intercept (§4.2)
    if (
        corpus_size == 1
        and len(support_scores) == 1
        and abs(float(expected_relevant) - 1.0) <= 1e-6
        and omega_col >= 1.0
    ):
        only_key = next(iter(support_scores))
        sc_val = float(kappa)
        if ceiling is not None:
            sc_val = min(sc_val, float(ceiling))
        combined_s = (
            {only_key: rel.weights[only_key] + sc_val}
            if rel.kind is RelationKind.EVIDENCE
            else {only_key: sc_val}
        )
        e_null_s = rel.e_null if rel.kind is RelationKind.EVIDENCE else 0.0
        cal_s = ExponentialTiltCalibration(
            alpha_q=float(kappa),
            beta_q=0.0,
            e_null=0.0,
            expected_relevant=1.0,
            corpus_size=1,
            epoch=epoch,
            max_posterior=1.0,
            c_q=0.0,
            variance_sum_vq=0.0,
            omega_col=1.0,
        )
        diag_s = DiagBundle(
            idf_cov=float(idf_cov),
            vec_abs_z=0.0,
            tail_ratio=float(kappa),
            xmodal_agree=0.5,
            margin_12=float(kappa),
            max_p_cond=1.0,
            exact_key_hit=1.0 if is_unique_key else float(exact_key_hit),
            top_witness_id=only_key,
            expected_count_prior=1.0,
            boundary_status="singleton_exact",
        )
        ev_s = LogitRelation(
            weights=combined_s,
            kind=RelationKind.EVIDENCE,
            evaluator=rel.evaluator,
            e_null=e_null_s,
            correlation_tag=correlation_tag or rel.correlation_tag,
            reliability=1.0,
            diag=diag_s,
        )
        return ev_s, cal_s

    if float(expected_relevant) >= float(omega_col) * float(corpus_size):
        return _suppressed_boundary("infeasible_count")

    cal, population_llrs = fit_exponential_tilt_llr(
        raw_scores,
        corpus_size=corpus_size,
        expected_relevant=expected_relevant,
        kappa=kappa,
        omega_col=omega_col,
        epoch=epoch,
    )
    llrs = {k: population_llrs[k] for k in support_scores}
    if ceiling is not None:
        llrs = {k: min(v, float(ceiling)) for k, v in llrs.items()}

    if rel.kind is RelationKind.EVIDENCE:
        combined = {k: rel.weights[k] + llrs[k] for k in llrs}
        e_null = rel.e_null + cal.e_null
    else:
        combined = llrs
        e_null = cal.e_null

    # Compute zero-extra-scan structural diagnostics phi_diag with count-aware cliff margin
    # (for R_q^+ = 1: s_(1) - s_(2); for R_q^+ = k > 1: s_(1) - s_(k+1) separating the relevant block)
    ranked = sorted(support_scores.items(), key=score_rank_key)
    top_id = ranked[0][0] if ranked else None
    max_p_cond = cal.cond_posterior(ranked[0][1]) if ranked else 0.0
    sigma_eff = kappa / cal.alpha_q
    k_cliff = max(1, int(math.ceil(expected_relevant)))
    cliff = ranked[k_cliff][1] if len(ranked) > k_cliff else 0.0
    margin_12 = float((ranked[0][1] - cliff) / sigma_eff) if ranked else 0.0

    diag = DiagBundle(
        idf_cov=float(idf_cov),
        vec_abs_z=0.0,
        tail_ratio=margin_12,
        xmodal_agree=0.5,
        margin_12=margin_12,
        max_p_cond=max_p_cond,
        exact_key_hit=float(exact_key_hit),
        top_witness_id=top_id,
        expected_count_prior=float(expected_relevant),
    )

    def lookup(key: X) -> DiagBundle | None:
        # A later graph step can promote a different source. Its coverage and
        # posterior belong to that document, not to the original text winner.
        if witness_coverage is None or key not in support_scores:
            return None
        coverage = witness_coverage(key)
        if coverage is None:
            return None
        raw = support_scores[key]
        # A lower-ranked match cannot inherit the leader's separation or
        # exact-key flag. Only credit its own margin above the relevance cliff.
        margin = max(0.0, (raw - cliff) / sigma_eff)
        return DiagBundle(
            top_witness_id=key,
            idf_cov=coverage,
            margin_12=margin,
            tail_ratio=margin,
            max_p_cond=cal.cond_posterior(raw),
            expected_count_prior=diag.expected_count_prior,
        )

    ev_rel = LogitRelation(
        weights=combined,
        kind=RelationKind.EVIDENCE,
        evaluator=rel.evaluator,
        e_null=e_null,
        correlation_tag=correlation_tag or rel.correlation_tag,
        reliability=max_p_cond,
        diag=diag,
        witnesses=WitnessTrace(diag, lookup=lookup) if witness_coverage is not None else None,
    )
    return ev_rel, cal


def score_vector_tail_llr(
    rel: LogitRelation[X],
    cosine_scores: Mapping[X, float],
    *,
    tail_threshold: float | None = None,
    ceiling: float | None = None,
    correlation_tag: str | None = "vector",
    bulk_mean: float | None = None,
    bulk_std: float | None = None,
) -> LogitRelation[X]:
    """Tail-unit log-linear vector LLR scorer + DiagBundle (Jeong, 2026, §3.5).

    Uses mean tail excess m_q = E[s - s_0 | s > s_0] to produce scale-equivariant
    slope 1/m_q without fragile Gaussian-background density ratios.
    """
    matched = {k: float(cosine_scores[k]) for k in rel.weights if k in cosine_scores}
    if not matched:
        return LogitRelation(
            weights={},
            kind=RelationKind.EVIDENCE,
            evaluator=rel.evaluator,
            e_null=0.0,
            correlation_tag=correlation_tag,
            reliability=0.0,
            diag=DiagBundle(idf_cov=0.0, max_p_cond=0.0, xmodal_agree=0.0),
        )

    vals = np.array(list(matched.values()), dtype=np.float64)
    s0 = float(np.median(vals)) if tail_threshold is None else float(tail_threshold)
    excess = vals[vals > s0] - s0
    std_all = float(np.std(vals))
    mean_ex = float(np.mean(excess)) if excess.size > 0 else 0.0
    # Affine-scale-equivariant tail unit m_q (prevents slope explosion on tightly clustered LLM embeddings)
    m_q = max(mean_ex, std_all, 1e-3)
    slope = 1.0 / m_q
    # Affine-invariant non-match baseline at the lower boundary of the top-k candidate pool
    s_floor = float(np.min(vals))
    e_null = -slope * max(s0 - s_floor, 0.0)
    max_s = float(np.max(vals))
    reliability = 0.0 if (max_s - s0 <= 1e-9) else 1.0

    ranked = sorted(matched.items(), key=score_rank_key)
    top_id = ranked[0][0]
    margin_12 = (
        float((ranked[0][1] - ranked[1][1]) / m_q)
        if len(ranked) >= 2
        else float((max_s - s0) / m_q)
    )
    tail_ratio = float((max_s - s0) / m_q)
    mu_b = float(np.mean(vals)) if bulk_mean is None else float(bulk_mean)
    sd_b = max(std_all, 1e-3) if bulk_std is None else max(float(bulk_std), 1e-3)
    vec_abs_z = float((max_s - mu_b) / sd_b)

    out: dict[X, float] = {}
    for k, s in matched.items():
        llr = slope * (s - s0)
        if ceiling is not None:
            llr = min(llr, float(ceiling))
        out[k] = float(llr)

    diag = DiagBundle(
        idf_cov=1.0,
        vec_abs_z=vec_abs_z,
        tail_ratio=tail_ratio,
        xmodal_agree=0.5,
        margin_12=margin_12,
        max_p_cond=reliability,
        exact_key_hit=0.0,
        top_witness_id=top_id,
        expected_count_prior=1.0,
    )

    def vector_witness(key: X) -> DiagBundle | None:
        if key not in matched:
            return None
        score = matched[key]
        return DiagBundle(
            top_witness_id=key,
            vec_abs_z=(score - mu_b) / sd_b,
            tail_ratio=(score - s0) / m_q,
            max_p_cond=float(score - s0 > 1e-9),
        )

    return LogitRelation(
        weights=out,
        kind=RelationKind.EVIDENCE,
        evaluator=rel.evaluator,
        e_null=float(e_null),
        correlation_tag=correlation_tag,
        reliability=reliability,
        diag=diag,
        witnesses=WitnessTrace(diag, lookup=vector_witness),
    )


def pool_evidence(
    relations: Sequence[LogitRelation[X]],
    *,
    correlation: float = 0.0,
) -> LogitRelation[X]:
    """POOL_EVIDENCE: correlation-attenuated LLR pooling over the union support (§4.1).

    Implements n_eff / n = 1 / (1 + (n - 1) * r) from Jeong (2026, Thm 4.2):
      - r = 0 -> exact independent LLR sum
      - r -> 1 -> scale-neutral LLR mean
    Candidates missing from signal i receive signal i's calibrated non-match baseline e_null_i.
    """
    if not relations:
        raise ValueError("pool_evidence requires at least one evidence relation")
    if not (0.0 <= correlation < 1.0):
        raise ValueError(f"correlation r must be in [0, 1), got {correlation!r}")

    for rel in relations:
        if rel.kind is not RelationKind.EVIDENCE:
            raise LVMTypeError(
                f"POOL_EVIDENCE requires EVIDENCE relations, got {rel.kind.value}"
            )

    n = len(relations)
    scale = 1.0 / (1.0 + (n - 1) * correlation)

    union_keys: set[X] = set()
    ev_kind = EvaluatorKind.EXACT
    for rel in relations:
        union_keys.update(rel.weights.keys())
        ev_kind = combine_evaluator_kinds(ev_kind, rel.evaluator)

    out: dict[X, float] = {}
    for k in union_keys:
        total = 0.0
        for rel in relations:
            total += rel.weights.get(k, rel.e_null)
        out[k] = scale * total

    e_null = scale * sum(rel.e_null for rel in relations)
    # Merge structural diagnostics across modalities and compute cross-modal agreement!
    merged_diag: DiagBundle | None = None
    diags = [rel.diag for rel in relations if rel.diag is not None]
    if diags:
        exp_count = max(d.expected_count_prior for d in diags)
        k_cliff = max(1, int(math.ceil(exp_count)))
        pooled_top_id = min(out.items(), key=score_rank_key)[0] if out else None
        if sum(bool(r) for r in relations) >= 2:
            # Count-aware cross-modal agreement: rank <= k_cliff counts as full agreement (1.0)
            agree_scores: list[float] = []
            check_k = max(10, k_cliff + 4)
            for r in relations:
                ranked_r = [k for k, _ in r.top_k(check_k)]
                if pooled_top_id in ranked_r:
                    rank_pos = ranked_r.index(pooled_top_id) + 1
                    agree_scores.append(1.0 if rank_pos <= k_cliff else float(k_cliff) / float(rank_pos))
                else:
                    agree_scores.append(0.0)
            xmodal_agree = float(np.mean(agree_scores))
        else:
            xmodal_agree = diags[0].xmodal_agree

        # Preserve lexical idf_cov from text streams and vector z/tail from vector streams
        text_diags = [
            rel.diag
            for rel in relations
            if rel.diag is not None and (rel.correlation_tag or "").startswith("text:")
        ]
        vec_diags = [
            rel.diag
            for rel in relations
            if rel.diag is not None and (rel.correlation_tag or "").startswith("vector:")
        ]
        idf_cov = min(d.idf_cov for d in text_diags) if text_diags else min(d.idf_cov for d in diags)
        vec_abs_z = max(d.vec_abs_z for d in vec_diags) if vec_diags else max(d.vec_abs_z for d in diags)
        tail_ratio = max(d.tail_ratio for d in vec_diags) if vec_diags else max(d.tail_ratio for d in diags)
        merged_diag = DiagBundle(
            idf_cov=idf_cov,
            vec_abs_z=vec_abs_z,
            tail_ratio=tail_ratio,
            xmodal_agree=xmodal_agree,
            margin_12=max(d.margin_12 for d in diags),
            max_p_cond=max(rel.reliability for rel in relations),
            exact_key_hit=max(d.exact_key_hit for d in diags),
            top_witness_id=pooled_top_id,
            expected_count_prior=max(d.expected_count_prior for d in diags),
        )

    return LogitRelation(
        weights=out,
        kind=RelationKind.EVIDENCE,
        evaluator=ev_kind,
        e_null=float(e_null),
        reliability=max(rel.reliability for rel in relations),
        diag=merged_diag,
    )


def effective_filter_pool_k(target_k: int, estimated_selectivity: float, margin: float = 2.0) -> int:
    """Selectivity-compensated candidate pool size for filtered SEEK_VECTOR (§7.2, Appendix A Suite F)."""
    if target_k <= 0:
        raise ValueError(f"target_k must be positive, got {target_k}")
    if not (0.0 < estimated_selectivity <= 1.0):
        raise ValueError(
            f"estimated_selectivity must lie in (0, 1], got {estimated_selectivity!r}"
        )
    return max(target_k, int(math.ceil(margin * target_k / estimated_selectivity)))
