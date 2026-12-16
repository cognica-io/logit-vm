#
# Logit Virtual Machine
#
# Copyright (c) 2023-2026 Cognica, Inc.
#

"""Log semirings and typed logit-valued relations (LVM §2, §4.1–4.7)."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass
from enum import Enum
from typing import Any, Generic, TypeVar

X = TypeVar("X")
Y = TypeVar("Y")
Z = TypeVar("Z")

NEG_INF: float = -math.inf


class RelationKind(str, Enum):
    """Distinguishes Boolean support relations from calibrated LLR evidence relations (§2.3)."""

    BOOL = "bool"
    EVIDENCE = "evidence"


class EvaluatorKind(str, Enum):
    """Distinguishes exact physical evaluators from epsilon-approximate ones (§9.1)."""

    EXACT = "exact"
    EPS_APPROX = "eps_approx"


class SemiringMode(str, Enum):
    """Semiring aggregation mode (§2.2).

    MAX_PLUS is the default retrieval/query semiring (idempotent, sign-preserving,
    immune to corpus multiplicity and cyclic graph path inflation).
    DISJOINT_LSE is restricted strictly to mutually exclusive latent-path marginalization.
    """

    MAX_PLUS = "max_plus"
    DISJOINT_LSE = "disjoint_lse"


class LVMError(Exception):
    """Base error for Logit Virtual Machine violations."""


class LVMTypeError(LVMError, TypeError):
    """Raised when an LVM typing rule or physical-exactness constraint is violated."""


class LVMExecutionError(LVMError, RuntimeError):
    """Raised on invalid VM execution state or runtime failure."""


def logaddexp(a: float, b: float) -> float:
    """Numerically stable log(exp(a) + exp(b)) over K_log = R U {-inf}."""
    if a == NEG_INF:
        return b
    if b == NEG_INF:
        return a
    m = a if a >= b else b
    return m + math.log1p(math.exp(-abs(a - b)))


def semiring_add(a: float, b: float, mode: SemiringMode = SemiringMode.MAX_PLUS) -> float:
    """Semiring addition a (+) b over K_log."""
    if mode is SemiringMode.MAX_PLUS:
        return a if a >= b else b
    return logaddexp(a, b)


def semiring_sum(values: Iterable[float], mode: SemiringMode = SemiringMode.MAX_PLUS) -> float:
    """Finite semiring aggregation over values in K_log (empty -> -inf)."""
    acc = NEG_INF
    if mode is SemiringMode.MAX_PLUS:
        for v in values:
            if v > acc:
                acc = v
        return acc
    finite = [v for v in values if v > NEG_INF]
    if not finite:
        return NEG_INF
    m = max(finite)
    return m + math.log(sum(math.exp(v - m) for v in finite))


def semiring_mul(a: float, b: float) -> float:
    """Semiring multiplication a (*) b = a + b with -inf absorbing."""
    if a == NEG_INF or b == NEG_INF:
        return NEG_INF
    return a + b


def combine_evaluator_kinds(a: EvaluatorKind, b: EvaluatorKind) -> EvaluatorKind:
    """Any operation depending on an eps-approximate input becomes eps-approximate."""
    if a is EvaluatorKind.EPS_APPROX or b is EvaluatorKind.EPS_APPROX:
        return EvaluatorKind.EPS_APPROX
    return EvaluatorKind.EXACT


@dataclass(frozen=True)
class DiagBundle:
    """Zero-extra-scan scale-invariant structural diagnostics phi_diag attached to Rel_ev (§4.8, §7.5).

    Supplied by UQA SCORE_TEXT / SCORE_VECTOR / POOL_EVIDENCE for post-seek VERIFY_WITNESS
    to detect 1-doc false-positive collisions without serializing witness text into prompts.
    """

    idf_cov: float = 1.0
    vec_abs_z: float = 0.0
    tail_ratio: float = 0.0
    xmodal_agree: float = 0.5
    margin_12: float = 0.0
    max_p_cond: float = 1.0
    exact_key_hit: float = 0.0
    top_witness_id: Any = None
    expected_count_prior: float = 1.0
    boundary_status: str = "ok"

    def to_feature_vector(self) -> tuple[float, ...]:
        """Return fixed-order 7-dim corpus-size-invariant feature tuple bounded in [-1, 1]."""
        return (
            float(self.idf_cov),
            math.tanh(float(self.vec_abs_z) / 4.0),
            math.tanh(float(self.tail_ratio) / 4.0),
            float(self.xmodal_agree),
            math.tanh(float(self.margin_12) / 4.0),
            float(self.max_p_cond),
            float(self.exact_key_hit),
        )


def score_rank_key(item: tuple[X, float]) -> tuple[float, str]:
    """Order candidates and their witnesses by score descending, then repr(key) ascending."""
    key, score = item
    return -score, repr(key)


@dataclass(frozen=True)
class LogitRelation(Generic[X]):
    """Sparse typed logit-valued relation R: X -> K_log (§2.3–2.4).

    Only tuples in supp(R) = {x : R(x) > -inf} are stored in `weights`.
    Absent keys implicitly map to -inf (structural absence).

    Invariants:
    - All stored values in `weights` are finite floats (no NaN, no +-inf).
    - `e_null` is a finite float (0.0 for BOOL; calibrated non-match LLR for EVIDENCE).
    - For BOOL relations, all stored weights equal 0.0.
    """

    weights: Mapping[X, float]
    kind: RelationKind = RelationKind.BOOL
    evaluator: EvaluatorKind = EvaluatorKind.EXACT
    e_null: float = 0.0
    correlation_tag: str | None = None
    reliability: float = 1.0
    diag: DiagBundle | None = None

    def __post_init__(self) -> None:
        if not math.isfinite(self.e_null):
            raise LVMTypeError(f"e_null must be finite, got {self.e_null!r}")
        if not math.isfinite(self.reliability) or not (0.0 <= self.reliability <= 1.0):
            raise LVMTypeError(f"reliability must lie in [0, 1], got {self.reliability!r}")
        cleaned: dict[X, float] = {}
        for k, v in self.weights.items():
            fv = float(v)
            if math.isnan(fv) or fv == math.inf:
                raise LVMTypeError(f"Invalid non-finite weight {v!r} for tuple {k!r}")
            if fv == NEG_INF:
                continue
            if self.kind is RelationKind.BOOL and fv != 0.0:
                raise LVMTypeError(
                    f"BOOL relation tuples must have weight 0.0 (got {fv!r} for {k!r}); "
                    "use RelationKind.EVIDENCE for weighted relations."
                )
            cleaned[k] = fv
        object.__setattr__(self, "weights", cleaned)

    @classmethod
    def boolean_embedding(
        cls,
        items: Iterable[X],
        *,
        evaluator: EvaluatorKind = EvaluatorKind.EXACT,
    ) -> LogitRelation[X]:
        """Embed a classical set B into Rel_bool via eta(B)(x) = 0 if x in B else -inf."""
        return cls(
            weights={x: 0.0 for x in items},
            kind=RelationKind.BOOL,
            evaluator=evaluator,
            e_null=0.0,
        )

    @classmethod
    def from_evidence(
        cls,
        weights: Mapping[X, float],
        *,
        e_null: float = 0.0,
        evaluator: EvaluatorKind = EvaluatorKind.EXACT,
        correlation_tag: str | None = None,
        reliability: float = 1.0,
        diag: DiagBundle | None = None,
    ) -> LogitRelation[X]:
        """Construct a calibrated Rel_ev relation with explicit non-match baseline e_null."""
        return cls(
            weights=weights,
            kind=RelationKind.EVIDENCE,
            evaluator=evaluator,
            e_null=e_null,
            correlation_tag=correlation_tag,
            reliability=reliability,
            diag=diag,
        )

    def get(self, key: X) -> float:
        """Return R(key) in K_log (-inf if outside support)."""
        return self.weights.get(key, NEG_INF)

    def support(self) -> frozenset[X]:
        """Return supp(R) = {x : R(x) > -inf}."""
        return frozenset(self.weights.keys())

    def __len__(self) -> int:
        return len(self.weights)

    def __contains__(self, key: object) -> bool:
        return key in self.weights

    def __iter__(self) -> Iterator[X]:
        return iter(self.weights)

    def items(self) -> Iterable[tuple[X, float]]:
        return self.weights.items()

    def top_k(self, k: int) -> list[tuple[X, float]]:
        """Deterministic top-k tuples sorted by weight descending, then repr(key) ascending."""
        return sorted(self.weights.items(), key=score_rank_key)[:k]


# ---------------------------------------------------------------------------
# Relational Algebra Operators over LogitRelation (§4.1–4.7)
# ---------------------------------------------------------------------------


def relation_union(
    left: LogitRelation[X],
    right: LogitRelation[X],
    *,
    mode: SemiringMode = SemiringMode.MAX_PLUS,
) -> LogitRelation[X]:
    """Union R U S under Max-Plus (default) or explicit DISJOINT_LSE (§4.1)."""
    if left.kind is not right.kind:
        raise LVMTypeError(
            f"UNION requires matching relation kinds, got {left.kind.value} and {right.kind.value}"
        )
    if left.kind is RelationKind.BOOL and mode is SemiringMode.DISJOINT_LSE:
        raise LVMTypeError("DISJOINT_LSE is invalid on BOOL relations (breaks exact {0, -inf} values)")

    out: dict[X, float] = dict(left.weights)
    for k, rv in right.weights.items():
        if k in out:
            out[k] = semiring_add(out[k], rv, mode=mode)
        else:
            out[k] = rv

    e_null = (
        0.0
        if left.kind is RelationKind.BOOL
        else semiring_add(left.e_null, right.e_null, mode=mode)
    )
    return LogitRelation(
        weights=out,
        kind=left.kind,
        evaluator=combine_evaluator_kinds(left.evaluator, right.evaluator),
        e_null=e_null,
        reliability=max(left.reliability, right.reliability),
        diag=left.diag if left.reliability >= right.reliability else right.diag,
    )


def _masked_diag(rel: LogitRelation[X], retained: Mapping[X, float] | set[X]) -> DiagBundle | None:
    """Drop witness features when a mask removes the document they describe."""
    diag = rel.diag
    if diag is None or len(retained) == len(rel) or diag.top_witness_id in retained:
        return diag
    # Scores alone cannot recover lexical coverage or exact-key status.
    # A missing bundle would implicitly verify every nonempty relation.
    return DiagBundle(idf_cov=0.0, max_p_cond=0.0, expected_count_prior=diag.expected_count_prior)


def relation_intersect(
    left: LogitRelation[X],
    right: LogitRelation[X],
) -> LogitRelation[X]:
    """Structural constraint intersection (§4.2).

    - BOOL cap BOOL -> BOOL with weight 0.0 on B1 cap B2.
    - EVIDENCE cap BOOL (or BOOL cap EVIDENCE) -> masks evidence support by Boolean constraint,
      preserving calibrated LLR weights and e_null without distorting scale.
    - EVIDENCE cap EVIDENCE -> support intersection with weight addition (use pool_evidence for
      correlated multi-signal relevance pooling!).
    """
    common = left.weights.keys() & right.weights.keys()
    ev_kind = combine_evaluator_kinds(left.evaluator, right.evaluator)

    if left.kind is RelationKind.BOOL and right.kind is RelationKind.BOOL:
        return LogitRelation(
            weights={k: 0.0 for k in common},
            kind=RelationKind.BOOL,
            evaluator=ev_kind,
            e_null=0.0,
        )
    if left.kind is RelationKind.EVIDENCE and right.kind is RelationKind.BOOL:
        return LogitRelation(
            weights={k: left.weights[k] for k in common},
            kind=RelationKind.EVIDENCE,
            evaluator=ev_kind,
            e_null=left.e_null,
            correlation_tag=left.correlation_tag,
            reliability=left.reliability,
            diag=_masked_diag(left, common),
        )
    if left.kind is RelationKind.BOOL and right.kind is RelationKind.EVIDENCE:
        return LogitRelation(
            weights={k: right.weights[k] for k in common},
            kind=RelationKind.EVIDENCE,
            evaluator=ev_kind,
            e_null=right.e_null,
            correlation_tag=right.correlation_tag,
            reliability=right.reliability,
            diag=_masked_diag(right, common),
        )
    # EVIDENCE cap EVIDENCE: independent event/log-potential conjunction
    return LogitRelation(
        weights={k: left.weights[k] + right.weights[k] for k in common},
        kind=RelationKind.EVIDENCE,
        evaluator=ev_kind,
        e_null=left.e_null + right.e_null,
        reliability=min(left.reliability, right.reliability),
        diag=_masked_diag(left, common) or _masked_diag(right, common),
    )


def relation_difference(
    left: LogitRelation[X],
    right: LogitRelation[X],
    *,
    allow_approximate_subtrahend: bool = False,
) -> LogitRelation[X]:
    """Support-level difference R \\ S (§4.3).

    Enforces Typing Constraint 4.3.1: the subtrahend S must come from an EXACT evaluator
    unless explicitly opted into approximate exclusion.
    """
    if right.evaluator is EvaluatorKind.EPS_APPROX and not allow_approximate_subtrahend:
        raise LVMTypeError(
            "Typing Constraint 4.3.1 violated: DIFFERENCE subtrahend S cannot be an "
            "eps-approximate relation (ANN recall misses cause false-positive leakage). "
            "Evaluate S with an exact index or set allow_approximate_subtrahend=True explicitly."
        )
    out = {k: v for k, v in left.weights.items() if k not in right.weights}
    return LogitRelation(
        weights=out,
        kind=left.kind,
        evaluator=combine_evaluator_kinds(left.evaluator, right.evaluator),
        e_null=left.e_null,
        correlation_tag=left.correlation_tag,
        reliability=left.reliability,
        diag=_masked_diag(left, out),
    )


def relation_filter(
    rel: LogitRelation[X],
    predicate: Callable[[X], bool],
) -> LogitRelation[X]:
    """Deterministic multiplicative mask Filter_phi(R) (§4.4)."""
    out = {k: v for k, v in rel.weights.items() if predicate(k)}
    return LogitRelation(
        weights=out,
        kind=rel.kind,
        evaluator=rel.evaluator,
        e_null=rel.e_null,
        correlation_tag=rel.correlation_tag,
        reliability=rel.reliability,
        diag=_masked_diag(rel, out),
    )


def relation_join(
    left: LogitRelation[X],
    right: LogitRelation[Y],
    predicate: Callable[[X, Y], bool],
) -> LogitRelation[tuple[X, Y]]:
    """Logit-valued join R |><|_theta S (§4.5).

    Joining EVIDENCE with BOOL preserves evidence weights (R(x) + 0 = R(x)) and e_null.
    """
    out: dict[tuple[X, Y], float] = {}
    for x, lx in left.weights.items():
        for y, ry in right.weights.items():
            if predicate(x, y):
                out[(x, y)] = lx + ry

    ev_kind = combine_evaluator_kinds(left.evaluator, right.evaluator)
    if left.kind is RelationKind.BOOL and right.kind is RelationKind.BOOL:
        kind = RelationKind.BOOL
        e_null = 0.0
        rel_val = 1.0
    elif left.kind is RelationKind.EVIDENCE and right.kind is RelationKind.BOOL:
        kind = RelationKind.EVIDENCE
        e_null = left.e_null
        rel_val = left.reliability
    elif left.kind is RelationKind.BOOL and right.kind is RelationKind.EVIDENCE:
        kind = RelationKind.EVIDENCE
        e_null = right.e_null
        rel_val = right.reliability
    else:
        kind = RelationKind.EVIDENCE
        e_null = left.e_null + right.e_null
        rel_val = min(left.reliability, right.reliability)

    return LogitRelation(
        weights=out,
        kind=kind,
        evaluator=ev_kind,
        e_null=e_null,
        reliability=rel_val,
        diag=left.diag or right.diag,
    )


def relation_project(
    rel: LogitRelation[X],
    projection: Callable[[X], Y],
    *,
    mode: SemiringMode = SemiringMode.MAX_PLUS,
) -> LogitRelation[Y]:
    """Projection Project_pi(R)(y) = (+) _{x: pi(x)=y} R(x) (§4.6, Max-Plus default)."""
    if rel.kind is RelationKind.BOOL and mode is SemiringMode.DISJOINT_LSE:
        raise LVMTypeError("DISJOINT_LSE projection is invalid on BOOL relations")

    buckets: dict[Y, list[float]] = {}
    for x, w in rel.weights.items():
        y = projection(x)
        buckets.setdefault(y, []).append(w)

    out = {y: semiring_sum(ws, mode=mode) for y, ws in buckets.items()}
    return LogitRelation(
        weights=out,
        kind=rel.kind,
        evaluator=rel.evaluator,
        e_null=rel.e_null,
        correlation_tag=rel.correlation_tag,
        reliability=rel.reliability,
        diag=rel.diag,
    )


def relation_traverse(
    frontier: LogitRelation[X],
    edges: Mapping[tuple[X, X], float],
    *,
    hops: int = 1,
    mode: SemiringMode = SemiringMode.MAX_PLUS,
    edges_kind: RelationKind = RelationKind.BOOL,
    edges_evaluator: EvaluatorKind = EvaluatorKind.EXACT,
) -> LogitRelation[X]:
    """Multi-hop graph traversal Traverse_r^k(F) via semiring matrix multiplication (§4.7)."""
    if hops < 0:
        raise ValueError(f"hops must be non-negative, got {hops}")
    if hops == 0:
        return frontier

    # Build adjacency list once for sparse O(|supp| * deg) traversal
    adj: dict[X, list[tuple[X, float]]] = {}
    for (u, v), ew in edges.items():
        if ew > NEG_INF:
            adj.setdefault(u, []).append((v, float(ew)))

    out_kind = (
        RelationKind.EVIDENCE
        if (frontier.kind is RelationKind.EVIDENCE or edges_kind is RelationKind.EVIDENCE)
        else RelationKind.BOOL
    )
    if out_kind is RelationKind.BOOL and mode is SemiringMode.DISJOINT_LSE:
        raise LVMTypeError("DISJOINT_LSE traversal is invalid on BOOL relations")

    cur = frontier
    for _ in range(hops):
        buckets: dict[X, list[float]] = {}
        for u, fw in cur.weights.items():
            for v, ew in adj.get(u, ()):
                buckets.setdefault(v, []).append(fw + ew)
        nxt_weights = {v: semiring_sum(ws, mode=mode) for v, ws in buckets.items()}
        cur = LogitRelation(
            weights=nxt_weights,
            kind=out_kind,
            evaluator=combine_evaluator_kinds(cur.evaluator, edges_evaluator),
            e_null=cur.e_null if out_kind is RelationKind.EVIDENCE else 0.0,
            correlation_tag=cur.correlation_tag,
            reliability=cur.reliability,
            diag=cur.diag,
        )
    return cur
