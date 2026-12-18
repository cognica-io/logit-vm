#
# Logit Virtual Machine
#
# Copyright (c) 2023-2026 Cognica, Inc.
#

"""Log semirings and typed logit-valued relations (LVM §2, §4.1)."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass, field, replace
from enum import Enum
from typing import Any, Generic, TypeVar

X = TypeVar("X")
Y = TypeVar("Y")
Z = TypeVar("Z")

NEG_INF: float = -math.inf


class RelationKind(str, Enum):
    """Distinguishes Boolean support relations from calibrated LLR evidence relations (§2.2)."""

    BOOL = "bool"
    EVIDENCE = "evidence"


class EvaluatorKind(str, Enum):
    """Distinguishes exact physical evaluators from epsilon-approximate ones (§7.2)."""

    EXACT = "exact"
    EPS_APPROX = "eps_approx"


class SemiringMode(str, Enum):
    """Semiring aggregation mode (§2.1).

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
    """Zero-extra-scan scale-invariant structural diagnostics phi_diag attached to Rel_ev (§3, §5.2).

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
class WitnessTrace(Generic[X]):
    """Map each result key back to a source document, across any number of hops.

    An absent map means the keys are still document IDs. Keep the original
    diagnostics even when their document temporarily loses the lead.
    """

    primary: DiagBundle
    origins: Mapping[X, Any] | None = None
    lookup: Callable[[Any], DiagBundle | None] | None = field(default=None, repr=False, compare=False)

    def origin(self, key: X) -> Any:
        return key if self.origins is None else self.origins.get(key)

    def select(self, weights: Mapping[X, float], current: DiagBundle | None) -> DiagBundle:
        if not weights and current is not None and current.top_witness_id is None:
            return current
        if weights:
            winner = min(weights.items(), key=score_rank_key)[0]
            source = self.origin(winner)
            if source is not None:
                if source == self.primary.top_witness_id:
                    return self.primary
                if current is not None and source == current.top_witness_id:
                    return current
                if self.lookup is not None:
                    diag = self.lookup(source)
                    if diag is not None:
                        return diag
        # None means unconditional approval to the default verifier. A stream
        # with a lost or ambiguous witness must instead explicitly abstain.
        return DiagBundle(
            idf_cov=0.0, max_p_cond=0.0, expected_count_prior=self.primary.expected_count_prior,
            boundary_status="missing_witness",
        )


@dataclass(frozen=True)
class LogitRelation(Generic[X]):
    """Sparse typed logit-valued relation R: X -> K_log (§2.2).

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
    witnesses: WitnessTrace[X] | None = field(default=None, repr=False)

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
        if self.witnesses is not None:
            diag = self.witnesses.select(cleaned, self.diag)
            if diag is not self.diag:
                object.__setattr__(self, "reliability", diag.max_p_cond)
                object.__setattr__(self, "diag", diag)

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

    def with_weights(
        self, weights: Mapping[X, float], *, e_null: float | None = None
    ) -> LogitRelation[X]:
        """Recheck the winning witness when masking or clipping existing candidates."""
        return replace(
            self,
            weights=weights,
            e_null=self.e_null if e_null is None else e_null,
            witnesses=_trace(self),
        )


# ---------------------------------------------------------------------------
# Relational Algebra Operators over LogitRelation (§4.1)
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


def _trace(rel: LogitRelation[X]) -> WitnessTrace[X] | None:
    if rel.witnesses is not None:
        return rel.witnesses
    return WitnessTrace(rel.diag) if rel.diag is not None else None


def relation_intersect(
    left: LogitRelation[X],
    right: LogitRelation[X],
) -> LogitRelation[X]:
    """Structural constraint intersection (§4.1).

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
        return replace(
            left,
            weights={k: left.weights[k] for k in common},
            evaluator=ev_kind,
            witnesses=_trace(left),
        )
    if left.kind is RelationKind.BOOL and right.kind is RelationKind.EVIDENCE:
        return replace(
            right,
            weights={k: right.weights[k] for k in common},
            evaluator=ev_kind,
            witnesses=_trace(right),
        )
    # EVIDENCE cap EVIDENCE: independent event/log-potential conjunction
    return LogitRelation(
        weights={k: left.weights[k] + right.weights[k] for k in common},
        kind=RelationKind.EVIDENCE,
        evaluator=ev_kind,
        e_null=left.e_null + right.e_null,
        reliability=min(left.reliability, right.reliability),
        witnesses=_trace(left) or _trace(right),
    )


def relation_difference(
    left: LogitRelation[X],
    right: LogitRelation[X],
    *,
    allow_approximate_subtrahend: bool = False,
) -> LogitRelation[X]:
    """Support-level difference R \\ S (§4.1).

    Enforces the §4.1 exact-support constraint: the subtrahend S must come from an EXACT evaluator
    unless explicitly opted into approximate exclusion.
    """
    if right.evaluator is EvaluatorKind.EPS_APPROX and not allow_approximate_subtrahend:
        raise LVMTypeError(
            "§4.1 exact-support constraint violated: DIFFERENCE subtrahend S cannot be an "
            "eps-approximate relation (ANN recall misses cause false-positive leakage). "
            "Evaluate S with an exact index or set allow_approximate_subtrahend=True explicitly."
        )
    out = {k: v for k, v in left.weights.items() if k not in right.weights}
    return replace(
        left, weights=out, witnesses=_trace(left),
        evaluator=combine_evaluator_kinds(left.evaluator, right.evaluator),
    )


def relation_filter(
    rel: LogitRelation[X],
    predicate: Callable[[X], bool],
) -> LogitRelation[X]:
    """Deterministic multiplicative mask Filter_phi(R) (§4.1)."""
    out = {k: v for k, v in rel.weights.items() if predicate(k)}
    return rel.with_weights(out)


def relation_join(
    left: LogitRelation[X],
    right: LogitRelation[Y],
    predicate: Callable[[X, Y], bool],
) -> LogitRelation[tuple[X, Y]]:
    """Logit-valued join R |><|_theta S (§4.1).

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


def _aggregate_paths(
    rel: LogitRelation[X],
    paths: Iterable[tuple[X, Y, float]],
    mode: SemiringMode,
    kind: RelationKind,
    evaluator: EvaluatorKind,
) -> LogitRelation[Y]:
    """Reduce incoming paths and carry their document IDs through key changes."""
    trace = _trace(rel)
    buckets: dict[Y, list[float]] = {}
    origins: dict[Y, Any] = {}
    best: dict[Y, float] = {}
    for src, dst, score in paths:
        buckets.setdefault(dst, []).append(score)
        if trace is None:
            continue
        origin = trace.origin(src)
        if mode is SemiringMode.DISJOINT_LSE:
            # A sum of independent paths from different documents has no
            # single document whose verification features describe the sum.
            if origins.setdefault(dst, origin) != origin:
                origins[dst] = None
        elif dst not in best or score > best[dst] or (
            score == best[dst] and repr(origin) < repr(origins[dst])
        ):
            best[dst] = score
            origins[dst] = origin

    return LogitRelation(
        weights={key: semiring_sum(ws, mode=mode) for key, ws in buckets.items()},
        kind=kind,
        evaluator=evaluator,
        e_null=rel.e_null if kind is RelationKind.EVIDENCE else 0.0,
        correlation_tag=rel.correlation_tag,
        reliability=rel.reliability,
        diag=rel.diag,
        witnesses=WitnessTrace(trace.primary, origins, trace.lookup) if trace else None,
    )


def relation_project(
    rel: LogitRelation[X],
    projection: Callable[[X], Y],
    *,
    mode: SemiringMode = SemiringMode.MAX_PLUS,
) -> LogitRelation[Y]:
    """Projection Project_pi(R)(y) = (+) _{x: pi(x)=y} R(x) (§4.1, Max-Plus default)."""
    if rel.kind is RelationKind.BOOL and mode is SemiringMode.DISJOINT_LSE:
        raise LVMTypeError("DISJOINT_LSE projection is invalid on BOOL relations")

    paths = ((x, projection(x), w) for x, w in rel.weights.items())
    return _aggregate_paths(rel, paths, mode, rel.kind, rel.evaluator)


def relation_traverse(
    frontier: LogitRelation[X],
    edges: Mapping[tuple[X, X], float],
    *,
    hops: int = 1,
    mode: SemiringMode = SemiringMode.MAX_PLUS,
    edges_kind: RelationKind = RelationKind.BOOL,
    edges_evaluator: EvaluatorKind = EvaluatorKind.EXACT,
) -> LogitRelation[X]:
    """Multi-hop graph traversal Traverse_r^k(F) via semiring matrix multiplication (§4.1)."""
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
        paths = (
            (u, v, fw + ew)
            for u, fw in cur.weights.items()
            for v, ew in adj.get(u, ())
        )
        cur = _aggregate_paths(
            cur, paths, mode, out_kind, combine_evaluator_kinds(cur.evaluator, edges_evaluator)
        )
    return cur
