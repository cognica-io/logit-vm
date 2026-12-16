#
# Logit Virtual Machine
#
# Copyright (c) 2023-2026 Cognica, Inc.
#

"""Baseline-shifted ACCUM (Thm 2.5.1) and Prefix-Conditional Finite-State ACCUM_TRIE (§4.9–4.10)."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
from typing import Generic, Protocol, TypeVar

import numpy as np
from numpy.typing import NDArray

from logit_vm.semiring import (
    NEG_INF,
    DiagBundle,
    LogitRelation,
    LVMTypeError,
    RelationKind,
    SemiringMode,
    semiring_sum,
)

X = TypeVar("X")
Y = TypeVar("Y")


class TokenizerProtocol(Protocol):
    """Minimal deterministic tokenizer interface required by ACCUM_TRIE."""

    @property
    def vocab_size(self) -> int: ...

    def encode(self, text: str) -> list[int]: ...

    def decode(self, token_ids: Sequence[int]) -> str: ...


class SimpleTokenizer:
    """Deterministic longest-match subword tokenizer for testing and standalone pipelines."""

    def __init__(self, vocab: Sequence[str]) -> None:
        if len(set(vocab)) != len(vocab):
            raise ValueError("Tokenizer vocabulary tokens must be unique")
        self._id_to_tok = list(vocab)
        self._tok_to_id = {t: i for i, t in enumerate(vocab)}
        self._sorted_toks = sorted(vocab, key=len, reverse=True)

    @property
    def vocab_size(self) -> int:
        return len(self._id_to_tok)

    def token_to_id(self, token: str) -> int:
        return self._tok_to_id[token]

    def id_to_token(self, token_id: int) -> str:
        return self._id_to_tok[token_id]

    def encode(self, text: str) -> list[int]:
        ids: list[int] = []
        pos = 0
        n = len(text)
        while pos < n:
            matched = False
            for tok in self._sorted_toks:
                if tok and text.startswith(tok, pos):
                    ids.append(self._tok_to_id[tok])
                    pos += len(tok)
                    matched = True
                    break
            if not matched:
                raise KeyError(f"Cannot tokenize substring starting at index {pos}: {text[pos:]!r}")
        return ids

    def decode(self, token_ids: Sequence[int]) -> str:
        return "".join(self._id_to_tok[i] for i in token_ids)


# ---------------------------------------------------------------------------
# Single-Slot Baseline-Shifted ACCUM (Theorem 2.5.1, §4.9)
# ---------------------------------------------------------------------------


def canonical_projection(x: X, y: Y) -> float:
    """Identity canonical projection kernel psi(x, y) = 0 if x == y else -inf."""
    return 0.0 if x == y else NEG_INF


def accum_sparse(
    rel: LogitRelation[X],
    projection: Callable[[X, Y], float],
    output_domain: Iterable[Y],
    *,
    mode: SemiringMode = SemiringMode.MAX_PLUS,
    max_magnitude: float | None = None,
) -> dict[Y, float]:
    """Single-slot baseline-shifted ACCUM returning sparse strictly-real deltas (§4.9, Thm 2.5.1).

    For each y in output_domain:
      Delta_omega(y) = ((+) _{x in C_y} (R(x) + psi(x, y))) - e_null   if C_y != empty
                       0.0                                              if C_y == empty

    Enforces Typing Rule 2.3.1: `rel` must be RelationKind.EVIDENCE (not raw BOOL).
    """
    if rel.kind is not RelationKind.EVIDENCE:
        raise LVMTypeError(
            "Typing Rule 2.3.1 violated: ACCUM requires RelationKind.EVIDENCE. "
            "Apply CALIBRATE_BOOL or SCORE_* before ACCUM."
        )

    delta: dict[Y, float] = {}
    for y in output_domain:
        contribs: list[float] = []
        for x, rx in rel.weights.items():
            psi_xy = projection(x, y)
            if psi_xy > NEG_INF:
                contribs.append(rx + psi_xy)
        if not contribs:
            delta[y] = 0.0
        else:
            raw = semiring_sum(contribs, mode=mode)
            shifted = raw - rel.e_null
            if max_magnitude is not None:
                shifted = max(-max_magnitude, min(max_magnitude, shifted))
            delta[y] = float(shifted)
    return delta


def accum_canonical_vector(
    rel: LogitRelation[X],
    symbol_to_index: Mapping[X, int],
    vocab_size: int,
    *,
    max_magnitude: float | None = None,
) -> NDArray[np.float64]:
    """O(|supp(R)|) sparse canonical ACCUM directly into a NumPy delta vector."""
    if rel.kind is not RelationKind.EVIDENCE:
        raise LVMTypeError(
            "Typing Rule 2.3.1 violated: ACCUM requires RelationKind.EVIDENCE."
        )

    out = np.zeros(vocab_size, dtype=np.float64)
    for x, rx in rel.weights.items():
        idx = symbol_to_index.get(x)
        if idx is None:
            continue
        shifted = rx - rel.e_null
        if max_magnitude is not None:
            shifted = max(-max_magnitude, min(max_magnitude, shifted))
        out[idx] = float(shifted)
    return out


# ---------------------------------------------------------------------------
# Prefix-Conditional Finite-State Multi-Token ACCUM_TRIE (§4.10)
# ---------------------------------------------------------------------------


class EpisodePhase(str, Enum):
    """Deterministic episode automaton state (Definition 4.10.2)."""

    ARMED = "armed"
    ACTIVE = "active"
    CONSUMED = "consumed"


@dataclass
class PrefixTrieACCUM(Generic[X]):
    """Deterministic Max-Plus Prefix-Trie Transducer for multi-token generation (§4.10).

    Compiled on-the-fly from a calibrated evidence relation + surface-form strings +
    the model's tokenizer (zero per-entity learned parameters -> zero-shot COMMIT support!).

    Guarantees (Proposition 4.10.3):
    - Discourse isolation while ARMED and slot_triggered == False (emits 0).
    - Exact shared-prefix disambiguation via Max-Plus edge propagation.
    - Bounded termination into CONSUMED (emits 0 forever -> 0 repetition loops).
    """

    vocab_size: int
    epoch: int = 0
    max_boost: float | None = None
    reliability: float = 1.0
    pi_ans: float = 1.0
    omega_col: float = 1.0
    deadzone_eta: float = 0.0
    diag: DiagBundle | None = None
    _children: list[dict[int, int]] = field(default_factory=lambda: [{}])
    _edge_scores: list[dict[int, float]] = field(default_factory=lambda: [{}])
    _is_terminal: list[bool] = field(default_factory=lambda: [False])
    _phase: EpisodePhase = EpisodePhase.ARMED
    _cur_node: int = 0
    _max_depth: int = 0

    @classmethod
    def from_relation(
        cls,
        rel: LogitRelation[X],
        tokenizer: TokenizerProtocol,
        *,
        surface_forms: Callable[[X], Sequence[str]] | None = None,
        alias_weights: Callable[[X, str], float] | None = None,
        epoch: int = 0,
        max_boost: float | None = None,
        pi_ans: float = 1.0,
        omega_col: float = 1.0,
        deadzone_eta: float = 0.0,
    ) -> PrefixTrieACCUM[X]:
        """Deterministically compile Rel_ev into a Max-Plus prefix-trie FST."""
        if rel.kind is not RelationKind.EVIDENCE:
            raise LVMTypeError(
                "Typing Rule 2.3.1 violated: ACCUM_TRIE requires RelationKind.EVIDENCE."
            )

        trie = cls(
            vocab_size=tokenizer.vocab_size,
            epoch=epoch,
            max_boost=max_boost,
            reliability=rel.reliability,
            pi_ans=float(pi_ans),
            omega_col=float(omega_col),
            deadzone_eta=float(deadzone_eta),
            diag=rel.diag,
        )
        get_surfaces = surface_forms or (lambda x: (str(x),))
        get_alias = alias_weights or (lambda _x, _s: 0.0)

        # Margin-preserving ceiling: when max(rx + alias) - e_null > max_boost (e.g. at N >= 10,000),
        # raise effective_null = max_raw - max_boost so the winner receives max_boost while exact
        # pairwise log-odds differences (rx_1 - rx_2) among top candidates are preserved instead of
        # clamping multiple shared-prefix competitors to the same flat ceiling.
        scored_entries: list[tuple[list[int], float]] = []
        max_raw = -math.inf
        for entity, rx in rel.weights.items():
            for surface in get_surfaces(entity):
                token_ids = tokenizer.encode(surface)
                if not token_ids:
                    continue
                raw = rx + float(get_alias(entity, surface))
                if raw > max_raw:
                    max_raw = raw
                scored_entries.append((token_ids, raw))

        effective_null = rel.e_null
        if max_boost is not None and scored_entries and (max_raw - rel.e_null) > max_boost:
            effective_null = max_raw - max_boost

        for token_ids, raw in scored_entries:
            score = raw - effective_null
            if max_boost is not None:
                lo_bound = 0.0 if effective_null > rel.e_null else -max_boost
                score = max(lo_bound, min(max_boost, score))
            trie._insert_sequence(token_ids, float(score))
        return trie

    def _insert_sequence(self, token_ids: Sequence[int], score: float) -> None:
        node = 0
        for tid in token_ids:
            if not (0 <= tid < self.vocab_size):
                raise ValueError(f"Token id {tid} out of range [0, {self.vocab_size})")
            if tid not in self._children[node]:
                nxt = len(self._children)
                self._children[node][tid] = nxt
                self._children.append({})
                self._edge_scores.append({})
                self._is_terminal.append(False)
                self._edge_scores[node][tid] = score
            else:
                # Max-Plus propagation across shared prefixes
                if score > self._edge_scores[node][tid]:
                    self._edge_scores[node][tid] = score
            node = self._children[node][tid]
        self._is_terminal[node] = True
        if len(token_ids) > self._max_depth:
            self._max_depth = len(token_ids)

    @property
    def phase(self) -> EpisodePhase:
        return self._phase

    @property
    def max_depth(self) -> int:
        return self._max_depth

    def reset(self) -> None:
        """Reset episode FSM to ARMED at root node 0."""
        self._phase = EpisodePhase.ARMED
        self._cur_node = 0

    def sparse_omega_at_step(self, *, slot_triggered: bool) -> dict[int, float]:
        """Return sparse {token_id: logit_delta} for the current decoding step."""
        if self._phase is EpisodePhase.CONSUMED:
            return {}
        if self._phase is EpisodePhase.ARMED:
            if not slot_triggered:
                return {}
            return dict(self._edge_scores[0])
        return dict(self._edge_scores[self._cur_node])

    def omega_at_step(self, *, slot_triggered: bool) -> NDArray[np.float64]:
        """Return dense strictly-real logit delta vector of shape (vocab_size,)."""
        out = np.zeros(self.vocab_size, dtype=np.float64)
        for tid, sc in self.sparse_omega_at_step(slot_triggered=slot_triggered).items():
            out[tid] = sc
        return out

    def observe_token(self, token_id: int, *, slot_triggered: bool) -> EpisodePhase:
        """Deterministically advance FSM state after token_id is decoded."""
        if self._phase is EpisodePhase.CONSUMED:
            return self._phase

        if self._phase is EpisodePhase.ARMED:
            if slot_triggered:
                if token_id in self._children[0]:
                    nxt = self._children[0][token_id]
                    if self._is_terminal[nxt] and not self._children[nxt]:
                        self._phase = EpisodePhase.CONSUMED
                    else:
                        self._phase = EpisodePhase.ACTIVE
                        self._cur_node = nxt
                elif self._children[0]:
                    # Proposition 4.3.2: on a triggered step over a nonempty trie,
                    # an off-trie token consumes the episode immediately.
                    self._phase = EpisodePhase.CONSUMED
            return self._phase

        # ACTIVE
        if token_id in self._children[self._cur_node]:
            nxt = self._children[self._cur_node][token_id]
            if self._is_terminal[nxt] and not self._children[nxt]:
                self._phase = EpisodePhase.CONSUMED
            else:
                self._cur_node = nxt
        else:
            self._phase = EpisodePhase.CONSUMED
        return self._phase
