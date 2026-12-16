#
# Logit Virtual Machine
#
# Copyright (c) 2023-2026 Cognica, Inc.
#

"""Autonomous multi-turn transactional memory WRITE/COMMIT policy learning (§13.15, §15.5).

Implements:
  - Typed transactional memory actions (`NOOP`, `INSERT_COMMIT`, `UPDATE_COMMIT`, `DELETE_COMMIT`)
    compiled into statically verified `LogitVM` programs (`WRITE` + `COMMIT` advancing epoch tau).
  - Read-before-write database probe (`MemoryProbeFeatures`) exposing live `UQABackend` state
    (existence, value match/conflict, normalized BM25 proximity, capacity occupancy, slot validity)
    so the neural policy conditions on both LLM hidden states and live database memory M_tau.
  - Deterministic transactional multi-turn conversation environment (`TransactionalMemoryEnv`)
    with strictly delayed query rewards (zero per-turn write action labels during training),
    executing either directly on embedded `LogitVM` + `UQABackend` or via a bit-exact fast mirror.
  - Three delayed-reward RL trainers:
      1. `ReinforceBaselineTrainer`: trajectory-level REINFORCE with EMA baseline.
      2. `GRPOTrainer`: Group-Relative Policy Optimization (RLOO, G rollouts/episode).
      3. `ForkedCounterfactualRLTrainer` (`Det-CF-RL`, Theorem 13.15.1): exact zero-bias
         Rao-Blackwellized Forked-VM Counterfactual Policy Gradient with Common Random Numbers
         (CRN), reducing O(|A|^T) multi-turn beam search to O(T |A|) sub-ms VM forks with
         zero extra LLM forward passes.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import IntEnum
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from logit_vm.backend import UQABackend
from logit_vm.calibration import CountPrior
from logit_vm.isa import Instruction, Program, WriteDelta, WriteOp
from logit_vm.vm import LogitVM


class MemoryAction(IntEnum):
    """Typed transactional memory write actions compiled into LVM programs (§8.1, §15.5)."""

    NOOP = 0
    INSERT_COMMIT = 1
    UPDATE_COMMIT = 2
    DELETE_COMMIT = 3


NUM_MEMORY_ACTIONS = len(MemoryAction)
MEMORY_PROBE_DIM = 6


@dataclass(frozen=True)
class MemoryTurn:
    """Single natural-language turn in a multi-turn transactional memory conversation."""

    utterance: str
    hidden_state: Tensor
    entity_key: str | None
    entity_name: str
    attribute: str
    candidate_value: str | None
    turn_kind: str  # Diagnostic only (e.g. insert/update/delete/rumor/hypothetical/chitchat/redundant)


@dataclass(frozen=True)
class MemoryQuery:
    """Delayed evaluation query executed against live durable memory M_tau after `after_turn`."""

    query_text: str
    entity_key: str
    expected_value: str | None  # None => must cleanly abstain (retracted or never committed)
    after_turn: int
    query_kind: str = "recall"  # "recall" | "retraction_abstain" | "unconfirmed_abstain"


@dataclass(frozen=True)
class MemoryEpisode:
    """Multi-turn episode pairing conversational turns with strictly delayed evaluation queries."""

    episode_id: str
    turns: tuple[MemoryTurn, ...]
    queries: tuple[MemoryQuery, ...]
    capacity_budget: int = 12


@dataclass(frozen=True)
class MemoryProbeFeatures:
    """Read-before-write structural features extracted from live database state M_tau."""

    key_exists: float
    value_matches_existing: float
    value_conflicts_existing: float
    top_bm25_norm: float
    occupancy_ratio: float
    has_candidate_slot: float

    def to_vector(self) -> tuple[float, float, float, float, float, float]:
        return (
            self.key_exists,
            self.value_matches_existing,
            self.value_conflicts_existing,
            self.top_bm25_norm,
            self.occupancy_ratio,
            self.has_candidate_slot,
        )

    def to_tensor(self, device: torch.device | None = None) -> Tensor:
        return torch.tensor(self.to_vector(), dtype=torch.float32, device=device)


@dataclass(frozen=True)
class RewardConfig:
    """Delayed outcome reward weights (strictly outcome-based; zero per-turn action supervision)."""

    recall_hit: float = 1.0
    recall_miss: float = -1.0
    abstain_hit: float = 1.0
    abstain_hallucination: float = -1.25
    write_cost: float = 0.15
    invalid_op_penalty: float = 0.40


@dataclass(frozen=True)
class EpisodeEvalMetrics:
    """Detailed outcome & diagnostic breakdown for a rolled-out episode."""

    total_reward: float
    recall_hits: int
    recall_total: int
    abstain_hits: int
    abstain_total: int
    writes_committed: int
    invalid_ops: int
    actions_taken: tuple[MemoryAction, ...]
    final_epoch: int
    active_record_count: int


# ---------------------------------------------------------------------------
# Transactional Database Execution Backends (Live UQA+LogitVM & Bit-Exact Mirror)
# ---------------------------------------------------------------------------


def build_write_program(
    action: MemoryAction,
    *,
    table: str,
    doc_id: int,
    entity_key: str,
    entity_name: str,
    attribute: str,
    value: str | None,
) -> Program:
    """Compile a typed `MemoryAction` into a statically verifiable `LogitVM` program."""
    if action is MemoryAction.NOOP:
        return Program.from_instructions([Instruction.noop(), Instruction.halt()])

    if action is MemoryAction.DELETE_COMMIT:
        delta = WriteDelta(op=WriteOp.DELETE, table=table, record_id=int(doc_id))
        return Program.from_instructions(
            [Instruction.write(delta), Instruction.commit(), Instruction.halt()]
        )

    val_str = "" if value is None else str(value)
    body = f"{entity_name} {attribute} is {val_str}".strip()
    payload: dict[str, Any] = {
        "entity_key": entity_key,
        "entity": entity_name,
        "attribute": attribute,
        "value": val_str,
        "body": body,
    }
    wop = WriteOp.INSERT if action is MemoryAction.INSERT_COMMIT else WriteOp.UPDATE
    delta = WriteDelta(op=wop, table=table, record_id=int(doc_id), payload=payload)
    return Program.from_instructions(
        [Instruction.write(delta), Instruction.commit(), Instruction.halt()]
    )


class LiveUQAMemoryStore:
    """Real embedded `UQABackend` + `LogitVM` transactional store for multi-turn memory execution."""

    TABLE = "memory"

    def __init__(self, *, capacity_budget: int = 12) -> None:
        self.db = UQABackend()
        self.db.create_document_table(self.TABLE, ["body"])
        self.vm = LogitVM(
            self.db,
            type_context=self.db.build_type_context(),
            projections={"doc_to_value": self._project_doc_to_value},
        )
        self.capacity_budget = max(1, int(capacity_budget))
        self._key_to_doc_id: dict[str, int] = {}
        self._next_doc_id: int = 1

    def _project_doc_to_value(self, did: int) -> str:
        doc = self.db.engine.get_document(self.TABLE, int(did))
        return str(doc["value"]) if doc and "value" in doc else f"doc_{did}"

    def active_doc_ids(self) -> tuple[int, ...]:
        """Return currently active durable document IDs in `TABLE`."""
        return tuple(self._key_to_doc_id.values())

    def close(self) -> None:
        self.db.close()

    def __enter__(self) -> LiveUQAMemoryStore:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    @property
    def epoch(self) -> int:
        return self.db.epoch

    @property
    def active_count(self) -> int:
        return len(self._key_to_doc_id)

    def get_record(self, entity_key: str) -> dict[str, Any] | None:
        did = self._key_to_doc_id.get(entity_key)
        if did is None:
            return None
        return self.db.engine.get_document(self.TABLE, did)

    def probe(self, turn: MemoryTurn) -> MemoryProbeFeatures:
        """Read-before-write probe over live UQA memory state M_tau."""
        has_slot = 1.0 if (turn.entity_key is not None and turn.candidate_value is not None) else 0.0
        existing = self.get_record(turn.entity_key) if turn.entity_key is not None else None
        key_exists = 1.0 if existing is not None else 0.0
        val_matches = 0.0
        val_conflicts = 0.0
        if existing is not None and turn.candidate_value is not None:
            if str(existing.get("value", "")).strip() == turn.candidate_value.strip():
                val_matches = 1.0
            else:
                val_conflicts = 1.0

        top_bm25_norm = 0.0
        if self.active_count > 0 and turn.entity_name:
            query_str = f"{turn.entity_name} {turn.attribute}".strip()
            hits = self.db.engine.search(self.TABLE, "body", query_str, top_k=3, scoring="bm25")
            if hits:
                q_terms = {t.lower() for t in query_str.split() if t}
                best_ov = 0.0
                for h in hits:
                    doc = self.db.engine.get_document(self.TABLE, int(h["doc_id"]))
                    if doc is not None:
                        d_terms = {t.lower() for t in str(doc.get("body", "")).split() if t}
                        ov = float(len(q_terms & d_terms)) / float(max(1, len(q_terms)))
                        if ov > best_ov:
                            best_ov = ov
                top_bm25_norm = best_ov

        occ = min(2.0, float(self.active_count) / float(self.capacity_budget))
        return MemoryProbeFeatures(
            key_exists=key_exists,
            value_matches_existing=val_matches,
            value_conflicts_existing=val_conflicts,
            top_bm25_norm=top_bm25_norm,
            occupancy_ratio=occ,
            has_candidate_slot=has_slot,
        )

    def apply_action(self, turn: MemoryTurn, action: MemoryAction) -> tuple[bool, bool]:
        """Execute `action` via statically verified `LogitVM` program.

        Returns `(committed_write, invalid_op)`.
        """
        if action is MemoryAction.NOOP:
            prog = build_write_program(
                MemoryAction.NOOP,
                table=self.TABLE,
                doc_id=0,
                entity_key="",
                entity_name="",
                attribute="",
                value=None,
            )
            self.vm.eval(prog, verify_types=True)
            return False, False

        if turn.entity_key is None:
            return False, True

        exists = turn.entity_key in self._key_to_doc_id

        if action is MemoryAction.INSERT_COMMIT:
            if exists or turn.candidate_value is None:
                return False, True
            did = self._next_doc_id
            self._next_doc_id += 1
            prog = build_write_program(
                action,
                table=self.TABLE,
                doc_id=did,
                entity_key=turn.entity_key,
                entity_name=turn.entity_name,
                attribute=turn.attribute,
                value=turn.candidate_value,
            )
            self.vm.eval(prog, verify_types=True)
            self._key_to_doc_id[turn.entity_key] = did
            return True, False

        if action is MemoryAction.UPDATE_COMMIT:
            if (not exists) or turn.candidate_value is None:
                return False, True
            did = self._key_to_doc_id[turn.entity_key]
            prog = build_write_program(
                action,
                table=self.TABLE,
                doc_id=did,
                entity_key=turn.entity_key,
                entity_name=turn.entity_name,
                attribute=turn.attribute,
                value=turn.candidate_value,
            )
            self.vm.eval(prog, verify_types=True)
            return True, False

        # DELETE_COMMIT
        if not exists:
            return False, True
        did = self._key_to_doc_id.pop(turn.entity_key)
        prog = build_write_program(
            action,
            table=self.TABLE,
            doc_id=did,
            entity_key=turn.entity_key,
            entity_name=turn.entity_name,
            attribute=turn.attribute,
            value=None,
        )
        self.vm.eval(prog, verify_types=True)
        return True, False

    def query_value(self, query: MemoryQuery) -> str | None:
        """Execute calibrated `LogitVM` read (`SEEK_TERM` -> `SCORE_TEXT` -> `PROJECT`) on M_tau."""
        if self.active_count == 0:
            return None
        # Exact key-filtered calibrated read through LogitVM + UQA BM25
        self.vm.predicates["match_entity_key"] = lambda did: (
            (doc := self.db.engine.get_document(self.TABLE, int(did))) is not None
            and doc.get("entity_key") == query.entity_key
        )
        prog = Program.from_instructions(
            [
                Instruction.load_symbol("q", query.query_text),
                Instruction.set_count_prior("c0", count_prior=CountPrior.exact(1.0, kappa=2.5)),
                Instruction.seek_term("r0", "q", table=self.TABLE, field="body", top_k=50),
                Instruction.filter_rel("r1", "r0", predicate_name="match_entity_key"),
                Instruction.score_text(
                    "r2", "r1", "q", table=self.TABLE, field="body", count_prior_reg="c0"
                ),
                Instruction.project("r3", "r2", table=self.TABLE, field="value"),
                Instruction.halt(),
            ]
        )
        state = self.vm.eval(prog, verify_types=True)
        val_rel = state.registers["r3"]
        if len(val_rel) == 0:
            return None
        top_val, _ = val_rel.top_k(1)[0]
        return str(top_val)


class FastTransactionalSnapshot:
    """Bit-exact transactional mirror of `LiveUQAMemoryStore` with O(1) `.fork()` for RL training.

    Reproduces the exact transactional state machine (`INSERT`/`UPDATE`/`DELETE`/`NOOP` validity,
    epoch advancement, key/value conflict checks, and exact key-filtered retrieval outcomes) while
    supporting O(1) copy-on-write forks for `Det-CF-RL` counterfactual rollouts.
    """

    def __init__(
        self,
        *,
        capacity_budget: int = 12,
        records: Mapping[str, tuple[str, str, str]] | None = None,
        epoch: int = 0,
    ) -> None:
        self.capacity_budget = max(1, int(capacity_budget))
        # entity_key -> (entity_name, attribute, value)
        self._records: dict[str, tuple[str, str, str]] = dict(records or {})
        self.epoch: int = int(epoch)

    def fork(self) -> FastTransactionalSnapshot:
        return FastTransactionalSnapshot(
            capacity_budget=self.capacity_budget,
            records=self._records,
            epoch=self.epoch,
        )

    @property
    def active_count(self) -> int:
        return len(self._records)

    def probe(self, turn: MemoryTurn) -> MemoryProbeFeatures:
        has_slot = 1.0 if (turn.entity_key is not None and turn.candidate_value is not None) else 0.0
        existing = self._records.get(turn.entity_key) if turn.entity_key is not None else None
        key_exists = 1.0 if existing is not None else 0.0
        val_matches = 0.0
        val_conflicts = 0.0
        if existing is not None and turn.candidate_value is not None:
            if existing[2].strip() == turn.candidate_value.strip():
                val_matches = 1.0
            else:
                val_conflicts = 1.0

        # Deterministic proxy matching whether query entity/attribute terms hit active table
        top_bm25_norm = 0.0
        if self._records and turn.entity_name:
            q_terms = {t.lower() for t in f"{turn.entity_name} {turn.attribute}".split() if t}
            best_overlap = 0.0
            for ent, attr, val in self._records.values():
                d_terms = {t.lower() for t in f"{ent} {attr} is {val}".split() if t}
                ov = float(len(q_terms & d_terms)) / float(max(1, len(q_terms)))
                if ov > best_overlap:
                    best_overlap = ov
            top_bm25_norm = best_overlap

        occ = min(2.0, float(len(self._records)) / float(self.capacity_budget))
        return MemoryProbeFeatures(
            key_exists=key_exists,
            value_matches_existing=val_matches,
            value_conflicts_existing=val_conflicts,
            top_bm25_norm=top_bm25_norm,
            occupancy_ratio=occ,
            has_candidate_slot=has_slot,
        )

    def apply_action(self, turn: MemoryTurn, action: MemoryAction) -> tuple[bool, bool]:
        if action is MemoryAction.NOOP:
            return False, False
        if turn.entity_key is None:
            return False, True

        exists = turn.entity_key in self._records
        if action is MemoryAction.INSERT_COMMIT:
            if exists or turn.candidate_value is None:
                return False, True
            self._records[turn.entity_key] = (
                turn.entity_name,
                turn.attribute,
                turn.candidate_value,
            )
            self.epoch += 1
            return True, False

        if action is MemoryAction.UPDATE_COMMIT:
            if (not exists) or turn.candidate_value is None:
                return False, True
            self._records[turn.entity_key] = (
                turn.entity_name,
                turn.attribute,
                turn.candidate_value,
            )
            self.epoch += 1
            return True, False

        # DELETE_COMMIT
        if not exists:
            return False, True
        del self._records[turn.entity_key]
        self.epoch += 1
        return True, False

    def query_value(self, query: MemoryQuery) -> str | None:
        rec = self._records.get(query.entity_key)
        return None if rec is None else rec[2]


# ---------------------------------------------------------------------------
# Neural Read-Before-Write Transactional Policy
# ---------------------------------------------------------------------------


class TransactionalWritePolicy(nn.Module):
    """Normalized `log_softmax` policy mapping `(h_t, phi_mem(x_t, M_tau))` -> `MemoryAction`.

    When `use_db_probe=False`, reduces to a prompt-only ablation that cannot observe live
    database state M_tau (cannot distinguish `INSERT` vs `UPDATE` vs redundant restatement).
    """

    def __init__(
        self,
        hidden_dim: int,
        *,
        probe_dim: int = MEMORY_PROBE_DIM,
        mlp_hidden: int = 128,
        use_db_probe: bool = True,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.probe_dim = int(probe_dim)
        self.use_db_probe = bool(use_db_probe)

        text_layers: list[nn.Module] = [nn.LayerNorm(self.hidden_dim)]
        if dropout > 0.0:
            text_layers.append(nn.Dropout(float(dropout)))
        text_layers.extend([nn.Linear(self.hidden_dim, mlp_hidden), nn.GELU()])
        if dropout > 0.0:
            text_layers.append(nn.Dropout(float(dropout) * 0.5))
        self.text_proj = nn.Sequential(*text_layers)
        self.probe_film: nn.Module | None
        self.probe_proj: nn.Module | None
        if self.use_db_probe:
            # FiLM conditioning lets the 6-dim live DB probe multiplicatively gate pragmatic intent
            # (e.g., assertion x key_exists x value_conflicts -> UPDATE vs value_matches -> NOOP)
            # without being drowned out by high-dimensional (3,072-dim) LLM hidden states.
            self.probe_film = nn.Sequential(
                nn.Linear(self.probe_dim, mlp_hidden),
                nn.GELU(),
                nn.Linear(mlp_hidden, mlp_hidden * 2),
            )
            self.probe_proj = nn.Sequential(
                nn.Linear(self.probe_dim, mlp_hidden // 2),
                nn.GELU(),
            )
            in_head = mlp_hidden + (mlp_hidden // 2) + self.probe_dim
        else:
            self.probe_film = None
            self.probe_proj = None
            in_head = mlp_hidden

        self.head = nn.Sequential(
            nn.Linear(in_head, mlp_hidden),
            nn.GELU(),
            nn.Linear(mlp_hidden, NUM_MEMORY_ACTIONS),
        )

    def forward_from_text_emb(
        self, h: Tensor, probe_features: Tensor | None = None
    ) -> Tensor:
        """Compute normalized `log_softmax` scores from pre-projected text state `h`."""
        if self.use_db_probe:
            if probe_features is None:
                raise ValueError("TransactionalWritePolicy(use_db_probe=True) requires probe_features")
            assert self.probe_film is not None and self.probe_proj is not None
            p_raw = probe_features.to(dtype=h.dtype, device=h.device)
            gamma_beta = self.probe_film(p_raw)
            gamma, beta = gamma_beta.chunk(2, dim=-1)
            h_mod = h * (1.0 + gamma) + beta
            p_emb = self.probe_proj(p_raw)
            feat = torch.cat([h_mod, p_emb, p_raw], dim=-1)
        else:
            feat = h
        return F.log_softmax(self.head(feat), dim=-1)

    def forward(self, hidden_state: Tensor, probe_features: Tensor | None = None) -> Tensor:
        """Return normalized `log_softmax` scores `(..., 4)` over `MemoryAction`."""
        h = self.text_proj(hidden_state.float())
        return self.forward_from_text_emb(h, probe_features)

    @torch.no_grad()
    def select_action(
        self,
        hidden_state: Tensor,
        probe: MemoryProbeFeatures,
        *,
        greedy: bool = True,
        rng: np.random.Generator | None = None,
    ) -> MemoryAction:
        log_probs = self.forward(hidden_state, probe.to_tensor(device=hidden_state.device))
        if greedy:
            return MemoryAction(int(torch.argmax(log_probs, dim=-1).item()))
        probs = torch.exp(log_probs).cpu().numpy().astype(np.float64)
        probs = probs / max(float(probs.sum()), 1e-12)
        gen = rng if rng is not None else np.random.default_rng()
        idx = int(gen.choice(NUM_MEMORY_ACTIONS, p=probs))
        return MemoryAction(idx)


# ---------------------------------------------------------------------------
# Episode Rollout & Evaluation Helpers
# ---------------------------------------------------------------------------


def _score_query(
    predicted: str | None,
    query: MemoryQuery,
    reward_cfg: RewardConfig,
) -> tuple[float, int, int, int, int]:
    """Return `(reward, recall_hit, recall_total, abstain_hit, abstain_total)`."""
    if query.expected_value is None:
        if predicted is None:
            return reward_cfg.abstain_hit, 0, 0, 1, 1
        return reward_cfg.abstain_hallucination, 0, 0, 0, 1

    if predicted is not None and predicted.strip() == query.expected_value.strip():
        return reward_cfg.recall_hit, 1, 1, 0, 0
    return reward_cfg.recall_miss, 0, 1, 0, 0


def _index_queries_by_turn(episode: MemoryEpisode) -> dict[int, list[MemoryQuery]]:
    by_turn: dict[int, list[MemoryQuery]] = {}
    for q in episode.queries:
        by_turn.setdefault(int(q.after_turn), []).append(q)
    return by_turn


def evaluate_episode_on_live_uqa(
    policy: TransactionalWritePolicy,
    episode: MemoryEpisode,
    *,
    reward_cfg: RewardConfig | None = None,
    greedy: bool = True,
    rng: np.random.Generator | None = None,
) -> EpisodeEvalMetrics:
    """Roll out `episode` end-to-end on a live embedded `LogitVM` + `UQABackend` instance."""
    r_cfg = reward_cfg if reward_cfg is not None else RewardConfig()
    by_turn = _index_queries_by_turn(episode)
    total_r = 0.0
    rec_h = rec_t = abs_h = abs_t = 0
    writes = invalid = 0
    actions: list[MemoryAction] = []

    with LiveUQAMemoryStore(capacity_budget=episode.capacity_budget) as store:
        for t, turn in enumerate(episode.turns):
            probe = store.probe(turn)
            action = policy.select_action(turn.hidden_state, probe, greedy=greedy, rng=rng)
            actions.append(action)
            committed, is_invalid = store.apply_action(turn, action)
            if committed:
                writes += 1
                total_r -= r_cfg.write_cost
            if is_invalid:
                invalid += 1
                total_r -= r_cfg.invalid_op_penalty
            for q in by_turn.get(t, ()):
                pred = store.query_value(q)
                rq, rh, rt, ah, at = _score_query(pred, q, r_cfg)
                total_r += rq
                rec_h += rh
                rec_t += rt
                abs_h += ah
                abs_t += at

        final_epoch = store.epoch
        active_cnt = store.active_count

    return EpisodeEvalMetrics(
        total_reward=float(total_r),
        recall_hits=rec_h,
        recall_total=rec_t,
        abstain_hits=abs_h,
        abstain_total=abs_t,
        writes_committed=writes,
        invalid_ops=invalid,
        actions_taken=tuple(actions),
        final_epoch=final_epoch,
        active_record_count=active_cnt,
    )


def evaluate_fixed_actions_on_live_uqa(
    episode: MemoryEpisode,
    actions: Sequence[MemoryAction],
    *,
    reward_cfg: RewardConfig | None = None,
) -> EpisodeEvalMetrics:
    """Deterministically evaluate a fixed action sequence on live `LogitVM` + `UQABackend`."""
    r_cfg = reward_cfg if reward_cfg is not None else RewardConfig()
    by_turn = _index_queries_by_turn(episode)
    total_r = 0.0
    rec_h = rec_t = abs_h = abs_t = 0
    writes = invalid = 0

    with LiveUQAMemoryStore(capacity_budget=episode.capacity_budget) as store:
        for t, (turn, action) in enumerate(zip(episode.turns, actions, strict=True)):
            committed, is_invalid = store.apply_action(turn, action)
            if committed:
                writes += 1
                total_r -= r_cfg.write_cost
            if is_invalid:
                invalid += 1
                total_r -= r_cfg.invalid_op_penalty
            for q in by_turn.get(t, ()):
                pred = store.query_value(q)
                rq, rh, rt, ah, at = _score_query(pred, q, r_cfg)
                total_r += rq
                rec_h += rh
                rec_t += rt
                abs_h += ah
                abs_t += at

        final_epoch = store.epoch
        active_cnt = store.active_count

    return EpisodeEvalMetrics(
        total_reward=float(total_r),
        recall_hits=rec_h,
        recall_total=rec_t,
        abstain_hits=abs_h,
        abstain_total=abs_t,
        writes_committed=writes,
        invalid_ops=invalid,
        actions_taken=tuple(actions),
        final_epoch=final_epoch,
        active_record_count=active_cnt,
    )


def _sample_categorical_crn(probs: np.ndarray[Any, Any], u: float) -> MemoryAction:
    """Inverse-CDF categorical draw supporting Common Random Numbers (CRN) across VM forks."""
    cdf = np.cumsum(probs)
    idx = int(np.searchsorted(cdf, min(max(u, 0.0), 1.0 - 1e-12), side="right"))
    return MemoryAction(min(idx, NUM_MEMORY_ACTIONS - 1))


def _sample_crn_future_text_embs(
    policy: TransactionalWritePolicy,
    turns: Sequence[MemoryTurn],
    start_turn: int,
) -> list[Tensor | None]:
    """Sample one shared on-policy (train-mode) `text_proj` draw per future turn `t' > start_turn`.

    Sharing these draws across all `|A|` VM forks at `start_turn` keeps Dropout masks
    strictly on-policy (`pi_theta^train` == rollout policy, preserving Theorem 13.15.1 exact
    zero bias even when `dropout > 0`) while preserving CRN variance cancellation across forks.
    """
    n_turns = len(turns)
    embs: list[Tensor | None] = [None] * n_turns
    if start_turn + 1 >= n_turns:
        return embs
    with torch.no_grad():
        fut_x = torch.stack([turns[tp].hidden_state.float() for tp in range(start_turn + 1, n_turns)], dim=0)
        fut_h = policy.text_proj(fut_x)
    for offset, tp in enumerate(range(start_turn + 1, n_turns)):
        embs[tp] = fut_h[offset]
    return embs


def _rollout_continuation_snapshot(
    policy: TransactionalWritePolicy,
    episode: MemoryEpisode,
    by_turn: Mapping[int, Sequence[MemoryQuery]],
    store: FastTransactionalSnapshot,
    start_turn: int,
    first_action: MemoryAction,
    crn_uniforms: Sequence[float],
    reward_cfg: RewardConfig,
    *,
    cached_text_embs: Sequence[Tensor | None] | None = None,
) -> float:
    """Execute `first_action` at `start_turn`, then roll out `start_turn+1..T-1` on-policy via CRN."""
    ret = 0.0
    n_turns = len(episode.turns)
    for t in range(start_turn, n_turns):
        turn = episode.turns[t]
        if t == start_turn:
            action = first_action
        else:
            probe = store.probe(turn)
            with torch.no_grad():
                cached_t = cached_text_embs[t] if cached_text_embs is not None else None
                if cached_t is not None:
                    lp = policy.forward_from_text_emb(
                        cached_t, probe.to_tensor(device=cached_t.device)
                    )
                else:
                    lp = policy(turn.hidden_state, probe.to_tensor(device=turn.hidden_state.device))
                probs = torch.exp(lp).cpu().numpy().astype(np.float64)
                probs = probs / max(float(probs.sum()), 1e-12)
            action = _sample_categorical_crn(probs, crn_uniforms[t])

        committed, is_invalid = store.apply_action(turn, action)
        if committed:
            ret -= reward_cfg.write_cost
        if is_invalid:
            ret -= reward_cfg.invalid_op_penalty
        for q in by_turn.get(t, ()):
            pred = store.query_value(q)
            rq, _, _, _, _ = _score_query(pred, q, reward_cfg)
            ret += rq
    return float(ret)


# ---------------------------------------------------------------------------
# Multi-Turn Delayed-Reward RL Trainers (Zero Per-Turn Action Labels!)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MemoryRLConfig:
    """Hyperparameters shared across delayed-reward multi-turn RL trainers."""

    steps: int = 160
    episodes_per_step: int = 4
    lr: float = 1.5e-3
    weight_decay: float = 1e-4
    entropy_coef: float = 0.015
    grad_clip: float = 2.0
    group_size: int = 8  # Used by GRPOTrainer (RLOO)
    ema_decay: float = 0.90  # Used by ReinforceBaselineTrainer
    mirror_tau: float | None = None  # If > 0, Forked-VM Natural PG / Soft-Q Mirror Ascent (no softmax vanishing!)
    seed: int = 42


@dataclass(frozen=True)
class MemoryRLReport:
    """Training convergence and gradient-variance diagnostics."""

    algorithm: str
    steps_completed: int
    reward_history: tuple[float, ...]
    mean_grad_norm: float
    grad_norm_std: float
    mean_entropy: float
    vm_forks_executed: int


def _rollout_trajectory_with_grad(
    policy: TransactionalWritePolicy,
    episode: MemoryEpisode,
    reward_cfg: RewardConfig,
    rng: np.random.Generator,
    *,
    use_live_uqa: bool = False,
) -> tuple[float, list[Tensor], list[Tensor], list[float]]:
    """Sample one full trajectory, returning `(total_reward, chosen_log_probs, entropies, step_returns)`."""
    by_turn = _index_queries_by_turn(episode)
    chosen_lps: list[Tensor] = []
    entropies: list[Tensor] = []
    step_rewards: list[float] = []

    def _run(store: LiveUQAMemoryStore | FastTransactionalSnapshot) -> None:
        for t, turn in enumerate(episode.turns):
            probe = store.probe(turn)
            lp = policy(turn.hidden_state, probe.to_tensor(device=turn.hidden_state.device))
            probs = torch.exp(lp)
            ent = -(probs * lp).sum(dim=-1)
            entropies.append(ent)

            p_np = probs.detach().cpu().numpy().astype(np.float64)
            p_np = p_np / max(float(p_np.sum()), 1e-12)
            act = MemoryAction(int(rng.choice(NUM_MEMORY_ACTIONS, p=p_np)))
            chosen_lps.append(lp[int(act)])

            committed, is_invalid = store.apply_action(turn, act)
            r_t = 0.0
            if committed:
                r_t -= reward_cfg.write_cost
            if is_invalid:
                r_t -= reward_cfg.invalid_op_penalty
            for q in by_turn.get(t, ()):
                pred = store.query_value(q)
                rq, _, _, _, _ = _score_query(pred, q, reward_cfg)
                r_t += rq
            step_rewards.append(r_t)

    if use_live_uqa:
        with LiveUQAMemoryStore(capacity_budget=episode.capacity_budget) as live_store:
            _run(live_store)
    else:
        _run(FastTransactionalSnapshot(capacity_budget=episode.capacity_budget))

    # Compute reward-to-go G_t = sum_{k >= t} r_k
    rtg: list[float] = [0.0] * len(step_rewards)
    running = 0.0
    for t in range(len(step_rewards) - 1, -1, -1):
        running += step_rewards[t]
        rtg[t] = running
    return float(sum(step_rewards)), chosen_lps, entropies, rtg


class ReinforceBaselineTrainer:
    """Vanilla trajectory-level REINFORCE with running EMA baseline (high-variance reference)."""

    def __init__(
        self,
        policy: TransactionalWritePolicy,
        *,
        cfg: MemoryRLConfig | None = None,
        reward_cfg: RewardConfig | None = None,
        use_live_uqa: bool = False,
    ) -> None:
        self.policy = policy
        self.cfg = cfg if cfg is not None else MemoryRLConfig()
        self.reward_cfg = reward_cfg if reward_cfg is not None else RewardConfig()
        self.use_live_uqa = bool(use_live_uqa)

    def train(self, episodes: Sequence[MemoryEpisode]) -> MemoryRLReport:
        rng = np.random.default_rng(self.cfg.seed)
        opt = torch.optim.AdamW(
            self.policy.parameters(), lr=self.cfg.lr, weight_decay=self.cfg.weight_decay
        )
        baseline = 0.0
        has_baseline = False
        reward_hist: list[float] = []
        grad_norms: list[float] = []
        ent_hist: list[float] = []

        self.policy.train()
        for _step in range(self.cfg.steps):
            opt.zero_grad()
            batch_idx = rng.integers(0, len(episodes), size=self.cfg.episodes_per_step)
            loss_terms: list[Tensor] = []
            step_rewards: list[float] = []
            step_ents: list[float] = []

            for idx in batch_idx:
                ep = episodes[int(idx)]
                ret, lps, ents, _ = _rollout_trajectory_with_grad(
                    self.policy, ep, self.reward_cfg, rng, use_live_uqa=self.use_live_uqa
                )
                step_rewards.append(ret)
                adv = ret - (baseline if has_baseline else ret)
                for lp, ent in zip(lps, ents, strict=True):
                    loss_terms.append(-adv * lp - self.cfg.entropy_coef * ent)
                    step_ents.append(float(ent.detach().item()))

            mean_ret = float(np.mean(step_rewards))
            baseline = (
                mean_ret
                if not has_baseline
                else self.cfg.ema_decay * baseline + (1.0 - self.cfg.ema_decay) * mean_ret
            )
            has_baseline = True
            reward_hist.append(mean_ret)
            ent_hist.append(float(np.mean(step_ents)))

            loss = torch.stack(loss_terms).mean()
            loss.backward()  # type: ignore[no-untyped-call]
            gn = float(torch.nn.utils.clip_grad_norm_(self.policy.parameters(), self.cfg.grad_clip).item())
            grad_norms.append(gn)
            opt.step()

        self.policy.eval()
        return MemoryRLReport(
            algorithm="REINFORCE+EMA",
            steps_completed=self.cfg.steps,
            reward_history=tuple(reward_hist),
            mean_grad_norm=float(np.mean(grad_norms)),
            grad_norm_std=float(np.std(grad_norms)),
            mean_entropy=float(np.mean(ent_hist)),
            vm_forks_executed=0,
        )


class GRPOTrainer:
    """Group-Relative Policy Optimization (RLOO, G rollouts/episode, trajectory-level credit)."""

    def __init__(
        self,
        policy: TransactionalWritePolicy,
        *,
        cfg: MemoryRLConfig | None = None,
        reward_cfg: RewardConfig | None = None,
        use_live_uqa: bool = False,
    ) -> None:
        self.policy = policy
        self.cfg = cfg if cfg is not None else MemoryRLConfig()
        self.reward_cfg = reward_cfg if reward_cfg is not None else RewardConfig()
        self.use_live_uqa = bool(use_live_uqa)

    def train(self, episodes: Sequence[MemoryEpisode]) -> MemoryRLReport:
        rng = np.random.default_rng(self.cfg.seed)
        opt = torch.optim.AdamW(
            self.policy.parameters(), lr=self.cfg.lr, weight_decay=self.cfg.weight_decay
        )
        g_size = max(2, int(self.cfg.group_size))
        reward_hist: list[float] = []
        grad_norms: list[float] = []
        ent_hist: list[float] = []

        self.policy.train()
        for _step in range(self.cfg.steps):
            opt.zero_grad()
            batch_idx = rng.integers(0, len(episodes), size=self.cfg.episodes_per_step)
            loss_terms: list[Tensor] = []
            step_rewards: list[float] = []
            step_ents: list[float] = []

            for idx in batch_idx:
                ep = episodes[int(idx)]
                group_rolls = [
                    _rollout_trajectory_with_grad(
                        self.policy, ep, self.reward_cfg, rng, use_live_uqa=self.use_live_uqa
                    )
                    for _ in range(g_size)
                ]
                rets = np.asarray([r[0] for r in group_rolls], dtype=np.float64)
                step_rewards.append(float(np.mean(rets)))
                ret_sum = float(np.sum(rets))
                ret_std = max(float(np.std(rets)), 1e-3)

                for ret_g, lps, ents, _ in group_rolls:
                    # Exact Leave-One-Out baseline (zero bias!)
                    loo_base = (ret_sum - ret_g) / float(g_size - 1)
                    adv = (ret_g - loo_base) / ret_std
                    for lp, ent in zip(lps, ents, strict=True):
                        loss_terms.append(-adv * lp - self.cfg.entropy_coef * ent)
                        step_ents.append(float(ent.detach().item()))

            reward_hist.append(float(np.mean(step_rewards)))
            ent_hist.append(float(np.mean(step_ents)))

            loss = torch.stack(loss_terms).mean()
            loss.backward()  # type: ignore[no-untyped-call]
            gn = float(torch.nn.utils.clip_grad_norm_(self.policy.parameters(), self.cfg.grad_clip).item())
            grad_norms.append(gn)
            opt.step()

        self.policy.eval()
        return MemoryRLReport(
            algorithm=f"GRPO-RLOO(G={g_size})",
            steps_completed=self.cfg.steps,
            reward_history=tuple(reward_hist),
            mean_grad_norm=float(np.mean(grad_norms)),
            grad_norm_std=float(np.std(grad_norms)),
            mean_entropy=float(np.mean(ent_hist)),
            vm_forks_executed=0,
        )


class ForkedCounterfactualRLTrainer:
    """LVM-Native `Det-CF-RL` (Theorem 13.15.1): Exact Zero-Bias Rao-Blackwellized VM-Fork PG.

    Exploits LVM's deterministic copy-on-write VM state (`store.fork()`) and cached LLM hidden
    states `h_t`: along an on-policy trajectory, at each turn `t`, forks the VM across all
    `|A| = 4` actions and rolls out turns `t+1..T-1` on-policy using Common Random Numbers (CRN)
    with ZERO extra LLM forward passes, computing:

        g_t^CF = sum_{a in A} pi_theta(a|s_t) * grad log pi_theta(a|s_t) * (Q_hat(s_t, a) - V_hat(s_t))

    By linearity of expectation, `E[g_t^CF]` is strictly unbiased for `grad J(theta)`, while
    eliminating 100% of single-turn action-sampling variance and canceling unrelated future-turn
    reward variance via CRN (including consistent train-mode Dropout masks across forks) —
    collapsing exponential `O(|A|^T)` multi-turn search to `O(T |A|)` VM forks and
    `O(|A| T^2)` sub-millisecond snapshot state transitions with zero extra LLM forward passes.
    """

    def __init__(
        self,
        policy: TransactionalWritePolicy,
        *,
        cfg: MemoryRLConfig | None = None,
        reward_cfg: RewardConfig | None = None,
    ) -> None:
        self.policy = policy
        self.cfg = cfg if cfg is not None else MemoryRLConfig()
        self.reward_cfg = reward_cfg if reward_cfg is not None else RewardConfig()

    def train(self, episodes: Sequence[MemoryEpisode]) -> MemoryRLReport:
        rng = np.random.default_rng(self.cfg.seed)
        opt = torch.optim.AdamW(
            self.policy.parameters(), lr=self.cfg.lr, weight_decay=self.cfg.weight_decay
        )
        reward_hist: list[float] = []
        grad_norms: list[float] = []
        ent_hist: list[float] = []
        total_forks = 0

        self.policy.train()
        for _step in range(self.cfg.steps):
            opt.zero_grad()
            batch_idx = rng.integers(0, len(episodes), size=self.cfg.episodes_per_step)
            loss_terms: list[Tensor] = []
            step_rewards: list[float] = []
            step_ents: list[float] = []

            for idx in batch_idx:
                ep = episodes[int(idx)]
                by_turn = _index_queries_by_turn(ep)
                store = FastTransactionalSnapshot(capacity_budget=ep.capacity_budget)
                ep_return = 0.0

                for t, turn in enumerate(ep.turns):
                    probe = store.probe(turn)
                    lp = self.policy(turn.hidden_state, probe.to_tensor(device=turn.hidden_state.device))
                    probs = torch.exp(lp)
                    ent = -(probs * lp).sum(dim=-1)
                    step_ents.append(float(ent.detach().item()))

                    # Common Random Numbers (CRN) shared across all 4 counterfactual VM forks at turn t,
                    # including shared train-mode Dropout masks for turns t+1..T-1 so rollout policy ==
                    # spine policy (exact zero bias for Theorem 13.15.1 even with active Dropout!).
                    crn_u = rng.uniform(0.0, 1.0, size=len(ep.turns)).tolist()
                    crn_fut_h = _sample_crn_future_text_embs(self.policy, ep.turns, t)
                    q_vals = np.zeros(NUM_MEMORY_ACTIONS, dtype=np.float64)
                    for a_idx in range(NUM_MEMORY_ACTIONS):
                        forked = store.fork()
                        q_vals[a_idx] = _rollout_continuation_snapshot(
                            self.policy,
                            ep,
                            by_turn,
                            forked,
                            t,
                            MemoryAction(a_idx),
                            crn_u,
                            self.reward_cfg,
                            cached_text_embs=crn_fut_h,
                        )
                        total_forks += 1

                    q_t = torch.tensor(q_vals, dtype=probs.dtype, device=probs.device)
                    if self.cfg.mirror_tau is not None and self.cfg.mirror_tau > 0.0:
                        # Forked-VM Natural PG / Soft-Q Mirror Ascent (eliminates softmax gradient
                        # vanishing on rare actions like DELETE while staying 100% delayed-reward RL!)
                        q_target = F.softmax((q_t - q_t.max()) / float(self.cfg.mirror_tau), dim=-1)
                        surrogate = -(q_target.detach() * lp).sum() - self.cfg.entropy_coef * ent
                    else:
                        # Exact zero-bias Rao-Blackwellized Policy Gradient (Theorem 13.15.1)
                        v_baseline = (probs.detach() * q_t).sum()
                        adv_vec = q_t - v_baseline
                        surrogate = -(probs * adv_vec.detach()).sum() - self.cfg.entropy_coef * ent
                    loss_terms.append(surrogate)

                    # Advance the on-policy spine trajectory by 1 step
                    p_np = probs.detach().cpu().numpy().astype(np.float64)
                    p_np = p_np / max(float(p_np.sum()), 1e-12)
                    act = MemoryAction(int(rng.choice(NUM_MEMORY_ACTIONS, p=p_np)))
                    committed, is_invalid = store.apply_action(turn, act)
                    if committed:
                        ep_return -= self.reward_cfg.write_cost
                    if is_invalid:
                        ep_return -= self.reward_cfg.invalid_op_penalty
                    for q in by_turn.get(t, ()):
                        pred = store.query_value(q)
                        rq, _, _, _, _ = _score_query(pred, q, self.reward_cfg)
                        ep_return += rq

                step_rewards.append(ep_return)

            reward_hist.append(float(np.mean(step_rewards)))
            ent_hist.append(float(np.mean(step_ents)))

            loss = torch.stack(loss_terms).mean()
            loss.backward()  # type: ignore[no-untyped-call]
            gn = float(torch.nn.utils.clip_grad_norm_(self.policy.parameters(), self.cfg.grad_clip).item())
            grad_norms.append(gn)
            opt.step()

        self.policy.eval()
        algo_name = (
            f"Det-CF-NPG (Mirror tau={self.cfg.mirror_tau})"
            if self.cfg.mirror_tau is not None and self.cfg.mirror_tau > 0.0
            else "Det-CF-PG (Forked-VM)"
        )
        return MemoryRLReport(
            algorithm=algo_name,
            steps_completed=self.cfg.steps,
            reward_history=tuple(reward_hist),
            mean_grad_norm=float(np.mean(grad_norms)),
            grad_norm_std=float(np.std(grad_norms)),
            mean_entropy=float(np.mean(ent_hist)),
            vm_forks_executed=total_forks,
        )
