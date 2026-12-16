#
# Logit Virtual Machine
#
# Copyright (c) 2023-2026 Cognica, Inc.
#

"""Deterministic Logit Virtual Machine small-step evaluator and epoch-aware episode cache (§3, §6)."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from copy import copy, deepcopy
from dataclasses import dataclass, field, replace
from typing import Any

from logit_vm.accum import (
    EpisodePhase,
    PrefixTrieACCUM,
    TokenizerProtocol,
    accum_sparse,
    canonical_projection,
)
from logit_vm.backend import DatabaseBackend
from logit_vm.calibration import AnswerabilityVerdict, CountPrior, calibrate_bool, pool_evidence
from logit_vm.isa import (
    Instruction,
    OpCode,
    Program,
    TypeChecker,
    TypeContext,
    WriteDelta,
)
from logit_vm.semiring import (
    LogitRelation,
    LVMExecutionError,
    LVMTypeError,
    RelationKind,
    SemiringMode,
    relation_difference,
    relation_filter,
    relation_intersect,
    relation_join,
    relation_project,
    relation_union,
)


@dataclass
class VMState:
    """Mutable execution state s = (pc, rho, M_tau, omega, sigma_ep) (§3.3).

    Supports copy-on-write `.fork()` for isolated interactive beam compilation (§5.1.2, Prop. 13.8.1).
    Forked states execute in speculative mode by default so branch-local COMMITs remain isolated
    from the live database backend until a selected program is explicitly evaluated or committed.
    """

    pc: int = 0
    registers: dict[str, Any] = field(default_factory=dict)
    write_buffer: list[WriteDelta] = field(default_factory=list)
    omega: dict[Any, float] = field(default_factory=dict)
    episode: PrefixTrieACCUM[Any] | None = None
    epoch: int = 0
    halted: bool = False
    trace: list[str] = field(default_factory=list)
    speculative: bool = False
    staged_commits: tuple[tuple[WriteDelta, ...], ...] = ()
    base_epoch: int | None = None

    def fork(self, *, speculative: bool | None = None) -> VMState:
        """Copy-on-write branch fork isolating registers, write buffers, and branch-local COMMITs."""
        is_spec = True if speculative is None else speculative
        base_ep = (
            self.epoch
            if not self.speculative
            else (self.epoch if self.base_epoch is None else self.base_epoch)
        )
        return VMState(
            pc=self.pc,
            registers=dict(self.registers),
            write_buffer=list(self.write_buffer),
            omega=dict(self.omega),
            # The trie topology is read-only. Its cursor and phase belong to this branch.
            episode=copy(self.episode),
            epoch=self.epoch,
            halted=self.halted,
            trace=list(self.trace),
            speculative=is_spec,
            staged_commits=self.staged_commits,
            base_epoch=base_ep,
        )


@dataclass(frozen=True)
class CachedEpisode:
    """Epoch-versioned cached episode E_e = (omega_e / trie_e, tau_e) (§6.0, Def. 6.0.1)."""

    epoch: int
    omega: Mapping[Any, float]
    episode_trie: PrefixTrieACCUM[Any] | None = None

    @classmethod
    def from_state(cls, state: VMState) -> CachedEpisode:
        """Snapshot a decode at the root, independently of the evaluator's cursor."""
        trie = copy(state.episode)
        if trie is not None:
            trie.reset()
        return cls(epoch=state.epoch, omega=dict(state.omega), episode_trie=trie)

    def for_decode(self) -> CachedEpisode:
        """Give each decoder its own position, leaving the cached template untouched."""
        return replace(self, omega=dict(self.omega), episode_trie=copy(self.episode_trie))

    def is_valid(self, current_epoch: int) -> bool:
        """Both the result and the underlying evidence must be from the current epoch."""
        trie = self.episode_trie
        return self.epoch == current_epoch and (
            trie is None or (trie.epoch == current_epoch and trie.phase is not EpisodePhase.CONSUMED)
        )


class EpisodeCache:
    """Deterministic epoch-aware cache preserving Proposition 6.0.2 semantics."""

    def __init__(self) -> None:
        self._entries: dict[str, CachedEpisode] = {}

    def get(self, key: str, *, current_epoch: int) -> CachedEpisode | None:
        entry = self._entries.get(key)
        if entry is None:
            return None
        if not entry.is_valid(current_epoch):
            del self._entries[key]
            return None
        return entry.for_decode()

    def put(self, key: str, state: VMState) -> CachedEpisode:
        entry = CachedEpisode.from_state(state)
        if not state.speculative and entry.is_valid(state.epoch):
            self._entries[key] = entry
        return entry.for_decode()

    def invalidate_all(self) -> None:
        self._entries.clear()


class LogitVM:
    """Deterministic small-step virtual machine over typed logit-valued relations (§3–§4, §7)."""

    def __init__(
        self,
        backend: DatabaseBackend,
        *,
        type_context: TypeContext | None = None,
        output_domain: Sequence[Any] = (),
        tokenizer: TokenizerProtocol | None = None,
        surface_forms: Callable[[Any], Sequence[str]] | None = None,
        predicates: Mapping[str, Callable[..., bool]] | None = None,
        projections: Mapping[str, Callable[[Any], Any]] | None = None,
        accum_kernels: Mapping[str, Callable[[Any, Any], float]] | None = None,
        verifiers: Mapping[str, Callable[[LogitRelation[Any], Any, VMState], AnswerabilityVerdict]] | None = None,
    ) -> None:
        self.backend = backend
        self.type_context = type_context
        self.output_domain = tuple(output_domain)
        self.tokenizer = tokenizer
        self.surface_forms = surface_forms
        self.predicates: dict[str, Callable[..., bool]] = dict(predicates or {})
        self.projections: dict[str, Callable[[Any], Any]] = dict(projections or {})
        self.accum_kernels: dict[str, Callable[[Any, Any], float]] = {
            "canonical": canonical_projection,
            **(accum_kernels or {}),
        }
        self.verifiers: dict[
            str, Callable[[LogitRelation[Any], Any, VMState], AnswerabilityVerdict]
        ] = dict(verifiers or {})
        self.cache = EpisodeCache()
        self._overlay_depth = 0

    def initial_state(
        self,
        registers: Mapping[str, Any] | None = None,
        *,
        speculative: bool = False,
    ) -> VMState:
        cur_epoch = self.backend.epoch
        return VMState(
            pc=0,
            registers=dict(registers or {}),
            epoch=cur_epoch,
            speculative=speculative,
            staged_commits=(),
            base_epoch=cur_epoch,
        )

    @contextmanager
    def execution_scope(self, state: VMState) -> Iterator[None]:
        """Run backend reads within `state`'s isolated speculative overlay when staged commits exist."""
        if state.speculative and state.staged_commits:
            with self.backend.speculative_overlay(state.staged_commits):
                self._overlay_depth += 1
                try:
                    yield
                finally:
                    self._overlay_depth -= 1
        else:
            yield

    def commit_speculative(self, state: VMState) -> int:
        """Atomically apply staged speculative COMMITs from `state` to the live backend."""
        if state.base_epoch is not None and state.base_epoch != self.backend.epoch:
            raise LVMExecutionError(
                f"Cannot commit stale speculative VMState: expected backend epoch "
                f"{state.base_epoch}, got {self.backend.epoch}"
            )
        new_epoch = self.backend.apply_commit_batches(state.staged_commits)
        state.staged_commits = ()
        state.speculative = False
        state.epoch = new_epoch
        state.base_epoch = new_epoch
        return new_epoch

    def step(self, state: VMState, inst: Instruction) -> VMState:
        """Small-step deterministic transition delta(s, a) -> s' (§3.5)."""
        if state.halted:
            return state

        op = inst.opcode
        state.trace.append(f"{state.pc}: {op.value} dst={inst.dst} srcs={inst.srcs}")

        if op is OpCode.NOOP:
            state.pc += 1
            return state

        if op is OpCode.HALT:
            state.halted = True
            if not state.speculative:
                state.epoch = self.backend.epoch
                state.base_epoch = self.backend.epoch
            return state

        if op is OpCode.LOAD_SYMBOL:
            if not inst.dst:
                raise LVMExecutionError("LOAD_SYMBOL requires dst register")
            state.registers[inst.dst] = inst.params["value"]

        elif op is OpCode.SEEK_TERM:
            if not inst.dst:
                raise LVMExecutionError("SEEK_TERM requires dst register")
            term = str(state.registers[inst.srcs[0]])
            with self.execution_scope(state):
                state.registers[inst.dst] = self.backend.seek_term(
                    table=str(inst.params["table"]),
                    field=str(inst.params["field"]),
                    query=term,
                    top_k=int(inst.params.get("top_k", 500)),
                )

        elif op is OpCode.SEEK_VECTOR:
            if not inst.dst:
                raise LVMExecutionError("SEEK_VECTOR requires dst register")
            qvec = state.registers[inst.srcs[0]]
            with self.execution_scope(state):
                state.registers[inst.dst] = self.backend.seek_vector(
                    table=str(inst.params["table"]),
                    field=str(inst.params["field"]),
                    query_vector=qvec,
                    k=int(inst.params.get("k", 10)),
                    filter_sql=inst.params.get("filter_sql"),
                    estimated_selectivity=inst.params.get("estimated_selectivity"),
                )

        elif op is OpCode.FILTER:
            if not inst.dst:
                raise LVMExecutionError("FILTER requires dst register")
            rel = self._require_relation(state, inst.srcs[0])
            pred_name = str(inst.params["predicate"])
            if pred_name not in self.predicates:
                raise LVMExecutionError(f"Unknown FILTER predicate {pred_name!r}")
            with self.execution_scope(state):
                state.registers[inst.dst] = relation_filter(rel, self.predicates[pred_name])

        elif op is OpCode.UNION:
            if not inst.dst:
                raise LVMExecutionError("UNION requires dst register")
            r1 = self._require_relation(state, inst.srcs[0])
            r2 = self._require_relation(state, inst.srcs[1])
            mode = inst.params.get("mode", SemiringMode.MAX_PLUS)
            state.registers[inst.dst] = relation_union(r1, r2, mode=mode)

        elif op is OpCode.INTERSECT:
            if not inst.dst:
                raise LVMExecutionError("INTERSECT requires dst register")
            r1 = self._require_relation(state, inst.srcs[0])
            r2 = self._require_relation(state, inst.srcs[1])
            state.registers[inst.dst] = relation_intersect(r1, r2)

        elif op is OpCode.DIFFERENCE:
            if not inst.dst:
                raise LVMExecutionError("DIFFERENCE requires dst register")
            r1 = self._require_relation(state, inst.srcs[0])
            r2 = self._require_relation(state, inst.srcs[1])
            allow_approx = bool(inst.params.get("allow_approximate_subtrahend", False))
            state.registers[inst.dst] = relation_difference(
                r1, r2, allow_approximate_subtrahend=allow_approx
            )

        elif op is OpCode.JOIN:
            if not inst.dst:
                raise LVMExecutionError("JOIN requires dst register")
            r1 = self._require_relation(state, inst.srcs[0])
            r2 = self._require_relation(state, inst.srcs[1])
            pred_name = str(inst.params["predicate"])
            if pred_name not in self.predicates:
                raise LVMExecutionError(f"Unknown JOIN predicate {pred_name!r}")
            with self.execution_scope(state):
                state.registers[inst.dst] = relation_join(r1, r2, self.predicates[pred_name])

        elif op is OpCode.PROJECT:
            if not inst.dst:
                raise LVMExecutionError("PROJECT requires dst register")
            rel = self._require_relation(state, inst.srcs[0])
            mode = inst.params.get("mode", SemiringMode.MAX_PLUS)
            proj_name = inst.params.get("projection")
            if proj_name is not None:
                if str(proj_name) not in self.projections:
                    raise LVMExecutionError(f"Unknown projection {proj_name!r}")
                with self.execution_scope(state):
                    state.registers[inst.dst] = relation_project(
                        rel, self.projections[str(proj_name)], mode=mode
                    )
            else:
                table = inst.params.get("table")
                fld = inst.params.get("field")
                if not table or not fld:
                    raise LVMExecutionError("PROJECT requires either projection_name or (table, field)")
                with self.execution_scope(state):
                    state.registers[inst.dst] = self.backend.project_field(
                        rel, str(table), str(fld), mode=mode
                    )

        elif op is OpCode.SCORE_GRAPH:
            inst.validate_graph_score()
            assert inst.dst is not None
            scored = self._require_relation(state, inst.srcs[0])
            graph = inst.params.get("graph")
            weight_field = inst.params.get("weight_field")
            hops = inst.params.get("hops", 1)
            # Unweighted reachability receives one gain, independent of path length.
            # A weighted path starts at zero on a Boolean frontier and adds edge logits.
            if scored.kind is RelationKind.BOOL and (weight_field is None or hops == 0):
                scored = calibrate_bool(scored, inst.params.get("gamma", 1.0))
            if graph is not None and hops:
                with self.execution_scope(state):
                    scored = self.backend.traverse_graph(
                        scored,
                        graph=graph,
                        edge_label=inst.params["edge_label"],
                        hops=hops,
                        mode=inst.params.get("mode", SemiringMode.MAX_PLUS),
                        **({"weight_field": weight_field} if weight_field is not None else {}),
                    )
            ceiling = inst.params.get("ceiling")
            if ceiling is not None:
                scored = scored.with_weights(
                    weights={k: min(w, ceiling) for k, w in scored.weights.items()},
                    e_null=min(scored.e_null, ceiling),
                )
            state.registers[inst.dst] = scored

        elif op is OpCode.TRAVERSE:
            if not inst.dst:
                raise LVMExecutionError("TRAVERSE requires dst register")
            frontier = self._require_relation(state, inst.srcs[0])
            with self.execution_scope(state):
                state.registers[inst.dst] = self.backend.traverse_graph(
                    frontier,
                    graph=str(inst.params["graph"]),
                    edge_label=str(inst.params["edge_label"]),
                    hops=int(inst.params.get("hops", 1)),
                    mode=inst.params.get("mode", SemiringMode.MAX_PLUS),
                )

        elif op is OpCode.CALIBRATE_BOOL:
            if not inst.dst:
                raise LVMExecutionError("CALIBRATE_BOOL requires dst register")
            rel = self._require_relation(state, inst.srcs[0])
            state.registers[inst.dst] = calibrate_bool(rel, float(inst.params["gamma"]))

        elif op is OpCode.SET_COUNT_PRIOR:
            if not inst.dst:
                raise LVMExecutionError("SET_COUNT_PRIOR requires dst register")
            cp_direct = inst.params.get("count_prior")
            if isinstance(cp_direct, CountPrior):
                state.registers[inst.dst] = cp_direct
            else:
                state.registers[inst.dst] = CountPrior(
                    r_q_plus=float(inst.params.get("r_q_plus", 1.0)),
                    kappa=float(inst.params.get("kappa", 2.5)),
                    omega_col=float(inst.params.get("omega_col", 1.0)),
                    schema_pinned=bool(inst.params.get("schema_pinned", False)),
                )

        elif op is OpCode.SCORE_TEXT:
            if not inst.dst:
                raise LVMExecutionError("SCORE_TEXT requires dst register")
            rel = self._require_relation(state, inst.srcs[0])
            query = str(state.registers[inst.srcs[1]])
            exp_rel = float(inst.params.get("expected_relevant", 1.0))
            kap = float(inst.params.get("kappa", 1.0))
            cp_obj: CountPrior | None = None
            cp_reg = inst.params.get("count_prior_reg")
            if cp_reg is not None:
                cp_raw = state.registers.get(str(cp_reg))
                if not isinstance(cp_raw, CountPrior):
                    raise LVMTypeError(
                        f"SCORE_TEXT expected CountPrior in {cp_reg!r}, got {type(cp_raw).__name__}"
                    )
                cp_obj = cp_raw
                exp_rel = cp_raw.r_q_plus
                kap = cp_raw.kappa
            with self.execution_scope(state):
                state.registers[inst.dst] = self.backend.score_text(
                    rel,
                    table=str(inst.params["table"]),
                    field=str(inst.params["field"]),
                    query=query,
                    expected_relevant=exp_rel,
                    kappa=kap,
                    ceiling=inst.params.get("ceiling"),
                    count_prior=cp_obj,
                    scope_size=inst.params.get("scope_size"),
                    is_unique_key=bool(inst.params.get("is_unique_key", False)),
                )

        elif op is OpCode.SCORE_VECTOR:
            if not inst.dst:
                raise LVMExecutionError("SCORE_VECTOR requires dst register")
            rel = self._require_relation(state, inst.srcs[0])
            qvec = state.registers[inst.srcs[1]]
            with self.execution_scope(state):
                state.registers[inst.dst] = self.backend.score_vector(
                    rel,
                    table=str(inst.params["table"]),
                    field=str(inst.params["field"]),
                    query_vector=qvec,
                    ceiling=inst.params.get("ceiling"),
                )

        elif op is OpCode.POOL_EVIDENCE:
            if not inst.dst:
                raise LVMExecutionError("POOL_EVIDENCE requires dst register")
            rels = [self._require_relation(state, s) for s in inst.srcs]
            state.registers[inst.dst] = pool_evidence(
                rels, correlation=float(inst.params.get("correlation", 0.0))
            )

        elif op is OpCode.VERIFY_WITNESS:
            if not inst.dst:
                raise LVMExecutionError("VERIFY_WITNESS requires dst register")
            rel = self._require_relation(state, inst.srcs[0])
            query_obj = state.registers[inst.srcs[1]] if len(inst.srcs) >= 2 else None
            ver_name = str(inst.params.get("verifier", "default"))
            omega_col = float(inst.params.get("omega_col", 1.0))
            if ver_name in self.verifiers:
                with self.execution_scope(state):
                    verdict = self.verifiers[ver_name](rel, query_obj, state)
            else:
                # Default deterministic diagnostic verifier using DiagBundle (phi_diag)
                diag = rel.diag
                if len(rel) == 0 or (diag is not None and diag.boundary_status == "missing_witness"):
                    verdict = AnswerabilityVerdict(pi_ans=0.0, omega_col=omega_col, raw_logit=-10.0)
                elif diag is None:
                    verdict = AnswerabilityVerdict(pi_ans=1.0, omega_col=omega_col, raw_logit=10.0)
                elif diag.exact_key_hit >= 0.5:
                    verdict = AnswerabilityVerdict(
                        pi_ans=1.0,
                        omega_col=omega_col,
                        raw_logit=10.0,
                        witness_id=diag.top_witness_id,
                    )
                else:
                    z = 8.0 * (diag.idf_cov - 0.65) + 0.5 * diag.margin_12
                    pi_val = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, z))))
                    verdict = AnswerabilityVerdict(
                        pi_ans=pi_val,
                        omega_col=omega_col,
                        raw_logit=z,
                        witness_id=diag.top_witness_id,
                    )
            state.registers[inst.dst] = verdict

        elif op is OpCode.ACCUM:
            rel = self._require_relation(state, inst.srcs[0])
            kernel_name = str(inst.params.get("projection", "canonical"))
            if kernel_name not in self.accum_kernels:
                raise LVMExecutionError(f"Unknown ACCUM projection kernel {kernel_name!r}")
            domain = self.output_domain if self.output_domain else tuple(rel.support())
            with self.execution_scope(state):
                delta = accum_sparse(
                    rel,
                    self.accum_kernels[kernel_name],
                    domain,
                    mode=SemiringMode.MAX_PLUS,
                    max_magnitude=inst.params.get("max_magnitude"),
                )
            for y, dv in delta.items():
                if not math.isfinite(dv):
                    raise LVMTypeError(f"ACCUM produced non-finite delta {dv!r} for {y!r}")
                new_val = state.omega.get(y, 0.0) + dv
                if new_val != 0.0:
                    state.omega[y] = new_val
                else:
                    state.omega.pop(y, None)

        elif op is OpCode.ACCUM_TRIE:
            if self.tokenizer is None:
                raise LVMExecutionError("ACCUM_TRIE requires LogitVM(tokenizer=...)")
            rel = self._require_relation(state, inst.srcs[0])
            pi_ans = 1.0
            omega_col = 1.0
            deadzone_eta = 0.0
            if len(inst.srcs) >= 2:
                ver_obj = state.registers.get(inst.srcs[1])
                if not isinstance(ver_obj, AnswerabilityVerdict):
                    raise LVMTypeError(
                        f"ACCUM_TRIE verify_reg expects AnswerabilityVerdict, got {type(ver_obj).__name__}"
                    )
                pi_ans = ver_obj.pi_ans
                omega_col = ver_obj.omega_col
                deadzone_eta = ver_obj.deadzone_eta
            with self.execution_scope(state):
                state.episode = PrefixTrieACCUM.from_relation(
                    rel,
                    self.tokenizer,
                    surface_forms=self.surface_forms,
                    epoch=state.epoch if state.speculative else self.backend.epoch,
                    max_boost=inst.params.get("max_boost"),
                    pi_ans=pi_ans,
                    omega_col=omega_col,
                    deadzone_eta=deadzone_eta,
                )

        elif op is OpCode.WRITE:
            delta = inst.params["delta"]
            if not isinstance(delta, WriteDelta):
                raise LVMTypeError(f"WRITE expects WriteDelta, got {type(delta).__name__}")
            # The caller may reuse the payload, including nested fields, before replay.
            state.write_buffer.append(replace(delta, payload=deepcopy(dict(delta.payload))))

        elif op is OpCode.COMMIT:
            if state.speculative:
                if state.write_buffer:
                    deltas = tuple(state.write_buffer)
                    with self.backend.speculative_overlay(state.staged_commits):
                        new_epoch = self.backend.apply_commit(deltas)
                    state.staged_commits = (*state.staged_commits, deltas)
                    state.write_buffer.clear()
                    state.epoch = new_epoch
            else:
                new_epoch = self.backend.apply_commit(state.write_buffer)
                state.write_buffer.clear()
                state.epoch = new_epoch
                state.base_epoch = new_epoch

        else:
            raise LVMExecutionError(f"Unsupported instruction opcode: {op!r}")

        state.pc += 1
        if not state.speculative:
            state.epoch = self.backend.epoch
            state.base_epoch = self.backend.epoch
        return state

    def eval(
        self,
        program: Program,
        *,
        initial_state: VMState | None = None,
        verify_types: bool = True,
    ) -> VMState:
        """Deterministically evaluate `program` on current backend state M_tau (Theorem 7.3.1)."""
        if verify_types and self.type_context is not None:
            TypeChecker.verify(program, self.type_context)

        state = (
            initial_state.fork(speculative=initial_state.speculative)
            if initial_state is not None
            else self.initial_state(speculative=False)
        )
        n = len(program.instructions)
        while not state.halted and state.pc < n:
            state = self.step(state, program.instructions[state.pc])
        state.halted = True
        if not state.speculative:
            state.epoch = self.backend.epoch
            state.base_epoch = self.backend.epoch
        return state

    def eval_cached(
        self,
        cache_key: str,
        program: Program,
        *,
        verify_types: bool = True,
    ) -> tuple[CachedEpisode, bool]:
        """Evaluate a read-only program, returning (episode, cache_hit)."""
        if any(inst.opcode in (OpCode.WRITE, OpCode.COMMIT) for inst in program.instructions):
            raise LVMTypeError("eval_cached requires a read-only program without WRITE or COMMIT")
        # Speculative epochs may collide with later live commits or a sibling branch.
        # Check the backend too, since another VM may have opened the overlay.
        if self._overlay_depth or getattr(self.backend, "in_speculative_overlay", False):
            state = self.eval(program, verify_types=verify_types)
            return CachedEpisode.from_state(state), False
        hit = self.cache.get(cache_key, current_epoch=self.backend.epoch)
        if hit is not None:
            return hit, True
        state = self.eval(program, verify_types=verify_types)
        return self.cache.put(cache_key, state), False

    @staticmethod
    def _require_relation(state: VMState, name: str) -> LogitRelation[Any]:
        if name not in state.registers:
            raise LVMExecutionError(f"Undefined register {name!r}")
        val = state.registers[name]
        if not isinstance(val, LogitRelation):
            raise LVMTypeError(f"Register {name!r} holds {type(val).__name__}, expected LogitRelation")
        return val
