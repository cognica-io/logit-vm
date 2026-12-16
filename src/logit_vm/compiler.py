#
# Logit Virtual Machine
#
# Copyright (c) 2023-2026 Cognica, Inc.
#

"""Normalized log_softmax typed neural compilation: Exact Best-First A* & Greedy (§5, §13.8–13.12)."""

from __future__ import annotations

import heapq
import math
from collections.abc import Callable, Mapping, Sequence
from contextlib import nullcontext
from dataclasses import dataclass, field
from typing import Protocol

from logit_vm.isa import Instruction, OpCode, Program
from logit_vm.semiring import NEG_INF
from logit_vm.vm import LogitVM, VMState


def log_softmax_masked(
    raw_scores: Mapping[str, float],
    valid_ids: Sequence[str],
) -> dict[str, float]:
    """Apply grammar masking and step-wise log_softmax normalization (§5.3).

    Guarantees g_theta(a | ...) <= 0 for every valid fragment a in valid_ids,
    ensuring partial prefix scores are exact finite admissible upper bounds (Thm 13.9.1).
    """
    if not valid_ids:
        return {}
    vals = [float(raw_scores.get(fid, 0.0)) for fid in valid_ids]
    if not all(math.isfinite(v) for v in vals):
        raise ValueError("All valid fragment logits must be finite")
    max_v = max(vals)
    shifted = [v - max_v for v in vals]
    log_z = math.log(sum(math.exp(v) for v in shifted))
    return {fid: v - log_z for fid, v in zip(valid_ids, shifted, strict=True)}


@dataclass(frozen=True)
class Transition:
    """Single well-typed grammar transition (q, a, q') in G_Gamma (§5.2)."""

    fragment_id: str
    next_state: str
    instruction: Instruction | None = None
    step_cost: float = 0.0

    def __post_init__(self) -> None:
        if self.step_cost < 0.0 or not math.isfinite(self.step_cost):
            raise ValueError(f"Transition step_cost must be finite and >= 0, got {self.step_cost!r}")


class TypedGrammarProtocol(Protocol):
    """Typed finite-state instruction grammar G_Gamma with interactive materialization (§5.1–5.2)."""

    @property
    def initial_state(self) -> str: ...

    def is_accepting(self, state: str) -> bool: ...

    def valid_transitions(
        self, state: str, vm_state: VMState | None = None
    ) -> Sequence[Transition]: ...


class FiniteStateGrammar:
    """Concrete typed instruction grammar supporting static edges and interactive materializers."""

    def __init__(
        self,
        *,
        initial_state: str,
        accepting_states: Sequence[str],
        transitions: Mapping[str, Sequence[Transition]] | None = None,
        dynamic_materializer: Callable[[str, VMState | None], Sequence[Transition]] | None = None,
    ) -> None:
        self._initial = initial_state
        self._accepting = frozenset(accepting_states)
        self._static: dict[str, tuple[Transition, ...]] = {
            st: tuple(sorted(ts, key=lambda t: t.fragment_id))
            for st, ts in (transitions or {}).items()
        }
        self._materializer = dynamic_materializer

    @property
    def initial_state(self) -> str:
        return self._initial

    def is_accepting(self, state: str) -> bool:
        return state in self._accepting

    def valid_transitions(
        self, state: str, vm_state: VMState | None = None
    ) -> tuple[Transition, ...]:
        out: list[Transition] = list(self._static.get(state, ()))
        if self._materializer is not None:
            out.extend(self._materializer(state, vm_state))
        # Deterministic total tie-breaking order (<) by fragment_id (§5.4)
        out.sort(key=lambda t: t.fragment_id)
        return tuple(out)


class ScorerProtocol(Protocol):
    """Neural or analytical fragment scorer returning raw logits over valid transitions."""

    def __call__(
        self,
        state: str,
        transitions: Sequence[Transition],
        history: tuple[str, ...],
        vm_state: VMState | None,
    ) -> Mapping[str, float]: ...


@dataclass(frozen=True)
class CompiledCandidate:
    """Completed compiled program with exact normalized cost-penalized score."""

    program: Program
    score: float
    fragment_ids: tuple[str, ...]
    final_vm_state: VMState | None = None


def _finish_candidate(
    instructions: tuple[Instruction, ...],
    score: float,
    fragment_ids: tuple[str, ...],
    vm: LogitVM | None,
    state: VMState | None,
) -> CompiledCandidate:
    """Complete the program and the matching speculative state, including implicit HALT."""
    if not instructions or instructions[-1].opcode is not OpCode.HALT:
        halt = Instruction.halt()
        instructions = (*instructions, halt)
        if vm is not None and state is not None:
            # Instruction-free grammar transitions can share state with pending siblings.
            state = vm.step(state.fork(), halt)
    return CompiledCandidate(Program(instructions), score, fragment_ids, state)


def _noop_candidate(vm: LogitVM | None, state: VMState | None) -> CompiledCandidate:
    program = Program.noop_halt()
    if vm is not None and state is not None:
        state = state.fork()
        for inst in program.instructions:
            vm.step(state, inst)
    return CompiledCandidate(program, NEG_INF, ("NOOP", "HALT"), state)


@dataclass
class CompilationStats:
    """Execution and pruning telemetry for compiler search (Prop. 13.8.1, Thm 13.9.1)."""

    nodes_scored: int = 0
    nodes_pruned: int = 0
    partial_db_steps: int = 0
    fell_back_to_noop: bool = False


@dataclass(order=True)
class _HeapItem:
    neg_upper_bound: float
    tie_key: tuple[str, ...]
    state: str = field(compare=False)
    instructions: tuple[Instruction, ...] = field(compare=False)
    vm_state: VMState | None = field(compare=False)
    depth: int = field(compare=False)


class AStarCompiler:
    """Exact Best-First A* Global Compiler over normalized log_softmax grammars (§5.4, §13.9).

    Because every valid step score satisfies g_theta <= 0 and step_cost >= 0,
    the partial prefix score U(P_{<i}) = S_theta^cost(P_{<i}) is an exact finite
    admissible upper bound on all completions. Popping the first B accepting nodes
    returns the exact deterministic global top-B set B_theta(x) (Theorem 13.9.1),
    whose top-1 strictly equals the zero-temperature limit of annealed training
    (Corollary 13.12.2).
    """

    def __init__(
        self,
        grammar: TypedGrammarProtocol,
        *,
        max_length: int = 16,
        cost_weight: float = 0.0,
        max_expansions: int = 50_000,
    ) -> None:
        if max_length <= 0:
            raise ValueError(f"max_length must be positive, got {max_length}")
        if cost_weight < 0.0 or not math.isfinite(cost_weight):
            raise ValueError(f"cost_weight must be finite and >= 0, got {cost_weight!r}")
        self.grammar = grammar
        self.max_length = max_length
        self.cost_weight = cost_weight
        self.max_expansions = max_expansions

    def compile_top_k(
        self,
        scorer: ScorerProtocol,
        k: int = 1,
        *,
        vm: LogitVM | None = None,
        initial_vm_state: VMState | None = None,
    ) -> tuple[list[CompiledCandidate], CompilationStats]:
        """Return the top-k completed programs and search telemetry.

        If the expansion budget prunes prefixes, only the candidates already reached
        compete for the result. Otherwise the top-k is exact within max_length.
        """
        if k <= 0:
            raise ValueError(f"k must be positive, got {k}")

        stats = CompilationStats()
        start_vm = (
            initial_vm_state.fork(speculative=True)
            if initial_vm_state is not None
            else (vm.initial_state(speculative=True) if vm is not None else None)
        )

        pq: list[_HeapItem] = [
            _HeapItem(
                neg_upper_bound=0.0,
                tie_key=(),
                state=self.grammar.initial_state,
                instructions=(),
                vm_state=start_vm,
                depth=0,
            )
        ]

        completed: list[CompiledCandidate] = []
        beta_k: float = NEG_INF
        expansions = 0

        while pq:
            item = heapq.heappop(pq)
            u = -item.neg_upper_bound

            # Theorem 13.9.1: beta_k is strictly from k ALREADY-COMPLETED programs
            if len(completed) >= k and u < beta_k:
                stats.nodes_pruned += len(pq) + 1
                break

            if self.grammar.is_accepting(item.state):
                completed.append(
                    _finish_candidate(item.instructions, u, item.tie_key, vm, item.vm_state)
                )
                if len(completed) == k:
                    beta_k = completed[-1].score
                    stats.nodes_pruned += len(pq)
                    break
                continue

            # Completed children of the final expansion still count as solutions.
            if item.depth >= self.max_length or expansions >= self.max_expansions:
                stats.nodes_pruned += 1
                continue

            expansions += 1
            scope = (
                vm.execution_scope(item.vm_state)
                if (vm is not None and item.vm_state is not None)
                else nullcontext()
            )
            with scope:
                transitions = self.grammar.valid_transitions(item.state, item.vm_state)
                if not transitions:
                    stats.nodes_pruned += 1
                    continue

                valid_ids = [t.fragment_id for t in transitions]
                raw = scorer(item.state, transitions, item.tie_key, item.vm_state)
            log_probs = log_softmax_masked(raw, valid_ids)
            stats.nodes_scored += len(transitions)

            for tr in transitions:
                step_delta = log_probs[tr.fragment_id] - self.cost_weight * tr.step_cost
                next_score = u + step_delta
                if len(completed) >= k and next_score < beta_k:
                    stats.nodes_pruned += 1
                    continue

                # Interactive Chain-of-Instruction: copy-on-write partial DB step (§5.1.2, Prop. 13.8.1)
                next_vm = item.vm_state
                next_insts = item.instructions
                if tr.instruction is not None:
                    next_insts = (*next_insts, tr.instruction)
                    if vm is not None and next_vm is not None:
                        next_vm = vm.step(next_vm.fork(speculative=True), tr.instruction)
                        stats.partial_db_steps += 1

                heapq.heappush(
                    pq,
                    _HeapItem(
                        neg_upper_bound=-next_score,
                        tie_key=(*item.tie_key, tr.fragment_id),
                        state=tr.next_state,
                        instructions=next_insts,
                        vm_state=next_vm,
                        depth=item.depth + 1,
                    ),
                )

        if not completed:
            # Theorem 5.5.1: guaranteed fallback to distinguished well-typed NOOP HALT
            stats.fell_back_to_noop = True
            completed.append(_noop_candidate(vm, start_vm))
        return completed, stats

    def compile(
        self,
        scorer: ScorerProtocol,
        *,
        vm: LogitVM | None = None,
        initial_vm_state: VMState | None = None,
    ) -> tuple[CompiledCandidate, CompilationStats]:
        """Compile the highest-scoring completion within the search budget."""
        cands, stats = self.compile_top_k(scorer, k=1, vm=vm, initial_vm_state=initial_vm_state)
        return cands[0], stats


class GreedyCompiler:
    """Fast step-wise greedy approximation compiler (§5.4, Corollary 13.12.2 caveat)."""

    def __init__(
        self,
        grammar: TypedGrammarProtocol,
        *,
        max_length: int = 16,
        cost_weight: float = 0.0,
    ) -> None:
        self.grammar = grammar
        self.max_length = max_length
        self.cost_weight = cost_weight

    def compile(
        self,
        scorer: ScorerProtocol,
        *,
        vm: LogitVM | None = None,
        initial_vm_state: VMState | None = None,
    ) -> tuple[CompiledCandidate, CompilationStats]:
        stats = CompilationStats()
        state = self.grammar.initial_state
        start_vm = (
            initial_vm_state.fork(speculative=True)
            if initial_vm_state is not None
            else (vm.initial_state(speculative=True) if vm is not None else None)
        )
        vm_state = start_vm.fork(speculative=True) if start_vm is not None else None
        insts: list[Instruction] = []
        history: list[str] = []
        total_score = 0.0

        for _ in range(self.max_length):
            if self.grammar.is_accepting(state):
                break
            scope = (
                vm.execution_scope(vm_state)
                if (vm is not None and vm_state is not None)
                else nullcontext()
            )
            with scope:
                transitions = self.grammar.valid_transitions(state, vm_state)
                if not transitions:
                    break
                valid_ids = [t.fragment_id for t in transitions]
                raw = scorer(state, transitions, tuple(history), vm_state)
            log_probs = log_softmax_masked(raw, valid_ids)
            stats.nodes_scored += len(transitions)

            # Deterministic stable argmax (tie-broken by fragment_id order)
            best_tr = max(
                transitions,
                key=lambda tr: (
                    log_probs[tr.fragment_id] - self.cost_weight * tr.step_cost,
                    # Reverse lex order isn't needed because `transitions` is already sorted and
                    # Python's max keeps first element on exact score tie.
                ),
            )
            total_score += log_probs[best_tr.fragment_id] - self.cost_weight * best_tr.step_cost
            history.append(best_tr.fragment_id)
            if best_tr.instruction is not None:
                insts.append(best_tr.instruction)
                if vm is not None and vm_state is not None:
                    vm_state = vm.step(vm_state, best_tr.instruction)
                    stats.partial_db_steps += 1
            state = best_tr.next_state

        if not self.grammar.is_accepting(state):
            stats.fell_back_to_noop = True
            return _noop_candidate(vm, start_vm), stats

        return _finish_candidate(tuple(insts), total_score, tuple(history), vm, vm_state), stats
