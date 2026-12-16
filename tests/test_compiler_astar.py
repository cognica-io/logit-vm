#
# Logit Virtual Machine
#
# Copyright (c) 2023-2026 Cognica, Inc.
#

"""Tests for Normalized log_softmax A* Global Compiler, Greedy Compiler, and Interactive Chain-of-Instruction."""

from __future__ import annotations

import numpy as np
import pytest

from logit_vm import (
    AStarCompiler,
    FiniteStateGrammar,
    GreedyCompiler,
    Instruction,
    LogitVM,
    OpCode,
    Program,
    Transition,
    UQABackend,
    VMState,
    log_softmax_masked,
)


def test_log_softmax_masked_always_nonpositive() -> None:
    lp = log_softmax_masked({"a": 100.0, "b": -50.0, "c": 100.0}, ["a", "b", "c"])
    for v in lp.values():
        assert v <= 0.0
    assert sum(np.exp(v) for v in lp.values()) == pytest.approx(1.0)


def test_astar_exact_global_top1_and_top4_vs_greedy() -> None:
    rng = np.random.default_rng(123)

    # 3-step branching-4 grammar (64 accepting programs)
    trans: dict[str, list[Transition]] = {"q0": []}
    for i0 in range(4):
        s1 = f"q1_{i0}"
        trans["q0"].append(Transition(f"a0_{i0}", s1, Instruction.noop(), step_cost=0.1 * i0))
        trans[s1] = []
        for i1 in range(4):
            s2 = f"q2_{i0}_{i1}"
            trans[s1].append(Transition(f"a1_{i1}", s2, Instruction.noop(), step_cost=0.05 * i1))
            trans[s2] = []
            for i2 in range(4):
                trans[s2].append(Transition(f"a2_{i2}", "q_acc", Instruction.halt(), step_cost=0.0))

    grammar = FiniteStateGrammar(
        initial_state="q0",
        accepting_states=["q_acc"],
        transitions=trans,
    )
    astar = AStarCompiler(grammar, max_length=6, cost_weight=0.5)
    greedy = GreedyCompiler(grammar, max_length=6, cost_weight=0.5)

    greedy_mismatches = 0
    total_scored_astar = 0
    n_trials = 250

    for _ in range(n_trials):
        g0 = rng.normal(0.0, 1.5, size=(4,))
        g1 = rng.normal(0.0, 1.5, size=(4, 4))
        g2 = rng.normal(0.0, 1.5, size=(4, 4, 4))

        # Brute-force reference using exact log_softmax_masked + cost
        lp0 = log_softmax_masked({f"a0_{i}": float(g0[i]) for i in range(4)}, [f"a0_{i}" for i in range(4)])
        all_paths: list[tuple[float, tuple[str, str, str]]] = []
        for i0 in range(4):
            lp1 = log_softmax_masked(
                {f"a1_{j}": float(g1[i0, j]) for j in range(4)}, [f"a1_{j}" for j in range(4)]
            )
            for i1 in range(4):
                lp2 = log_softmax_masked(
                    {f"a2_{k}": float(g2[i0, i1, k]) for k in range(4)}, [f"a2_{k}" for k in range(4)]
                )
                for i2 in range(4):
                    sc = (
                        lp0[f"a0_{i0}"] - 0.5 * (0.1 * i0)
                        + lp1[f"a1_{i1}"] - 0.5 * (0.05 * i1)
                        + lp2[f"a2_{i2}"]
                    )
                    all_paths.append((sc, (f"a0_{i0}", f"a1_{i1}", f"a2_{i2}")))
        all_paths.sort(key=lambda x: (-x[0], x[1]))

        def scorer(
            state: str,
            trs: object,
            hist: tuple[str, ...],
            _vm: VMState | None,
            _g0: np.ndarray = g0,
            _g1: np.ndarray = g1,
            _g2: np.ndarray = g2,
        ) -> dict[str, float]:
            if state == "q0":
                return {f"a0_{i}": float(_g0[i]) for i in range(4)}
            if state.startswith("q1_"):
                i0 = int(state.split("_")[1])
                return {f"a1_{j}": float(_g1[i0, j]) for j in range(4)}
            _, i0_s, i1_s = state.split("_")
            return {f"a2_{k}": float(_g2[int(i0_s), int(i1_s), k]) for k in range(4)}

        top4, stats = astar.compile_top_k(scorer, k=4)
        total_scored_astar += stats.nodes_scored
        assert [c.fragment_ids for c in top4] == [p for _, p in all_paths[:4]]
        assert top4[0].score == pytest.approx(all_paths[0][0])

        g_cand, _ = greedy.compile(scorer)
        if g_cand.fragment_ids != all_paths[0][1]:
            greedy_mismatches += 1

    # A* has 0/250 mismatches AND saves substantial scoring work vs 84 brute-force nodes/trial
    assert total_scored_astar / n_trials < 55.0
    # Greedy exhibits genuine search error (validating Corollary 13.12.2 caveat!)
    assert greedy_mismatches > 15


def test_compiler_falls_back_to_noop_halt_on_max_length_theorem_5_5_1() -> None:
    grammar = FiniteStateGrammar(
        initial_state="q0",
        accepting_states=["q_acc"],
        transitions={"q0": [Transition("step", "q1")], "q1": [Transition("done", "q_acc")]},
    )
    astar = AStarCompiler(grammar, max_length=1)
    cand, stats = astar.compile(lambda _s, trs, _h, _v: {t.fragment_id: 0.0 for t in trs})
    assert stats.fell_back_to_noop
    assert cand.program == Program.noop_halt()


def test_interactive_chain_of_instruction_with_uqa_backend() -> None:
    """Step 1 dynamically materializes candidate companies from Step 0's SEEK_TERM register."""
    with UQABackend() as db:
        db.create_document_table("articles", ["body"])
        db.add_document("articles", 1, {"body": "Instagram acquired by Meta", "company": "Meta"})
        db.add_document("articles", 2, {"body": "Instagram photo filter tips", "company": "PhotoCorp"})
        vm = LogitVM(db, output_domain=["Meta", "PhotoCorp"])

        def materializer(state: str, vm_state: VMState | None) -> list[Transition]:
            if state == "q_init":
                return [
                    Transition(
                        "seek_ig",
                        "q_sought",
                        Instruction.seek_term("r0", "s0", table="articles", field="body"),
                        step_cost=1.0,
                    )
                ]
            if state == "q_sought" and vm_state is not None:
                # Dynamically materialize score+project transition only if r0 has hits!
                if len(vm_state.registers["r0"]) > 0:
                    return [
                        Transition(
                            "score_and_proj",
                            "q_scored",
                            Instruction.score_text("r1", "r0", "s0", table="articles", field="body"),
                            step_cost=1.0,
                        )
                    ]
                return [Transition("empty_halt", "q_acc", Instruction.halt(), step_cost=0.0)]
            if state == "q_scored":
                return [
                    Transition(
                        "proj_company",
                        "q_proj",
                        Instruction.project("r2", "r1", table="articles", field="company"),
                        step_cost=0.5,
                    )
                ]
            if state == "q_proj":
                return [
                    Transition("emit_accum", "q_acc", Instruction.accum("r2"), step_cost=0.5)
                ]
            return []

        grammar = FiniteStateGrammar(
            initial_state="q_init",
            accepting_states=["q_acc"],
            dynamic_materializer=materializer,
        )
        astar = AStarCompiler(grammar, max_length=6)
        init_vm = vm.initial_state(registers={"s0": "Instagram acquired"})

        cand, stats = astar.compile(
            lambda _s, trs, _h, _v: {t.fragment_id: 0.0 for t in trs},
            vm=vm,
            initial_vm_state=init_vm,
        )
        assert not stats.fell_back_to_noop
        assert stats.partial_db_steps == 4
        assert cand.final_vm_state is not None
        assert cand.final_vm_state.omega["Meta"] > cand.final_vm_state.omega["PhotoCorp"]
        assert cand.program.instructions[-1].opcode is OpCode.HALT
