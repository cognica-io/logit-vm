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
    WriteDelta,
    WriteOp,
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


def test_astar_isolates_rejected_write_commit_branch_from_live_db() -> None:
    """P0 regression: rejected A* branches executing WRITE+COMMIT must NEVER mutate the live DB."""
    with UQABackend() as db:
        db.create_document_table("docs", ["body"])
        db.add_document("docs", 1, {"body": "baseline document"})
        vm = LogitVM(db, type_context=db.build_type_context())

        # Write branch scores higher at step 0 so A* expands WRITE + COMMIT before NOOP HALT wins!
        grammar = FiniteStateGrammar(
            initial_state="q0",
            accepting_states=["q_acc"],
            transitions={
                "q0": [
                    Transition(
                        "branch_write",
                        "q_written",
                        Instruction.write(
                            WriteDelta(WriteOp.INSERT, "docs", 2, {"body": "leaked speculative row"})
                        ),
                        step_cost=0.0,
                    ),
                    Transition("branch_noop", "q_noop", Instruction.noop(), step_cost=0.0),
                ],
                "q_written": [
                    Transition("do_commit", "q_committed", Instruction.commit(), step_cost=0.0),
                ],
                "q_committed": [
                    Transition("halt_write", "q_acc", Instruction.halt(), step_cost=10.0),
                ],
                "q_noop": [
                    Transition("halt_noop", "q_acc", Instruction.halt(), step_cost=0.0),
                ],
            },
        )

        def scorer(state: str, trs: object, _hist: tuple[str, ...], _vm: VMState | None) -> dict[str, float]:
            if state == "q0":
                return {"branch_write": 2.0, "branch_noop": 0.0}
            return {t.fragment_id: 0.0 for t in trs}  # type: ignore[attr-defined]

        astar = AStarCompiler(grammar, max_length=6, cost_weight=1.0)
        cand, stats = astar.compile(scorer, vm=vm)

        # Prove A* genuinely stepped WRITE + COMMIT on the rejected branch, yet NOOP HALT won
        assert stats.partial_db_steps >= 3
        assert cand.program == Program.noop_halt()
        # Live DB MUST remain completely untouched at epoch 0
        assert db.epoch == 0
        assert db.engine.get_document("docs", 2) is None
        assert db.engine.document_count("docs") == 1


def test_astar_isolates_competing_write_then_read_branches_and_commits_only_after_selection() -> None:
    """P0 regression: competing WRITE+COMMIT+READ branches stay mutually isolated & pure during search."""
    with UQABackend() as db:
        db.create_document_table("docs", ["body"])
        for i in range(1, 11):
            db.add_document("docs", i, {"body": f"background corpus note {i}", "ent": f"BG_{i}"})
        vm = LogitVM(db, type_context=db.build_type_context(), output_domain=["Hyperion", "Orion"])

        grammar = FiniteStateGrammar(
            initial_state="q0",
            accepting_states=["q_acc"],
            transitions={
                "q0": [
                    Transition(
                        "w_hyperion",
                        "qa1",
                        Instruction.write(
                            WriteDelta(
                                WriteOp.INSERT,
                                "docs",
                                99,
                                {"body": "hyperion beacon launch", "ent": "Hyperion"},
                            )
                        ),
                    ),
                    Transition(
                        "w_orion",
                        "qb1",
                        Instruction.write(
                            WriteDelta(
                                WriteOp.INSERT,
                                "docs",
                                99,
                                {"body": "orion beacon launch", "ent": "Orion"},
                            )
                        ),
                    ),
                    Transition(
                        "ro_load",
                        "qc1",
                        Instruction.load_symbol("q", "hyperion"),
                    ),
                ],
                "qa1": [Transition("ca", "qa2", Instruction.commit())],
                "qa2": [Transition("la", "qa3", Instruction.load_symbol("q", "hyperion"))],
                "qa3": [Transition("sa", "qa4", Instruction.seek_term("r0", "q", table="docs", field="body"))],
                "qa4": [Transition("ta", "qa5", Instruction.score_text("r1", "r0", "q", table="docs", field="body"))],
                "qa5": [Transition("pa", "qa6", Instruction.project("r2", "r1", table="docs", field="ent"))],
                "qa6": [Transition("aa", "q_acc", Instruction.accum("r2"))],
                "qb1": [Transition("cb", "qb2", Instruction.commit())],
                "qb2": [Transition("lb", "qb3", Instruction.load_symbol("q", "hyperion"))],
                "qb3": [Transition("sb", "q_acc", Instruction.seek_term("r0", "q", table="docs", field="body"))],
                "qc1": [Transition("sc", "q_acc", Instruction.seek_term("r0", "q", table="docs", field="body"))],
            },
        )

        def scorer(state: str, trs: object, _hist: tuple[str, ...], _vm: VMState | None) -> dict[str, float]:
            if state == "q0":
                return {"w_hyperion": 2.0, "w_orion": 1.0, "ro_load": 0.0}
            return {t.fragment_id: 0.0 for t in trs}  # type: ignore[attr-defined]

        astar = AStarCompiler(grammar, max_length=10)
        top3, _ = astar.compile_top_k(scorer, k=3, vm=vm)
        by_head = {c.fragment_ids[0]: c for c in top3}

        # Live DB MUST remain untouched after compile_top_k!
        assert db.epoch == 0
        assert db.engine.get_document("docs", 99) is None
        assert db.engine.document_count("docs") == 10

        # Branch A saw its own Hyperion doc; Branch B saw Orion (not Hyperion); Branch C saw base DB
        cand_a = by_head["w_hyperion"]
        cand_b = by_head["w_orion"]
        cand_c = by_head["ro_load"]
        assert cand_a.final_vm_state is not None and cand_a.final_vm_state.epoch == 1
        assert 99 in cand_a.final_vm_state.registers["r0"]
        assert cand_a.final_vm_state.omega["Hyperion"] > 0.0
        assert cand_b.final_vm_state is not None and cand_b.final_vm_state.epoch == 1
        assert len(cand_b.final_vm_state.registers["r0"]) == 0
        assert cand_c.final_vm_state is not None and cand_c.final_vm_state.epoch == 0
        assert len(cand_c.final_vm_state.registers["r0"]) == 0

        # Executing the selected winner applies COMMIT ONCE to live DB with identical omega
        live_st = vm.eval(cand_a.program)
        assert db.epoch == 1
        assert db.engine.get_document("docs", 99) is not None
        assert live_st.omega == pytest.approx(cand_a.final_vm_state.omega)


def test_astar_sql_pk_winner_and_greedy_deadend_write_isolation() -> None:
    """P0 regression: winning SQL PK INSERT commits cleanly on vm.eval(); Greedy dead-end does not leak."""
    with UQABackend() as db:
        db.create_sql_table("items", "CREATE TABLE items (id INTEGER PRIMARY KEY, val TEXT)")
        db.execute_sql("INSERT INTO items (id, val) VALUES ($1, $2)", [1, "init"])
        vm = LogitVM(db, type_context=db.build_type_context())

        win_grammar = FiniteStateGrammar(
            initial_state="q0",
            accepting_states=["q_acc"],
            transitions={
                "q0": [
                    Transition(
                        "ins",
                        "q1",
                        Instruction.write(WriteDelta(WriteOp.INSERT, "items", 2, {"val": "chosen"})),
                    )
                ],
                "q1": [Transition("com", "q_acc", Instruction.commit())],
            },
        )
        cand, _ = AStarCompiler(win_grammar, max_length=4).compile(
            lambda _s, trs, _h, _v: {t.fragment_id: 0.0 for t in trs}, vm=vm
        )
        # Before executing chosen program, live DB has NOT been mutated (avoids duplicate PK on eval!)
        assert db.epoch == 0
        assert db.execute_sql("SELECT id, val FROM items ORDER BY id") == [{"id": 1, "val": "init"}]

        vm.eval(cand.program)
        assert db.epoch == 1
        assert db.execute_sql("SELECT id, val FROM items ORDER BY id") == [
            {"id": 1, "val": "init"},
            {"id": 2, "val": "chosen"},
        ]

        # GreedyCompiler executing WRITE+COMMIT then hitting a dead-end MUST NOT leak to live DB
        deadend_grammar = FiniteStateGrammar(
            initial_state="q0",
            accepting_states=["q_acc"],
            transitions={
                "q0": [
                    Transition(
                        "ins_dead",
                        "q1",
                        Instruction.write(WriteDelta(WriteOp.INSERT, "items", 3, {"val": "dead"})),
                    )
                ],
                "q1": [Transition("com_dead", "q_dead", Instruction.commit())],
            },
        )
        g_cand, g_stats = GreedyCompiler(deadend_grammar, max_length=4).compile(
            lambda _s, trs, _h, _v: {t.fragment_id: 0.0 for t in trs}, vm=vm
        )
        assert g_stats.fell_back_to_noop
        assert g_cand.program == Program.noop_halt()
        assert db.epoch == 1
        assert db.execute_sql("SELECT id, val FROM items ORDER BY id") == [
            {"id": 1, "val": "init"},
            {"id": 2, "val": "chosen"},
        ]

