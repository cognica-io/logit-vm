#
# Logit Virtual Machine
#
# Copyright (c) 2023-2026 Cognica, Inc.
#

"""Behavioral regression tests for the typed VM and search compilers."""

import math

import pytest

from logit_vm import (
    AStarCompiler,
    EpisodePhase,
    EvaluatorKind,
    FiniteStateGrammar,
    GreedyCompiler,
    LogitRelation,
    LogitVM,
    LVMExecutionError,
    LVMTypeError,
    OpCode,
    Program,
    RegisterClass,
    RegisterType,
    RelationKind,
    SemiringMode,
    SimpleTokenizer,
    Transition,
    TypeChecker,
    TypeContext,
    UQABackend,
    WriteDelta,
    WriteOp,
    log_softmax_masked,
)
from logit_vm import (
    Instruction as I,
)


def _write(body, doc_id=1):
    return I.write(WriteDelta(WriteOp.INSERT, "docs", doc_id, {"body": body}))


def _query(*tail):
    return Program.from_instructions(
        [
            I.load_symbol("q", "hyperion"),
            I.seek_term("r", "q", table="docs", field="body"),
            I.calibrate_bool("e", "r", gamma=3.0),
            *tail,
            I.halt(),
        ]
    )


def _trie_vm(db):
    db.create_document_table("docs", ["body"])
    db.add_document("docs", 1, {"body": "hyperion"})
    return LogitVM(
        db,
        tokenizer=SimpleTokenizer(["New", " York"]),
        surface_forms=lambda _: ("New York",),
        type_context=db.build_type_context(),
    )


def test_speculative_cache_cannot_leak_into_real_commit():
    with UQABackend() as db:
        db.create_document_table("docs", ["body"])
        vm = LogitVM(db, type_context=db.build_type_context())
        read = _query(I.accum("e"))
        branch = vm.initial_state().fork()
        vm.step(branch, _write("hyperion"))
        vm.step(branch, I.commit())
        with vm.execution_scope(branch):
            speculative, _ = vm.eval_cached("hyperion", read)
            assert speculative.omega == {1: 3.0}
        assert db.epoch == 0 and db.engine.document_count("docs") == 0
        vm.eval(Program.from_instructions([_write("other", 2), I.commit(), I.halt()]))
        assert db.epoch == 1
        direct = vm.eval(read)
        cached, _ = vm.eval_cached("hyperion", read)
        assert cached.omega == direct.omega == {}


def test_fork_preserves_independent_trie_cursors():
    with UQABackend() as db:
        vm = _trie_vm(db)
        parent = vm.eval(_query(I.accum_trie("e")))
        child = parent.fork()
        child.episode.observe_token(0, slot_triggered=True)
        assert child.episode.phase is EpisodePhase.ACTIVE
        assert parent.episode.phase is EpisodePhase.ARMED


def test_cached_trie_starts_at_root_for_each_lookup():
    with UQABackend() as db:
        vm = _trie_vm(db)
        program = _query(I.accum_trie("e"))
        one, _ = vm.eval_cached("name", program)
        one.episode_trie.observe_token(0, slot_triggered=True)
        two, _ = vm.eval_cached("name", program)
        assert two.episode_trie.sparse_omega_at_step(slot_triggered=True) == {0: 3.0}


def test_speculative_commit_persists_the_validated_payload():
    with UQABackend() as db:
        db.create_document_table("docs", ["body"])
        vm = LogitVM(db, type_context=db.build_type_context())
        data = {"body": "hyperion"}
        branch = vm.initial_state().fork()
        vm.step(branch, I.write(WriteDelta(WriteOp.INSERT, "docs", 1, data)))
        vm.step(branch, I.commit())
        with vm.execution_scope(branch):
            assert db.get_witness_document("docs", 1)["body"] == "hyperion"
        data["body"] = "next request"
        vm.commit_speculative(branch)
        assert db.get_witness_document("docs", 1)["body"] == "hyperion"


def test_astar_accepts_solution_at_expansion_limit():
    grammar = FiniteStateGrammar(
        initial_state="start",
        accepting_states=["done"],
        transitions={"start": [Transition("load", "done", I.load_symbol("q", "x"))]},
    )
    winner, stats = AStarCompiler(grammar, max_expansions=1).compile(lambda *_: {"load": 0.0})
    assert winner.fragment_ids == ("load",)
    assert not stats.fell_back_to_noop


@pytest.mark.parametrize("compiler", [AStarCompiler, GreedyCompiler])
def test_implicit_halt_is_present_in_final_state(compiler):
    grammar = FiniteStateGrammar(
        initial_state="start",
        accepting_states=["done"],
        transitions={"start": [Transition("load", "done", I.load_symbol("q", "x"))]},
    )
    with UQABackend() as db:
        vm = LogitVM(db)
        winner, _ = compiler(grammar).compile(lambda *_: {"load": 0.0}, vm=vm)
        assert winner.program.instructions[-1].opcode is OpCode.HALT
        assert winner.final_vm_state.halted == vm.eval(winner.program).halted


def test_nan_score_is_rejected_even_when_not_first():
    with pytest.raises(ValueError):
        log_softmax_masked({"a": 1.0, "b": float("nan")}, ["a", "b"])


def test_count_prior_is_not_a_witness_verdict():
    with UQABackend() as db:
        vm = _trie_vm(db)
        bad = _query(I.set_count_prior("prior"), I.accum_trie("e", verify_reg="prior"))
        with pytest.raises(LVMTypeError):
            vm.eval(bad)
        with pytest.raises(LVMTypeError):
            TypeChecker.verify(bad, vm.type_context)


def test_a_verified_graph_score_instruction_must_be_executable():
    with UQABackend() as db:
        vm = _trie_vm(db)
        program = _query(
            I(OpCode.SCORE_GRAPH, dst="out", srcs=("r",)),
            I.score_graph("graded", "e"),
            I.accum("out"),
        )
        typed = TypeChecker.verify(program, vm.type_context)
        assert typed["out"].reg_class is RegisterClass.EV_REL
        result = vm.eval(program)
        assert result.omega == {1: 1.0}
        assert result.registers["graded"] == result.registers["e"]


def test_graph_scores_signed_paths_and_parallel_edges():
    with UQABackend() as db:
        db.create_graph("kg", edge_labels=["LINK"])
        for src, dst, w in [
            ("A", "B", 2.0),
            ("A", "B", 1.0),
            ("A", "C", -0.5),
            ("B", "D", -0.25),
            ("C", "D", 1.0),
            ("C", "E", -1.0),
        ]:
            db.run_cypher(
                "kg", f"CREATE (a:N {{name:'{src}'}})-[:LINK {{llr: {w}}}]->(b:N {{name:'{dst}'}})"
            )
        gamma = TypeContext(
            graphs=db.build_type_context().graphs,
            initial_registers={
                "nodes": RegisterType(RegisterClass.BOOL_REL, EvaluatorKind.EPS_APPROX)
            },
        )
        vm = LogitVM(db, type_context=gamma)
        init = vm.initial_state(
            {"nodes": LogitRelation.boolean_embedding(["A"], evaluator=EvaluatorKind.EPS_APPROX)}
        )
        edge = {"graph": "kg", "edge_label": "LINK"}
        program = Program.from_instructions(
            [
                I.score_graph("weighted", "nodes", **edge, hops=2, weight_field="llr"),
                I.score_graph("capped", "weighted", ceiling=1.0),
                I.score_graph(
                    "sum", "nodes", **edge, weight_field="llr", mode=SemiringMode.DISJOINT_LSE
                ),
                I.score_graph("reach", "nodes", **edge, hops=2, gamma=3.0),
                I.score_graph("start", "nodes", **edge, hops=0, weight_field="llr", gamma=2.0),
                I.score_graph("propagated", "start", **edge, weight_field="llr"),
                I.score_graph("empty", "weighted", **edge, weight_field="llr"),
                I.halt(),
            ]
        )
        assert TypeChecker.verify(program, gamma)["weighted"] == RegisterType(
            RegisterClass.EV_REL, EvaluatorKind.EPS_APPROX
        )
        result = vm.eval(program, initial_state=init).registers
        assert result["weighted"].kind is RelationKind.EVIDENCE
        assert result["weighted"].evaluator is EvaluatorKind.EPS_APPROX
        assert result["weighted"].weights == {"D": 1.75, "E": -1.5}
        assert result["capped"].weights == {"D": 1.0, "E": -1.5}
        assert result["sum"].get("B") == pytest.approx(math.log(math.exp(2) + math.exp(1)))
        assert result["reach"].weights == {"D": 3.0, "E": 3.0}
        assert result["start"].weights == {"A": 2.0}
        assert result["propagated"].weights == {"B": 4.0, "C": 1.5}
        assert not result["empty"].weights
        with pytest.raises(LVMExecutionError, match="llr_missing"):
            vm.step(init, I.score_graph("out", "nodes", **edge, weight_field="llr_missing"))


def test_invalid_graph_scores_are_rejected_before_execution():
    with UQABackend() as db:
        db.create_graph("kg", edge_labels=["LINK"])
        vm = _trie_vm(db)
        for inst in [
            I.score_graph("out", "q"),
            I.score_graph("out", "r", graph="kg"),
            I.score_graph("out", "r", edge_label="LINK"),
            I.score_graph("out", "r", graph="kg", edge_label="UNKNOWN"),
            I.score_graph("out", "r", graph="kg", edge_label="LINK", hops=-1),
            I.score_graph("out", "r", weight_field="llr"),
            I.score_graph("out", "r", gamma=0.0),
            I.score_graph("out", "r", ceiling=math.nan),
            I(OpCode.SCORE_GRAPH, dst="out", srcs=("r", "e")),
        ]:
            with pytest.raises(LVMTypeError):
                TypeChecker.verify(_query(inst), vm.type_context)


def test_mixed_read_write_cannot_cache_pre_commit_evidence_as_current():
    with UQABackend() as db:
        vm = _trie_vm(db)
        program = _query(
            I.accum_trie("e"),
            I.write(WriteDelta(WriteOp.DELETE, "docs", 1)),
            I.commit(),
        )
        try:
            vm.eval_cached("name", program)
        except LVMTypeError:
            # Rejecting a mutating program from this cache is also a valid design.
            return
        assert db.get_witness_document("docs", 1) is None
        second, _ = vm.eval_cached("name", program)
        assert second.episode_trie.sparse_omega_at_step(slot_triggered=True) == {}


def test_score_graph_ceiling_clamps_e_null():
    with UQABackend() as db:
        db.create_graph("kg", edge_labels=["LINK"])
        db.run_cypher("kg", "CREATE (a:N {name:'A'})-[:LINK {llr: 5.0}]->(b:N {name:'B'})")
        gamma = TypeContext(
            graphs=db.build_type_context().graphs,
            initial_registers={"nodes": RegisterType(RegisterClass.EV_REL, EvaluatorKind.EXACT)},
        )
        vm = LogitVM(db, type_context=gamma)
        init = vm.initial_state({"nodes": LogitRelation.from_evidence({"A": 2.0}, e_null=1.5)})
        program = Program.from_instructions(
            [
                I.score_graph("out", "nodes", graph="kg", edge_label="LINK", weight_field="llr", ceiling=1.0),
                I.halt(),
            ]
        )
        out = vm.eval(program, initial_state=init).registers["out"]
        assert out.weights == {"B": 1.0}
        assert out.e_null == 1.0
