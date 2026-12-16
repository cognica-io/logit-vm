#
# Logit Virtual Machine
#
# Copyright (c) 2023-2026 Cognica, Inc.
#

"""A graph answer's witness must be a document supporting its winning path."""

import math

import pytest

from logit_vm import (
    DiagBundle,
    LogitRelation,
    LogitVM,
    Program,
    RelationKind,
    SemiringMode,
    UQABackend,
    WriteDelta,
    WriteOp,
    compute_idf_coverage,
    relation_filter,
    relation_project,
    relation_traverse,
    score_vector_tail_llr,
)
from logit_vm import Instruction as I


def _run(edges, *steps):
    with UQABackend() as db:
        db.create_document_table("docs", ["body"])
        for did, company, body in [
            (1, "A", "alpine glacier"),
            (2, "B", "alpine"),
            (3, "C", "other record"),
            (4, "D", "another document"),
        ]:
            db.add_document("docs", did, {"company": company, "body": body})
        db.create_graph("kg", edge_labels=["LINK"])
        for src, dst, weight in edges:
            db.run_cypher(
                "kg",
                f"CREATE (a:N {{name:'{src}'}})-[:LINK {{llr: {weight}}}]->(b:N {{name:'{dst}'}})",
            )
        vm = LogitVM(db, type_context=db.build_type_context())
        program = Program.from_instructions(
            [
                I.load_symbol("q", "alpine glacier"),
                I.seek_term("hits", "q", table="docs", field="body"),
                I.score_text("docs", "hits", "q", table="docs", field="body"),
                I.verify_witness("before", "docs"),
                I.project("companies", "docs", table="docs", field="company"),
                *steps,
                I.verify_witness("after", "answer"),
                I.halt(),
            ]
        )
        return vm.eval(program).registers


@pytest.mark.parametrize(
    ("step", "gain"),
    [
        (I.traverse("answer", "companies", graph="kg", edge_label="LINK"), 0.0),
        (
            I.score_graph("answer", "companies", graph="kg", edge_label="LINK", weight_field="llr"),
            2.0,
        ),
    ],
)
def test_disconnected_text_winner_cannot_verify_graph_answer(step, gain):
    r = _run([("B", "Y", 2.0)], step)
    assert r["before"].witness_id == 1
    assert r["answer"].weights == {"Y": pytest.approx(r["docs"].get(2) + gain)}
    assert r["answer"].e_null == r["docs"].e_null
    assert r["after"].witness_id == 2
    coverage = compute_idf_coverage("alpine glacier", "alpine", {"alpine": 2, "glacier": 1}, 4)
    assert r["answer"].diag.idf_cov == pytest.approx(coverage)
    assert r["answer"].diag.margin_12 == 0.0
    assert r["answer"].reliability == r["answer"].diag.max_p_cond < r["docs"].reliability
    assert r["after"].pi_ans < 0.5 < r["before"].pi_ans


def test_weighted_second_hop_selects_the_winning_document_at_a_shared_destination():
    edge = {"graph": "kg", "edge_label": "LINK", "weight_field": "llr"}
    r = _run(
        [("A", "X", 0.0), ("B", "Y", 0.0), ("X", "Z", -1.0), ("Y", "Z", 3.0)],
        I.score_graph("middle", "companies", **edge),
        I.verify_witness("first_hop", "middle"),
        I.score_graph("answer", "middle", **edge),
        I.score_graph("both", "companies", hops=2, **edge),
        I.verify_witness("two_hops", "both"),
    )
    assert r["first_hop"].witness_id == 1
    assert r["answer"].weights == r["both"].weights == {"Z": pytest.approx(r["docs"].get(2) + 3.0)}
    assert r["after"].witness_id == r["two_hops"].witness_id == 2


def test_ceiling_tie_selects_a_different_source_and_mask_keeps_original_id():
    r = _run(
        [("A", "Z", 2.0), ("B", "X", 1.0)],
        I.score_graph("uncapped", "companies", graph="kg", edge_label="LINK", weight_field="llr"),
        I.score_graph("answer", "uncapped", ceiling=0.5),
    )
    assert r["uncapped"].diag.top_witness_id == 1
    assert r["answer"].top_k(1) == [("X", 0.5)]
    assert r["after"].witness_id == 2
    assert relation_filter(r["answer"], lambda key: key == "Z").diag.top_witness_id == 1


def test_mixed_source_lse_preserves_path_sum_but_has_no_single_witness():
    r = _run(
        [("A", "Y", 1.0), ("B", "Y", 2.0)],
        I.score_graph(
            "answer",
            "companies",
            graph="kg",
            edge_label="LINK",
            weight_field="llr",
            mode=SemiringMode.DISJOINT_LSE,
        ),
    )
    expected = math.log(math.exp(r["docs"].get(1) + 1.0) + math.exp(r["docs"].get(2) + 2.0))
    assert r["answer"].get("Y") == pytest.approx(expected)
    assert r["answer"].reliability == 0.0
    assert r["after"].witness_id is None and r["after"].pi_ans == 0.0


def test_single_source_lse_keeps_the_document_through_a_diamond():
    start = LogitRelation.from_evidence(
        {1: 0.5}, diag=DiagBundle(top_witness_id=1, exact_key_hit=1.0)
    )
    nodes = relation_project(start, lambda _: "A")
    result = relation_traverse(
        nodes,
        {("A", "B"): 0.0, ("A", "C"): 0.0, ("B", "Y"): 0.0, ("C", "Y"): 0.0},
        hops=2,
        mode=SemiringMode.DISJOINT_LSE,
    )
    assert result.get("Y") == pytest.approx(0.5 + math.log(2))
    assert result.diag == start.diag


def test_unrecoverable_witness_does_not_pass_as_an_exact_key_or_undiagnosed_relation():
    source = LogitRelation.from_evidence(
        {1: 1.0, 2: 0.5}, diag=DiagBundle(top_witness_id=1, exact_key_hit=1.0)
    )
    # Even if a destination has the old document's numeric ID it isn't evidence for this path.
    result = relation_traverse(source, {(2, 1): 0.0})
    assert result.weights == {1: 0.5}
    assert result.diag.exact_key_hit == 0.0 and result.reliability == 0.0
    with UQABackend() as db:
        vm = LogitVM(db)
        state = vm.initial_state({"out": result})
        vm.step(state, I.verify_witness("check", "out"))
        assert state.registers["check"].pi_ans == 0.0
        assert state.registers["check"].witness_id is None


def test_vector_witness_uses_the_selected_candidates_statistics():
    source = score_vector_tail_llr(LogitRelation.boolean_embedding([1, 2]), {1: 0.9, 2: 0.1})
    result = relation_traverse(
        source, {(1, 3): -5.0, (2, 3): 1.0}, edges_kind=RelationKind.EVIDENCE
    )
    assert result.diag.top_witness_id == 2
    assert result.diag.vec_abs_z < 0.0 < source.diag.vec_abs_z
    assert result.diag.margin_12 == 0.0


def test_alternate_witness_never_reads_a_different_epoch_or_speculative_branch():
    with UQABackend() as db:
        db.create_document_table("docs", ["body"])
        for i, text in enumerate(["alpine glacier", "alpine", "other"], 1):
            db.add_document("docs", i, {"body": text})
        hits = db.seek_term("docs", "body", "alpine glacier")
        original = db.score_text(hits, "docs", "body", "alpine glacier")
        with db.speculative_overlay([[WriteDelta(WriteOp.INSERT, "docs", 4, {"body": "other"})]]):
            trial = db.score_text(hits, "docs", "body", "alpine glacier")
        db.apply_commit([WriteDelta(WriteOp.UPDATE, "docs", 2, {"body": "alpine glacier"})])
        stale = relation_traverse(original, {(2, 3): 0.0})
        assert stale.diag.top_witness_id is None and stale.reliability == 0.0
        saved = relation_traverse(trial, {(2, 3): 0.0})
        assert saved.diag.top_witness_id == 2 and 0.0 < saved.diag.idf_cov < 1.0
