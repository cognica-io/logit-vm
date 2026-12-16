#
# Logit Virtual Machine
#
# Copyright (c) 2023-2026 Cognica, Inc.
#

"""UQA probes. The SQL, document tables, and disk store here are disposable."""

import pytest
import uqa

from logit_vm import LVMExecutionError, UQABackend, WriteDelta, WriteOp


def test_fanout_includes_sparse_document_ids():
    with UQABackend() as db:
        db.create_document_table("docs", ["body"])
        for doc_id in (101, 105):
            db.add_document("docs", doc_id, {"body": "red", "group_name": "shared"})
        explicit = db.compute_group_fanout("docs", "group_name", "g", doc_ids=[101, 105])
        assert explicit == 2.0
        assert db.compute_group_fanout("docs", "group_name", "g") == explicit


def test_document_vector_filter_enforced_before_final_limit():
    with UQABackend() as db:
        db.create_document_table("docs", ["body"], vector_fields={"vec": 3})
        db.add_document("docs", 101, {"body": "red", "cat": 1}, vectors={"vec": [1.0, 0.0, 0.0]})
        db.add_document("docs", 105, {"body": "blue", "cat": 2}, vectors={"vec": [0.0, 1.0, 0.0]})
        q = [1.0, 0.0, 0.0]
        assert db.seek_vector("docs", "vec", q, k=1, filter_sql="cat = 2").support() == {105}
        assert not db.seek_vector("docs", "vec", q, k=2, filter_sql="cat = 3").support()


@pytest.fixture
def vector_store():
    with UQABackend() as db:
        db.create_sql_table(
            "items",
            "CREATE TABLE items (id INTEGER PRIMARY KEY, cat INTEGER, emb VECTOR(3))",
            vector_fields=["emb"],
        )
        for i in range(120):
            db.execute_sql(
                "INSERT INTO items (id, cat, emb) VALUES ($1, $2, $3)",
                [i, int(i >= 110), uqa.vector([1.0, i / 120.0, 0.0])],
            )
        yield db


def test_filtered_vector_scores_survive_interleaved_seek(vector_store):
    db = vector_store
    q = [1.0, 0.0, 0.0]
    rel = db.seek_vector("items", "emb", q, k=2, filter_sql="cat = 1", estimated_selectivity=0.02)
    first = db.score_vector(rel, "items", "emb", q)
    assert first.support() == {110, 111}
    assert db.seek_vector("items", "emb", q, k=2, filter_sql="cat = 1").support() == {110, 111}
    db.seek_vector("items", "emb", [0.0, 1.0, 0.0], k=2)
    again = db.score_vector(rel, "items", "emb", q)
    assert again.weights == pytest.approx(first.weights)


def test_sql_near_tie_preserves_diagnostics_after_interleaved_seek():
    with UQABackend() as db:
        db.create_sql_table(
            "items",
            "CREATE TABLE items (id INTEGER PRIMARY KEY, emb VECTOR(3))",
            vector_fields=["emb"],
        )
        q = [0.5, 0.2, 0.4]
        for i, v in enumerate([q, [0.5, 0.2001, 0.4]]):
            db.execute_sql("INSERT INTO items VALUES ($1, $2)", [i, uqa.vector(v)])
        rel = db.seek_vector("items", "emb", q, k=2)
        first = db.score_vector(rel, "items", "emb", q)
        db.seek_vector("items", "emb", [0.0, 1.0, 0.0], k=2)
        assert db.score_vector(rel, "items", "emb", q) == first


def test_reopened_store_witness_visible_to_backend(tmp_path):
    path = tmp_path / "store"
    with UQABackend(path) as db:
        db.create_document_table("docs", ["body"])
        db.apply_commit([WriteDelta(WriteOp.INSERT, "docs", 100, {"body": "quantum"})])
    with UQABackend(path) as db:
        assert db.engine.get_document("docs", 100)["body"] == "quantum"
        assert db.seek_term("docs", "body", "quantum").support() == {100}
        actual = db.get_witness_document("docs", 100)
        assert actual is not None and actual["body"] == "quantum"
        assert "docs" in db.build_type_context().tables


def test_reopen_preserves_epoch_types_and_transactional_vector_witnesses(tmp_path):
    path = tmp_path / "store"
    with UQABackend(path) as db:
        db.create_document_table("docs", ["body"], vector_fields={"emb": 3})
        db.add_document(
            "docs", 101, {"body": "red"}, vectors={"emb": [1.0, 0.0, 0.0]}, advance_epoch=True
        )
        db.create_graph("kg", edge_labels=["LINK"])
        db.register_relation_fanout("group", 2.5)
        db.create_sql_table(
            "items",
            "CREATE TABLE items (id INTEGER PRIMARY KEY, emb VECTOR(3))",
            vector_fields=["emb"],
        )
        db.create_hnsw_index("items", "emb")
        schema = db.build_type_context()
    with UQABackend(path) as db:
        assert db.build_type_context() == schema
        assert db.stats.table_doc_counts == {"docs": 1}
        assert db.stats.relation_mean_fanouts["group"] == 2.5
        assert db.epoch == 1
        delete = WriteDelta(WriteOp.DELETE, "docs", 101)
        with db.speculative_overlay([[delete]]):
            assert db.in_speculative_overlay and db.epoch == 2
            assert db.get_witness_vector("docs", "emb", 101) is None
        with pytest.raises(LVMExecutionError):
            db.apply_commit_batches([[delete], [WriteDelta(WriteOp.DELETE, "missing", 101)]])
        assert not db.in_speculative_overlay and db.epoch == 1
    with UQABackend(path) as db:
        assert db.epoch == 1
        db.apply_commit([WriteDelta(WriteOp.MERGE, "docs", 101, {"cat": 2})])
    with UQABackend(path) as db:
        assert db.epoch == 2
        assert db.get_witness_vector("docs", "emb", 101) == (1.0, 0.0, 0.0)
        assert db.seek_vector("docs", "emb", [1.0, 0.0, 0.0], filter_sql="cat=2").support() == {101}
        db.apply_commit([delete])
    with UQABackend(path) as db:
        assert db.epoch == 3 and db.get_witness_vector("docs", "emb", 101) is None


def test_legacy_store_can_read_witness_and_upgrade_on_first_write(tmp_path):
    path = tmp_path / "store"
    engine = uqa.Engine.open(path)
    engine.create_default_table("docs", ["body"])
    engine.add_document("docs", 101, {"body": "red"})
    engine.close()
    with UQABackend(path) as db:
        assert db.get_witness_document("docs", 101)["body"] == "red"
        assert db.engine.table_names() == ["public.docs"]
        db.apply_commit([WriteDelta(WriteOp.INSERT, "docs", 102, {"body": "blue"})])
    with UQABackend(path) as db:
        assert db.epoch == 1
        assert db.seek_term("docs", "body", "blue").support() == {102}
