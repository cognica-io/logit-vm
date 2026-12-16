#
# Logit Virtual Machine
#
# Copyright (c) 2023-2026 Cognica, Inc.
#

"""Database backend protocol and UQA Engine (uqa) implementation (§3.1, §8, §9)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Protocol

import uqa

from logit_vm.calibration import (
    CountPrior,
    EpochStats,
    PopulationScope,
    compute_idf_coverage,
    effective_filter_pool_k,
    score_relation_llr,
    score_vector_tail_llr,
    tokenize_lexical_terms,
)
from logit_vm.isa import TypeContext, WriteDelta, WriteOp
from logit_vm.semiring import (
    EvaluatorKind,
    LogitRelation,
    LVMExecutionError,
    RelationKind,
    SemiringMode,
    relation_project,
    relation_traverse,
)


def _as_int(val: Any) -> int:
    if isinstance(val, (int, float, str)):
        return int(val)
    raise LVMExecutionError(f"Expected numeric id, got {val!r}")


def _as_float(val: Any) -> float:
    if isinstance(val, (int, float, str)):
        return float(val)
    raise LVMExecutionError(f"Expected numeric score, got {val!r}")


class DatabaseBackend(Protocol):
    """Abstract deterministic database evaluator backend for LogitVM."""

    @property
    def epoch(self) -> int: ...

    @property
    def stats(self) -> EpochStats: ...

    def seek_term(
        self, table: str, field: str, query: str, *, top_k: int = 500
    ) -> LogitRelation[int]: ...

    def score_text(
        self,
        rel: LogitRelation[int],
        table: str,
        field: str,
        query: str,
        *,
        expected_relevant: float = 1.0,
        kappa: float = 1.0,
        ceiling: float | None = None,
        count_prior: CountPrior | None = None,
        scope_size: int | None = None,
        is_unique_key: bool = False,
    ) -> LogitRelation[int]: ...

    def seek_vector(
        self,
        table: str,
        field: str,
        query_vector: Sequence[float],
        *,
        k: int = 10,
        filter_sql: str | None = None,
        estimated_selectivity: float | None = None,
    ) -> LogitRelation[int]: ...

    def score_vector(
        self,
        rel: LogitRelation[int],
        table: str,
        field: str,
        query_vector: Sequence[float],
        *,
        ceiling: float | None = None,
    ) -> LogitRelation[int]: ...

    def project_field(
        self,
        rel: LogitRelation[int],
        table: str,
        field: str,
        *,
        mode: SemiringMode = SemiringMode.MAX_PLUS,
    ) -> LogitRelation[Any]: ...

    def traverse_graph(
        self,
        frontier: LogitRelation[Any],
        graph: str,
        edge_label: str,
        *,
        hops: int = 1,
        mode: SemiringMode = SemiringMode.MAX_PLUS,
    ) -> LogitRelation[Any]: ...

    def apply_commit(self, deltas: Sequence[WriteDelta]) -> int: ...

    def close(self) -> None: ...


class UQABackend:
    """Multimodal UQA Engine backend for Logit Virtual Machines.

    Integrates:
    - Document / FTS tables (`create_default_table`, BM25 -> count-constrained native LLR)
    - SQL tables with exact cosine or HNSW vector indexes (tracking EvaluatorKind!)
    - Property graphs via Cypher (`create_graph`, `run_cypher`)
    - Epoch-versioned statistics T_tau updated atomically on COMMIT (§8.2)
    """

    def __init__(self, path: str | Path | None = None) -> None:
        self._engine: uqa.Engine = uqa.Engine.open(path) if path is not None else uqa.Engine()
        self._stats = EpochStats(epoch=0)
        self._closed = False
        self._doc_tables: dict[str, frozenset[str]] = {}
        self._sql_tables: set[str] = set()
        self._vector_evaluators: dict[tuple[str, str], EvaluatorKind] = {}
        self._graphs: dict[str, set[str]] = {}
        # Cache of last raw vector scores per (table, field) for immediate SCORE_VECTOR
        self._last_vector_scores: dict[tuple[str, str], dict[int, float]] = {}
        # Lightweight zero-extra-scan IDF statistics & witness vector store for DiagBundle / VERIFY_WITNESS
        self._term_df: dict[tuple[str, str], dict[str, int]] = {}
        self._term_df_counts: dict[str, int] = {}
        self._witness_vectors: dict[tuple[str, str, int], tuple[float, ...]] = {}

    def __enter__(self) -> UQABackend:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    @property
    def engine(self) -> uqa.Engine:
        return self._engine

    @property
    def epoch(self) -> int:
        return self._stats.epoch

    @property
    def stats(self) -> EpochStats:
        return self._stats

    def close(self) -> None:
        if not self._closed:
            self._engine.close()
            self._closed = True

    def build_type_context(self, *, allow_writes: bool = True) -> TypeContext:
        """Build a static TypeContext (Gamma) reflecting current UQA tables, indexes, and graphs."""
        tables = frozenset(self._doc_tables.keys()) | frozenset(self._sql_tables)
        vec_map: dict[str, dict[str, EvaluatorKind]] = {}
        for (tbl, fld), ev in self._vector_evaluators.items():
            vec_map.setdefault(tbl, {})[fld] = ev
        graph_map = {g: frozenset(labels) for g, labels in self._graphs.items()}
        return TypeContext(
            tables=tables,
            text_fields=dict(self._doc_tables),
            vector_fields=vec_map,
            graphs=graph_map,
            allow_writes=allow_writes,
        )

    # --- Schema & Ingestion helpers ---

    def create_document_table(
        self,
        name: str,
        fts_fields: Sequence[str],
        *,
        vector_fields: Mapping[str, int] | None = None,
    ) -> None:
        self._engine.create_default_table(name, list(fts_fields))
        self._doc_tables[name] = frozenset(fts_fields)
        self._stats.table_doc_counts[name] = 0
        if vector_fields:
            for fld, dims in vector_fields.items():
                self._engine.create_vector_field(name, fld, dims)
                self._vector_evaluators[(name, fld)] = EvaluatorKind.EXACT

    def add_document(
        self,
        table: str,
        doc_id: int,
        document: Mapping[str, Any],
        *,
        vectors: Mapping[str, Sequence[float]] | None = None,
        advance_epoch: bool = False,
    ) -> None:
        if vectors:
            self._engine.add_document_with_vectors(table, doc_id, document, vectors)
            for vfld, vec in vectors.items():
                self._witness_vectors[(table, vfld, int(doc_id))] = tuple(float(x) for x in vec)
        else:
            self._engine.add_document(table, doc_id, document)
        for fts_f in self._doc_tables.get(table, ()):
            if fts_f in document:
                df_map = self._term_df.setdefault((table, fts_f), {})
                for term in set(tokenize_lexical_terms(str(document[fts_f]))):
                    df_map[term] = df_map.get(term, 0) + 1
        self._term_df_counts[table] = self._term_df_counts.get(table, 0) + 1
        self._stats.table_doc_counts[table] = self._engine.document_count(table)
        if advance_epoch:
            self._stats.advance_epoch([table])

    def get_witness_document(self, table: str, doc_id: int) -> dict[str, Any] | None:
        """Materialize witness document payload for VERIFY_WITNESS."""
        if table in self._doc_tables:
            doc = self._engine.get_document(table, int(doc_id))
            return dict(doc) if doc is not None else None
        return None

    def get_witness_vector(self, table: str, field: str, doc_id: int) -> tuple[float, ...] | None:
        """Materialize pre-indexed witness embedding u_{d*} in O(1) without LLM re-encoding."""
        return self._witness_vectors.get((table, field, int(doc_id)))

    def _resolve_term_dfs(self, table: str, field: str, query: str, doc_count: int) -> dict[str, int]:
        """Return exact inverted-index df(t) per query term (0-scan when tracked, else posting count)."""
        if self._term_df_counts.get(table) == doc_count and (table, field) in self._term_df:
            return self._term_df[(table, field)]
        out: dict[str, int] = {}
        for term in set(tokenize_lexical_terms(query)):
            hits_t = self._engine.search(table, field, term, top_k=doc_count, scoring="bm25")
            out[term] = len(hits_t)
        return out

    def create_sql_table(
        self,
        name: str,
        ddl: str,
        *,
        vector_fields: Sequence[str] = (),
    ) -> None:
        self._engine.sql(ddl)
        self._sql_tables.add(name)
        for fld in vector_fields:
            self._vector_evaluators[(name, fld)] = EvaluatorKind.EXACT

    def create_hnsw_index(
        self,
        table: str,
        field: str,
        *,
        index_name: str | None = None,
        m: int = 16,
        ef_construction: int = 64,
        ef_search: int = 64,
        seed: int = 7,
    ) -> None:
        idx = index_name or f"{table}_{field}_hnsw"
        self._engine.sql(
            f"CREATE INDEX {idx} ON {table} USING hnsw ({field}) "
            f"WITH (m={m}, ef_construction={ef_construction}, ef_search={ef_search}, seed={seed})"
        )
        # Register physical evaluator as EPS_APPROX (enforcing Typing Constraint 4.3.1!)
        self._vector_evaluators[(table, field)] = EvaluatorKind.EPS_APPROX

    def execute_sql(
        self, query: str, params: Sequence[Any] | None = None
    ) -> list[dict[str, Any]]:
        return list(self._engine.sql(query, params).rows)

    def create_graph(self, name: str, *, edge_labels: Sequence[str] = ()) -> None:
        self._engine.create_graph(name)
        self._graphs[name] = set(edge_labels)

    def run_cypher(
        self, graph: str, query: str, params: Mapping[str, Any] | None = None
    ) -> list[dict[str, Any]]:
        return list(self._engine.run_cypher(graph, query, params).rows)

    def register_edge_label(self, graph: str, edge_label: str) -> None:
        self._graphs.setdefault(graph, set()).add(edge_label)

    # --- LVM VM Execution Primitives ---

    def seek_term(
        self, table: str, field: str, query: str, *, top_k: int = 500
    ) -> LogitRelation[int]:
        """Exact inverted-index term seek returning Rel_bool(DocID)."""
        hits = self._engine.search(table, field, query, top_k=top_k, scoring="bm25")
        return LogitRelation.boolean_embedding(
            (int(r["doc_id"]) for r in hits),
            evaluator=EvaluatorKind.EXACT,
        )

    def register_relation_fanout(self, relation_key: str, mean_fanout: float) -> None:
        """Record an epoch-maintained 1:N mean fanout d_bar_rel(T_tau) for CATALOG_FANOUT."""
        self._stats.relation_mean_fanouts[relation_key] = max(1e-4, float(mean_fanout))

    def compute_group_fanout(
        self,
        table: str,
        group_field: str,
        relation_key: str,
        *,
        doc_ids: Sequence[int] | None = None,
    ) -> float:
        """Compute and register exact mean group cardinality d_bar_rel(T_tau) from live UQA docs."""
        counts: dict[Any, int] = {}
        ids = (
            list(doc_ids)
            if doc_ids is not None
            else list(range(1, self._engine.document_count(table) + 1))
        )
        for did in ids:
            doc = self._engine.get_document(table, int(did))
            if doc is not None and group_field in doc and doc[group_field] is not None:
                val = doc[group_field]
                counts[val] = counts.get(val, 0) + 1
        mean_f = float(sum(counts.values()) / len(counts)) if counts else 1.0
        self.register_relation_fanout(relation_key, mean_f)
        return mean_f

    def score_text(
        self,
        rel: LogitRelation[int],
        table: str,
        field: str,
        query: str,
        *,
        expected_relevant: float = 1.0,
        kappa: float = 1.0,
        ceiling: float | None = None,
        count_prior: CountPrior | None = None,
        scope_size: int | None = None,
        is_unique_key: bool = False,
    ) -> LogitRelation[int]:
        """Score candidate relation with epoch-calibrated count-constrained LLR (§4.8, §8.2).

        When a typed `CountPrior` is supplied, resolves `R_q^+` dynamically against `EpochStats`
        (`T_tau`) and binds explicitly to `CORPUS` or `FILTERED_SCOPE` (`scope_size`), keeping
        population size structurally decoupled from retrieval `LIMIT k` (`top_k`).
        """
        full_count = self._engine.document_count(table)
        self._stats.table_doc_counts[table] = full_count

        if count_prior is not None:
            resolved_r, pop_n = count_prior.resolve(
                self._stats,
                table,
                scope_size=scope_size,
                is_unique_key=is_unique_key,
            )
            eff_kappa = count_prior.kappa
            eff_omega = count_prior.omega_col
            # If FILTERED_SCOPE, restrict BM25 scoring to the active filtered relation support
            # and solve count constraint over the exact filtered slice population N_scope!
            is_filtered_scope = count_prior.scope is PopulationScope.FILTERED_SCOPE
        else:
            pop_n = int(scope_size) if scope_size is not None else full_count
            resolved_r = float(expected_relevant)
            eff_kappa = float(kappa)
            eff_omega = 1.0
            is_filtered_scope = scope_size is not None and scope_size < full_count

        # Fetch BM25 scores over all matching documents when the table is non-empty
        if full_count > 0:
            hits = self._engine.search(table, field, query, top_k=full_count, scoring="bm25")
            if is_filtered_scope:
                rel_keys = set(rel.weights.keys())
                raw_scores = {
                    int(r["doc_id"]): float(r["score"])
                    for r in hits
                    if int(r["doc_id"]) in rel_keys
                }
            else:
                raw_scores = {int(r["doc_id"]): float(r["score"]) for r in hits}
        else:
            raw_scores = {}

        # Compute exact weighted IDF coverage of the winning witness d* for DiagBundle
        support_hits = [(did, raw_scores[did]) for did in rel.weights if did in raw_scores]
        idf_cov = 0.0
        if support_hits and full_count > 0:
            top_did = max(support_hits, key=lambda kv: (kv[1], -kv[0]))[0]
            witness_doc = self._engine.get_document(table, int(top_did))
            if witness_doc is not None and field in witness_doc:
                term_dfs = self._resolve_term_dfs(table, field, query, full_count)
                idf_cov = compute_idf_coverage(query, str(witness_doc[field]), term_dfs, full_count)

        ev_rel, cal = score_relation_llr(
            rel,
            raw_scores,
            corpus_size=pop_n,
            expected_relevant=resolved_r,
            kappa=eff_kappa,
            omega_col=eff_omega,
            ceiling=ceiling,
            epoch=self._stats.epoch,
            correlation_tag=f"text:{table}.{field}",
            idf_cov=idf_cov,
            exact_key_hit=0.0,
            is_unique_key=is_unique_key,
        )
        self._stats.query_calibrations[(table, f"{field}:{query}")] = cal
        return ev_rel

    def seek_vector(
        self,
        table: str,
        field: str,
        query_vector: Sequence[float],
        *,
        k: int = 10,
        filter_sql: str | None = None,
        estimated_selectivity: float | None = None,
    ) -> LogitRelation[int]:
        """Vector candidate seek returning Rel_bool(DocID) tagged EXACT or EPS_APPROX (§9.1)."""
        ev_kind = self._vector_evaluators.get((table, field), EvaluatorKind.EXACT)
        pool_k = (
            effective_filter_pool_k(k, estimated_selectivity)
            if (filter_sql is not None and estimated_selectivity is not None)
            else k
        )

        if table in self._sql_tables:
            where = f"knn_match({field}, $1, {pool_k})"
            if filter_sql:
                where = f"{where} AND ({filter_sql})"
            sql = f"SELECT id, _score FROM {table} WHERE {where} ORDER BY _score DESC, id ASC LIMIT {k}"
            rows = self._engine.sql(sql, [uqa.vector(list(query_vector))]).rows
            scores = {_as_int(r["id"]): _as_float(r["_score"]) for r in rows}
        else:
            hits = self._engine.knn_search(table, field, list(query_vector), top_k=pool_k)
            scores = {int(r["doc_id"]): float(r["score"]) for r in hits[:k]}

        self._last_vector_scores[(table, field)] = scores
        return LogitRelation.boolean_embedding(scores.keys(), evaluator=ev_kind)

    def score_vector(
        self,
        rel: LogitRelation[int],
        table: str,
        field: str,
        query_vector: Sequence[float],
        *,
        ceiling: float | None = None,
    ) -> LogitRelation[int]:
        """Tail-unit log-linear cosine LLR scorer over vector candidates (§4.8)."""
        cached = self._last_vector_scores.get((table, field))
        if cached is None or not (rel.support() <= cached.keys()):
            # Re-score via vector lookup if candidate relation wasn't just produced by seek_vector
            if table in self._sql_tables:
                k_req = max(len(rel), 100)
                rows = self._engine.sql(
                    f"SELECT id, _score FROM {table} WHERE knn_match({field}, $1, {k_req}) "
                    "ORDER BY _score DESC, id ASC",
                    [uqa.vector(list(query_vector))],
                ).rows
                cached = {_as_int(r["id"]): _as_float(r["_score"]) for r in rows}
            else:
                k_req = max(self._engine.document_count(table), len(rel), 10)
                hits = self._engine.knn_search(table, field, list(query_vector), top_k=k_req)
                cached = {int(r["doc_id"]): float(r["score"]) for r in hits}
            self._last_vector_scores[(table, field)] = cached

        return score_vector_tail_llr(
            rel,
            cached,
            ceiling=ceiling,
            correlation_tag=f"vector:{table}.{field}",
        )

    def project_field(
        self,
        rel: LogitRelation[int],
        table: str,
        field: str,
        *,
        mode: SemiringMode = SemiringMode.MAX_PLUS,
    ) -> LogitRelation[Any]:
        """Project DocID relation onto a document field via UQA lookup (§4.6, Max-Plus default)."""
        mapping: dict[int, Any] = {}
        for doc_id in rel.weights:
            if table in self._doc_tables:
                doc = self._engine.get_document(table, int(doc_id))
                if doc is None or field not in doc:
                    raise LVMExecutionError(f"Document {doc_id} missing field {field!r} in {table!r}")
                mapping[doc_id] = doc[field]
            elif table in self._sql_tables:
                rows = self._engine.sql(
                    f"SELECT {field} AS val FROM {table} WHERE id = $1", [int(doc_id)]
                ).rows
                if not rows:
                    raise LVMExecutionError(f"Row id={doc_id} not found in SQL table {table!r}")
                mapping[doc_id] = rows[0]["val"]
            else:
                raise LVMExecutionError(f"Unknown table {table!r} in PROJECT")

        return relation_project(rel, lambda did: mapping[did], mode=mode)

    def traverse_graph(
        self,
        frontier: LogitRelation[Any],
        graph: str,
        edge_label: str,
        *,
        hops: int = 1,
        mode: SemiringMode = SemiringMode.MAX_PLUS,
    ) -> LogitRelation[Any]:
        """Traverse directed property-graph edges via UQA Cypher under Max-Plus (§4.7)."""
        res = self._engine.run_cypher(
            graph,
            f"MATCH (a)-[:{edge_label}]->(b) RETURN a.name AS src, b.name AS dst",
        )
        edges: dict[tuple[Any, Any], float] = {
            (row["src"], row["dst"]): 0.0 for row in res.rows
        }
        return relation_traverse(
            frontier,
            edges,
            hops=hops,
            mode=mode,
            edges_kind=RelationKind.BOOL,
            edges_evaluator=EvaluatorKind.EXACT,
        )

    def apply_commit(self, deltas: Sequence[WriteDelta]) -> int:
        """Atomically apply buffered WriteDeltas, advance epoch tau -> tau + 1, and invalidate T_tau (§8.2)."""
        if not deltas:
            return self._stats.epoch

        affected: list[str] = []
        for delta in deltas:
            tbl = delta.table
            affected.append(tbl)
            if tbl in self._doc_tables:
                did = int(delta.record_id)
                if delta.op is WriteOp.DELETE:
                    self._engine.delete_document(tbl, did)
                elif delta.op in (WriteOp.INSERT, WriteOp.UPDATE, WriteOp.MERGE):
                    payload = dict(delta.payload)
                    if delta.op is WriteOp.MERGE:
                        existing = self._engine.get_document(tbl, did)
                        if existing is not None:
                            merged = dict(existing)
                            merged.update(payload)
                            payload = merged
                    if delta.op in (WriteOp.UPDATE, WriteOp.MERGE) and self._engine.get_document(tbl, did) is not None:
                        self._engine.delete_document(tbl, did)
                    self._engine.add_document(tbl, did, payload)
                # Invalidate cached incremental DF counts on mutation so exact DF is recomputed
                self._term_df_counts.pop(tbl, None)
                self._stats.table_doc_counts[tbl] = self._engine.document_count(tbl)
            elif tbl in self._sql_tables:
                if delta.op is WriteOp.DELETE:
                    self._engine.sql(f"DELETE FROM {tbl} WHERE id = $1", [delta.record_id])
                elif delta.op is WriteOp.INSERT:
                    cols = ["id", *delta.payload.keys()]
                    placeholders = ", ".join(f"${i + 1}" for i in range(len(cols)))
                    vals = [delta.record_id, *delta.payload.values()]
                    self._engine.sql(
                        f"INSERT INTO {tbl} ({', '.join(cols)}) VALUES ({placeholders})", vals
                    )
                elif delta.op in (WriteOp.UPDATE, WriteOp.MERGE):
                    if not delta.payload:
                        continue
                    assigns = ", ".join(
                        f"{col} = ${i + 1}" for i, col in enumerate(delta.payload.keys())
                    )
                    vals = [*delta.payload.values(), delta.record_id]
                    self._engine.sql(
                        f"UPDATE {tbl} SET {assigns} WHERE id = ${len(vals)}", vals
                    )
            else:
                raise LVMExecutionError(f"COMMIT failed: unknown table {tbl!r}")

        return self._stats.advance_epoch(affected)
