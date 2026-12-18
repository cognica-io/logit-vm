#
# Logit Virtual Machine
#
# Copyright (c) 2023-2026 Cognica, Inc.
#

"""Database backend protocol and UQA Engine (uqa) implementation (§3, §7.1–7.2)."""

from __future__ import annotations

import json
import math
import weakref
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import AbstractContextManager, contextmanager, nullcontext, suppress
from pathlib import Path
from typing import Any, Protocol

import numpy as np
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
    score_rank_key,
    semiring_sum,
)

_CATALOG = "__logit_vm_catalog_v1"


def _as_int(val: Any) -> int:
    if isinstance(val, int | float | str):
        return int(val)
    raise LVMExecutionError(f"Expected numeric id, got {val!r}")


def _as_float(val: Any) -> float:
    if isinstance(val, int | float | str):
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
        weight_field: str | None = None,
    ) -> LogitRelation[Any]: ...

    def apply_commit(self, deltas: Sequence[WriteDelta]) -> int: ...

    def apply_commit_batches(self, batches: Sequence[Sequence[WriteDelta]]) -> int: ...

    def speculative_overlay(
        self, staged_commits: Sequence[Sequence[WriteDelta]]
    ) -> AbstractContextManager[None]: ...

    def close(self) -> None: ...


class UQABackend:
    """Multimodal UQA Engine backend for Logit Virtual Machines.

    Integrates:
    - Document / FTS tables (`create_default_table`, BM25 -> count-constrained native LLR)
    - SQL tables with exact cosine or HNSW vector indexes (tracking EvaluatorKind!)
    - Property graphs via Cypher (`create_graph`, `run_cypher`)
    - Epoch-versioned statistics T_tau updated atomically on COMMIT (§7.1)
    """

    def __init__(self, path: str | Path | None = None) -> None:
        self._engine: uqa.Engine = uqa.Engine.open(path) if path is not None else uqa.Engine()
        self._stats = EpochStats(epoch=0)
        self._closed = False
        self._doc_tables: dict[str, frozenset[str]] = {}
        self._sql_tables: set[str] = set()
        self._vector_evaluators: dict[tuple[str, str], EvaluatorKind] = {}
        self._graphs: dict[str, set[str]] = {}
        # Cache of last raw vector scores per (table, field), tagged by query vector
        self._last_vector_scores: dict[tuple[str, str], tuple[tuple[float, ...], dict[int, float]]] = {}
        # Lightweight zero-extra-scan IDF statistics & witness vector store for DiagBundle / VERIFY_WITNESS
        self._term_df: dict[tuple[str, str], dict[str, int]] = {}
        self._term_df_counts: dict[str, int] = {}
        self._witness_vectors: dict[tuple[str, str, int], tuple[float, ...]] = {}
        # Explicit ACID transaction nesting depth (0 = autocommit, >0 = active BEGIN/SAVEPOINT)
        self._tx_depth: int = 0
        self._savepoint_seq: int = 0
        self._persistent = path is not None
        self._has_catalog = False
        if self._persistent:
            self._load_catalog()

    def _load_catalog(self) -> None:
        """Restore declarations UQA doesn't expose through information_schema."""
        tables = {
            t.removeprefix("public.") for t in self._engine.table_names() if t.startswith("public.")
        }
        if _CATALOG in tables:
            row = self.execute_sql(
                f"SELECT payload, epoch FROM {_CATALOG} WHERE entry = 'schema'"
            )[0]
            schema = json.loads(row["payload"])
            self._stats.epoch = int(row["epoch"])
            self._doc_tables = {t: frozenset(fs) for t, fs in schema["documents"].items()}
            self._sql_tables = set(schema["sql"])
            self._vector_evaluators = {
                (t, f): EvaluatorKind(kind) for t, f, kind in schema["vectors"]
            }
            self._graphs = {g: set(labels) for g, labels in schema["graphs"].items()}
            self._stats.relation_mean_fanouts.update(schema.get("fanouts", {}))
        elif tables or self._engine.list_graphs():
            # Legacy stores have no declared FTS field list. Keep witness lookup
            # and projection available without guessing fields from the first row.
            columns = self.execute_sql(
                "SELECT table_name FROM information_schema.columns WHERE table_schema = 'public'"
            )
            self._sql_tables = tables.intersection(r["table_name"] for r in columns)
            self._doc_tables = {t: frozenset() for t in tables - self._sql_tables}
            self._graphs = {g: set() for g in self._engine.list_graphs()}
        for table in self._doc_tables:
            self._stats.table_doc_counts[table] = self._engine.document_count(table)
        self._has_catalog = _CATALOG in tables

    def _save_schema(self) -> None:
        if not self._persistent:
            return
        if not self._has_catalog:
            self._engine.sql(
                f"CREATE TABLE {_CATALOG} (entry TEXT PRIMARY KEY, payload TEXT, epoch BIGINT)"
            )
        schema = {
            "documents": {t: sorted(fs) for t, fs in self._doc_tables.items()},
            "sql": sorted(self._sql_tables),
            "vectors": [(t, f, ev.value) for (t, f), ev in self._vector_evaluators.items()],
            "graphs": {g: sorted(labels) for g, labels in self._graphs.items()},
            "fanouts": self._stats.relation_mean_fanouts,
        }
        self._engine.sql(
            f"INSERT INTO {_CATALOG} (entry, payload, epoch) VALUES ('schema', $1, $2) "
            "ON CONFLICT (entry) DO UPDATE SET payload = EXCLUDED.payload, epoch = EXCLUDED.epoch",
            [json.dumps(schema), self.epoch],
        )
        self._has_catalog = True

    def _persist_next_epoch(self) -> None:
        if self._persistent and self._has_catalog:
            self._engine.sql(
                f"UPDATE {_CATALOG} SET epoch = $1 WHERE entry = 'schema'", [self.epoch + 1]
            )

    def _prepare_legacy_write(self) -> None:
        # Leave a legacy database unchanged on a read-only open. Create the
        # catalog before the first durable write, outside any overlay rollback.
        if self._persistent and not self._has_catalog and not self._tx_depth:
            self._save_schema()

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

    @property
    def in_speculative_overlay(self) -> bool:
        """Never share VM cache entries while the engine exposes an uncommitted view."""
        return self._tx_depth > 0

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
            text_fields={t: fields for t, fields in self._doc_tables.items() if fields},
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
        self._save_schema()

    def add_document(
        self,
        table: str,
        doc_id: int,
        document: Mapping[str, Any],
        *,
        vectors: Mapping[str, Sequence[float]] | None = None,
        advance_epoch: bool = False,
    ) -> None:
        self._prepare_legacy_write()
        embeddings = {f: tuple(map(float, v)) for f, v in (vectors or {}).items()}
        # The vector index supports kNN but not retrieval of a document's raw
        # embedding. Store the witness alongside the index in the same transaction.
        persist = self._persistent and self._has_catalog
        atomic = persist and (embeddings or advance_epoch)
        with self._engine_transaction() if atomic else nullcontext():
            if embeddings:
                self._engine.add_document_with_vectors(table, doc_id, document, embeddings)
                if persist:
                    self._engine.sql(
                        f"INSERT INTO {_CATALOG} (entry, payload) VALUES ($1, $2) "
                        "ON CONFLICT (entry) DO UPDATE SET payload = EXCLUDED.payload",
                        [json.dumps([table, int(doc_id)]), json.dumps(embeddings)],
                    )
            else:
                self._engine.add_document(table, doc_id, document)
            if advance_epoch:
                self._persist_next_epoch()
        for vfld, vec in embeddings.items():
            self._witness_vectors[(table, vfld, int(doc_id))] = vec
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
        """Materialize a pre-indexed witness embedding without LLM re-encoding."""
        key = (table, field, int(doc_id))
        if key not in self._witness_vectors and self._persistent and self._has_catalog:
            rows = self.execute_sql(
                f"SELECT payload FROM {_CATALOG} WHERE entry = $1", [json.dumps([table, int(doc_id)])]
            )
            if rows:
                for name, vec in json.loads(rows[0]["payload"]).items():
                    self._witness_vectors[(table, name, int(doc_id))] = tuple(vec)
        return self._witness_vectors.get(key)

    def _resolve_term_dfs(self, table: str, field: str, query: str, doc_count: int) -> dict[str, int]:
        """Return exact inverted-index df(t) per query term (0-scan when tracked, else posting count)."""
        if self._term_df_counts.get(table) == doc_count and (table, field) in self._term_df:
            return self._term_df[(table, field)]
        out: dict[str, int] = {}
        for term in set(tokenize_lexical_terms(query)):
            hits_t = self._engine.search(table, field, term, top_k=doc_count, scoring="bm25")
            out[term] = len(hits_t)
        return out

    def _witness_coverage(
        self, table: str, field: str, query: str, count: int, candidates: Sequence[int]
    ) -> Callable[[int], float | None]:
        """Look up only winning documents, using the query's original IDF statistics."""
        dfs = self._resolve_term_dfs(table, field, query, count)
        freqs = {term: dfs.get(term, 0) for term in tokenize_lexical_terms(query)}
        owner = weakref.ref(self)
        epoch = self.epoch
        speculative = self.in_speculative_overlay

        def coverage(did: int) -> float | None:
            db = owner()
            if db is None or db._closed or db.epoch != epoch or db.in_speculative_overlay != speculative:
                return None
            doc = db.get_witness_document(table, did)
            if doc is None or field not in doc:
                return None
            return compute_idf_coverage(query, str(doc[field]), freqs, count)

        if speculative:
            # Each speculative instruction may roll back its own overlay. Snapshot
            # candidate coverage now so no later branch can supply the witness.
            return {did: coverage(did) for did in candidates}.get
        return coverage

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
        self._save_schema()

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
        # Register physical evaluator as EPS_APPROX (enforcing §4.1 DIFFERENCE exact-support rule!)
        self._vector_evaluators[(table, field)] = EvaluatorKind.EPS_APPROX
        self._save_schema()

    def execute_sql(
        self, query: str, params: Sequence[Any] | None = None
    ) -> list[dict[str, Any]]:
        return list(self._engine.sql(query, params).rows)

    def create_graph(self, name: str, *, edge_labels: Sequence[str] = ()) -> None:
        self._engine.create_graph(name)
        self._graphs[name] = set(edge_labels)
        self._save_schema()

    def run_cypher(
        self, graph: str, query: str, params: Mapping[str, Any] | None = None
    ) -> list[dict[str, Any]]:
        return list(self._engine.run_cypher(graph, query, params).rows)

    def register_edge_label(self, graph: str, edge_label: str) -> None:
        self._graphs.setdefault(graph, set()).add(edge_label)
        self._save_schema()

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
        if not self.in_speculative_overlay:
            self._save_schema()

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
        if doc_ids is None:
            rows = self.execute_sql(
                f"SELECT {group_field} AS grp, COUNT(*) AS n FROM {table} GROUP BY {group_field}"
            )
            counts = {r["grp"]: int(r["n"]) for r in rows if r["grp"] is not None}
        else:
            for did in doc_ids:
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
        """Score candidate relation with epoch-calibrated count-constrained LLR (§4.2, §7.1).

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

        # Keep alternate witnesses available if projection or traversal changes the winner.
        support_hits = [(did, raw_scores[did]) for did in rel.weights if did in raw_scores]
        idf_cov = 0.0
        coverage = None
        if support_hits and full_count > 0:
            top_did = min(support_hits, key=score_rank_key)[0]
            coverage = self._witness_coverage(
                table, field, query, full_count, [did for did, _ in support_hits]
            )
            idf_cov = coverage(top_did) or 0.0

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
            witness_coverage=coverage,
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
        """Vector candidate seek returning Rel_bool(DocID) tagged EXACT or EPS_APPROX (§7.2)."""
        ev_kind = self._vector_evaluators.get((table, field), EvaluatorKind.EXACT)
        if k <= 0:
            raise ValueError("k must be positive")
        pool_k = (
            effective_filter_pool_k(k, estimated_selectivity)
            if (filter_sql is not None and estimated_selectivity is not None)
            else k
        )

        if table in self._sql_tables or filter_sql:
            id_field = "id" if table in self._sql_tables else "_doc_id"
            def filtered_scores(limit: int) -> dict[int, float]:
                where = f"knn_match({field}, $1, {limit})"
                if filter_sql:
                    where = f"{where} AND ({filter_sql})"
                sql = (
                    f"SELECT {id_field} AS did, _score FROM {table} WHERE {where} "
                    f"ORDER BY _score DESC, {id_field} ASC LIMIT {k}"
                )
                rows = self._engine.sql(sql, [uqa.vector(list(query_vector))]).rows
                return {_as_int(r["did"]): _as_float(r["_score"]) for r in rows}

            scores = filtered_scores(pool_k)
            # UQA applies the predicate after choosing a global kNN pool. For
            # an exact evaluator a poor estimate must not drop eligible rows.
            if filter_sql and len(scores) < k and ev_kind is EvaluatorKind.EXACT:
                total = (
                    int(self.execute_sql(f"SELECT COUNT(*) AS n FROM {table}")[0]["n"])
                    if table in self._sql_tables else self._engine.document_count(table)
                )
                if total > pool_k:
                    scores = filtered_scores(total)
        else:
            hits = self._engine.knn_search(table, field, list(query_vector), top_k=pool_k)
            scores = {int(r["doc_id"]): float(r["score"]) for r in hits[:k]}

        qvec_key = tuple(float(x) for x in query_vector)
        if table in self._sql_tables:
            # Always use the same cosine arithmetic for initial and later SQL
            # scoring. Mixing index and NumPy rounding can reverse near ties.
            self._last_vector_scores.pop((table, field), None)
        else:
            self._last_vector_scores[(table, field)] = (qvec_key, scores)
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
        """Tail-unit log-linear cosine LLR scorer over vector candidates (Jeong, 2026, §3.5)."""
        qvec_key = tuple(float(x) for x in query_vector)
        cached_entry = self._last_vector_scores.get((table, field))
        cached: dict[int, float] | None = (
            cached_entry[1]
            if (cached_entry is not None and cached_entry[0] == qvec_key)
            else None
        )
        if cached is None or not (rel.support() <= cached.keys()):
            # Re-score via vector lookup if candidate relation wasn't just produced by seek_vector
            if table in self._sql_tables:
                # A global kNN prefix need not contain any of the filtered IDs.
                # Fetch only the requested vectors, even for approximate indexes.
                ids = list(rel.weights)
                q = np.asarray(qvec_key, dtype=np.float64)
                q_norm = float(np.linalg.norm(q))
                cached = {}
                for start in range(0, len(ids), 256):
                    batch = ids[start : start + 256]
                    params = ", ".join(f"${i + 1}" for i in range(len(batch)))
                    rows = self.execute_sql(
                        f"SELECT id, {field} AS vec FROM {table} WHERE id IN ({params})", batch
                    )
                    for row in rows:
                        if row["vec"] is None:
                            continue
                        v = np.asarray(row["vec"], dtype=np.float64)
                        norm = q_norm * float(np.linalg.norm(v))
                        cached[_as_int(row["id"])] = float(q @ v) / norm if norm else 0.0
            else:
                k_req = max(self._engine.document_count(table), len(rel), 10)
                hits = self._engine.knn_search(table, field, list(query_vector), top_k=k_req)
                cached = {int(r["doc_id"]): float(r["score"]) for r in hits}
            self._last_vector_scores[(table, field)] = (qvec_key, cached)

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
        """Project DocID relation onto a document field via UQA lookup (§4.1, Max-Plus default)."""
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
        weight_field: str | None = None,
    ) -> LogitRelation[Any]:
        """Traverse directed edges, optionally using a signed logit from each edge."""
        if hops == 0:
            return frontier
        if weight_field is None:
            rows = self.run_cypher(
                graph, f"MATCH (a)-[:{edge_label}]->(b) RETURN a.name AS src, b.name AS dst"
            )
            edges = {(row["src"], row["dst"]): 0.0 for row in rows}
        else:
            rows = self.run_cypher(
                graph,
                f"MATCH (a)-[r:{edge_label}]->(b) "
                "RETURN a.name AS src, b.name AS dst, properties(r) AS props",
            )
            parallel: dict[tuple[Any, Any], list[float]] = {}
            for row in rows:
                weight = row["props"].get(weight_field)
                if type(weight) not in (int, float) or not math.isfinite(weight):
                    raise LVMExecutionError(
                        f"SCORE_GRAPH requires finite numeric {graph}.{edge_label}.{weight_field}"
                    )
                parallel.setdefault((row["src"], row["dst"]), []).append(float(weight))
            edges = {pair: semiring_sum(ws, mode) for pair, ws in parallel.items()}
        return relation_traverse(
            frontier,
            edges,
            hops=hops,
            mode=mode,
            edges_kind=RelationKind.BOOL if weight_field is None else RelationKind.EVIDENCE,
            edges_evaluator=EvaluatorKind.EXACT,
        )

    @contextmanager
    def _engine_transaction(self) -> Iterator[None]:
        """Open a top-level ACID BEGIN/COMMIT/ROLLBACK or nested SAVEPOINT on UQA."""
        if self._tx_depth == 0:
            self._engine.sql("BEGIN")
            self._tx_depth += 1
            committed = False
            try:
                yield
                self._engine.sql("COMMIT")
                committed = True
            except BaseException:
                if not committed:
                    with suppress(Exception):
                        self._engine.sql("ROLLBACK")
                raise
            finally:
                self._tx_depth -= 1
        else:
            self._savepoint_seq += 1
            sp = f"lvm_sp_{self._savepoint_seq}"
            self._engine.sql(f"SAVEPOINT {sp}")
            self._tx_depth += 1
            released = False
            try:
                yield
                self._engine.sql(f"RELEASE SAVEPOINT {sp}")
                released = True
            except BaseException:
                if not released:
                    with suppress(Exception):
                        self._engine.sql(f"ROLLBACK TO SAVEPOINT {sp}")
                        self._engine.sql(f"RELEASE SAVEPOINT {sp}")
                raise
            finally:
                self._tx_depth -= 1

    def _snapshot_caches(
        self,
    ) -> tuple[
        dict[str, int],
        dict[tuple[str, str], tuple[tuple[float, ...], dict[int, float]]],
        dict[tuple[str, str, int], tuple[float, ...]],
    ]:
        return (
            dict(self._term_df_counts),
            {k: (v[0], dict(v[1])) for k, v in self._last_vector_scores.items()},
            dict(self._witness_vectors),
        )

    def _restore_caches(
        self,
        snap: tuple[
            dict[str, int],
            dict[tuple[str, str], tuple[tuple[float, ...], dict[int, float]]],
            dict[tuple[str, str, int], tuple[float, ...]],
        ],
    ) -> None:
        self._term_df_counts, self._last_vector_scores, self._witness_vectors = snap

    @contextmanager
    def speculative_overlay(
        self, staged_commits: Sequence[Sequence[WriteDelta]]
    ) -> Iterator[None]:
        """Run reads or trial COMMITs on an isolated branch view, always rolling back on exit.

        Guarantees that speculative search branches (e.g., A* / Greedy compilation or direct
        `VMState.fork()` branches) see their own committed writes without ever mutating the
        live database, epoch counter, existing `db.stats` object references, or caches.
        """
        live_stats = self._stats
        saved_caches = self._snapshot_caches()
        if self._tx_depth == 0:
            self._engine.sql("BEGIN")
            self._tx_depth += 1
            try:
                self._stats = live_stats.copy()
                for batch in staged_commits:
                    if batch:
                        self.apply_commit(batch)
                yield
            finally:
                try:
                    self._engine.sql("ROLLBACK")
                finally:
                    self._tx_depth -= 1
                    self._stats = live_stats
                    self._restore_caches(saved_caches)
        else:
            self._savepoint_seq += 1
            sp = f"lvm_spec_{self._savepoint_seq}"
            self._engine.sql(f"SAVEPOINT {sp}")
            self._tx_depth += 1
            try:
                self._stats = live_stats.copy()
                for batch in staged_commits:
                    if batch:
                        self.apply_commit(batch)
                yield
            finally:
                try:
                    self._engine.sql(f"ROLLBACK TO SAVEPOINT {sp}")
                    self._engine.sql(f"RELEASE SAVEPOINT {sp}")
                finally:
                    self._tx_depth -= 1
                    self._stats = live_stats
                    self._restore_caches(saved_caches)

    def apply_commit(self, deltas: Sequence[WriteDelta]) -> int:
        """Atomically apply buffered WriteDeltas, advance epoch tau -> tau + 1, and invalidate T_tau (§7.1).

        All document-table and SQL-table mutations execute within a single ACID UQA transaction
        (or nested SAVEPOINT when inside an active transaction/overlay). Any error on any delta
        rolls back all prior mutations and leaves `epoch`, `EpochStats`, and caches unchanged.
        """
        if not deltas:
            return self._stats.epoch
        self._prepare_legacy_write()

        affected: list[str] = []
        mutated_doc_tables: set[str] = set()
        deleted_doc_keys: set[tuple[str, int]] = set()
        updated_doc_keys: set[tuple[str, int]] = set()

        try:
            with self._engine_transaction():
                for delta in deltas:
                    tbl = delta.table
                    affected.append(tbl)
                    if tbl in self._doc_tables:
                        try:
                            did = int(delta.record_id)
                        except (TypeError, ValueError) as exc:
                            raise LVMExecutionError(
                                f"COMMIT failed: document table {tbl!r} requires integer record_id, "
                                f"got {delta.record_id!r}"
                            ) from exc
                        mutated_doc_tables.add(tbl)
                        if delta.op is WriteOp.DELETE:
                            self._engine.delete_document(tbl, did)
                            deleted_doc_keys.add((tbl, did))
                            updated_doc_keys.discard((tbl, did))
                        elif delta.op in (WriteOp.INSERT, WriteOp.UPDATE, WriteOp.MERGE):
                            payload = dict(delta.payload)
                            existing_vecs: dict[str, list[float]] | None = None
                            existing = (
                                self._engine.get_document(tbl, did)
                                if delta.op in (WriteOp.UPDATE, WriteOp.MERGE)
                                else None
                            )
                            if delta.op is WriteOp.MERGE and existing is not None:
                                merged = {k: v for k, v in existing.items() if k != "xmin"}
                                merged.update(payload)
                                payload = merged
                                if (tbl, did) not in deleted_doc_keys and (tbl, did) not in updated_doc_keys:
                                    vecs = {
                                        vfld: list(vec)
                                        for t, vfld in self._vector_evaluators
                                        if t == tbl and (vec := self.get_witness_vector(t, vfld, did)) is not None
                                    }
                                    if vecs:
                                        existing_vecs = vecs
                            if existing is not None:
                                self._engine.delete_document(tbl, did)
                            if existing_vecs:
                                self._engine.add_document_with_vectors(tbl, did, payload, existing_vecs)
                            else:
                                self._engine.add_document(tbl, did, payload)
                                if delta.op in (WriteOp.INSERT, WriteOp.UPDATE):
                                    updated_doc_keys.add((tbl, did))
                                    deleted_doc_keys.discard((tbl, did))
                        else:
                            raise LVMExecutionError(
                                f"COMMIT failed: unsupported WriteOp {delta.op!r}"
                            )
                    elif tbl in self._sql_tables:
                        if delta.op is WriteOp.DELETE:
                            self._engine.sql(f"DELETE FROM {tbl} WHERE id = $1", [delta.record_id])
                        elif delta.op is WriteOp.INSERT:
                            cols = ["id", *delta.payload.keys()]
                            placeholders = ", ".join(f"${i + 1}" for i in range(len(cols)))
                            vals = [delta.record_id, *delta.payload.values()]
                            self._engine.sql(
                                f"INSERT INTO {tbl} ({', '.join(cols)}) VALUES ({placeholders})",
                                vals,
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
                            raise LVMExecutionError(
                                f"COMMIT failed: unsupported WriteOp {delta.op!r}"
                            )
                    else:
                        raise LVMExecutionError(f"COMMIT failed: unknown table {tbl!r}")
                if self._persistent and self._has_catalog:
                    vector_tables = {t for t, _ in self._vector_evaluators}
                    for table, doc_id in deleted_doc_keys | updated_doc_keys:
                        if table not in vector_tables:
                            continue
                        self._engine.sql(
                            f"DELETE FROM {_CATALOG} WHERE entry = $1", [json.dumps([table, doc_id])]
                        )
                    self._persist_next_epoch()
        except LVMExecutionError:
            raise
        except Exception as exc:
            raise LVMExecutionError(f"COMMIT failed: {exc}") from exc

        # Engine transaction committed cleanly — now update Python-side caches & stats atomically
        for tbl in mutated_doc_tables:
            self._term_df_counts.pop(tbl, None)
            self._stats.table_doc_counts[tbl] = self._engine.document_count(tbl)

        affected_set = set(affected)
        for key in [k for k in self._last_vector_scores if k[0] in affected_set]:
            del self._last_vector_scores[key]

        stale_witness = deleted_doc_keys | updated_doc_keys
        if stale_witness:
            for wkey in [wk for wk in self._witness_vectors if (wk[0], wk[2]) in stale_witness]:
                del self._witness_vectors[wkey]

        return self._stats.advance_epoch(affected)

    def apply_commit_batches(self, batches: Sequence[Sequence[WriteDelta]]) -> int:
        """Atomically apply multiple staged commit batches in one all-or-nothing transaction."""
        non_empty = [tuple(b) for b in batches if b]
        if not non_empty:
            return self._stats.epoch
        self._prepare_legacy_write()
        live_stats = self._stats
        saved_caches = self._snapshot_caches()
        scratch_stats = live_stats.copy()
        try:
            self._stats = scratch_stats
            with self._engine_transaction():
                for batch in non_empty:
                    self.apply_commit(batch)
        except BaseException:
            self._stats = live_stats
            self._restore_caches(saved_caches)
            raise
        live_stats.restore_from(scratch_stats)
        self._stats = live_stats
        return self._stats.epoch
