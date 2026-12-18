#
# Logit Virtual Machine
#
# Copyright (c) 2023-2026 Cognica, Inc.
#

"""Typed LVM instruction set architecture, static TypeChecker, and transaction deltas (§3, §5.1, §7.1)."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Literal

from logit_vm.semiring import (
    EvaluatorKind,
    LVMTypeError,
    SemiringMode,
    combine_evaluator_kinds,
)


class OpCode(str, Enum):
    """Typed LVM virtual machine instruction opcodes (§3)."""

    NOOP = "NOOP"
    LOAD_SYMBOL = "LOAD_SYMBOL"
    SEEK_TERM = "SEEK_TERM"
    SEEK_VECTOR = "SEEK_VECTOR"
    FILTER = "FILTER"
    UNION = "UNION"
    INTERSECT = "INTERSECT"
    DIFFERENCE = "DIFFERENCE"
    JOIN = "JOIN"
    PROJECT = "PROJECT"
    TRAVERSE = "TRAVERSE"
    CALIBRATE_BOOL = "CALIBRATE_BOOL"
    SET_COUNT_PRIOR = "SET_COUNT_PRIOR"
    SCORE_TEXT = "SCORE_TEXT"
    SCORE_VECTOR = "SCORE_VECTOR"
    SCORE_GRAPH = "SCORE_GRAPH"
    POOL_EVIDENCE = "POOL_EVIDENCE"
    VERIFY_WITNESS = "VERIFY_WITNESS"
    ACCUM = "ACCUM"
    ACCUM_TRIE = "ACCUM_TRIE"
    WRITE = "WRITE"
    COMMIT = "COMMIT"
    HALT = "HALT"


class RegisterClass(str, Enum):
    """Typed VM register spaces (§3)."""

    BOOL_REL = "bool_rel"
    EV_REL = "ev_rel"
    SYMBOL = "symbol"
    LOGIT = "logit"
    BUFFER = "buffer"


class WriteOp(str, Enum):
    """Typed durable memory write operation (§7.1)."""

    INSERT = "insert"
    UPDATE = "update"
    MERGE = "merge"
    DELETE = "delete"


@dataclass(frozen=True)
class WriteDelta:
    """Typed memory write delta Delta = (op, table, record_id, payload, evidence, timestamp) (§7.1)."""

    op: WriteOp
    table: str
    record_id: int | str
    payload: Mapping[str, Any] = field(default_factory=dict)
    evidence: float = 0.0
    timestamp: float = 0.0

    def __post_init__(self) -> None:
        if not math.isfinite(self.evidence):
            raise LVMTypeError(f"WriteDelta.evidence must be finite, got {self.evidence!r}")


@dataclass(frozen=True)
class Instruction:
    """Single typed LVM instruction with deterministic cost >= 0."""

    opcode: OpCode
    dst: str | None = None
    srcs: tuple[str, ...] = ()
    params: Mapping[str, Any] = field(default_factory=dict)
    cost: float = 0.0

    def __post_init__(self) -> None:
        if self.cost < 0.0 or not math.isfinite(self.cost):
            raise ValueError(f"Instruction cost must be finite and >= 0, got {self.cost!r}")
        object.__setattr__(self, "params", dict(self.params))

    # --- Convenience constructors ---

    @classmethod
    def noop(cls) -> Instruction:
        return cls(OpCode.NOOP, cost=0.0)

    @classmethod
    def halt(cls) -> Instruction:
        return cls(OpCode.HALT, cost=0.0)

    @classmethod
    def load_symbol(cls, dst: str, value: Any, *, cost: float = 0.0) -> Instruction:
        return cls(OpCode.LOAD_SYMBOL, dst=dst, params={"value": value}, cost=cost)

    @classmethod
    def seek_term(
        cls,
        dst: str,
        term_reg: str,
        *,
        table: str,
        field: str,
        top_k: int = 500,
        cost: float = 1.0,
    ) -> Instruction:
        return cls(
            OpCode.SEEK_TERM,
            dst=dst,
            srcs=(term_reg,),
            params={"table": table, "field": field, "top_k": top_k},
            cost=cost,
        )

    @classmethod
    def seek_vector(
        cls,
        dst: str,
        vector_reg: str,
        *,
        table: str,
        field: str,
        k: int = 10,
        filter_sql: str | None = None,
        estimated_selectivity: float | None = None,
        cost: float = 1.0,
    ) -> Instruction:
        return cls(
            OpCode.SEEK_VECTOR,
            dst=dst,
            srcs=(vector_reg,),
            params={
                "table": table,
                "field": field,
                "k": k,
                "filter_sql": filter_sql,
                "estimated_selectivity": estimated_selectivity,
            },
            cost=cost,
        )

    @classmethod
    def filter_rel(
        cls, dst: str, src: str, *, predicate_name: str, cost: float = 0.5
    ) -> Instruction:
        return cls(
            OpCode.FILTER,
            dst=dst,
            srcs=(src,),
            params={"predicate": predicate_name},
            cost=cost,
        )

    @classmethod
    def union(
        cls,
        dst: str,
        left: str,
        right: str,
        *,
        mode: SemiringMode = SemiringMode.MAX_PLUS,
        cost: float = 0.5,
    ) -> Instruction:
        return cls(
            OpCode.UNION,
            dst=dst,
            srcs=(left, right),
            params={"mode": mode},
            cost=cost,
        )

    @classmethod
    def intersect(cls, dst: str, left: str, right: str, *, cost: float = 0.5) -> Instruction:
        return cls(OpCode.INTERSECT, dst=dst, srcs=(left, right), cost=cost)

    @classmethod
    def difference(
        cls,
        dst: str,
        left: str,
        right: str,
        *,
        allow_approximate_subtrahend: bool = False,
        cost: float = 0.5,
    ) -> Instruction:
        return cls(
            OpCode.DIFFERENCE,
            dst=dst,
            srcs=(left, right),
            params={"allow_approximate_subtrahend": allow_approximate_subtrahend},
            cost=cost,
        )

    @classmethod
    def join(
        cls,
        dst: str,
        left: str,
        right: str,
        *,
        predicate_name: str,
        cost: float = 1.0,
    ) -> Instruction:
        return cls(
            OpCode.JOIN,
            dst=dst,
            srcs=(left, right),
            params={"predicate": predicate_name},
            cost=cost,
        )

    @classmethod
    def project(
        cls,
        dst: str,
        src: str,
        *,
        table: str | None = None,
        field: str | None = None,
        projection_name: str | None = None,
        mode: SemiringMode = SemiringMode.MAX_PLUS,
        cost: float = 0.5,
    ) -> Instruction:
        return cls(
            OpCode.PROJECT,
            dst=dst,
            srcs=(src,),
            params={
                "table": table,
                "field": field,
                "projection": projection_name,
                "mode": mode,
            },
            cost=cost,
        )

    @classmethod
    def traverse(
        cls,
        dst: str,
        frontier_reg: str,
        *,
        graph: str,
        edge_label: str,
        hops: int = 1,
        mode: SemiringMode = SemiringMode.MAX_PLUS,
        cost: float = 1.0,
    ) -> Instruction:
        return cls(
            OpCode.TRAVERSE,
            dst=dst,
            srcs=(frontier_reg,),
            params={"graph": graph, "edge_label": edge_label, "hops": hops, "mode": mode},
            cost=cost,
        )

    @classmethod
    def calibrate_bool(cls, dst: str, src: str, *, gamma: float, cost: float = 0.1) -> Instruction:
        return cls(OpCode.CALIBRATE_BOOL, dst=dst, srcs=(src,), params={"gamma": gamma}, cost=cost)

    @classmethod
    def set_count_prior(
        cls,
        dst: str,
        *,
        r_q_plus: float = 1.0,
        kappa: float = 2.5,
        omega_col: float = 1.0,
        schema_pinned: bool = False,
        count_prior: Any = None,
        cost: float = 0.05,
    ) -> Instruction:
        """Pre-execution typed count prior instruction SET_COUNT_PRIOR -> R_logit.

        Accepts either explicit `(r_q_plus, kappa, omega_col, schema_pinned)` or a typed
        `CountPrior` enum (`AUTO`, `EXACT`, `RATE`, `COLLECTION_CAL`, `CATALOG_FANOUT`,
        `BUCKET`, `PREVALENCE_BUCKET`) resolved dynamically against epoch stats `T_tau`.
        """
        if count_prior is not None:
            return cls(
                OpCode.SET_COUNT_PRIOR,
                dst=dst,
                params={
                    "count_prior": count_prior,
                    "r_q_plus": float(count_prior.r_q_plus),
                    "kappa": float(count_prior.kappa),
                    "omega_col": float(count_prior.omega_col),
                    "schema_pinned": bool(count_prior.schema_pinned),
                },
                cost=cost,
            )
        return cls(
            OpCode.SET_COUNT_PRIOR,
            dst=dst,
            params={
                "r_q_plus": float(r_q_plus),
                "kappa": float(kappa),
                "omega_col": float(omega_col),
                "schema_pinned": bool(schema_pinned),
            },
            cost=cost,
        )

    @classmethod
    def score_text(
        cls,
        dst: str,
        rel_reg: str,
        term_reg: str,
        *,
        table: str,
        field: str,
        expected_relevant: float = 1.0,
        kappa: float = 1.0,
        ceiling: float | None = None,
        count_prior_reg: str | None = None,
        scope_size: int | None = None,
        is_unique_key: bool = False,
        cost: float = 1.0,
    ) -> Instruction:
        srcs: tuple[str, ...] = (
            (rel_reg, term_reg, count_prior_reg)
            if count_prior_reg is not None
            else (rel_reg, term_reg)
        )
        return cls(
            OpCode.SCORE_TEXT,
            dst=dst,
            srcs=srcs,
            params={
                "table": table,
                "field": field,
                "expected_relevant": expected_relevant,
                "kappa": kappa,
                "ceiling": ceiling,
                "count_prior_reg": count_prior_reg,
                "scope_size": scope_size,
                "is_unique_key": is_unique_key,
            },
            cost=cost,
        )

    @classmethod
    def score_vector(
        cls,
        dst: str,
        rel_reg: str,
        vector_reg: str,
        *,
        table: str,
        field: str,
        ceiling: float | None = None,
        cost: float = 1.0,
    ) -> Instruction:
        return cls(
            OpCode.SCORE_VECTOR,
            dst=dst,
            srcs=(rel_reg, vector_reg),
            params={"table": table, "field": field, "ceiling": ceiling},
            cost=cost,
        )

    @classmethod
    def score_graph(
        cls,
        dst: str,
        rel_reg: str,
        *,
        graph: str | None = None,
        edge_label: str | None = None,
        weight_field: str | None = None,
        hops: int = 1,
        mode: SemiringMode = SemiringMode.MAX_PLUS,
        gamma: float = 1.0,
        ceiling: float | None = None,
        cost: float = 1.0,
    ) -> Instruction:
        """Score reachable nodes or extend a frontier over directed, optionally weighted edges.

        Without edge weights, promote Boolean reachability once by gamma and retain
        existing evidence. A weight_field supplies signed additive edge logits.
        """
        return cls(
            OpCode.SCORE_GRAPH,
            dst=dst,
            srcs=(rel_reg,),
            params={
                "graph": graph,
                "edge_label": edge_label,
                "weight_field": weight_field,
                "hops": hops,
                "mode": mode,
                "gamma": gamma,
                "ceiling": ceiling,
            },
            cost=cost,
        )

    def validate_graph_score(self) -> None:
        """Check the same operands during static verification and unchecked VM steps."""
        if not self.dst or len(self.srcs) != 1:
            raise LVMTypeError("SCORE_GRAPH requires one source relation and a destination")
        graph, label = self.params.get("graph"), self.params.get("edge_label")
        weight = self.params.get("weight_field")
        hops = self.params.get("hops", 1)
        mode = self.params.get("mode", SemiringMode.MAX_PLUS)
        if type(hops) is not int or hops < 0 or not isinstance(mode, SemiringMode):
            raise LVMTypeError("SCORE_GRAPH requires nonnegative integer hops and a SemiringMode")
        if graph is None:
            if label is not None or weight is not None or hops != 1 or mode is not SemiringMode.MAX_PLUS:
                raise LVMTypeError("SCORE_GRAPH traversal options require graph and edge_label")
        elif not isinstance(graph, str) or not graph or not isinstance(label, str) or not label.isidentifier():
            raise LVMTypeError("SCORE_GRAPH requires a graph name and an edge_label identifier")
        if weight is not None and (not isinstance(weight, str) or not weight):
            raise LVMTypeError("SCORE_GRAPH weight_field must name an edge property")
        gain, cap = self.params.get("gamma", 1.0), self.params.get("ceiling")
        if type(gain) not in (int, float) or not math.isfinite(gain) or gain <= 0:
            raise LVMTypeError("SCORE_GRAPH gamma must be finite and positive")
        if cap is not None and (type(cap) not in (int, float) or not math.isfinite(cap)):
            raise LVMTypeError("SCORE_GRAPH ceiling must be finite")

    @classmethod
    def pool_evidence(
        cls,
        dst: str,
        srcs: Sequence[str],
        *,
        correlation: float = 0.0,
        cost: float = 0.5,
    ) -> Instruction:
        return cls(
            OpCode.POOL_EVIDENCE,
            dst=dst,
            srcs=tuple(srcs),
            params={"correlation": correlation},
            cost=cost,
        )

    @classmethod
    def accum(
        cls,
        src: str,
        *,
        projection_name: str = "canonical",
        max_magnitude: float | None = None,
        cost: float = 0.5,
    ) -> Instruction:
        return cls(
            OpCode.ACCUM,
            srcs=(src,),
            params={"projection": projection_name, "max_magnitude": max_magnitude},
            cost=cost,
        )

    @classmethod
    def verify_witness(
        cls,
        dst: str,
        rel_reg: str,
        *,
        query_reg: str | None = None,
        verifier_name: str = "default",
        table: str | None = None,
        omega_col: float = 1.0,
        cost: float = 0.1,
    ) -> Instruction:
        """Post-seek Chain-of-Instruction witness verifier VERIFY_WITNESS -> R_logit(pi_ans)."""
        srcs: tuple[str, ...] = (rel_reg, query_reg) if query_reg is not None else (rel_reg,)
        return cls(
            OpCode.VERIFY_WITNESS,
            dst=dst,
            srcs=srcs,
            params={
                "verifier": verifier_name,
                "table": table,
                "omega_col": float(omega_col),
            },
            cost=cost,
        )

    @classmethod
    def accum_trie(
        cls,
        src: str,
        *,
        verify_reg: str | None = None,
        max_boost: float | None = None,
        cost: float = 0.5,
    ) -> Instruction:
        srcs: tuple[str, ...] = (src, verify_reg) if verify_reg is not None else (src,)
        return cls(
            OpCode.ACCUM_TRIE,
            srcs=srcs,
            params={"max_boost": max_boost, "verify_reg": verify_reg},
            cost=cost,
        )

    @classmethod
    def write(cls, delta: WriteDelta, *, cost: float = 1.0) -> Instruction:
        return cls(OpCode.WRITE, params={"delta": delta}, cost=cost)

    @classmethod
    def commit(cls, *, cost: float = 2.0) -> Instruction:
        return cls(OpCode.COMMIT, cost=cost)


@dataclass(frozen=True)
class Program:
    """Finite well-typed sequence of LVM instructions P = (a_0, ..., a_{n-1})."""

    instructions: tuple[Instruction, ...]

    @classmethod
    def from_instructions(cls, instructions: Sequence[Instruction]) -> Program:
        return cls(tuple(instructions))

    @classmethod
    def noop_halt(cls) -> Program:
        """Distinguished well-typed fallback program `NOOP HALT` (§5.1)."""
        return cls((Instruction.noop(), Instruction.halt()))

    @property
    def total_cost(self) -> float:
        return sum(inst.cost for inst in self.instructions)

    def __len__(self) -> int:
        return len(self.instructions)

    def compose(self, other: Program) -> Program:
        """Sequential composition P; Q stripping any trailing HALT from P (Proposition 6.1.1(3))."""
        left = self.instructions
        if left and left[-1].opcode is OpCode.HALT:
            left = left[:-1]
        return Program(left + other.instructions)


# ---------------------------------------------------------------------------
# Static Typing Context (Gamma) & Pre-Execution TypeChecker (§5.1, Prop. 6.1.1)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RegisterType:
    """Static register type. LOGIT inputs must specify their payload via logit_kind."""

    reg_class: RegisterClass
    evaluator: EvaluatorKind = EvaluatorKind.EXACT
    logit_kind: Literal["count_prior", "verdict"] | None = None


@dataclass(frozen=True)
class TypeContext:
    """Typing context Gamma governing schema, evaluator exactness, and permissions (§5.1)."""

    tables: frozenset[str] = frozenset()
    text_fields: Mapping[str, frozenset[str]] = field(default_factory=dict)
    vector_fields: Mapping[str, Mapping[str, EvaluatorKind]] = field(default_factory=dict)
    graphs: Mapping[str, frozenset[str]] = field(default_factory=dict)
    allow_writes: bool = True
    initial_registers: Mapping[str, RegisterType] = field(default_factory=dict)


class TypeChecker:
    """Static verifier enforcing Proposition 6.1.1, Typing Rule 2.2.1, and §4.1 exact-support DIFFERENCE."""

    @staticmethod
    def verify(program: Program, gamma: TypeContext) -> dict[str, RegisterType]:
        """Type-check `program` under `gamma`; raises LVMTypeError on any violation."""
        env: dict[str, RegisterType] = dict(gamma.initial_registers)

        def require_reg(name: str, inst: Instruction) -> RegisterType:
            if name not in env:
                raise LVMTypeError(f"{inst.opcode.value}: undefined source register {name!r}")
            return env[name]

        for idx, inst in enumerate(program.instructions):
            op = inst.opcode

            if op in (OpCode.NOOP, OpCode.HALT):
                continue

            if op is OpCode.LOAD_SYMBOL:
                if not inst.dst:
                    raise LVMTypeError(f"Step {idx}: LOAD_SYMBOL requires destination register")
                env[inst.dst] = RegisterType(RegisterClass.SYMBOL, EvaluatorKind.EXACT)

            elif op is OpCode.SEEK_TERM:
                if not inst.dst or len(inst.srcs) != 1:
                    raise LVMTypeError(f"Step {idx}: SEEK_TERM requires 1 source and 1 dst")
                src_t = require_reg(inst.srcs[0], inst)
                if src_t.reg_class is not RegisterClass.SYMBOL:
                    raise LVMTypeError(f"Step {idx}: SEEK_TERM expects SYMBOL reg, got {src_t}")
                table = str(inst.params.get("table", ""))
                fld = str(inst.params.get("field", ""))
                if gamma.tables and table not in gamma.tables:
                    raise LVMTypeError(f"Step {idx}: unknown table {table!r}")
                if table in gamma.text_fields and fld not in gamma.text_fields[table]:
                    raise LVMTypeError(f"Step {idx}: unknown text field {table}.{fld}")
                env[inst.dst] = RegisterType(RegisterClass.BOOL_REL, EvaluatorKind.EXACT)

            elif op is OpCode.SEEK_VECTOR:
                if not inst.dst or len(inst.srcs) != 1:
                    raise LVMTypeError(f"Step {idx}: SEEK_VECTOR requires 1 source and 1 dst")
                require_reg(inst.srcs[0], inst)
                table = str(inst.params.get("table", ""))
                fld = str(inst.params.get("field", ""))
                if gamma.tables and table not in gamma.tables:
                    raise LVMTypeError(f"Step {idx}: unknown table {table!r}")
                ev_kind = EvaluatorKind.EXACT
                if table in gamma.vector_fields:
                    if fld not in gamma.vector_fields[table]:
                        raise LVMTypeError(f"Step {idx}: unknown vector field {table}.{fld}")
                    ev_kind = gamma.vector_fields[table][fld]
                env[inst.dst] = RegisterType(RegisterClass.BOOL_REL, ev_kind)

            elif op is OpCode.FILTER:
                if not inst.dst or len(inst.srcs) != 1:
                    raise LVMTypeError(f"Step {idx}: FILTER requires 1 source and 1 dst")
                src_t = require_reg(inst.srcs[0], inst)
                if src_t.reg_class not in (RegisterClass.BOOL_REL, RegisterClass.EV_REL):
                    raise LVMTypeError(f"Step {idx}: FILTER requires relation reg, got {src_t}")
                env[inst.dst] = src_t

            elif op is OpCode.UNION:
                if not inst.dst or len(inst.srcs) != 2:
                    raise LVMTypeError(f"Step {idx}: UNION requires 2 sources and 1 dst")
                t1 = require_reg(inst.srcs[0], inst)
                t2 = require_reg(inst.srcs[1], inst)
                if t1.reg_class is not t2.reg_class or t1.reg_class not in (
                    RegisterClass.BOOL_REL,
                    RegisterClass.EV_REL,
                ):
                    raise LVMTypeError(f"Step {idx}: UNION kind mismatch ({t1} vs {t2})")
                mode = inst.params.get("mode", SemiringMode.MAX_PLUS)
                if t1.reg_class is RegisterClass.BOOL_REL and mode is SemiringMode.DISJOINT_LSE:
                    raise LVMTypeError(f"Step {idx}: DISJOINT_LSE forbidden on BOOL_REL")
                env[inst.dst] = RegisterType(
                    t1.reg_class, combine_evaluator_kinds(t1.evaluator, t2.evaluator)
                )

            elif op in (OpCode.INTERSECT, OpCode.JOIN):
                if not inst.dst or len(inst.srcs) != 2:
                    raise LVMTypeError(f"Step {idx}: {op.value} requires 2 sources and 1 dst")
                t1 = require_reg(inst.srcs[0], inst)
                t2 = require_reg(inst.srcs[1], inst)
                if t1.reg_class not in (RegisterClass.BOOL_REL, RegisterClass.EV_REL) or (
                    t2.reg_class not in (RegisterClass.BOOL_REL, RegisterClass.EV_REL)
                ):
                    raise LVMTypeError(f"Step {idx}: {op.value} requires relation registers")
                out_cls = (
                    RegisterClass.EV_REL
                    if (t1.reg_class is RegisterClass.EV_REL or t2.reg_class is RegisterClass.EV_REL)
                    else RegisterClass.BOOL_REL
                )
                env[inst.dst] = RegisterType(
                    out_cls, combine_evaluator_kinds(t1.evaluator, t2.evaluator)
                )

            elif op is OpCode.DIFFERENCE:
                if not inst.dst or len(inst.srcs) != 2:
                    raise LVMTypeError(f"Step {idx}: DIFFERENCE requires 2 sources and 1 dst")
                t1 = require_reg(inst.srcs[0], inst)
                t2 = require_reg(inst.srcs[1], inst)
                if t1.reg_class not in (RegisterClass.BOOL_REL, RegisterClass.EV_REL) or (
                    t2.reg_class not in (RegisterClass.BOOL_REL, RegisterClass.EV_REL)
                ):
                    raise LVMTypeError(f"Step {idx}: DIFFERENCE requires relation registers")
                allow_approx = bool(inst.params.get("allow_approximate_subtrahend", False))
                if t2.evaluator is EvaluatorKind.EPS_APPROX and not allow_approx:
                    raise LVMTypeError(
                        f"Step {idx}: §4.1 exact-support constraint violated — DIFFERENCE subtrahend "
                        f"{inst.srcs[1]!r} is EPS_APPROX"
                    )
                env[inst.dst] = RegisterType(
                    t1.reg_class, combine_evaluator_kinds(t1.evaluator, t2.evaluator)
                )

            elif op is OpCode.PROJECT:
                if not inst.dst or len(inst.srcs) != 1:
                    raise LVMTypeError(f"Step {idx}: PROJECT requires 1 source and 1 dst")
                src_t = require_reg(inst.srcs[0], inst)
                if src_t.reg_class not in (RegisterClass.BOOL_REL, RegisterClass.EV_REL):
                    raise LVMTypeError(f"Step {idx}: PROJECT requires relation reg, got {src_t}")
                mode = inst.params.get("mode", SemiringMode.MAX_PLUS)
                if src_t.reg_class is RegisterClass.BOOL_REL and mode is SemiringMode.DISJOINT_LSE:
                    raise LVMTypeError(f"Step {idx}: DISJOINT_LSE PROJECT forbidden on BOOL_REL")
                env[inst.dst] = src_t

            elif op in (OpCode.TRAVERSE, OpCode.SCORE_GRAPH):
                if op is OpCode.SCORE_GRAPH:
                    inst.validate_graph_score()
                if not inst.dst or len(inst.srcs) != 1:
                    raise LVMTypeError(f"Step {idx}: {op.value} requires 1 source and 1 dst")
                src_t = require_reg(inst.srcs[0], inst)
                if src_t.reg_class not in (RegisterClass.BOOL_REL, RegisterClass.EV_REL):
                    raise LVMTypeError(f"Step {idx}: {op.value} requires relation reg, got {src_t}")
                graph = inst.params.get("graph")
                label = inst.params.get("edge_label")
                if gamma.graphs and (op is OpCode.TRAVERSE or graph is not None):
                    if graph is None or graph not in gamma.graphs:
                        raise LVMTypeError(f"Step {idx}: unknown graph {graph!r}")
                    if gamma.graphs[graph] and label not in gamma.graphs[graph]:
                        raise LVMTypeError(f"Step {idx}: unknown edge label {graph}.{label}")
                env[inst.dst] = (
                    RegisterType(RegisterClass.EV_REL, src_t.evaluator)
                    if op is OpCode.SCORE_GRAPH else src_t
                )

            elif op is OpCode.CALIBRATE_BOOL:
                if not inst.dst or len(inst.srcs) != 1:
                    raise LVMTypeError(f"Step {idx}: CALIBRATE_BOOL requires 1 source and 1 dst")
                src_t = require_reg(inst.srcs[0], inst)
                if src_t.reg_class is not RegisterClass.BOOL_REL:
                    raise LVMTypeError(f"Step {idx}: CALIBRATE_BOOL requires BOOL_REL, got {src_t}")
                gamma_val = float(inst.params.get("gamma", 0.0))
                if not math.isfinite(gamma_val) or gamma_val <= 0.0:
                    raise LVMTypeError(f"Step {idx}: CALIBRATE_BOOL gain gamma must be > 0")
                env[inst.dst] = RegisterType(RegisterClass.EV_REL, src_t.evaluator)

            elif op is OpCode.SET_COUNT_PRIOR:
                if not inst.dst:
                    raise LVMTypeError(f"Step {idx}: SET_COUNT_PRIOR requires destination register")
                rq = float(inst.params.get("r_q_plus", 1.0))
                kap = float(inst.params.get("kappa", 1.0))
                omc = float(inst.params.get("omega_col", 1.0))
                if not math.isfinite(rq) or rq <= 0.0:
                    raise LVMTypeError(f"Step {idx}: SET_COUNT_PRIOR r_q_plus must be > 0")
                if not math.isfinite(kap) or kap <= 0.0:
                    raise LVMTypeError(f"Step {idx}: SET_COUNT_PRIOR kappa must be > 0")
                if not math.isfinite(omc) or not (0.0 < omc <= 1.0):
                    raise LVMTypeError(f"Step {idx}: SET_COUNT_PRIOR omega_col must lie in (0, 1]")
                env[inst.dst] = RegisterType(RegisterClass.LOGIT, logit_kind="count_prior")

            elif op in (OpCode.SCORE_TEXT, OpCode.SCORE_VECTOR):
                if not inst.dst or len(inst.srcs) < 2:
                    raise LVMTypeError(f"Step {idx}: {op.value} requires a relation, query and dst")
                rel_t = require_reg(inst.srcs[0], inst)
                for s in inst.srcs[1:]:
                    require_reg(s, inst)
                if rel_t.reg_class not in (RegisterClass.BOOL_REL, RegisterClass.EV_REL):
                    raise LVMTypeError(f"Step {idx}: {op.value} requires relation reg, got {rel_t}")
                cp_reg = inst.params.get("count_prior_reg")
                if cp_reg is not None:
                    cp_t = require_reg(str(cp_reg), inst)
                    if cp_t.reg_class is not RegisterClass.LOGIT or cp_t.logit_kind != "count_prior":
                        raise LVMTypeError(
                            f"Step {idx}: {op.value} count_prior_reg must be LOGIT (CountPrior), got {cp_t}"
                        )
                env[inst.dst] = RegisterType(RegisterClass.EV_REL, rel_t.evaluator)

            elif op is OpCode.POOL_EVIDENCE:
                if not inst.dst or len(inst.srcs) < 1:
                    raise LVMTypeError(f"Step {idx}: POOL_EVIDENCE requires >= 1 source and 1 dst")
                r_corr = float(inst.params.get("correlation", 0.0))
                if not (0.0 <= r_corr < 1.0):
                    raise LVMTypeError(f"Step {idx}: POOL_EVIDENCE correlation must be in [0, 1)")
                ev_kind = EvaluatorKind.EXACT
                for s in inst.srcs:
                    st = require_reg(s, inst)
                    if st.reg_class is not RegisterClass.EV_REL:
                        raise LVMTypeError(
                            f"Step {idx}: POOL_EVIDENCE requires EV_REL inputs, got {st}"
                        )
                    ev_kind = combine_evaluator_kinds(ev_kind, st.evaluator)
                env[inst.dst] = RegisterType(RegisterClass.EV_REL, ev_kind)

            elif op is OpCode.VERIFY_WITNESS:
                if not inst.dst or len(inst.srcs) not in (1, 2):
                    raise LVMTypeError(f"Step {idx}: VERIFY_WITNESS requires 1-2 sources and 1 dst")
                rel_t = require_reg(inst.srcs[0], inst)
                if rel_t.reg_class is not RegisterClass.EV_REL:
                    raise LVMTypeError(
                        f"Step {idx}: VERIFY_WITNESS requires EV_REL input, got {rel_t}"
                    )
                if len(inst.srcs) == 2:
                    require_reg(inst.srcs[1], inst)
                env[inst.dst] = RegisterType(RegisterClass.LOGIT, rel_t.evaluator, "verdict")

            elif op in (OpCode.ACCUM, OpCode.ACCUM_TRIE):
                if op is OpCode.ACCUM and len(inst.srcs) != 1:
                    raise LVMTypeError(f"Step {idx}: ACCUM requires 1 source register")
                if op is OpCode.ACCUM_TRIE and len(inst.srcs) not in (1, 2):
                    raise LVMTypeError(f"Step {idx}: ACCUM_TRIE requires 1 or 2 source registers")
                src_t = require_reg(inst.srcs[0], inst)
                if src_t.reg_class is not RegisterClass.EV_REL:
                    raise LVMTypeError(
                        f"Step {idx}: Typing Rule 2.2.1 violated — {op.value} requires EV_REL, "
                        f"got {src_t.reg_class.value}. Apply CALIBRATE_BOOL or SCORE_* first."
                    )
                if len(inst.srcs) == 2:
                    ver_t = require_reg(inst.srcs[1], inst)
                    if ver_t.reg_class is not RegisterClass.LOGIT or ver_t.logit_kind != "verdict":
                        raise LVMTypeError(
                            f"Step {idx}: ACCUM_TRIE verify_reg must be LOGIT (AnswerabilityVerdict), got {ver_t}"
                        )

            elif op in (OpCode.WRITE, OpCode.COMMIT):
                if not gamma.allow_writes:
                    raise LVMTypeError(f"Step {idx}: {op.value} forbidden by read-only TypeContext")
                if op is OpCode.WRITE and not isinstance(inst.params.get("delta"), WriteDelta):
                    raise LVMTypeError(f"Step {idx}: WRITE requires params['delta'] of type WriteDelta")

            else:
                raise LVMTypeError(f"Step {idx}: unsupported opcode {op!r}")

        return env
