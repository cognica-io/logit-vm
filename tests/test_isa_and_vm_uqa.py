#
# Logit Virtual Machine
#
# Copyright (c) 2023-2026 Cognica, Inc.
#

"""Integration tests for ISA TypeChecker, LogitVM, and UQABackend (uqa 0.7.0)."""

from __future__ import annotations

import numpy as np
import pytest

from logit_vm import (
    AnswerabilityVerdict,
    CountPrior,
    EpisodePhase,
    EvaluatorKind,
    Instruction,
    LogitVM,
    LVMExecutionError,
    LVMTypeError,
    Program,
    SemiringMode,
    SimpleTokenizer,
    TypeChecker,
    UQABackend,
    WriteDelta,
    WriteOp,
    calibrate_collection_ceiling,
    calibrate_verifier_temperature,
    fit_exponential_tilt_llr,
    fuse_logits,
    log_loss_skill,
    stable_argmax,
)


def test_worked_example_section_10_end_to_end_on_uqa() -> None:
    """End-to-end execution of §8 worked trace pattern: Instagram -> Meta -> Mark Zuckerberg on UQA 0.7.0."""
    tok = SimpleTokenizer(
        [
            ".", "The", " founder", " of", " Meta", " is",
            " Mark", " Zuck", "er", "berg",
            " Jane", " Doe", " Kevin", " Sy", "strom",
        ]
    )

    with UQABackend() as db:
        db.create_document_table("articles", ["body"])
        db.add_document(
            "articles",
            1,
            {
                "body": "Instagram acquisition confirmed: Instagram was acquired by Meta Facebook",
                "company": "Meta",
            },
        )
        # 50 noisy low-scoring distractor docs mentioning Instagram + PhotoCorp
        for i in range(2, 52):
            db.add_document(
                "articles",
                i,
                {
                    "body": f"Photo guide {i}: Instagram filters with PhotoCorp app tools",
                    "company": "PhotoCorp",
                },
            )
        for i in range(52, 120):
            db.add_document(
                "articles",
                i,
                {"body": f"Enterprise database SQL release notes {i}", "company": "OtherCorp"},
            )

        db.create_graph("kg", edge_labels=["FOUNDED_BY"])
        db.run_cypher("kg", "CREATE (m:Company {name: 'Meta'})-[:FOUNDED_BY]->(p:Person {name: 'Mark Zuckerberg'})")
        db.run_cypher("kg", "CREATE (c:Company {name: 'PhotoCorp'})-[:FOUNDED_BY]->(p:Person {name: 'Jane Doe'})")

        gamma = db.build_type_context()
        vm = LogitVM(
            db,
            type_context=gamma,
            tokenizer=tok,
            surface_forms=lambda entity: (f" {entity}",),
        )

        prog = Program.from_instructions(
            [
                Instruction.load_symbol("s0", "Instagram acquired"),
                Instruction.seek_term("r0", "s0", table="articles", field="body"),
                Instruction.score_text("r1", "r0", "s0", table="articles", field="body"),
                Instruction.project("r2", "r1", table="articles", field="company", mode=SemiringMode.MAX_PLUS),
                Instruction.traverse("r3", "r2", graph="kg", edge_label="FOUNDED_BY", hops=1),
                Instruction.accum_trie("r3", max_boost=15.0),
                Instruction.halt(),
            ]
        )

        # Determinism check (Proposition 6.1.1(3)): two runs yield identical registers & trie scores
        st1 = vm.eval(prog)
        st2 = vm.eval(prog)
        assert st1.episode is not None and st2.episode is not None
        assert st1.registers["r3"].get("Mark Zuckerberg") > st1.registers["r3"].get("Jane Doe")
        assert st1.episode.sparse_omega_at_step(slot_triggered=True) == st2.episode.sparse_omega_at_step(
            slot_triggered=True
        )

        # Decode multi-token answer with strong wrong base prior favoring " Kevin"
        trie = st1.episode
        emitted: list[int] = []
        for step in range(8):
            lm = np.full(tok.vocab_size, -3.0)
            if step == 0:
                lm[tok.token_to_id(" Kevin")] = 5.0
                lm[tok.token_to_id(" Mark")] = 0.0
            else:
                lm[tok.token_to_id(".")] = 4.0
            tid = stable_argmax(fuse_logits(lm, trie.omega_at_step(slot_triggered=(step == 0))))
            emitted.append(tid)
            trie.observe_token(tid, slot_triggered=(step == 0))
            if tok.id_to_token(tid) == ".":
                break
        assert tok.decode(emitted) == " Mark Zuckerberg."
        assert trie.phase is EpisodePhase.CONSUMED


def test_static_typechecker_enforces_rule_2_3_1_and_constraint_4_3_1() -> None:
    with UQABackend() as db:
        db.create_document_table("docs", ["body"])
        db.create_sql_table(
            "vecs",
            "CREATE TABLE vecs (id INTEGER PRIMARY KEY, emb VECTOR(4))",
            vector_fields=["emb"],
        )
        db.create_hnsw_index("vecs", "emb", m=4, ef_construction=16, ef_search=16)
        gamma = db.build_type_context(allow_writes=False)

        # 1. Typing Rule 2.2.1: raw BOOL -> ACCUM rejected statically BEFORE execution
        bad_bool_accum = Program.from_instructions(
            [
                Instruction.load_symbol("s0", "hello"),
                Instruction.seek_term("r0", "s0", table="docs", field="body"),
                Instruction.accum("r0"),
                Instruction.halt(),
            ]
        )
        with pytest.raises(LVMTypeError, match="Typing Rule 2.2.1"):
            TypeChecker.verify(bad_bool_accum, gamma)

        # 2. §4.1 exact-support constraint: HNSW (EPS_APPROX) as DIFFERENCE subtrahend rejected statically
        bad_diff = Program.from_instructions(
            [
                Instruction.load_symbol("s0", "hello"),
                Instruction.seek_term("r0", "s0", table="docs", field="body"),
                Instruction.load_symbol("qvec", [1.0, 0.0, 0.0, 0.0]),
                Instruction.seek_vector("r_approx", "qvec", table="vecs", field="emb", k=5),
                Instruction.difference("r_bad", "r0", "r_approx"),
                Instruction.halt(),
            ]
        )
        with pytest.raises(LVMTypeError, match="§4.1 exact-support constraint"):
            TypeChecker.verify(bad_diff, gamma)

        # 3. Read-only TypeContext blocks WRITE / COMMIT
        bad_write = Program.from_instructions(
            [
                Instruction.write(WriteDelta(WriteOp.INSERT, "docs", 1, {"body": "x"})),
                Instruction.commit(),
                Instruction.halt(),
            ]
        )
        with pytest.raises(LVMTypeError, match="read-only"):
            TypeChecker.verify(bad_write, gamma)


def test_commit_advances_epoch_invalidates_cache_and_recalibrates_on_uqa() -> None:
    with UQABackend() as db:
        db.create_document_table("mem", ["body"])
        db.add_document("mem", 1, {"body": "quantum architecture design breakthrough"})
        for i in range(2, 22):
            db.add_document("mem", i, {"body": f"classical relational index note {i}"})

        vm = LogitVM(db, type_context=db.build_type_context(), output_domain=[1, 2])
        read_prog = Program.from_instructions(
            [
                Instruction.load_symbol("q", "quantum architecture"),
                Instruction.seek_term("r0", "q", table="mem", field="body"),
                Instruction.score_text("r1", "r0", "q", table="mem", field="body"),
                Instruction.accum("r1"),
                Instruction.halt(),
            ]
        )

        # First call misses cache; second call hits cache at epoch 0
        ep1, hit1 = vm.eval_cached("q1", read_prog)
        ep2, hit2 = vm.eval_cached("q1", read_prog)
        assert not hit1 and hit2
        assert ep1.epoch == 0 and ep2.omega == ep1.omega

        # Transactional WRITE + COMMIT adds 40 distractor docs -> advances epoch to 1
        write_insts = [
            Instruction.write(
                WriteDelta(WriteOp.INSERT, "mem", 100 + i, {"body": f"quantum physics seminar {i}"})
            )
            for i in range(40)
        ]
        commit_prog = Program.from_instructions([*write_insts, Instruction.commit(), Instruction.halt()])
        st_commit = vm.eval(commit_prog)
        assert st_commit.epoch == 1
        assert db.epoch == 1

        # Cache MUST invalidate automatically at epoch 1 (§6.1, §7.1) and stay finite
        ep3, hit3 = vm.eval_cached("q1", read_prog)
        assert not hit3
        assert ep3.epoch == 1
        assert ep3.omega[1] > 0.0
        assert np.isfinite(ep3.omega[1])


def test_program_composition_and_cow_write_buffer_isolation() -> None:
    with UQABackend() as db:
        db.create_document_table("items", ["body"])
        db.add_document("items", 1, {"body": "alpha record"})
        vm = LogitVM(db, type_context=db.build_type_context())

        p1 = Program.from_instructions(
            [
                Instruction.load_symbol("q", "alpha"),
                Instruction.seek_term("r0", "q", table="items", field="body"),
                Instruction.halt(),
            ]
        )
        p2 = Program.from_instructions(
            [
                Instruction.calibrate_bool("r1", "r0", gamma=3.0),
                Instruction.accum("r1"),
                Instruction.halt(),
            ]
        )

        # Proposition 6.1.1(3): Eval(P1; P2, s) == Eval(P2, Eval(P1, s))
        s_comp = vm.eval(p1.compose(p2))
        s_mid = vm.eval(p1)
        s_mid.halted = False
        s_mid.pc = 0
        s_seq = vm.eval(p2, initial_state=s_mid, verify_types=False)
        assert s_comp.omega == s_seq.omega == {1: pytest.approx(3.0)}

        # CoW fork isolates pending WRITE buffers
        base_state = vm.initial_state()
        b1 = base_state.fork()
        b2 = base_state.fork()
        vm.step(b1, Instruction.write(WriteDelta(WriteOp.INSERT, "items", 2, {"body": "beta"})))
        assert len(b1.write_buffer) == 1
        assert len(b2.write_buffer) == 0
        assert db.epoch == 0  # WRITE alone never mutates durable DB


def test_selectivity_compensated_filtered_vector_search_on_uqa() -> None:
    rng = np.random.default_rng(7)
    n, d = 300, 16
    vecs = rng.normal(0.0, 1.0, size=(n, d)).astype(np.float32)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    q = vecs[0]  # cat=0

    with UQABackend() as db:
        db.create_sql_table(
            "items",
            "CREATE TABLE items (id INTEGER PRIMARY KEY, cat INTEGER, emb VECTOR(16))",
            vector_fields=["emb"],
        )
        import uqa

        for i in range(n):
            db.execute_sql(
                "INSERT INTO items (id, cat, emb) VALUES ($1, $2, $3)",
                [i, i % 5, uqa.vector(vecs[i].tolist())],
            )

        # With estimated_selectivity=0.2, pool_k expands automatically to ceil(2*10/0.2)=100
        rel_comp = db.seek_vector(
            "items",
            "emb",
            q.tolist(),
            k=10,
            filter_sql="cat = 0",
            estimated_selectivity=0.2,
        )
        assert rel_comp.evaluator is EvaluatorKind.EXACT
        assert len(rel_comp) == 10
        assert 0 in rel_comp


def test_lvm_v3_two_pass_isa_set_count_prior_diag_bundle_and_verify_witness() -> None:
    tok = SimpleTokenizer([" Paris", " Valmont", " Alpha", " Beta", " Gamma", " Delta"])
    with UQABackend() as db:
        db.create_document_table("docs", ["body"])
        # 1 true positive multi-entity group (4 docs) + 1 low-IDF 1-doc collision + 30 filler docs
        for i, member in enumerate(["Alpha", "Beta", "Gamma", "Delta"], start=1):
            db.add_document(
                "docs",
                i,
                {"body": f"Quantum Mesh team member record: engineer {member}", "ent": member},
            )
        db.add_document(
            "docs",
            5,
            {"body": "The provincial capital city logistics hub is Valmont", "ent": "Valmont"},
        )
        for i in range(6, 36):
            db.add_document("docs", i, {"body": f"Unrelated warehouse archive note {i}", "ent": f"bg_{i}"})

        gamma = db.build_type_context()
        vm = LogitVM(
            db,
            type_context=gamma,
            tokenizer=tok,
            surface_forms=lambda x: (f" {x}",),
        )

        # 1. Multi-cardinality SET_COUNT_PRIOR(r_q_plus=4.0) -> SCORE_TEXT -> VERIFY_WITNESS -> ACCUM_TRIE
        prog_multi = Program.from_instructions(
            [
                Instruction.load_symbol("q0", "Quantum Mesh engineer"),
                Instruction.set_count_prior("c0", r_q_plus=4.0, kappa=2.5, omega_col=1.0),
                Instruction.seek_term("r0", "q0", table="docs", field="body"),
                Instruction.score_text("r1", "r0", "q0", table="docs", field="body", count_prior_reg="c0"),
                Instruction.verify_witness("c1", "r1", query_reg="q0"),
                Instruction.project("r2", "r1", table="docs", field="ent", mode=SemiringMode.MAX_PLUS),
                Instruction.accum_trie("r2", verify_reg="c1", max_boost=20.0),
                Instruction.halt(),
            ]
        )
        st_multi = vm.eval(prog_multi, verify_types=True)
        assert isinstance(st_multi.registers["c0"], CountPrior)
        assert st_multi.registers["c0"].r_q_plus == pytest.approx(4.0)
        assert isinstance(st_multi.registers["c1"], AnswerabilityVerdict)
        assert st_multi.registers["r1"].diag is not None
        assert st_multi.registers["r1"].diag.idf_cov == pytest.approx(1.0)
        assert st_multi.registers["c1"].pi_ans > 0.90
        assert st_multi.episode is not None and st_multi.episode.pi_ans > 0.90

        # 2. Low-IDF 1-doc collision ("France" missing!) drops idf_cov and lowers default pi_ans!
        prog_col = Program.from_instructions(
            [
                Instruction.load_symbol("q0", "capital city France"),
                Instruction.set_count_prior("c0", r_q_plus=1.0, kappa=2.5, schema_pinned=True),
                Instruction.seek_term("r0", "q0", table="docs", field="body"),
                Instruction.score_text("r1", "r0", "q0", table="docs", field="body", count_prior_reg="c0"),
                Instruction.verify_witness("c1", "r1", query_reg="q0"),
                Instruction.project("r2", "r1", table="docs", field="ent", mode=SemiringMode.MAX_PLUS),
                Instruction.accum_trie("r2", verify_reg="c1", max_boost=20.0),
                Instruction.halt(),
            ]
        )
        st_col = vm.eval(prog_col, verify_types=True)
        assert st_col.registers["r1"].diag is not None
        assert st_col.registers["r1"].diag.idf_cov < 0.65
        assert st_col.registers["c1"].pi_ans < st_multi.registers["c1"].pi_ans

        # 3. Static TypeChecker rejects non-LOGIT verify_reg in ACCUM_TRIE and non-EV_REL in VERIFY_WITNESS
        bad_ver = Program.from_instructions(
            [
                Instruction.load_symbol("q0", "capital"),
                Instruction.seek_term("r0", "q0", table="docs", field="body"),
                Instruction.verify_witness("c1", "r0", query_reg="q0"),
                Instruction.halt(),
            ]
        )
        with pytest.raises(LVMTypeError, match="VERIFY_WITNESS requires EV_REL"):
            TypeChecker.verify(bad_ver, gamma)

        bad_acc = Program.from_instructions(
            [
                Instruction.load_symbol("q0", "capital"),
                Instruction.seek_term("r0", "q0", table="docs", field="body"),
                Instruction.score_text("r1", "r0", "q0", table="docs", field="body"),
                Instruction.accum_trie("r1", verify_reg="r0"),
                Instruction.halt(),
            ]
        )
        with pytest.raises(LVMTypeError, match="verify_reg must be LOGIT"):
            TypeChecker.verify(bad_acc, gamma)

    # 4. Calibration helpers: multi-record count constraint, ceiling, verifier temperature, log_loss_skill
    scores_4 = {1: 8.0, 2: 7.9, 3: 7.8, 4: 7.7}
    cal_r1, _ = fit_exponential_tilt_llr(scores_4, corpus_size=200, expected_relevant=1.0, kappa=2.5)
    cal_r4, _ = fit_exponential_tilt_llr(scores_4, corpus_size=200, expected_relevant=4.0, kappa=2.5)
    sum_p_r1 = sum(cal_r1.cond_posterior(v) for v in scores_4.values())
    sum_p_r4 = sum(cal_r4.cond_posterior(v) for v in scores_4.values())
    assert sum_p_r1 == pytest.approx(1.0, abs=0.05)
    assert sum_p_r4 > 3.5
    # Unconditional posterior applies pi_ans * omega_col externally (non-cancelling!)
    assert cal_r4.unconditional_posterior(8.0, pi_ans=0.25, omega_col=0.8) == pytest.approx(
        0.2 * cal_r4.cond_posterior(8.0)
    )
    assert calibrate_collection_ceiling([1, 0, 1, 0], [1.0, 1.0, 1.0, 1.0]) == pytest.approx(0.5)
    t_ver = calibrate_verifier_temperature([8.0, -8.0, 6.0, -6.0], [1, 0, 1, 0])
    assert 0.25 <= t_ver <= 16.0
    assert log_loss_skill([0.95, 0.05, 0.90, 0.10], [1, 0, 1, 0], prevalence=0.5) > 0.70


def test_typed_count_prior_modes_scope_binding_and_commit_extensivity_on_uqa() -> None:
    from logit_vm import CountPriorMode, PopulationScope

    with UQABackend() as db:
        db.create_document_table("items", ["body"])
        # Epoch 0: 100 docs across 2 tenants (50 each), 5% topical prevalence (5 docs total, 2 in tenant 42)
        for i in range(1, 101):
            tenant = 42 if i <= 50 else 99
            is_rel = (i <= 2) or (51 <= i <= 53)
            dept = f"dept_{i % 20}"  # 5 docs/dept initially
            body = f"tenant_{tenant} {dept} quantum optics milestone {i}" if is_rel else f"tenant_{tenant} {dept} routine note {i}"
            db.add_document("items", i, {"body": body, "tenant": tenant, "dept": dept})

        mean_f0 = db.compute_group_fanout("items", "dept", "dept_members")
        assert mean_f0 == pytest.approx(5.0)

        # 1. Typed modes resolve properly against EpochStats T_0
        r_rate_0, n_0 = CountPrior.rate(0.05).resolve(db.stats, "items")
        assert (r_rate_0, n_0) == (pytest.approx(5.0), 100)
        r_fan_0, _ = CountPrior.catalog_fanout("dept_members", mult=1.0).resolve(db.stats, "items")
        assert r_fan_0 == pytest.approx(5.0)
        r_auto_pk, _ = CountPrior.auto().resolve(db.stats, "items", is_unique_key=True)
        assert r_auto_pk == pytest.approx(1.0)
        r_exact, _ = CountPrior.exact(3.0).resolve(db.stats, "items")
        assert r_exact == pytest.approx(3.0)

        # 2. FILTERED_SCOPE binds strictly to tenant_id=42 slice (N_scope=50), NOT corpus (100) or LIMIT!
        tenant42_ids = [i for i in range(1, 51)]
        r_filt, n_filt = CountPrior.rate(0.04, scope=PopulationScope.FILTERED_SCOPE).resolve(
            db.stats, "items", scope_size=len(tenant42_ids)
        )
        assert (r_filt, n_filt) == (pytest.approx(2.0), 50)
        with pytest.raises(ValueError, match="FILTERED_SCOPE requires positive scope_size"):
            CountPrior.rate(0.04, scope=PopulationScope.FILTERED_SCOPE).resolve(db.stats, "items")

        # 3. COMMIT 300 more docs (4x growth: N=100 -> 400, 20 docs/dept!) -> intensive priors auto-rescale!
        deltas = [
            WriteDelta(
                WriteOp.INSERT,
                "items",
                100 + j,
                {"body": f"tenant_99 dept_{j % 20} routine note {100 + j}", "tenant": 99, "dept": f"dept_{j % 20}"},
            )
            for j in range(1, 301)
        ]
        db.apply_commit(deltas)
        db.compute_group_fanout("items", "dept", "dept_members")
        assert db.stats.table_doc_counts["items"] == 400

        r_rate_1, n_1 = CountPrior.rate(0.05).resolve(db.stats, "items")
        assert (r_rate_1, n_1) == (pytest.approx(20.0), 400)  # scaled 4x automatically!
        r_cal_1, _ = CountPrior.collection_cal(0.9, r_ref=5.0, n_ref=100).resolve(db.stats, "items")
        assert r_cal_1 == pytest.approx(20.0)  # Jeong (2026, Prop. 2.14(ii)) exact linear scaling!
        r_fan_1, _ = CountPrior.catalog_fanout("dept_members", mult=1.0).resolve(db.stats, "items")
        assert r_fan_1 == pytest.approx(20.0)  # catalog fanout scaled 4x automatically!
        r_exact_1, _ = CountPrior.exact(3.0).resolve(db.stats, "items")
        assert r_exact_1 == pytest.approx(3.0)  # fixed entity count stayed invariant!

        # 4. End-to-end VM execution using typed SET_COUNT_PRIOR(CountPrior.catalog_fanout(...))
        vm = LogitVM(db, type_context=db.build_type_context())
        prog = Program.from_instructions(
            [
                Instruction.load_symbol("q", "quantum optics"),
                Instruction.set_count_prior("c0", count_prior=CountPrior.catalog_fanout("dept_members")),
                Instruction.seek_term("r0", "q", table="items", field="body"),
                Instruction.score_text("r1", "r0", "q", table="items", field="body", count_prior_reg="c0"),
                Instruction.halt(),
            ]
        )
        st = vm.eval(prog, verify_types=True)
        assert st.registers["c0"].mode is CountPriorMode.CATALOG_FANOUT
        cal_used = db.stats.query_calibrations[("items", "body:quantum optics")]
        assert cal_used.expected_relevant == pytest.approx(20.0)
        assert cal_used.variance_sum_vq > 0.0


def test_section_4_2_ceiling_nonlinear_llr_feasibility_and_boundary_contracts() -> None:
    """Verify §4.2: omega_col < 1 nonlinear relevance LLR, strict feasibility, and boundary scopes."""
    from scipy.special import logit as sp_logit

    from logit_vm.calibration import score_relation_llr, solve_count_constrained_newton
    from logit_vm.semiring import LogitRelation

    # 1. Exact nonlinear relevance LLR for omega_col < 1.0:
    #    LLR(s) = logit(omega_col * q(s)) - logit(R_q / N), bounded by logit(omega_col) - logit(R_q / N)
    scores = {1: 12.0, 2: 6.0, 3: 1.0}
    omega = 0.6
    r_q = 2.0
    n_docs = 100
    cal, llrs = fit_exponential_tilt_llr(
        scores, corpus_size=n_docs, expected_relevant=r_q, kappa=2.0, omega_col=omega
    )
    pi_rel = r_q / float(n_docs)
    for k, s in scores.items():
        q_s = cal.cond_posterior(s)
        expected_llr = float(sp_logit(omega * q_s) - sp_logit(pi_rel))
        assert llrs[k] == pytest.approx(expected_llr, abs=1e-10)
    # Exact e_null at s = 0
    q0 = cal.cond_posterior(0.0)
    assert cal.e_null == pytest.approx(float(sp_logit(omega * q0) - sp_logit(pi_rel)), abs=1e-10)
    # Upper saturation ceiling stays strictly finite & accurate even at huge score s = 1e4 (zero float64 saturation)
    asymp_ceiling = float(sp_logit(omega) - sp_logit(pi_rel))
    assert cal.llr(1e4) == pytest.approx(asymp_ceiling, abs=1e-12)

    # 2. Strict feasibility check 0 < R_q < omega_col * N
    with pytest.raises(ValueError, match="omega_col"):
        fit_exponential_tilt_llr(scores, corpus_size=10, expected_relevant=6.0, omega_col=0.6)
    with pytest.raises(ValueError, match="omega_col"):
        solve_count_constrained_newton(
            [5.0, 2.0], alpha_q=1.0, n_unmatched=8, expected_relevant=7.0, omega_col=0.6
        )

    # 3. Boundary cases via score_relation_llr & live UQABackend.score_text
    bool_rel = LogitRelation.boolean_embedding([1])
    ev_empty, cal_empty = score_relation_llr(bool_rel, {}, corpus_size=0, expected_relevant=1.0)
    assert len(ev_empty) == 0 and ev_empty.reliability == 0.0
    assert ev_empty.diag is not None and ev_empty.diag.boundary_status == "empty_scope"
    assert cal_empty.variance_sum_vq == 0.0

    ev_sing, cal_sing = score_relation_llr(
        bool_rel, {1: 4.2}, corpus_size=1, expected_relevant=1.0, kappa=2.5, is_unique_key=True
    )
    assert ev_sing.weights == {1: pytest.approx(2.5)}
    assert ev_sing.e_null == 0.0 and ev_sing.reliability == 1.0
    assert ev_sing.diag is not None and ev_sing.diag.boundary_status == "singleton_exact"
    assert ev_sing.diag.exact_key_hit == 1.0 and cal_sing.variance_sum_vq == 0.0

    ev_infeas, cal_infeas = score_relation_llr(
        bool_rel, {1: 4.2}, corpus_size=10, expected_relevant=7.0, omega_col=0.6
    )
    assert len(ev_infeas) == 0 and ev_infeas.reliability == 0.0
    assert ev_infeas.diag is not None and ev_infeas.diag.boundary_status == "infeasible_count"
    assert cal_infeas.variance_sum_vq == 0.0

    # 4. End-to-end UQABackend.score_text forwards CountPrior.omega_col and handles singleton + empty tables
    with UQABackend() as db:
        db.create_document_table("tiny", ["body"])
        # Empty table -> suppressed empty_scope without crashing
        ev_t0 = db.score_text(
            LogitRelation.boolean_embedding([]), "tiny", "body", "alpha", count_prior=CountPrior.exact(1.0)
        )
        assert len(ev_t0) == 0 and ev_t0.diag is not None and ev_t0.diag.boundary_status == "empty_scope"

        # Single-doc table with EXACT(1) -> verified singleton_exact (no fabricated 2nd doc)
        db.add_document("tiny", 1, {"body": "alpha photon beacon"})
        ev_t1 = db.score_text(
            LogitRelation.boolean_embedding([1]),
            "tiny",
            "body",
            "alpha",
            count_prior=CountPrior.exact(1.0, kappa=2.5),
            is_unique_key=True,
        )
        assert ev_t1.diag is not None and ev_t1.diag.boundary_status == "singleton_exact"
        assert ev_t1.weights[1] == pytest.approx(2.5)

        # Multi-doc table with CountPrior.collection_cal(omega_col=0.6) propagates omega_col accurately
        for i in range(2, 21):
            db.add_document("tiny", i, {"body": f"background note {i}"})
        cp_cal = CountPrior.collection_cal(0.6, r_ref=2.0, n_ref=20, kappa=2.0)
        r0 = db.seek_term("tiny", "body", "alpha")
        ev_cal = db.score_text(r0, "tiny", "body", "alpha", count_prior=cp_cal)
        used_cal = db.stats.query_calibrations[("tiny", "body:alpha")]
        assert used_cal.omega_col == pytest.approx(0.6)
        assert ev_cal.diag is not None and ev_cal.diag.boundary_status == "ok"
        assert ev_cal.weights[1] <= float(sp_logit(0.6) - sp_logit(2.0 / 20.0)) + 1e-9
        assert ev_cal.weights[1] > ev_cal.e_null


def test_atomic_commit_rolls_back_on_partial_failure_preserving_cache_consistency() -> None:
    """P0 regression: partial COMMIT failure rolls back ALL doc/SQL mutations, stats, and caches."""
    with UQABackend() as db:
        db.create_document_table("mem", ["body"], vector_fields={"emb": 3})
        db.add_document(
            "mem",
            1,
            {"body": "quantum architecture design breakthrough"},
            vectors={"emb": [1.0, 0.0, 0.0]},
        )
        for i in range(2, 12):
            db.add_document(
                "mem",
                i,
                {"body": f"classical storage archive note {i}"},
                vectors={"emb": [0.0, 1.0, 0.0]},
            )
        db.create_sql_table(
            "items",
            "CREATE TABLE items (id INTEGER PRIMARY KEY, label TEXT)",
        )
        db.execute_sql("INSERT INTO items (id, label) VALUES ($1, $2)", [1, "orig"])

        vm = LogitVM(db, type_context=db.build_type_context(), output_domain=[1, 100])
        read_prog = Program.from_instructions(
            [
                Instruction.load_symbol("q", "quantum architecture"),
                Instruction.seek_term("r0", "q", table="mem", field="body"),
                Instruction.score_text("r1", "r0", "q", table="mem", field="body"),
                Instruction.accum("r1"),
                Instruction.halt(),
            ]
        )

        ep0, hit0 = vm.eval_cached("q1", read_prog)
        assert not hit0 and ep0.epoch == 0

        # Case A: First INSERT succeeds inside tx, second INSERT targets nonexistent table -> FULL rollback
        bad_table_prog = Program.from_instructions(
            [
                Instruction.write(
                    WriteDelta(WriteOp.INSERT, "mem", 100, {"body": "quantum architecture ghost"})
                ),
                Instruction.write(
                    WriteDelta(WriteOp.INSERT, "nonexistent_table", 101, {"body": "boom"})
                ),
                Instruction.commit(),
                Instruction.halt(),
            ]
        )
        with pytest.raises(LVMExecutionError, match="unknown table"):
            vm.eval(bad_table_prog, verify_types=False)

        assert db.epoch == 0
        assert db.engine.get_document("mem", 100) is None
        assert db.engine.document_count("mem") == 11
        assert db.stats.table_doc_counts["mem"] == 11
        # Cached query and direct query MUST remain 100% identical after failed COMMIT
        ep_after, hit_after = vm.eval_cached("q1", read_prog)
        direct_after = vm.eval(read_prog)
        assert hit_after and ep_after.epoch == 0
        assert ep_after.omega == direct_after.omega

        # Case B: Mixed doc + SQL batch fails on SQL PRIMARY KEY constraint -> rolls back BOTH tables
        with pytest.raises(LVMExecutionError, match="COMMIT failed"):
            db.apply_commit(
                [
                    WriteDelta(WriteOp.INSERT, "mem", 102, {"body": "quantum mixed ghost"}),
                    WriteDelta(WriteOp.INSERT, "items", 2, {"label": "temp_row"}),
                    WriteDelta(WriteOp.INSERT, "items", 1, {"label": "duplicate_pk"}),
                ]
            )
        assert db.epoch == 0
        assert db.engine.get_document("mem", 102) is None
        assert db.engine.document_count("mem") == 11
        assert db.execute_sql("SELECT id, label FROM items ORDER BY id") == [
            {"id": 1, "label": "orig"}
        ]

        # Case C: DELETE of vector-backed doc followed by invalid record_id -> doc & witness vector preserved
        with pytest.raises(LVMExecutionError, match="integer record_id"):
            db.apply_commit(
                [
                    WriteDelta(WriteOp.DELETE, "mem", 1),
                    WriteDelta(WriteOp.INSERT, "mem", "not_an_int", {"body": "bad"}),
                ]
            )
        assert db.epoch == 0
        assert db.engine.get_document("mem", 1) is not None
        assert db.get_witness_vector("mem", "emb", 1) == (1.0, 0.0, 0.0)
        assert 1 in db.seek_vector("mem", "emb", [1.0, 0.0, 0.0], k=1)

        # Case D: Subsequent valid COMMIT succeeds atomically and invalidates EpisodeCache cleanly
        good_prog = Program.from_instructions(
            [
                Instruction.write(
                    WriteDelta(WriteOp.INSERT, "mem", 100, {"body": "quantum architecture update"})
                ),
                Instruction.write(WriteDelta(WriteOp.INSERT, "items", 2, {"label": "committed"})),
                Instruction.commit(),
                Instruction.halt(),
            ]
        )
        st_ok = vm.eval(good_prog)
        assert st_ok.epoch == 1 and db.epoch == 1
        assert db.engine.get_document("mem", 100) is not None
        assert len(db.execute_sql("SELECT id FROM items")) == 2
        ep1, hit1 = vm.eval_cached("q1", read_prog)
        assert not hit1 and ep1.epoch == 1
        assert ep1.omega == vm.eval(read_prog).omega


def test_vm_state_fork_isolates_branch_local_commits_and_reads() -> None:
    """P0 regression: direct VMState.fork() isolates branch-local COMMITs from live DB and siblings."""
    with UQABackend() as db:
        db.create_document_table("items", ["body"])
        db.add_document("items", 1, {"body": "alpha baseline"})
        vm = LogitVM(db, type_context=db.build_type_context())

        base = vm.initial_state()
        b1 = base.fork()
        b2 = base.fork()

        # Branch 1 commits doc 2 speculatively and reads it back
        vm.step(b1, Instruction.write(WriteDelta(WriteOp.INSERT, "items", 2, {"body": "hyperion secret"})))
        vm.step(b1, Instruction.commit())
        vm.step(b1, Instruction.load_symbol("q", "hyperion"))
        vm.step(b1, Instruction.seek_term("r0", "q", table="items", field="body"))

        assert b1.speculative is True
        assert b1.epoch == 1
        assert 2 in b1.registers["r0"]

        # Live DB and sibling Branch 2 remain 100% isolated at epoch 0
        assert db.epoch == 0
        assert db.engine.get_document("items", 2) is None
        vm.step(b2, Instruction.load_symbol("q", "hyperion"))
        vm.step(b2, Instruction.seek_term("r0", "q", table="items", field="body"))
        assert b2.epoch == 0
        assert len(b2.registers["r0"]) == 0

        # Explicit materialization of chosen branch commits atomically; stale sibling commit is rejected
        new_ep = vm.commit_speculative(b1)
        assert new_ep == 1 and db.epoch == 1
        assert db.engine.get_document("items", 2) is not None
        with pytest.raises(LVMExecutionError, match="stale speculative"):
            vm.commit_speculative(b2)


def test_speculative_rollback_preserves_existing_stats_reference_and_custom_callbacks_see_branch_data() -> None:
    """Follow-up regression: pre-saved db.stats stays unmutated, and custom callbacks see branch writes."""
    tok = SimpleTokenizer([" Hyperion", " missing"])
    with UQABackend() as db:
        db.create_document_table("docs", ["body"])
        stats_ref = db.stats
        doc_counts_ref = stats_ref.table_doc_counts
        assert stats_ref.epoch == 0 and doc_counts_ref["docs"] == 0

        def db_lookup_projection(doc_id: int) -> str:
            doc = db.get_witness_document("docs", int(doc_id))
            return str(doc["label"]) if doc is not None else "missing"

        def db_lookup_filter(doc_id: int) -> bool:
            doc = db.get_witness_document("docs", int(doc_id))
            return doc is not None and doc.get("label") == "Hyperion"

        def db_lookup_surface_forms(entity: str) -> tuple[str, ...]:
            # Confirms ACCUM_TRIE surface_forms also executes inside branch overlay
            return (f" {entity}",) if db.stats.epoch >= 1 else (" missing",)

        vm = LogitVM(
            db,
            type_context=db.build_type_context(),
            tokenizer=tok,
            surface_forms=db_lookup_surface_forms,
            predicates={"is_hyperion": db_lookup_filter},
            projections={"lookup_label": db_lookup_projection},
        )

        # Speculative branch writes + commits doc 1, then runs FILTER, custom PROJECT, and ACCUM_TRIE
        branch = vm.initial_state().fork()
        vm.step(
            branch,
            Instruction.write(
                WriteDelta(WriteOp.INSERT, "docs", 1, {"body": "hyperion beacon", "label": "Hyperion"})
            ),
        )
        vm.step(branch, Instruction.commit())
        vm.step(branch, Instruction.load_symbol("q", "hyperion"))
        vm.step(branch, Instruction.seek_term("r0", "q", table="docs", field="body"))
        vm.step(branch, Instruction.filter_rel("r_f", "r0", predicate_name="is_hyperion"))
        vm.step(branch, Instruction.calibrate_bool("r_ev", "r_f", gamma=5.0))
        vm.step(branch, Instruction.project("r_p", "r_ev", projection_name="lookup_label"))
        vm.step(branch, Instruction.accum_trie("r_p", max_boost=10.0))

        # Custom FILTER, custom PROJECT, and ACCUM_TRIE surface_forms ALL saw branch-local doc 1!
        assert 1 in branch.registers["r_f"]
        assert "Hyperion" in branch.registers["r_p"]
        assert "missing" not in branch.registers["r_p"]
        assert branch.episode is not None
        omega_step0 = branch.episode.sparse_omega_at_step(slot_triggered=True)
        assert tok.token_to_id(" Hyperion") in omega_step0

        # Pre-saved db.stats reference & db.stats itself MUST keep identity and remain at epoch 0 / count 0
        assert db.stats is stats_ref
        assert stats_ref.epoch == 0
        assert stats_ref.table_doc_counts is doc_counts_ref
        assert stats_ref.table_doc_counts["docs"] == 0
        assert db.engine.document_count("docs") == 0

        # Failed multi-batch commit also preserves stats_ref identity and values
        with pytest.raises(LVMExecutionError):
            db.apply_commit_batches(
                [
                    (WriteDelta(WriteOp.INSERT, "docs", 1, {"body": "temp"}),),
                    (WriteDelta(WriteOp.INSERT, "nonexistent_table", 2, {"body": "boom"}),),
                ]
            )
        assert db.stats is stats_ref
        assert stats_ref.epoch == 0
        assert stats_ref.table_doc_counts["docs"] == 0

        # Committing the selected branch updates the SAME stats_ref in-place
        vm.commit_speculative(branch)
        assert db.stats is stats_ref
        assert stats_ref.epoch == 1
        assert stats_ref.table_doc_counts["docs"] == 1



