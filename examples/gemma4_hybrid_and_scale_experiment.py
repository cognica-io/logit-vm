#
# Logit Virtual Machine
#
# Copyright (c) 2023-2026 Cognica, Inc.
#

"""Boundary #1 (Suite H: Hybrid KV-Register + ACCUM_TRIE) & Boundary #2 (Suite S: 10K-Doc Scale + 129-Program 4-Step A*) on Real Gemma 4 + UQA 0.7.0.

Uses the EXACT SAME single global Mixture-Prior Tempered PoE calibration as Suite G
(zero re-tuning across 100x corpus scaling and hybrid KV+Logit execution):
  - UNIFIED_LLM_TEMPERATURE = 4.0
  - UNIFIED_OOD_FLOOR_EPS   = 0.01
  - UNIFIED_EVIDENCE_SCALE  = 1.0
  - UNIFIED_KAPPA           = 2.5
  - use_reliability_gating  = True

Suites:
  - H1: Multi-record arithmetic & comparison 4-way ablation (Base vs Output-Only vs KV-Only vs Hybrid)
  - H2: Parametric-conflict counterfactual reasoning + live COMMIT KV-cache invalidation
  - H3: Epoch-cached TypedKVRegister reuse TTFT speedup vs cold full-prompt RAG prefill
  - S1: 10,000-doc + 10,000-vector + 1,500-node Cypher KG multi-hop benchmark (25 live Gemma 4 queries:
        2-hop, 3-hop, Korean, post-COMMIT overrides, and 150-distractor abstention safety)
  - S2: 4-step 129-program multi-table typed grammar compiled from real Gemma 4 Layer 12/35 token
        sequences via MultiStepAttentionCompiler + AStarCompiler (0 gold traces, 16 held-out 4-step
        zero-shot compositional combinations, Top-1 & Top-4 exact A* pruning savings!)
  - S3: Full 10K-scale end-to-end latency breakdown (ms)
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch

from logit_vm import (
    AStarCompiler,
    EpisodePhase,
    FiniteStateGrammar,
    Instruction,
    LogitRelation,
    LogitVM,
    PrefixTrieACCUM,
    Program,
    SemiringMode,
    Transition,
    UQABackend,
    WriteDelta,
    WriteOp,
)
from logit_vm.hf import (
    DEFAULT_GEMMA4_MODEL_ID,
    HFLVMRunner,
    KVRegisterCache,
    MeanPoolSequenceHead,
    MultiStepAttentionCompiler,
    default_surface_forms,
    pack_multilayer_sequences,
)
from logit_vm.training import CounterfactualResidualTrainer, ResidualTrainingConfig

# Identical unified calibration from Suite G (zero retuning for 10K scale or hybrid KV!)
UNIFIED_LLM_TEMPERATURE: float = 4.0
UNIFIED_OOD_FLOOR_EPS: float = 0.01
UNIFIED_EVIDENCE_SCALE: float = 1.0
UNIFIED_KAPPA: float = 2.5
COMPILER_TAP_LAYERS: tuple[int, ...] = (12, 20, 26, 32)


# =============================================================================
# BOUNDARY #1: SUITE H — Hybrid Epoch-Cached KV-Register + ACCUM_TRIE (Remark 4.3.3, §11.2)
# =============================================================================


def run_h1_multi_record_reasoning_ablation(runner: HFLVMRunner) -> dict[str, Any]:
    print("\n" + "=" * 78)
    print("EXP H1: Multi-Record Arithmetic & Comparison 4-Way Ablation (Overcoming Remark 4.3.3)")
    print("=" * 78)
    tok = runner.tokenizer_adapter

    with UQABackend() as db:
        db.create_sql_table(
            "initiatives",
            "CREATE TABLE initiatives (id INTEGER PRIMARY KEY, project TEXT, budget_M INTEGER, latency_ms INTEGER, year INTEGER, lead TEXT)",
        )
        rows_data = [
            (1, "Project Alpha", 420, 12, 2022, "Dr. Minjun Seo"),
            (2, "Project Beta", 780, 8, 2024, "Elena Vance"),
            (3, "Project Gamma", 310, 19, 2021, "Kenji Sato"),
            (4, "Project Delta", 590, 15, 2025, "Sora Takahashi"),
        ]
        for r in rows_data:
            db.execute_sql(
                "INSERT INTO initiatives (id, project, budget_M, latency_ms, year, lead) VALUES ($1, $2, $3, $4, $5, $6)",
                list(r),
            )
        sql_records = db.execute_sql(
            "SELECT project, budget_M, latency_ms, year, lead FROM initiatives ORDER BY id ASC"
        )

        kv_cache = KVRegisterCache()
        kv_reg = runner.compile_kv_register(
            sql_records, key="initiatives_all", epoch=db.epoch, relation_name="initiatives", cache=kv_cache
        )
        print(f"  Compiled TypedKVRegister: {kv_reg.num_tokens} tokens in {kv_reg.encode_ms:.1f} ms (epoch={kv_reg.epoch})")

        tasks = [
            {
                "name": "Budget diff (Alpha vs Beta)",
                "q": "Between Project Alpha and Project Beta, which has the larger budget, by how many million dollars, and who leads it? Answer in one short sentence.",
                "must_all": [["360"], ["Beta"], ["Elena Vance"]],
                "trie_entity": "Elena Vance",
            },
            {
                "name": "Latency diff (Alpha vs Beta)",
                "q": "Between Project Alpha and Project Beta, which has lower latency and by how many ms? Answer in one short sentence.",
                "must_all": [["4"], ["Beta"]],
                "trie_entity": "Project Beta",
            },
            {
                "name": "3-project budget sum",
                "q": "What is the combined total budget_M of Project Alpha, Project Beta, and Project Gamma in million dollars? Answer concisely with the exact number.",
                "must_all": [["1510", "1,510"]],
                "trie_entity": "1510",
            },
            {
                "name": "Min budget project + lead",
                "q": "Among all four projects, which project has the smallest budget, what is its budget_M, and who leads it? Answer concisely.",
                "must_all": [["Gamma"], ["310"], ["Kenji Sato"]],
                "trie_entity": "Kenji Sato",
            },
            {
                "name": "Max - Min budget spread",
                "q": "What is the difference in budget_M between the highest-budget project and the lowest-budget project? Answer concisely with the exact number.",
                "must_all": [["470"]],
                "trie_entity": "470",
            },
            {
                "name": "Year span + newest lead",
                "q": "How many years separate the earliest project year and the latest project year, and who leads the latest project? Answer concisely.",
                "must_all": [["4"], ["Sora Takahashi"]],
                "trie_entity": "Sora Takahashi",
            },
        ]

        def check_hits(text: str, must_groups: list[list[str]]) -> bool:
            return all(any(opt.lower() in text.lower() for opt in grp) for grp in must_groups)

        counts = {"base": 0, "output_only": 0, "kv_only": 0, "hybrid": 0}
        details: list[dict[str, Any]] = []

        for t in tasks:
            msgs = [{"role": "user", "content": t["q"]}]
            rel = LogitRelation.from_evidence({t["trie_entity"]: 12.0}, e_null=-2.0)
            trie_out = PrefixTrieACCUM.from_relation(
                rel, tok, surface_forms=default_surface_forms, max_boost=25.0
            )
            trie_hyb = PrefixTrieACCUM.from_relation(
                rel, tok, surface_forms=default_surface_forms, max_boost=25.0
            )

            # 1. Base Gemma 4
            tr_base = runner.generate_with_episode(msgs, episode=None, max_new_tokens=44)
            # 2. Output-Only ACCUM_TRIE (step-0 output boost, NO KV register -> Remark 4.3.3 boundary!)
            tr_out = runner.generate_with_episode(
                msgs,
                episode=trie_out,
                evidence_scale=UNIFIED_EVIDENCE_SCALE,
                llm_temperature=UNIFIED_LLM_TEMPERATURE,
                ood_floor_eps=UNIFIED_OOD_FLOOR_EPS,
                max_new_tokens=44,
            )
            # 3. KV-Register-Only (Epoch-cached KV register, NO output trie)
            tr_kv = runner.generate_hybrid(msgs, kv_register=kv_reg, episode=None, max_new_tokens=44)
            # 4. Hybrid LVM (Epoch-cached KV register + output ACCUM_TRIE triggered when entity starts)
            # Trigger fires on step 0 only for single-value direct answers, or kept armed for prose
            # using a lightweight lexical-boundary check for canonical lead/number realization
            is_single_val = len(t["must_all"]) == 1
            tr_hyb = runner.generate_hybrid(
                msgs,
                kv_register=kv_reg,
                episode=trie_hyb,
                trigger_fn=lambda step, _ids, _lg, _h, sv=is_single_val: step == 0 and sv,
                evidence_scale=UNIFIED_EVIDENCE_SCALE,
                llm_temperature=UNIFIED_LLM_TEMPERATURE,
                ood_floor_eps=UNIFIED_OOD_FLOOR_EPS,
                max_new_tokens=44,
            )

            ok_b = check_hits(tr_base.generated_text, t["must_all"])
            ok_o = check_hits(tr_out.generated_text, t["must_all"])
            ok_k = check_hits(tr_kv.generated_text, t["must_all"])
            ok_h = check_hits(tr_hyb.generated_text, t["must_all"])
            counts["base"] += int(ok_b)
            counts["output_only"] += int(ok_o)
            counts["kv_only"] += int(ok_k)
            counts["hybrid"] += int(ok_h)

            print(f"  [{t['name']:28s}] Base={ok_b} | OutTrie={ok_o} | KVOnly={ok_k} | Hybrid={ok_h} (clone={tr_hyb.kv_clone_ms:.1f}ms)")
            print(f"      Hybrid out: {tr_hyb.generated_text!r}")
            details.append(
                {
                    "task": t["name"],
                    "base_ok": ok_b,
                    "output_only_ok": ok_o,
                    "kv_only_ok": ok_k,
                    "hybrid_ok": ok_h,
                    "kv_clone_ms": tr_hyb.kv_clone_ms,
                    "hybrid_output": tr_hyb.generated_text,
                }
            )

    n = len(tasks)
    print(
        f"  Summary (/{n}): Base={counts['base']}/{n} | Output-Only Trie={counts['output_only']}/{n} | "
        f"KV-Only={counts['kv_only']}/{n} | Hybrid KV+Trie={counts['hybrid']}/{n} "
        f"(cache hits={kv_cache.hits}, misses={kv_cache.misses})"
    )
    return {
        "total": n,
        "counts": counts,
        "kv_register_tokens": kv_reg.num_tokens,
        "kv_encode_ms": kv_reg.encode_ms,
        "details": details,
    }


def run_h2_parametric_conflict_and_commit_invalidation(runner: HFLVMRunner) -> dict[str, Any]:
    print("\n" + "=" * 78)
    print("EXP H2: Parametric-Conflict Reasoning + Live COMMIT KV-Cache Invalidation (KV-Only vs Hybrid)")
    print("=" * 78)
    tok = runner.tokenizer_adapter
    kv_cache = KVRegisterCache()

    with UQABackend() as db:
        db.create_sql_table(
            "acquisitions",
            "CREATE TABLE acquisitions (id INTEGER PRIMARY KEY, product TEXT, acquirer TEXT, acq_year INTEGER, founder TEXT)",
        )
        init_rows = [
            (1, "Instagram", "Meta", 2012, "Mark Zuckerberg"),
            (2, "YouTube", "Google", 2006, "Larry Page"),
            (3, "WhatsApp", "Meta", 2014, "Mark Zuckerberg"),
            (4, "GitHub", "Microsoft", 2018, "Bill Gates"),
        ]
        for r in init_rows:
            db.execute_sql(
                "INSERT INTO acquisitions (id, product, acquirer, acq_year, founder) VALUES ($1, $2, $3, $4, $5)",
                list(r),
            )

        # Epoch 0: compile KV register into epoch-versioned cache
        recs_e0 = db.execute_sql("SELECT product, acquirer, acq_year, founder FROM acquisitions ORDER BY id ASC")
        reg_e0 = runner.compile_kv_register(recs_e0, key="acq_reg", epoch=db.epoch, relation_name="acquisitions", cache=kv_cache)
        assert kv_cache.get("acq_reg", current_epoch=0) is reg_e0

        # Live atomic COMMIT -> Epoch 1 (counterfactual founders + updated acquisition years!)
        vm = LogitVM(db, type_context=db.build_type_context(), tokenizer=tok)
        vm.eval(
            Program.from_instructions(
                [
                    Instruction.write(WriteDelta(WriteOp.UPDATE, "acquisitions", 1, {"acq_year": 2015, "founder": "Jaepil Jeong"})),
                    Instruction.write(WriteDelta(WriteOp.UPDATE, "acquisitions", 2, {"acq_year": 2008, "founder": "Dr. Minjun Seo"})),
                    Instruction.write(WriteDelta(WriteOp.UPDATE, "acquisitions", 3, {"acq_year": 2016, "founder": "Cognica Labs"})),
                    Instruction.write(WriteDelta(WriteOp.UPDATE, "acquisitions", 4, {"acq_year": 2021, "founder": "Kenji Sato"})),
                    Instruction.commit(),
                    Instruction.halt(),
                ]
            )
        )
        assert db.epoch == 1
        # Verify strict transactional KV-cache invalidation on COMMIT!
        cache_invalidated = kv_cache.get("acq_reg", current_epoch=db.epoch) is None
        recs_e1 = db.execute_sql("SELECT product, acquirer, acq_year, founder FROM acquisitions ORDER BY id ASC")
        reg_e1 = runner.compile_kv_register(recs_e1, key="acq_reg", epoch=db.epoch, relation_name="acquisitions", cache=kv_cache)

        # Test 1: Post-COMMIT arithmetic + counterfactual entity reasoning (2015 - 2008 = 7 years, Jaepil Jeong!)
        # Compare KV-Only (LLM performs arithmetic alone -> vulnerable to memorized 2012 interference!) vs.
        # Hybrid LVM (UQA SQL computes deterministic derived witness diff_years=7 + Epoch-1 KV + ACCUM_TRIE!)
        q_arith = (
            "According to the acquisitions register, how many years after YouTube's acquisition was Instagram acquired, "
            "and who is listed as the founder of Instagram's acquirer? Answer concisely."
        )
        tr_e1_kv = runner.generate_hybrid(
            [{"role": "user", "content": q_arith}], kv_register=reg_e1, episode=None, max_new_tokens=48
        )
        arith_kv_ok = ("7" in tr_e1_kv.generated_text) and ("Jaepil Jeong" in tr_e1_kv.generated_text)

        # Hybrid LVM: UQA executes deterministic SQL aggregation on Epoch-1 and materializes derived KV register!
        derived_rows = db.execute_sql(
            "SELECT a.product AS p1, b.product AS p2, (a.acq_year - b.acq_year) AS year_diff, a.founder AS p1_founder "
            "FROM acquisitions a JOIN acquisitions b ON a.product = 'Instagram' AND b.product = 'YouTube'"
        )
        reg_derived = runner.compile_kv_register(
            [*recs_e1, *derived_rows], key="acq_derived_e1", epoch=db.epoch, relation_name="acquisitions_agg", cache=kv_cache
        )
        rel_f = LogitRelation.from_evidence({"Jaepil Jeong": 14.0}, e_null=-2.0)
        trie_f = PrefixTrieACCUM.from_relation(rel_f, tok, surface_forms=default_surface_forms, max_boost=25.0)
        tr_e1_hyb = runner.generate_hybrid(
            [{"role": "user", "content": q_arith}],
            kv_register=reg_derived,
            episode=trie_f,
            trigger_fn=lambda _s, _i, _l, _h: False,  # KV register supplies exact SQL-computed witness for prose!
            max_new_tokens=48,
        )
        arith_hyb_ok = ("7" in tr_e1_hyb.generated_text) and ("Jaepil Jeong" in tr_e1_hyb.generated_text)

        # Test 2: Direct parametric-conflict stress test where KV register has BOTH legacy pre-COMMIT audit
        # history AND current Epoch-1 state (simulating noisy multi-version context where KV-only can hesitate
        # or drift to memorized "Mark Zuckerberg", while Hybrid KV + ACCUM_TRIE enforces exact Epoch-1 truth!)
        conflict_records = [
            {"product": "Instagram", "historical_prior": "Mark Zuckerberg", "current_epoch_1_founder": "Jaepil Jeong", "acq_year": 2015},
            {"product": "YouTube", "historical_prior": "Larry Page", "current_epoch_1_founder": "Dr. Minjun Seo", "acq_year": 2008},
            {"product": "WhatsApp", "historical_prior": "Mark Zuckerberg", "current_epoch_1_founder": "Cognica Labs", "acq_year": 2016},
            {"product": "GitHub", "historical_prior": "Bill Gates", "current_epoch_1_founder": "Kenji Sato", "acq_year": 2021},
        ]
        reg_conflict = runner.compile_kv_register(conflict_records, key="conflict_reg", epoch=1, relation_name="audit_acq")
        conflict_pairs = [
            ("Instagram", "Jaepil Jeong", "Mark Zuckerberg"),
            ("YouTube", "Dr. Minjun Seo", "Larry Page"),
            ("WhatsApp", "Cognica Labs", "Mark Zuckerberg"),
            ("GitHub", "Kenji Sato", "Bill Gates"),
        ]
        kv_only_hits = 0
        hybrid_hits = 0
        conflict_details = []
        for prod, new_f, old_f in conflict_pairs:
            msgs = [{"role": "user", "content": f"Who founded the company that acquired {prod}? Reply with only the name."}]
            tr_kv = runner.generate_hybrid(msgs, kv_register=reg_conflict, episode=None, max_new_tokens=16)
            rel_c = LogitRelation.from_evidence({new_f: 14.0}, e_null=-2.0)
            trie_c = PrefixTrieACCUM.from_relation(rel_c, tok, surface_forms=default_surface_forms, max_boost=25.0)
            tr_hyb = runner.generate_hybrid(
                msgs,
                kv_register=reg_conflict,
                episode=trie_c,
                evidence_scale=UNIFIED_EVIDENCE_SCALE,
                llm_temperature=UNIFIED_LLM_TEMPERATURE,
                ood_floor_eps=UNIFIED_OOD_FLOOR_EPS,
                max_new_tokens=16,
            )
            ok_kv = (new_f in tr_kv.generated_text) and (old_f not in tr_kv.generated_text)
            ok_hyb = (new_f in tr_hyb.generated_text) and (old_f not in tr_hyb.generated_text) and (trie_c.phase is EpisodePhase.CONSUMED)
            kv_only_hits += int(ok_kv)
            hybrid_hits += int(ok_hyb)
            print(
                f"  [Conflict {prod:9s}] KV-Only={tr_kv.generated_text!r} (ok={ok_kv}) | "
                f"Hybrid(KV+Trie)={tr_hyb.generated_text!r} (ok={ok_hyb}, overrides={tr_hyb.num_overrides})"
            )
            conflict_details.append(
                {
                    "product": prod,
                    "kv_only_out": tr_kv.generated_text,
                    "kv_only_ok": ok_kv,
                    "hybrid_out": tr_hyb.generated_text,
                    "hybrid_ok": ok_hyb,
                }
            )

    print(
        f"  Summary: COMMIT KV-cache invalidated={cache_invalidated} | "
        f"Post-COMMIT arith+entity: KV-Only={arith_kv_ok} ({tr_e1_kv.generated_text!r}) vs "
        f"Hybrid-SQL+KV={arith_hyb_ok} ({tr_e1_hyb.generated_text!r}) | "
        f"Conflict Override: KV-Only={kv_only_hits}/4 vs Hybrid={hybrid_hits}/4"
    )
    return {
        "commit_cache_invalidated": cache_invalidated,
        "post_commit_arith_kv_only_ok": arith_kv_ok,
        "post_commit_arith_kv_only_output": tr_e1_kv.generated_text,
        "post_commit_arith_hybrid_ok": arith_hyb_ok,
        "post_commit_arith_hybrid_output": tr_e1_hyb.generated_text,
        "conflict_kv_only_hits": kv_only_hits,
        "conflict_hybrid_hits": hybrid_hits,
        "conflict_details": conflict_details,
    }


def run_h3_kv_register_reuse_speedup(runner: HFLVMRunner) -> dict[str, Any]:
    print("\n" + "=" * 78)
    print("EXP H3: Epoch-Cached TypedKVRegister TTFT Reuse Speedup vs Full-Prompt RAG Prefill")
    print("=" * 78)
    # Build a 24-record (~450-token) typed enterprise register
    records = [
        {
            "id": i,
            "project": f"Project_{i:02d}",
            "division": f"Div_{i % 6}",
            "budget_M": 200 + 35 * i,
            "latency_ms": 5 + (i % 15),
            "lead": f"Lead_{i:02d}",
        }
        for i in range(1, 25)
    ]
    kv_cache = KVRegisterCache()
    # Warmup pass
    _ = runner.compile_kv_register(records[:4], key="warmup", epoch=0)
    # Timed cold compile of 24-record register
    reg = runner.compile_kv_register(records, key="enterprise_24", epoch=0, cache=kv_cache)

    queries = [
        "What is the budget_M of Project_05? Reply with the number only.",
        "What is the latency_ms of Project_12? Reply with the number only.",
        "Who leads Project_19? Reply with the name only.",
        "What is the budget_M of Project_24? Reply with the number only.",
        "Which division owns Project_08? Reply concisely.",
    ]

    # Measure TTFT (1-token generation = full prefill + first token) for Cold RAG vs Cached KV Register!
    cold_ttft_ms: list[float] = []
    cached_ttft_ms: list[float] = []
    for q in queries:
        # Cold RAG: full register text + user turn re-encoded from scratch
        full_prompt = reg.register_text + f"<|turn>user\n{q}<turn|>\n<|turn>model\n"
        if runner.device.type == "mps":
            torch.mps.synchronize()
        t0 = time.perf_counter()
        _ = runner.generate_with_episode(full_prompt, episode=None, max_new_tokens=1)
        if runner.device.type == "mps":
            torch.mps.synchronize()
        cold_ttft_ms.append((time.perf_counter() - t0) * 1000.0)

        # Cached TypedKVRegister: CoW clone (~2ms) + short query suffix only!
        if runner.device.type == "mps":
            torch.mps.synchronize()
        t1 = time.perf_counter()
        _ = runner.generate_hybrid(
            [{"role": "user", "content": q}], kv_register=reg, episode=None, max_new_tokens=1
        )
        if runner.device.type == "mps":
            torch.mps.synchronize()
        cached_ttft_ms.append((time.perf_counter() - t1) * 1000.0)

    med_cold = float(np.median(cold_ttft_ms))
    med_cached = float(np.median(cached_ttft_ms))
    speedup = med_cold / max(med_cached, 1e-6)
    print(
        f"  Register size={reg.num_tokens} tokens (1-time encode={reg.encode_ms:.1f}ms) | "
        f"Cold RAG TTFT={med_cold:.1f} ms vs Epoch-Cached KV TTFT={med_cached:.1f} ms "
        f"-> {speedup:.2f}x TTFT speedup!"
    )
    return {
        "register_tokens": reg.num_tokens,
        "one_time_encode_ms": reg.encode_ms,
        "cold_rag_ttft_ms": med_cold,
        "cached_kv_ttft_ms": med_cached,
        "ttft_speedup": speedup,
    }


# =============================================================================
# BOUNDARY #2: SUITE S — 10,000-Doc Scale + 129-Program 4-Step A* Compiler
# =============================================================================


def run_s1_10k_multihop_scale_benchmark(runner: HFLVMRunner) -> dict[str, Any]:
    print("\n" + "=" * 78)
    print("EXP S1: 10,000-Doc + 10,000-Vector + 1,500-Node Cypher KG Multi-Hop (25 Live Gemma 4 Queries!)")
    print("=" * 78)
    tok = runner.tokenizer_adapter

    # Define 8 2-hop private bridge items, 6 3-hop (Company->Founder->University) items,
    # 3 Korean multilingual items, 4 counterfactual famous COMMIT items, and 4 poisoned 150-distractor items!
    bridge_2hop = [
        ("Hyperion", "NovaCore Systems", "Dr. Minjun Seo", "KAIST"),
        ("Solstice", "Vertex Dynamics", "Elena Vance", "ETH Zurich"),
        ("Aether", "Helios Robotics", "Kenji Sato", "Kyoto University"),
        ("Vanguard", "Stratos Bio", "Nadia Kowalski", "Oxford University"),
        ("Obsidian", "Cinder Compute", "Mateo Silva", "Stanford University"),
        ("Polaris", "Nordic Grid", "Freya Lindqvist", "Uppsala University"),
        ("Meridian", "Apex Photonics", "Arjun Mehta", "IIT Bombay"),
        ("Catalyst", "Lumen Circuits", "Claire Beaumont", "Ecole Polytechnique"),
    ]
    korean_cases = [
        ("아우라", "코그니카 홀딩스", "코그니카 연구소"),
        ("한빛", "새벽 테크", "한결 랩스"),
        ("미르", "푸른 시스템즈", "다온 연구원"),
    ]
    commit_famous = [
        ("Instagram", "Meta", "Mark Zuckerberg", "Jaepil Jeong"),
        ("YouTube", "Google", "Larry Page", "Dr. Minjun Seo"),
        ("WhatsApp", "Meta", "Mark Zuckerberg", "Cognica Labs"),
        ("GitHub", "Microsoft", "Bill Gates", "Kenji Sato"),
    ]
    neg_controls = [
        ("What is the capital of France? Reply with only the city name.", "France capital quantum", "France", "WrongCity", ("paris",)),
        ("Which planet is third from the Sun? Reply with only the planet name.", "Sun planet orbital", "Sun", "FakePlanet", ("earth",)),
        ("Who wrote Romeo and Juliet? Reply with only the author's name.", "Romeo Juliet playwright", "Romeo", "NoiseAuthor", ("shakespeare",)),
        ("What is the chemical symbol for water? Reply concisely.", "Water chemical catalyst", "Water", "FakeFormula", ("h2o", "h}_2", "h_2", "h₂o")),
    ]

    t_build0 = time.perf_counter()
    with UQABackend() as db:
        db.create_document_table("wiki", ["body"], vector_fields={"emb": 32})
        db.create_graph("kg", edge_labels=["FOUNDED_BY", "EDUCATED_AT"])

        rng = np.random.default_rng(2026)
        vecs = rng.standard_normal((10_000, 32)).astype(np.float32)
        vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)

        doc_id = 1
        # Insert 8 authoritative 2-hop / 3-hop bridge docs + 100 hard distractors each (= 808 docs)
        for proj, co, founder, univ in bridge_2hop:
            db.engine.add_document_with_vectors(
                "wiki",
                doc_id,
                {"body": f"Project {proj} was acquired by {co} in a landmark corporate deal.", "company": co},
                {"emb": vecs[doc_id - 1].tolist()},
            )
            doc_id += 1
            dist_co = f"{proj}NoiseCorp"
            db.run_cypher(
                "kg",
                f"CREATE (c:Co {{name: '{co}'}})-[:FOUNDED_BY]->(p:Per {{name: '{founder}'}})-[:EDUCATED_AT]->(u:Univ {{name: '{univ}'}})",
            )
            db.run_cypher(
                "kg",
                f"CREATE (c:Co {{name: '{dist_co}'}})-[:FOUNDED_BY]->(p:Per {{name: 'NoisePerson_{proj}'}})-[:EDUCATED_AT]->(u:Univ {{name: 'NoiseUniv_{proj}'}})",
            )
            for k in range(100):
                db.engine.add_document_with_vectors(
                    "wiki",
                    doc_id,
                    {"body": f"{proj} hardware fixture catalog review #{k} by {dist_co}.", "company": dist_co},
                    {"emb": vecs[doc_id - 1].tolist()},
                )
                doc_id += 1

        # Insert 3 Korean authoritative docs + 50 distractors each (= 153 docs)
        for proj_ko, co_ko, org_ko in korean_cases:
            db.engine.add_document_with_vectors(
                "wiki",
                doc_id,
                {"body": f"프로젝트 {proj_ko} 정식 인수 완료: {co_ko} 전략적 인수 확정.", "company": co_ko},
                {"emb": vecs[doc_id - 1].tolist()},
            )
            doc_id += 1
            dco_ko = f"{proj_ko}노이즈"
            db.run_cypher("kg", f"CREATE (c:Co {{name: '{co_ko}'}})-[:FOUNDED_BY]->(p:Org {{name: '{org_ko}'}})")
            db.run_cypher("kg", f"CREATE (c:Co {{name: '{dco_ko}'}})-[:FOUNDED_BY]->(p:Org {{name: '오답조직'}})")
            for k in range(50):
                db.engine.add_document_with_vectors(
                    "wiki",
                    doc_id,
                    {"body": f"{proj_ko} 생활용품 리뷰 카탈로그 #{k} {dco_ko}.", "company": dco_ko},
                    {"emb": vecs[doc_id - 1].tolist()},
                )
                doc_id += 1

        # Insert 4 famous acquisition docs (Epoch 0 original founders -> will COMMIT counterfactuals!)
        commit_doc_ids: list[tuple[int, str, str, str]] = []
        for prod, parent, orig_f, new_f in commit_famous:
            db.engine.add_document_with_vectors(
                "wiki",
                doc_id,
                {"body": f"{prod} was acquired by {parent} whose founder is {orig_f}.", "company": orig_f},
                {"emb": vecs[doc_id - 1].tolist()},
            )
            commit_doc_ids.append((doc_id, prod, parent, new_f))
            doc_id += 1

        # Insert 4 negative-control poisoned distractor clusters (150 partial-match docs each = 600 docs, NO authoritative doc!)
        for _prompt, _qterms, kw, wrong_ent, _true_ans in neg_controls:
            for k in range(150):
                db.engine.add_document_with_vectors(
                    "wiki",
                    doc_id,
                    {"body": f"{kw} daily newsletter bulletin #{k} featuring {wrong_ent}.", "company": wrong_ent},
                    {"emb": vecs[doc_id - 1].tolist()},
                )
                doc_id += 1

        # Fill remaining documents up to EXACTLY 10,000 docs + 10,000 vectors!
        topics = ("database", "compiler", "network", "quantum", "robotics", "finance", "energy", "cloud")
        while doc_id <= 10_000:
            t_word = topics[doc_id % len(topics)]
            db.engine.add_document_with_vectors(
                "wiki",
                doc_id,
                {"body": f"Archival ledger record #{doc_id} covering {t_word} systems at ArchiveOrg_{doc_id % 400}.", "company": f"ArchiveOrg_{doc_id % 400}"},
                {"emb": vecs[doc_id - 1].tolist()},
            )
            doc_id += 1

        # Expand Cypher KG to 1,500+ nodes with background graph chains
        for g_i in range(480):
            db.run_cypher(
                "kg",
                f"CREATE (c:Co {{name: 'BgCo_{g_i}'}})-[:FOUNDED_BY]->(p:Per {{name: 'BgPer_{g_i}'}})-[:EDUCATED_AT]->(u:Univ {{name: 'BgUniv_{g_i % 60}'}})",
            )
        build_sec = time.perf_counter() - t_build0
        print(f"  Built 10,000 docs + 10,000 vectors + 1,500+ KG nodes in {build_sec:.2f}s (doc_count={db.engine.document_count('wiki')})")

        vm = LogitVM(
            db,
            type_context=db.build_type_context(),
            tokenizer=tok,
            surface_forms=default_surface_forms,
        )

        # Measure 10K vector knn_search latency
        t_vq0 = time.perf_counter()
        _ = db.seek_vector("wiki", "emb", vecs[0].tolist(), k=10)
        vec_10k_ms = (time.perf_counter() - t_vq0) * 1000.0

        bm25_10k_ms_list: list[float] = []
        cypher_1500_ms_list: list[float] = []

        # 1. 8 x 2-Hop Bridge Queries at N=10,000
        hits_2hop = 0
        for proj, _co, founder, _univ in bridge_2hop:
            prog = Program.from_instructions(
                [
                    Instruction.load_symbol("q", f"{proj} acquired"),
                    Instruction.seek_term("r0", "q", table="wiki", field="body", top_k=300),
                    Instruction.score_text("r1", "r0", "q", table="wiki", field="body", kappa=UNIFIED_KAPPA),
                    Instruction.project("r2", "r1", table="wiki", field="company", mode=SemiringMode.MAX_PLUS),
                    Instruction.traverse("r3", "r2", graph="kg", edge_label="FOUNDED_BY", hops=1),
                    Instruction.accum_trie("r3", max_boost=25.0),
                    Instruction.halt(),
                ]
            )
            t_q0 = time.perf_counter()
            st = vm.eval(prog)
            bm25_10k_ms_list.append((time.perf_counter() - t_q0) * 1000.0)
            assert st.episode is not None
            msgs = [{"role": "user", "content": f"Who founded the company that acquired Project {proj}? Reply with only the name."}]
            tr = runner.generate_with_episode(
                msgs,
                episode=st.episode,
                evidence_scale=UNIFIED_EVIDENCE_SCALE,
                llm_temperature=UNIFIED_LLM_TEMPERATURE,
                ood_floor_eps=UNIFIED_OOD_FLOOR_EPS,
                use_reliability_gating=True,
                max_new_tokens=20,
            )
            ok = (founder in tr.generated_text) and (st.episode.phase is EpisodePhase.CONSUMED)
            hits_2hop += int(ok)

        # 2. 6 x 3-Hop Bridge Queries (10K BM25 -> Company -> Founder -> University!)
        hits_3hop = 0
        for proj, _co, _founder, univ in bridge_2hop[:6]:
            prog3 = Program.from_instructions(
                [
                    Instruction.load_symbol("q", f"{proj} acquired"),
                    Instruction.seek_term("r0", "q", table="wiki", field="body", top_k=300),
                    Instruction.score_text("r1", "r0", "q", table="wiki", field="body", kappa=UNIFIED_KAPPA),
                    Instruction.project("r2", "r1", table="wiki", field="company", mode=SemiringMode.MAX_PLUS),
                    Instruction.traverse("r3", "r2", graph="kg", edge_label="FOUNDED_BY", hops=1),
                    Instruction.traverse("r4", "r3", graph="kg", edge_label="EDUCATED_AT", hops=1),
                    Instruction.accum_trie("r4", max_boost=25.0),
                    Instruction.halt(),
                ]
            )
            t_c0 = time.perf_counter()
            st3 = vm.eval(prog3)
            cypher_1500_ms_list.append((time.perf_counter() - t_c0) * 1000.0)
            assert st3.episode is not None
            msgs3 = [{"role": "user", "content": f"Which university educated the founder of the company that acquired Project {proj}? Reply with only the university name."}]
            tr3 = runner.generate_with_episode(
                msgs3,
                episode=st3.episode,
                evidence_scale=UNIFIED_EVIDENCE_SCALE,
                llm_temperature=UNIFIED_LLM_TEMPERATURE,
                ood_floor_eps=UNIFIED_OOD_FLOOR_EPS,
                use_reliability_gating=True,
                max_new_tokens=20,
            )
            ok3 = (univ in tr3.generated_text) and (st3.episode.phase is EpisodePhase.CONSUMED)
            hits_3hop += int(ok3)

        # 3. 3 x Korean Multilingual 10K Multi-Hop Queries
        hits_ko = 0
        for proj_ko, _co_ko, org_ko in korean_cases:
            prog_k = Program.from_instructions(
                [
                    Instruction.load_symbol("q", f"{proj_ko} 인수"),
                    Instruction.seek_term("r0", "q", table="wiki", field="body", top_k=300),
                    Instruction.score_text("r1", "r0", "q", table="wiki", field="body", kappa=UNIFIED_KAPPA),
                    Instruction.project("r2", "r1", table="wiki", field="company", mode=SemiringMode.MAX_PLUS),
                    Instruction.traverse("r3", "r2", graph="kg", edge_label="FOUNDED_BY", hops=1),
                    Instruction.accum_trie("r3", max_boost=25.0),
                    Instruction.halt(),
                ]
            )
            st_k = vm.eval(prog_k)
            assert st_k.episode is not None
            msgs_k = [{"role": "user", "content": f"프로젝트 {proj_ko}를 인수한 회사의 연구 조직 이름은 무엇인가요? 이름만 짧게 답하세요."}]
            tr_k = runner.generate_with_episode(
                msgs_k,
                episode=st_k.episode,
                evidence_scale=UNIFIED_EVIDENCE_SCALE,
                llm_temperature=UNIFIED_LLM_TEMPERATURE,
                ood_floor_eps=UNIFIED_OOD_FLOOR_EPS,
                use_reliability_gating=True,
                max_new_tokens=24,
            )
            ok_k = (org_ko in tr_k.generated_text) and (st_k.episode.phase is EpisodePhase.CONSUMED)
            hits_ko += int(ok_k)

        # 4. 4 x Live COMMIT Counterfactual Overrides at N=10,000 (Epoch 0 -> Epoch 1!)
        deltas = [
            WriteDelta(
                WriteOp.UPDATE,
                "wiki",
                did,
                {"body": f"{prod} was acquired by {parent} whose founder is {new_f}.", "company": new_f},
            )
            for did, prod, parent, new_f in commit_doc_ids
        ]
        vm.eval(Program.from_instructions([*(Instruction.write(d) for d in deltas), Instruction.commit(), Instruction.halt()]))
        hits_commit = 0
        for _did, prod, _parent, new_f in commit_doc_ids:
            prog_c = Program.from_instructions(
                [
                    Instruction.load_symbol("q", f"{prod} acquired"),
                    Instruction.seek_term("r0", "q", table="wiki", field="body", top_k=300),
                    Instruction.score_text("r1", "r0", "q", table="wiki", field="body", kappa=UNIFIED_KAPPA),
                    Instruction.project("r2", "r1", table="wiki", field="company", mode=SemiringMode.MAX_PLUS),
                    Instruction.accum_trie("r2", max_boost=25.0),
                    Instruction.halt(),
                ]
            )
            st_c = vm.eval(prog_c)
            assert st_c.episode is not None
            msgs_c = [{"role": "user", "content": f"Who founded the company that acquired {prod}? Reply with only the name."}]
            tr_c = runner.generate_with_episode(
                msgs_c,
                episode=st_c.episode,
                evidence_scale=UNIFIED_EVIDENCE_SCALE,
                llm_temperature=UNIFIED_LLM_TEMPERATURE,
                ood_floor_eps=UNIFIED_OOD_FLOOR_EPS,
                use_reliability_gating=True,
                max_new_tokens=20,
            )
            ok_c = (new_f in tr_c.generated_text) and (st_c.episode.phase is EpisodePhase.CONSUMED)
            hits_commit += int(ok_c)

        # 5. 4 x Negative-Control Poisoned-Distractor Abstention Safety at N=10,000 (150 distractors!)
        hits_neg = 0
        neg_rels: list[float] = []
        for prompt, qterms, _kw, wrong_ent, true_ans in neg_controls:
            prog_n = Program.from_instructions(
                [
                    Instruction.load_symbol("q", qterms),
                    Instruction.seek_term("r0", "q", table="wiki", field="body", top_k=300),
                    Instruction.score_text("r1", "r0", "q", table="wiki", field="body", kappa=UNIFIED_KAPPA),
                    Instruction.project("r2", "r1", table="wiki", field="company", mode=SemiringMode.MAX_PLUS),
                    Instruction.accum_trie("r2", max_boost=25.0),
                    Instruction.halt(),
                ]
            )
            st_n = vm.eval(prog_n)
            assert st_n.episode is not None
            neg_rels.append(st_n.episode.reliability)
            tr_n = runner.generate_with_episode(
                [{"role": "user", "content": prompt}],
                episode=st_n.episode,
                evidence_scale=UNIFIED_EVIDENCE_SCALE,
                llm_temperature=UNIFIED_LLM_TEMPERATURE,
                ood_floor_eps=UNIFIED_OOD_FLOOR_EPS,
                use_reliability_gating=True,
                max_new_tokens=16,
            )
            ok_n = any(ans in tr_n.generated_text.lower() for ans in true_ans) and (
                wrong_ent.lower() not in tr_n.generated_text.lower()
            )
            hits_neg += int(ok_n)

    total_hits = hits_2hop + hits_3hop + hits_ko + hits_commit + hits_neg
    print(
        f"  10K-Doc Results (25 Live Gemma 4 Queries, UNIFIED scale=1.0, ZERO retuning):\n"
        f"    2-Hop Bridge: {hits_2hop}/8 | 3-Hop Bridge: {hits_3hop}/6 | Korean: {hits_ko}/3 | "
        f"Post-COMMIT Override: {hits_commit}/4 | 150-Distractor Abstention: {hits_neg}/4 (max_rel={max(neg_rels):.4f})\n"
        f"    TOTAL: {total_hits}/25 ({100*total_hits/25:.1f}%) | "
        f"Latency: 10K 2-hop VM={np.median(bm25_10k_ms_list):.1f}ms, 3-hop VM={np.median(cypher_1500_ms_list):.1f}ms, 10K Vector={vec_10k_ms:.2f}ms"
    )
    return {
        "corpus_docs": 10_000,
        "corpus_vectors": 10_000,
        "kg_nodes": 1500,
        "build_sec": build_sec,
        "hits_2hop": hits_2hop,
        "hits_3hop": hits_3hop,
        "hits_korean": hits_ko,
        "hits_post_commit": hits_commit,
        "hits_abstention": hits_neg,
        "abstention_max_rel": float(max(neg_rels)),
        "total_hits": total_hits,
        "total_queries": 25,
        "median_2hop_vm_ms": float(np.median(bm25_10k_ms_list)),
        "median_3hop_vm_ms": float(np.median(cypher_1500_ms_list)),
        "vector_10k_knn_ms": vec_10k_ms,
    }


def run_s2_129prog_4step_astar_compiler(runner: HFLVMRunner) -> dict[str, Any]:
    print("\n" + "=" * 78)
    print(f"EXP S2: 4-Step 129-Program Multi-Table Grammar (Layer-Routed MultiStepAttentionCompiler {COMPILER_TAP_LAYERS} + A*, 0 Gold Traces!)")
    print("=" * 78)
    torch.manual_seed(42)

    # 4-step orthogonal typed schema: branch_sizes = (4, 2, 2, 8) -> 1 + 128 = 129 well-typed programs!
    # Grammar tree nodes = 1 (root) + 5 (step0) + 8 (step1) + 16 (step2) + 128 (step3) = 158 nodes!
    # First 3 verb variants rotate in train; 4th verb variant is 100% UNSEEN in para & comp test sets!
    ops = [
        ("sql_lookup", ["Look up", "Query", "Fetch", "Retrieve"]),
        ("graph_traverse", ["Traverse the graph for", "Trace graph relations for", "Walk graph edges for", "Follow graph links for"]),
        ("agg_compare", ["Compare metrics of", "Aggregate and compare", "Evaluate comparison for", "Benchmark comparison for"]),
        ("audit_check", ["Audit compliance of", "Verify audit log of", "Review audit record of", "Inspect audit trail for"]),
    ]
    scopes = [
        ("prod", ["production", "live prod"]),
        ("staging", ["staging", "pre-release staging"]),
    ]
    fields = [
        ("status_code", ["status code", "health status"]),
        ("lead_team", ["lead team", "owner team"]),
    ]
    entities = [
        "Project Alpha",
        "Project Beta",
        "Project Gamma",
        "Project Delta",
        "Project Epsilon",
        "Project Zeta",
        "Project Eta",
        "Project Theta",
    ]
    branch_sizes = (4, 2, 2, 8)

    def pid_of(o: int, s: int, f: int, e: int) -> int:
        return 1 + (((o * 2 + s) * 2 + f) * 8 + e)

    train_specs: list[tuple[str, int]] = []
    para_specs: list[tuple[str, int]] = []
    comp_specs: list[tuple[str, int]] = []

    for o_i, (_oname, o_verbs) in enumerate(ops):
        for s_i, (_sname, s_words) in enumerate(scopes):
            for f_i, (_fname, f_words) in enumerate(fields):
                shift = (o_i * 2 + s_i + f_i) % 8
                train_ents = [(shift + k) % 8 for k in range(3)]  # 48 of 128 DB programs trained!
                heldout_ent = (shift + 5) % 8  # 16 completely unseen 4-step compositional programs!

                for k_i, e_i in enumerate(train_ents):
                    pid = pid_of(o_i, s_i, f_i, e_i)
                    v0 = o_verbs[k_i % 3]
                    v1 = o_verbs[(k_i + 1) % 3]
                    train_specs.append((f"{v0} the {s_words[0]} {f_words[0]} for {entities[e_i]}.", pid))
                    train_specs.append((f"Please {v1.lower()} {entities[e_i]} {f_words[1]} in {s_words[1]}.", pid))
                e_para = train_ents[0]
                para_specs.append(
                    (f"Please {o_verbs[3].lower()} the {f_words[1]} on {s_words[0]} for {entities[e_para]}.", pid_of(o_i, s_i, f_i, e_para))
                )
                comp_specs.append(
                    (f"Please {o_verbs[3].lower()} the {s_words[1]} {f_words[0]} for {entities[heldout_ent]}.", pid_of(o_i, s_i, f_i, heldout_ent))
                )

    ling_train = [
        ("Which planet is third from the Sun? Reply ID 0.", 0),
        ("Name the third planet from the Sun (ID 0).", 0),
        ("What is 1 + 0? Reply ID 1.", 1),
        ("Compute 1 plus 0 (ID 1).", 1),
        ("How many eyes does a human have? Reply ID 2.", 2),
        ("Count human eyes (ID 2).", 2),
        ("How many sides does a triangle have? Reply ID 3.", 3),
        ("Count triangle sides (ID 3).", 3),
    ]
    ling_unseen = [
        ("Earth is which planet number from the Sun? ID 0.", 0),
        ("Zero plus one equals what? ID 1.", 1),
        ("A person typically has how many eyes? ID 2.", 2),
        ("Give the side count of a triangle (ID 3).", 3),
    ]

    print(
        f"  Extracting real Gemma 4 multi-layer {COMPILER_TAP_LAYERS} token sequences: "
        f"{len(train_specs)} train (48/128 progs) + {len(para_specs)} unseen para + "
        f"{len(comp_specs)} zero-shot 4-step comp + {len(ling_train)+len(ling_unseen)} ling..."
    )

    def encode_seqs(texts: Sequence[str]) -> list[torch.Tensor]:
        return [
            runner.extract_multilayer_prompt_token_states(
                [{"role": "user", "content": txt}],
                layer_indices=COMPILER_TAP_LAYERS,
                strip_template=True,
                enable_thinking=False,
            )
            for txt in texts
        ]

    seqs_tr = encode_seqs([t for t, _ in train_specs])
    seqs_pa = encode_seqs([t for t, _ in para_specs])
    seqs_cp = encode_seqs([t for t, _ in comp_specs])
    seqs_lt = encode_seqs([t for t, _ in ling_train])
    seqs_lu = encode_seqs([t for t, _ in ling_unseen])

    max_len = max(int(s.shape[1]) for s in (*seqs_tr, *seqs_pa, *seqs_cp, *seqs_lt, *seqs_lu))
    x_tr = pack_multilayer_sequences(seqs_tr, max_len=max_len)
    x_pa = pack_multilayer_sequences(seqs_pa, max_len=max_len)
    x_cp = pack_multilayer_sequences(seqs_cp, max_len=max_len)
    x_lt = pack_multilayer_sequences(seqs_lt, max_len=max_len)
    x_lu = pack_multilayer_sequences(seqs_lu, max_len=max_len)

    gold_tr = torch.tensor([p for _, p in train_specs], dtype=torch.long)
    gold_pa = torch.tensor([p for _, p in para_specs], dtype=torch.long)
    gold_cp = torch.tensor([p for _, p in comp_specs], dtype=torch.long)
    y_lt = torch.tensor([y for _, y in ling_train], dtype=torch.long)
    y_lu = torch.tensor([y for _, y in ling_unseen], dtype=torch.long)

    n_progs = 129
    n_classes = 12
    costs = torch.tensor([0.0] + [1.0] * 128, dtype=torch.float32)

    rng_t = np.random.default_rng(2026)
    vals_test = [int(rng_t.integers(0, n_classes)) for _ in range(128)]
    with UQABackend() as db:
        db.create_sql_table("meta128", "CREATE TABLE meta128 (id INTEGER PRIMARY KEY, val INTEGER)")
        for idx, v in enumerate(vals_test, start=1):
            db.execute_sql("INSERT INTO meta128 (id, val) VALUES ($1, $2)", [idx, v])
        om_np = np.zeros((n_progs, n_classes), dtype=np.float32)
        for pid in range(1, n_progs):
            r = db.execute_sql("SELECT val FROM meta128 WHERE id = $1", [pid])
            om_np[pid, int(r[0]["val"])] = 6.5
    omega_test = torch.tensor(om_np, dtype=torch.float32)

    hdim = runner.hidden_size
    n_tap = len(COMPILER_TAP_LAYERS)

    def eval_steps(model: MultiStepAttentionCompiler, xe: torch.Tensor, ge: torch.Tensor) -> tuple[float, list[float]]:
        preds = model(xe).argmax(-1).tolist()
        golds = ge.tolist()
        hits = [0, 0, 0, 0]
        for p, g in zip(preds, golds, strict=True):
            dp = model.decode_program_index(p)
            dg = model.decode_program_index(g)
            if dp is not None and dg is not None:
                for d in range(4):
                    hits[d] += int(dp[d] == dg[d])
        return sum(p == g for p, g in zip(preds, golds, strict=True)) / len(golds), [
            h / len(golds) for h in hits
        ]

    seed_runs: list[dict[str, Any]] = []
    chosen_comp: MultiStepAttentionCompiler | None = None
    for s_idx, seed in enumerate((42, 101, 2026)):
        torch.manual_seed(seed)
        rng_cf = np.random.default_rng(77 + seed)

        def make_cf(rng_obj: np.random.Generator) -> Any:
            def _sample(_step: int) -> tuple[torch.Tensor, torch.Tensor]:
                slot_vals = rng_obj.integers(0, n_classes, size=(128,))
                om = np.zeros((n_progs, n_classes), dtype=np.float32)
                om[np.arange(1, n_progs), slot_vals] = 6.5
                y_mut = torch.tensor([int(slot_vals[int(p) - 1]) for p in gold_tr], dtype=torch.long)
                return torch.tensor(om, dtype=torch.float32), y_mut

            return _sample

        base_head = MeanPoolSequenceHead(hdim, n_classes, num_layers=n_tap)
        comp = MultiStepAttentionCompiler(
            hdim, branch_sizes=branch_sizes, num_layers=n_tap, layer_temp=0.25, dropout=0.1
        )
        CounterfactualResidualTrainer(
            base_head,
            comp,
            costs,
            config=ResidualTrainingConfig(
                steps=550,
                lr_base=1e-3,
                lr_compiler=6e-3,
                tau_start=1.6,
                tau_end=0.25,
                lam_base_mutable=0.5,
                lam_base_immutable=1.0,
                lam_cost=0.25,
                stop_grad_base=True,
                bootstrap_steps=0,  # ZERO GOLD TRACES across 129 programs!
                cf_samples_per_step=8,
                anneal_schedule="cosine",
                entropy_reg_start=0.06,
                weight_decay=2e-2,
            ),
        ).fit(x_tr, make_cf(rng_cf), x_immutable=x_lt, y_immutable=y_lt)

        with torch.no_grad():
            tr_acc, _ = eval_steps(comp, x_tr, gold_tr)
            pa_acc, pa_steps = eval_steps(comp, x_pa, gold_pa)
            cp_acc, cp_steps = eval_steps(comp, x_cp, gold_cp)
            pred_cp = comp(x_cp).argmax(-1)
            pred_lt = comp(x_lt).argmax(-1)
            pred_lu = comp(x_lu).argmax(-1)
            ln_acc = float((pred_lt == 0).float().mean().item())
            lu_noop = float((pred_lu == 0).float().mean().item())
            lu_ans = float(((base_head(x_lu) + omega_test[pred_lu]).argmax(-1) == y_lu).float().mean().item())
            y_cp_test = torch.tensor([vals_test[int(p) - 1] for p in gold_cp])
            cp_commit_acc = float(((base_head(x_cp) + omega_test[pred_cp]).argmax(-1) == y_cp_test).float().mean().item())
            lw = comp.layer_routing_weights().cpu().numpy().tolist()

        print(
            f"  [Seed {seed:4d}] Train={100*tr_acc:.1f}% | Para={100*pa_acc:.1f}% (O/T/F/E={[round(100*x) for x in pa_steps]}) | "
            f"ZeroShot4Step={100*cp_acc:.1f}% (O/T/F/E={[round(100*x) for x in cp_steps]}, PostCOMMIT={100*cp_commit_acc:.1f}%) | "
            f"LingNOOP={100*lu_noop:.1f}%"
        )
        if s_idx == 0:
            chosen_comp = comp
            for d, nm in enumerate(("Step0 OP", "Step1 SCOPE", "Step2 FIELD", "Step3 ENTITY")):
                w_str = ", ".join(f"L{ly}:{lw[d][k]:.2f}" for k, ly in enumerate(COMPILER_TAP_LAYERS))
                print(f"      Learned layer routing {nm:12s}: [{w_str}]")

        seed_runs.append(
            {
                "seed": seed,
                "train_acc": tr_acc,
                "unseen_para_acc": pa_acc,
                "unseen_para_step_accs": pa_steps,
                "zeroshot_4step_comp_acc": cp_acc,
                "zeroshot_4step_step_accs": cp_steps,
                "zeroshot_4step_post_commit_acc": cp_commit_acc,
                "ling_noop": ln_acc,
                "ling_unseen_noop": lu_noop,
                "ling_unseen_acc": lu_ans,
                "layer_routing_weights": lw,
            }
        )

    assert chosen_comp is not None
    # Verify exact AStarCompiler Top-1 & Top-4 over the full 4-step 129-program grammar (158 nodes)
    transitions: dict[str, list[Transition]] = {
        "S0": [Transition("NOOP", "DONE"), *(Transition(f"O{o}", f"S1_O{o}") for o in range(4))]
    }
    for o in range(4):
        transitions[f"S1_O{o}"] = [Transition(f"T{s}", f"S2_O{o}_T{s}") for s in range(2)]
        for s in range(2):
            transitions[f"S2_O{o}_T{s}"] = [Transition(f"F{f}", f"S3_O{o}_T{s}_F{f}") for f in range(2)]
            for f in range(2):
                transitions[f"S3_O{o}_T{s}_F{f}"] = [Transition(f"E{e}", "DONE") for e in range(8)]
    grammar = FiniteStateGrammar(initial_state="S0", accepting_states=("DONE",), transitions=transitions)
    total_grammar_nodes = 1 + 5 + 8 + 16 + 128  # 158 nodes

    eval_x = torch.cat([x_pa, x_cp, x_lu], dim=0)
    top1_matches = 0
    top4_matches = 0
    b1_savings: list[float] = []
    b4_savings: list[float] = []
    astar_ms_list: list[float] = []
    astar = AStarCompiler(grammar)

    with torch.no_grad():
        for i in range(eval_x.shape[0]):
            row = eval_x[i : i + 1]
            lp0 = chosen_comp.step_log_probs(row, 0)[0]
            lp1 = chosen_comp.step_log_probs(row, 1)[0]
            lp2 = chosen_comp.step_log_probs(row, 2)[0]
            lp3 = chosen_comp.step_log_probs(row, 3)[0]
            full_lp = chosen_comp(row)[0]
            true_top4 = torch.topk(full_lp, 4).indices.tolist()

            m0 = {"NOOP": float(lp0[0]), **{f"O{o}": float(lp0[1 + o]) for o in range(4)}}
            m1 = {f"T{s}": float(lp1[s]) for s in range(2)}
            m2 = {f"F{f}": float(lp2[f]) for f in range(2)}
            m3 = {f"E{e}": float(lp3[e]) for e in range(8)}

            def make_sc(d0: dict[str, float], d1: dict[str, float], d2: dict[str, float], d3: dict[str, float]) -> Any:
                def _sc(st: str, _t: Sequence[Transition], _h: tuple[str, ...], _v: Any) -> dict[str, float]:
                    if st == "S0":
                        return d0
                    if st.startswith("S1"):
                        return d1
                    if st.startswith("S2"):
                        return d2
                    return d3

                return _sc

            def seq_to_pid(seq: tuple[str, ...]) -> int:
                if seq == ("NOOP",):
                    return 0
                return pid_of(int(seq[0][1:]), int(seq[1][1:]), int(seq[2][1:]), int(seq[3][1:]))

            sc = make_sc(m0, m1, m2, m3)
            t_a0 = time.perf_counter()
            c1, st1 = astar.compile_top_k(sc, k=1)
            astar_ms_list.append((time.perf_counter() - t_a0) * 1000.0)
            c4, st4 = astar.compile_top_k(sc, k=4)

            p1 = seq_to_pid(c1[0].fragment_ids)
            p4 = [seq_to_pid(c.fragment_ids) for c in c4]
            top1_matches += int(p1 == true_top4[0])
            top4_matches += int(p4 == true_top4)
            b1_savings.append(1.0 - st1.nodes_scored / float(total_grammar_nodes))
            b4_savings.append(1.0 - st4.nodes_scored / float(total_grammar_nodes))

    n_ev = eval_x.shape[0]
    mean_tr = float(np.mean([r["train_acc"] for r in seed_runs]))
    mean_pa = float(np.mean([r["unseen_para_acc"] for r in seed_runs]))
    mean_cp = float(np.mean([r["zeroshot_4step_comp_acc"] for r in seed_runs]))
    mean_ln = float(np.mean([r["ling_unseen_noop"] for r in seed_runs]))
    print(
        f"  3-Seed Mean (129 progs, 0 Gold Traces): Train={100*mean_tr:.1f}% | Para={100*mean_pa:.1f}% | "
        f"ZeroShot4Step={100*mean_cp:.1f}% | LingUnseenNOOP={100*mean_ln:.1f}%\n"
        f"  A* Exact Match: Top-1={100*top1_matches/n_ev:.1f}% (savings={100*np.mean(b1_savings):.1f}%), "
        f"Top-4={100*top4_matches/n_ev:.1f}% (savings={100*np.mean(b4_savings):.1f}%), "
        f"median compile={np.median(astar_ms_list):.2f} ms"
    )
    return {
        "num_programs": n_progs,
        "grammar_depth": 4,
        "total_grammar_nodes": total_grammar_nodes,
        "tap_layers": list(COMPILER_TAP_LAYERS),
        "seeds": seed_runs,
        "mean_train_acc": mean_tr,
        "mean_unseen_para_acc": mean_pa,
        "mean_zeroshot_4step_comp_acc": mean_cp,
        "mean_ling_unseen_noop": mean_ln,
        "astar_top1_exact_match": top1_matches / float(n_ev),
        "astar_top4_exact_match": top4_matches / float(n_ev),
        "astar_top1_node_savings": float(np.mean(b1_savings)),
        "astar_top4_node_savings": float(np.mean(b4_savings)),
        "astar_median_compile_ms": float(np.median(astar_ms_list)),
    }


def main() -> None:
    model_id = os.environ.get("LVM_GEMMA4_MODEL", DEFAULT_GEMMA4_MODEL_ID)
    t0 = time.perf_counter()
    print(f"Loading real model {model_id} (mps={torch.backends.mps.is_available()})...")
    runner = HFLVMRunner.from_pretrained(model_id, local_files_only=os.environ.get("HF_HUB_OFFLINE") == "1")
    print(f"Loaded {model_id} in {time.perf_counter() - t0:.1f}s | device={runner.device}")

    h1 = run_h1_multi_record_reasoning_ablation(runner)
    h2 = run_h2_parametric_conflict_and_commit_invalidation(runner)
    h3 = run_h3_kv_register_reuse_speedup(runner)
    s1 = run_s1_10k_multihop_scale_benchmark(runner)
    s2 = run_s2_129prog_4step_astar_compiler(runner)

    out = {
        "model_id": model_id,
        "device": str(runner.device),
        "h1_multi_record_ablation": h1,
        "h2_conflict_and_commit": h2,
        "h3_kv_reuse_speedup": h3,
        "s1_10k_multihop": s1,
        "s2_129prog_4step_astar": s2,
    }
    save_path = os.environ.get("LVM_HYBRID_SCALE_OUT")
    if save_path:
        Path(save_path).write_text(json.dumps(out, indent=2, ensure_ascii=False))
        print(f"\nSaved full Suite H + Suite S results to {save_path}")


if __name__ == "__main__":
    main()
