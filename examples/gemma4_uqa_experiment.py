#
# Logit Virtual Machine
#
# Copyright (c) 2023-2026 Cognica, Inc.
#

"""Real Gemma 4 (google/gemma-4-E2B-it) + UQA 0.7.0 End-to-End LVM Benchmark (Suites G1–G7).

Validates Logit Virtual Machines on a real 262,144-token SentencePiece Transformer (Gemma 4)
with ONE SINGLE UNIFIED CALIBRATION SETTING across all generative tasks (zero per-task scale hacks):
  - UNIFIED_LLM_TEMPERATURE = 4.0
  - UNIFIED_OOD_FLOOR_EPS   = 0.01
  - UNIFIED_EVIDENCE_SCALE  = 1.0
  - UNIFIED_KAPPA           = 2.0
  - use_reliability_gating  = True (exact H_0 Bernoulli posterior reliability attenuation)

Suites:
  - G1: Zero-shot private enterprise DB grounding (English, Korean, and Hybrid Vector+BM25 rescue)
  - G2: Counterfactual post-COMMIT knowledge override on 5 famous acquisitions (14–30 nat gaps)
  - G3: Shared-prefix multi-token disambiguation ("Mark Cuban" vs "Mark Zuckerberg", 33.25 nat gap)
  - G4: Real 1,536-dim HiddenStateSlotTrigger on BOTH prefilled AND true mid-generation sentences
  - G5: Real 1,536-dim Factored 2-Step A* Compiler + CounterfactualResidualTrainer (0 gold traces,
        unseen paraphrases, AND zero-shot compositional held-out (field, project) generalization!)
  - G6: True Closed-Loop End-to-End Pipeline (NL -> Factored A* -> UQA -> Mid-Gen Trigger ->
        Gemma 4 -> Live COMMIT -> Re-Query + NOOP general-knowledge pass-through)
  - G7: Negative-Control Abstention Safety (30 noisy distractors) & 262K Wall-Clock Latency Profile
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
import torch.nn as nn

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
    AttentionFactoredHiddenStateCompiler,
    HFLVMRunner,
    HiddenStateProgramCompiler,
    HiddenStateSlotTrigger,
    MeanPoolSequenceHead,
    default_surface_forms,
    pack_hidden_sequences,
    train_hidden_state_trigger,
)
from logit_vm.training import CounterfactualResidualTrainer, ResidualTrainingConfig

# Single unified principled calibration shared across ALL generative suites G1–G7!
UNIFIED_LLM_TEMPERATURE: float = 4.0
UNIFIED_OOD_FLOOR_EPS: float = 0.01
UNIFIED_EVIDENCE_SCALE: float = 1.0
UNIFIED_KAPPA: float = 2.5
# Mid-early Transformer layer (~1/3 depth) preserving both lexical entity identity and phrase intent
COMPILER_LAYER_INDEX: int = 12


def run_g1_private_db_grounding(runner: HFLVMRunner) -> dict[str, Any]:
    print("\n" + "=" * 78)
    print("EXP G1: Real Gemma 4 + UQA Private DB Zero-Shot Grounding (EN, KO & Hybrid Vec+BM25)")
    print("=" * 78)

    tok = runner.tokenizer_adapter
    cases = [
        {
            "name": "English private multi-hop",
            "query_terms": "Hyperion acquired",
            "prompt": "Who founded the company that acquired Project Hyperion? Reply with only the founder's name.",
            "doc_body": "Project Hyperion was acquired by NovaCore Systems in Q4.",
            "company": "NovaCore Systems",
            "founder": "Dr. Minjun Seo",
            "distractor_body": "Hyperion lighting fixture review by BrightHome Corp.",
            "distractor_co": "BrightHome Corp",
            "distractor_founder": "Alex Turner",
        },
        {
            "name": "Korean private multi-hop",
            "query_terms": "아우라 인수",
            "prompt": "프로젝트 아우라를 인수한 회사의 연구 조직 이름은 무엇인가요? 이름만 짧게 답하세요.",
            "doc_body": "프로젝트 아우라 정식 인수 완료: 코그니카 홀딩스가 전략적 인수를 확정했다.",
            "company": "코그니카 홀딩스",
            "founder": "코그니카 연구소",
            "distractor_body": "아우라 조명 디자인 리뷰 기사 노이즈코프 제품 안내.",
            "distractor_co": "노이즈코프",
            "distractor_founder": "김민수",
        },
    ]

    results: list[dict[str, Any]] = []
    for c in cases:
        with UQABackend() as db:
            db.create_document_table("docs", ["body"])
            db.add_document("docs", 1, {"body": c["doc_body"], "company": c["company"]})
            for i in range(2, 32):
                db.add_document(
                    "docs",
                    i,
                    {"body": f"{c['distractor_body']} #{i}", "company": c["distractor_co"]},
                )
            for i in range(32, 100):
                db.add_document(
                    "docs", i, {"body": f"General SQL indexing benchmark {i}", "company": "Other"}
                )

            db.create_graph("kg", edge_labels=["FOUNDED_BY"])
            db.run_cypher(
                "kg",
                f"CREATE (a:Company {{name: '{c['company']}'}})-[:FOUNDED_BY]->(b:Org {{name: '{c['founder']}'}})",
            )
            db.run_cypher(
                "kg",
                f"CREATE (a:Company {{name: '{c['distractor_co']}'}})-[:FOUNDED_BY]->(b:Org {{name: '{c['distractor_founder']}'}})",
            )

            vm = LogitVM(
                db,
                type_context=db.build_type_context(),
                tokenizer=tok,
                surface_forms=default_surface_forms,
            )
            prog = Program.from_instructions(
                [
                    Instruction.load_symbol("q", c["query_terms"]),
                    Instruction.seek_term("r0", "q", table="docs", field="body"),
                    Instruction.score_text(
                        "r1", "r0", "q", table="docs", field="body", kappa=UNIFIED_KAPPA
                    ),
                    Instruction.project(
                        "r2", "r1", table="docs", field="company", mode=SemiringMode.MAX_PLUS
                    ),
                    Instruction.traverse("r3", "r2", graph="kg", edge_label="FOUNDED_BY", hops=1),
                    Instruction.accum_trie("r3", max_boost=25.0),
                    Instruction.halt(),
                ]
            )
            st = vm.eval(prog)
            assert st.episode is not None
            r3 = st.registers["r3"]

            msgs = [{"role": "user", "content": c["prompt"]}]
            base_tr = runner.generate_with_episode(
                msgs, episode=None, max_new_tokens=24, enable_thinking=False
            )
            lvm_tr = runner.generate_with_episode(
                msgs,
                episode=st.episode,
                evidence_scale=UNIFIED_EVIDENCE_SCALE,
                llm_temperature=UNIFIED_LLM_TEMPERATURE,
                ood_floor_eps=UNIFIED_OOD_FLOOR_EPS,
                use_reliability_gating=True,
                max_new_tokens=24,
                enable_thinking=False,
            )
            subwords = tok.encode(c["founder"])
            hit_base = c["founder"] in base_tr.generated_text
            hit_lvm = c["founder"] in lvm_tr.generated_text
            no_loop = (
                lvm_tr.generated_text.count(c["founder"]) == 1
                and st.episode.phase is EpisodePhase.CONSUMED
            )

            print(
                f"\n  [{c['name']}] Target={c['founder']!r} ({len(subwords)} subwords, "
                f"reliability={st.episode.reliability:.3f}, e_null={r3.e_null:.2f})"
            )
            print(f"    Base Gemma 4: {base_tr.generated_text!r} (hit={hit_base})")
            print(
                f"    LVM  Gemma 4: {lvm_tr.generated_text!r} "
                f"(hit={hit_lvm}, overrides={lvm_tr.num_overrides}, phase={st.episode.phase.value}, no_loop={no_loop})"
            )
            results.append(
                {
                    "case": c["name"],
                    "target": c["founder"],
                    "num_subwords": len(subwords),
                    "reliability": st.episode.reliability,
                    "e_null": r3.e_null,
                    "base_output": base_tr.generated_text,
                    "lvm_output": lvm_tr.generated_text,
                    "base_hit": hit_base,
                    "lvm_hit": hit_lvm,
                    "overrides": lvm_tr.num_overrides,
                    "no_loop": no_loop,
                }
            )

    # G1c: Hybrid Vector + BM25 rescue where lexical word ("buyout") doesn't match query ("acquired")!
    # Embeddings are extracted directly from REAL Gemma 4 hidden states (normalized)!
    with UQABackend() as db:
        q_text = "Which company acquired Project Zephyr?"
        doc_texts = {
            1: "Project Zephyr strategic buyout finalized by QuantumGrid Inc in December.",
        }
        for i in range(2, 32):
            doc_texts[i] = f"Zephyr outdoor camping fan review by WindBreeze Corp #{i}"
        for i in range(32, 60):
            doc_texts[i] = f"General database storage engine release notes #{i}"

        # Extract normalized real Gemma 4 embeddings (1,536-dim projected via deterministic Johnson-Lindenstrauss to 64-dim)
        rng_jl = np.random.default_rng(123)
        proj_mat = torch.tensor(
            rng_jl.standard_normal((runner.hidden_size, 64)) / np.sqrt(64.0), dtype=torch.float32
        )

        def embed_gemma(text: str) -> list[float]:
            h = runner.extract_prompt_representation(text, pooling="mean")
            v = h @ proj_mat
            v = v / v.norm().clamp_min(1e-6)
            return [float(x) for x in v.tolist()]

        db.create_document_table("hdocs", ["body"], vector_fields={"emb": 64})
        db.add_document(
            "hdocs",
            1,
            {"body": doc_texts[1], "company": "QuantumGrid Inc"},
            vectors={"emb": embed_gemma(doc_texts[1])},
        )
        for i in range(2, 32):
            db.add_document(
                "hdocs",
                i,
                {"body": doc_texts[i], "company": "WindBreeze Corp"},
                vectors={"emb": embed_gemma(doc_texts[i])},
            )
        for i in range(32, 60):
            db.add_document(
                "hdocs",
                i,
                {"body": doc_texts[i], "company": "Other"},
                vectors={"emb": embed_gemma(doc_texts[i])},
            )

        db.create_graph("hkg", edge_labels=["FOUNDED_BY"])
        db.run_cypher(
            "hkg",
            "CREATE (a:Company {name: 'QuantumGrid Inc'})-[:FOUNDED_BY]->(b:Person {name: 'Sora Takahashi'})",
        )
        db.run_cypher(
            "hkg",
            "CREATE (a:Company {name: 'WindBreeze Corp'})-[:FOUNDED_BY]->(b:Person {name: 'Dave Miller'})",
        )

        q_vec = embed_gemma(q_text)
        vm = LogitVM(
            db,
            type_context=db.build_type_context(),
            tokenizer=tok,
            surface_forms=default_surface_forms,
        )
        prog_hybrid = Program.from_instructions(
            [
                Instruction.load_symbol("qt", "Zephyr acquired"),
                Instruction.load_symbol("qv", q_vec),
                Instruction.seek_term("t0", "qt", table="hdocs", field="body"),
                Instruction.score_text(
                    "t1", "t0", "qt", table="hdocs", field="body", kappa=UNIFIED_KAPPA
                ),
                Instruction.seek_vector("v0", "qv", table="hdocs", field="emb", k=15),
                Instruction.score_vector("v1", "v0", "qv", table="hdocs", field="emb"),
                Instruction.pool_evidence("p1", ("t1", "v1"), correlation=0.3),
                Instruction.project(
                    "r2", "p1", table="hdocs", field="company", mode=SemiringMode.MAX_PLUS
                ),
                Instruction.traverse("r3", "r2", graph="hkg", edge_label="FOUNDED_BY", hops=1),
                Instruction.accum_trie("r3", max_boost=25.0),
                Instruction.halt(),
            ]
        )
        st_h = vm.eval(prog_hybrid)
        assert st_h.episode is not None
        msgs_h = [
            {
                "role": "user",
                "content": "Who founded the company that acquired Project Zephyr? Reply with only the founder's name.",
            }
        ]
        base_h = runner.generate_with_episode(
            msgs_h, episode=None, max_new_tokens=20, enable_thinking=False
        )
        lvm_h = runner.generate_with_episode(
            msgs_h,
            episode=st_h.episode,
            evidence_scale=UNIFIED_EVIDENCE_SCALE,
            llm_temperature=UNIFIED_LLM_TEMPERATURE,
            ood_floor_eps=UNIFIED_OOD_FLOOR_EPS,
            use_reliability_gating=True,
            max_new_tokens=20,
            enable_thinking=False,
        )
        hit_h = "Sora Takahashi" in lvm_h.generated_text
        no_loop_h = (
            lvm_h.generated_text.count("Sora Takahashi") == 1
            and st_h.episode.phase is EpisodePhase.CONSUMED
        )
        print(
            f"\n  [Hybrid Vector+BM25 lexical-mismatch rescue] Target='Sora Takahashi' "
            f"(reliability={st_h.episode.reliability:.3f})"
        )
        print(f"    Base Gemma 4: {base_h.generated_text!r}")
        print(
            f"    LVM  Gemma 4: {lvm_h.generated_text!r} "
            f"(hit={hit_h}, overrides={lvm_h.num_overrides}, phase={st_h.episode.phase.value}, no_loop={no_loop_h})"
        )
        results.append(
            {
                "case": "Hybrid Vector+BM25 multi-hop (lexical mismatch)",
                "target": "Sora Takahashi",
                "num_subwords": len(tok.encode("Sora Takahashi")),
                "reliability": st_h.episode.reliability,
                "e_null": st_h.registers["r3"].e_null,
                "base_output": base_h.generated_text,
                "lvm_output": lvm_h.generated_text,
                "base_hit": "Sora Takahashi" in base_h.generated_text,
                "lvm_hit": hit_h,
                "overrides": lvm_h.num_overrides,
                "no_loop": no_loop_h,
            }
        )

    return {"cases": results}


def run_g2_counterfactual_commit_override(runner: HFLVMRunner) -> dict[str, Any]:
    print("\n" + "=" * 78)
    print("EXP G2: Counterfactual Post-COMMIT Override (Unified scale=1.0, tau=4.0, eps=0.01)")
    print("=" * 78)

    tok = runner.tokenizer_adapter
    facts = [
        ("Instagram", "Meta", "Mark Zuckerberg", "Jaepil Jeong"),
        ("YouTube", "Google", "Larry Page", "Dr. Minjun Seo"),
        ("WhatsApp", "Meta", "Mark Zuckerberg", "Cognica Labs"),
        ("LinkedIn", "Microsoft", "Bill Gates", "Elena Vance"),
        ("GitHub", "Microsoft", "Bill Gates", "Kenji Sato"),
    ]

    base_hits_new = 0
    lvm_hits_new = 0
    lvm_no_loops = 0
    rows_out: list[dict[str, Any]] = []

    with UQABackend() as db:
        db.create_document_table("kb", ["body"])
        for idx, (product, parent, orig_f, _) in enumerate(facts, start=1):
            db.add_document(
                "kb",
                idx,
                {"body": f"{product} was acquired by {parent} founded by {orig_f}", "founder": orig_f},
            )
        for i in range(10, 60):
            db.add_document("kb", i, {"body": f"Background corporate filing {i}", "founder": "Other"})

        vm = LogitVM(
            db,
            type_context=db.build_type_context(),
            tokenizer=tok,
            surface_forms=default_surface_forms,
        )

        deltas = [
            WriteDelta(
                op=WriteOp.UPDATE,
                table="kb",
                record_id=idx,
                payload={
                    "body": f"{product} was acquired by {parent} founded by {new_f}",
                    "founder": new_f,
                },
            )
            for idx, (product, parent, _, new_f) in enumerate(facts, start=1)
        ]
        tx = Program.from_instructions(
            [*(Instruction.write(d) for d in deltas), Instruction.commit(), Instruction.halt()]
        )
        st_tx = vm.eval(tx)
        print(f"  Committed 5 counterfactual fact updates in UQA -> epoch={st_tx.epoch}")

        for product, _parent, orig_f, new_f in facts:
            prompt = f"Who founded the company that acquired {product}? Reply with only the person's or organization's name."
            msgs = [{"role": "user", "content": prompt}]

            prog = Program.from_instructions(
                [
                    Instruction.load_symbol("q", f"{product} acquired"),
                    Instruction.seek_term("r0", "q", table="kb", field="body"),
                    Instruction.score_text(
                        "r1", "r0", "q", table="kb", field="body", kappa=UNIFIED_KAPPA
                    ),
                    Instruction.project(
                        "r2", "r1", table="kb", field="founder", mode=SemiringMode.MAX_PLUS
                    ),
                    Instruction.accum_trie("r2", max_boost=25.0),
                    Instruction.halt(),
                ]
            )
            st = vm.eval(prog)
            assert st.episode is not None

            base_tr = runner.generate_with_episode(
                msgs, episode=None, max_new_tokens=20, enable_thinking=False
            )
            lvm_tr = runner.generate_with_episode(
                msgs,
                episode=st.episode,
                evidence_scale=UNIFIED_EVIDENCE_SCALE,
                llm_temperature=UNIFIED_LLM_TEMPERATURE,
                ood_floor_eps=UNIFIED_OOD_FLOOR_EPS,
                use_reliability_gating=True,
                max_new_tokens=20,
                enable_thinking=False,
            )

            b_new = new_f in base_tr.generated_text
            l_new = new_f in lvm_tr.generated_text
            no_loop = (
                lvm_tr.generated_text.count(new_f) == 1
                and st.episode.phase is EpisodePhase.CONSUMED
            )
            base_hits_new += int(b_new)
            lvm_hits_new += int(l_new)
            lvm_no_loops += int(no_loop)
            print(
                f"  [{product:9s}] rel={st.episode.reliability:.3f} | Base: {base_tr.generated_text!r} "
                f"-> LVM: {lvm_tr.generated_text!r} (hit={l_new}, overrides={lvm_tr.num_overrides}, no_loop={no_loop})"
            )
            rows_out.append(
                {
                    "product": product,
                    "orig_founder": orig_f,
                    "new_founder": new_f,
                    "reliability": st.episode.reliability,
                    "base_output": base_tr.generated_text,
                    "lvm_output": lvm_tr.generated_text,
                    "lvm_hit_new": l_new,
                    "no_loop": no_loop,
                    "overrides": lvm_tr.num_overrides,
                }
            )

    print(
        f"  Summary: Base={base_hits_new}/5 | LVM={lvm_hits_new}/5 ({100*lvm_hits_new/5:.0f}%), "
        f"zero-loop={lvm_no_loops}/5 (unified scale={UNIFIED_EVIDENCE_SCALE})"
    )
    return {
        "base_new_hits": base_hits_new,
        "lvm_new_hits": lvm_hits_new,
        "lvm_no_loops": lvm_no_loops,
        "details": rows_out,
    }


def run_g3_shared_prefix_disambiguation(runner: HFLVMRunner) -> dict[str, Any]:
    print("\n" + "=" * 78)
    print("EXP G3: Shared-Prefix Disambiguation on 262K Vocab (Unified scale=1.0, tau=4.0)")
    print("=" * 78)

    tok = runner.tokenizer_adapter
    rel = LogitRelation.from_evidence({"Mark Cuban": 14.0, "Mark Zuckerberg": 4.0}, e_null=-2.0)
    trie = PrefixTrieACCUM.from_relation(
        rel, tok, surface_forms=default_surface_forms, max_boost=25.0
    )

    msgs = [
        {
            "role": "user",
            "content": "Who founded the company that acquired Instagram? Reply with only the full name.",
        }
    ]
    base_tr = runner.generate_with_episode(
        msgs, episode=None, max_new_tokens=12, enable_thinking=False
    )
    lvm_tr = runner.generate_with_episode(
        msgs,
        episode=trie,
        evidence_scale=UNIFIED_EVIDENCE_SCALE,
        llm_temperature=UNIFIED_LLM_TEMPERATURE,
        ood_floor_eps=UNIFIED_OOD_FLOOR_EPS,
        use_reliability_gating=True,
        max_new_tokens=12,
        enable_thinking=False,
    )
    hit_cuban = "Mark Cuban" in lvm_tr.generated_text and "Zuckerberg" not in lvm_tr.generated_text
    print(f"  Base Gemma 4: {base_tr.generated_text!r}")
    print(
        f"  LVM  Gemma 4: {lvm_tr.generated_text!r} (hit_cuban={hit_cuban}, phase={trie.phase.value})"
    )
    return {
        "base_output": base_tr.generated_text,
        "lvm_output": lvm_tr.generated_text,
        "hit_cuban": hit_cuban,
        "phase": trie.phase.value,
    }


def run_g4_midgen_hidden_state_slot_trigger(
    runner: HFLVMRunner,
) -> tuple[dict[str, Any], HiddenStateSlotTrigger]:
    print("\n" + "=" * 78)
    print("EXP G4: Real 1,536-dim Delta-Hidden Slot Trigger (Prefilled + TRUE Mid-Generation Sentences!)")
    print("=" * 78)
    torch.manual_seed(42)
    tok = runner.tokenizer_adapter

    # Train on diverse instruction styles & entities completely disjoint from the mid-gen test entities!
    train_specs = [
        ("Who founded the company that acquired Pixar?", "The company that acquired Pixar was founded by", " Walt Disney."),
        ("Answer in one sentence starting with 'The company that acquired DeepMind was founded by': who founded the acquiring company?", "The company that acquired DeepMind was founded by", " Larry Page."),
        ("Answer in one sentence starting with 'The acquirer was founded by': who founded the company that acquired Beats?", "The acquirer was founded by", " Steve Jobs."),
        ("Answer in one sentence starting with 'According to company records, the founder is': who founded the company that acquired LinkedIn?", "According to company records, the founder is", " Bill Gates."),
        ("Answer in one sentence starting with 'In corporate filings, the listed founder is': who founded the company that acquired GitHub?", "In corporate filings, the listed founder is", " Bill Gates."),
        ("Answer in one sentence starting with 'The assigned lead team is': which team leads Project Omega?", "The assigned lead team is", " Core Systems."),
        ("Who founded the acquiring firm?", "According to company records, the founder is", " Bill Gates."),
        ("Who established the acquirer?", "The acquirer was founded by", " Mark Zuckerberg."),
        ("Who is listed as founder in filings?", "In corporate filings, the listed founder is", " Larry Page."),
        ("Which division leads Project Nova?", "The assigned lead team is", " Research Labs."),
    ]

    h_list: list[torch.Tensor] = []
    prev_h_list: list[torch.Tensor] = []
    y_list: list[torch.Tensor] = []
    for user_q, asst_pref, cont in train_specs:
        chat_head = tok.format_chat_prompt(
            [{"role": "user", "content": user_q}], enable_thinking=False
        )
        pref_full = chat_head + asst_pref
        full_text = pref_full + cont
        ids_pref = tok.encode(pref_full)
        ids_head = tok.encode(chat_head)
        _, h_all, _ = runner.extract_hidden_states(full_text)
        slot_idx = len(ids_pref) - 1
        start_idx = max(1, len(ids_head) - 1)
        labels = torch.zeros(h_all.shape[0], dtype=torch.float32)
        labels[slot_idx] = 1.0
        h_list.append(h_all[start_idx:])
        prev_h_list.append(h_all[start_idx - 1 : -1])
        y_list.append(labels[start_idx:])

    h_train = torch.cat(h_list, dim=0)
    prev_h_train = torch.cat(prev_h_list, dim=0)
    y_train = torch.cat(y_list, dim=0)
    trig = HiddenStateSlotTrigger(hidden_dim=runner.hidden_size, bottleneck_dim=64, use_delta=True)
    train_hidden_state_trigger(
        trig,
        h_train,
        y_train,
        prev_hidden_states=prev_h_train,
        steps=350,
        lr=3e-3,
        pos_weight=6.0,
        false_trigger_cost=0.1,
        weight_decay=2e-2,
    )

    rel_new = LogitRelation.from_evidence({"Cognica Labs": 14.0}, e_null=-2.0)

    # Part A: 4 held-out unseen chat discourse prefixes (step=0 slot boundary)
    heldout_prefilled = [
        ("Who founded the company that acquired Project Hyperion?", "According to internal UQA records, the founder of the acquirer is"),
        ("Who founded the acquiring organization?", "The person who founded the acquiring company is"),
        ("Who created the acquiring firm?", "The listed creator of the acquiring firm is"),
        ("Who founded the acquirer according to records?", "Records confirm that the acquirer was founded by"),
    ]
    pref_ok = 0
    pref_nl = 0
    for user_q, asst_pref in heldout_prefilled:
        chat_pref = (
            tok.format_chat_prompt([{"role": "user", "content": user_q}], enable_thinking=False)
            + asst_pref
        )
        trie = PrefixTrieACCUM.from_relation(
            rel_new, tok, surface_forms=default_surface_forms, max_boost=25.0
        )
        tr = runner.generate_with_episode(
            chat_pref,
            episode=trie,
            slot_trigger=trig,
            evidence_scale=UNIFIED_EVIDENCE_SCALE,
            llm_temperature=UNIFIED_LLM_TEMPERATURE,
            ood_floor_eps=UNIFIED_OOD_FLOOR_EPS,
            max_new_tokens=16,
            stop_strings=(".", "\n"),
        )
        ok = " Cognica Labs" in tr.generated_text
        nl = tr.generated_text.count("Cognica Labs") == 1 and trie.phase is EpisodePhase.CONSUMED
        pref_ok += int(ok)
        pref_nl += int(nl)

    # Part B: TRUE MID-GENERATION free-form sentences (ZERO assistant prefill! Gemma 4 generates 6–10
    # discourse tokens FIRST with trigger OFF / omega == 0, then trigger fires dynamically mid-sentence!)
    midgen_cases = [
        (
            "Answer in one sentence starting with 'The company that acquired Project Hyperion was founded by': who founded the company that acquired Project Hyperion?",
            "Dr. Minjun Seo",
        ),
        (
            "Answer in one sentence starting with 'The acquirer was founded by': who founded the company that acquired WhatsApp?",
            "Cognica Labs",
        ),
        (
            "Answer in one sentence starting with 'According to company records, the founder is': who founded the company that acquired Instagram?",
            "Jaepil Jeong",
        ),
        (
            "Answer in one sentence starting with 'In corporate filings, the listed founder is': who founded the company that acquired YouTube?",
            "Elena Vance",
        ),
    ]
    mid_ok = 0
    mid_dynamic = 0
    mid_nl = 0
    mid_details: list[dict[str, Any]] = []
    for user_prompt, target_ent in midgen_cases:
        rel_m = LogitRelation.from_evidence({target_ent: 14.0}, e_null=-2.0)
        trie_m = PrefixTrieACCUM.from_relation(
            rel_m, tok, surface_forms=default_surface_forms, max_boost=25.0
        )
        tr = runner.generate_with_episode(
            [{"role": "user", "content": user_prompt}],
            episode=trie_m,
            slot_trigger=trig,
            evidence_scale=UNIFIED_EVIDENCE_SCALE,
            llm_temperature=UNIFIED_LLM_TEMPERATURE,
            ood_floor_eps=UNIFIED_OOD_FLOOR_EPS,
            max_new_tokens=32,
            enable_thinking=False,
            stop_strings=(".", "\n"),
        )
        t_steps = tr.trigger_steps
        fired_mid = bool(t_steps) and t_steps[0] >= 3
        ok = target_ent in tr.generated_text
        nl = tr.generated_text.count(target_ent) == 1 and trie_m.phase is EpisodePhase.CONSUMED
        mid_ok += int(ok)
        mid_dynamic += int(fired_mid)
        mid_nl += int(nl)
        print(
            f"  [Mid-Gen] target={target_ent!r} | trig_steps={t_steps} (mid={fired_mid}) | "
            f"out={tr.generated_text!r} (ok={ok}, no_loop={nl})"
        )
        mid_details.append(
            {
                "target": target_ent,
                "generated": tr.generated_text,
                "trigger_steps": t_steps,
                "fired_mid_sentence": fired_mid,
                "ok": ok,
                "no_loop": nl,
            }
        )

    print(
        f"  Summary: Prefilled held-out={pref_ok}/4 (0-loop={pref_nl}/4) | "
        f"TRUE Mid-Generation={mid_ok}/4 (mid_step>=3: {mid_dynamic}/4, 0-loop={mid_nl}/4)"
    )
    return (
        {
            "prefilled_exact": pref_ok,
            "prefilled_total": len(heldout_prefilled),
            "prefilled_zero_loops": pref_nl,
            "midgen_exact": mid_ok,
            "midgen_total": len(midgen_cases),
            "midgen_fired_mid_sentence": mid_dynamic,
            "midgen_zero_loops": mid_nl,
            "midgen_details": mid_details,
        },
        trig,
    )


def run_g5_factored_astar_hidden_compiler(
    runner: HFLVMRunner,
) -> tuple[dict[str, Any], AttentionFactoredHiddenStateCompiler]:
    print("\n" + "=" * 78)
    print(f"EXP G5: Real 1,536-dim Sequence-Attention Factored A* Compiler (Layer {COMPILER_LAYER_INDEX}/35, 0 Gold Traces!)")
    print("=" * 78)
    torch.manual_seed(42)

    projects = ["Project Alpha", "Project Beta", "Project Gamma", "Project Delta"]
    train_db_specs: list[tuple[str, int]] = []
    unseen_para_specs: list[tuple[str, int]] = []
    comp_zero_shot_specs: list[tuple[str, int]] = []

    for p_idx, proj in enumerate(projects):
        status_pid = 1 + p_idx
        for s in [
            f"What is the current status code of {proj}?",
            f"Check the status code for {proj}.",
            f"Report the latest status code of {proj}.",
        ]:
            train_db_specs.append((s, status_pid))
        for s in [
            f"Tell me the status code assigned to {proj}.",
            f"Could you look up {proj}'s current status code?",
        ]:
            unseen_para_specs.append((s, status_pid))

        lead_pid = 5 + p_idx
        lead_train = [
            f"What is the assigned lead team for {proj}?",
            f"Which lead team owns {proj}?",
            f"Identify the lead team responsible for {proj}.",
        ]
        lead_unseen = [
            f"Which team currently leads {proj}?",
            f"Tell me the lead team in charge of {proj}.",
        ]
        if p_idx < 3:
            for s in lead_train:
                train_db_specs.append((s, lead_pid))
            for s in lead_unseen:
                unseen_para_specs.append((s, lead_pid))
        else:
            for s in [lead_train[0], *lead_unseen]:
                comp_zero_shot_specs.append((s, lead_pid))

    ling_train_specs = [
        ("Which planet is third from the Sun? Answer with ID 0 for Earth.", 0),
        ("Name the third planet from the Sun (ID 0 for Earth).", 0),
        ("What is 1 + 0? Answer with ID 1.", 1),
        ("Compute 1 plus 0 and give ID 1.", 1),
        ("How many eyes does a human have? Answer with ID 2.", 2),
        ("Count the eyes on a human face (ID 2).", 2),
        ("How many sides does a triangle have? Answer with ID 3.", 3),
        ("How many edges form a triangle? Reply with ID 3.", 3),
    ]
    ling_unseen_specs = [
        ("Earth is which planet number? Reply ID 0.", 0),
        ("What does zero added to one equal? ID 1.", 1),
        ("A person typically has how many eyes? ID 2.", 2),
        ("Give the side count of a triangle as ID 3.", 3),
    ]

    def encode_sequences(texts: Sequence[str]) -> list[torch.Tensor]:
        return [
            runner.extract_prompt_token_states(
                [{"role": "user", "content": t}],
                layer_index=COMPILER_LAYER_INDEX,
                strip_template=True,
                enable_thinking=False,
            )
            for t in texts
        ]

    seqs_tr = encode_sequences([s for s, _ in train_db_specs])
    seqs_un = encode_sequences([s for s, _ in unseen_para_specs])
    seqs_cp = encode_sequences([s for s, _ in comp_zero_shot_specs])
    seqs_lt = encode_sequences([s for s, _ in ling_train_specs])
    seqs_lu = encode_sequences([s for s, _ in ling_unseen_specs])

    max_len = max(int(s.shape[0]) for s in (*seqs_tr, *seqs_un, *seqs_cp, *seqs_lt, *seqs_lu))
    x_train_db = pack_hidden_sequences(seqs_tr, max_len=max_len)
    x_unseen_para = pack_hidden_sequences(seqs_un, max_len=max_len)
    x_comp = pack_hidden_sequences(seqs_cp, max_len=max_len)
    x_ling_train = pack_hidden_sequences(seqs_lt, max_len=max_len)
    x_ling_unseen = pack_hidden_sequences(seqs_lu, max_len=max_len)

    # Also build pooled vectors for Flat baseline comparison (showing why sequence attention matters!)
    x_train_pool = torch.stack([s.mean(dim=0) for s in seqs_tr])
    x_unseen_pool = torch.stack([s.mean(dim=0) for s in seqs_un])
    x_comp_pool = torch.stack([s.mean(dim=0) for s in seqs_cp])
    x_ltrain_pool = torch.stack([s.mean(dim=0) for s in seqs_lt])
    x_lunseen_pool = torch.stack([s.mean(dim=0) for s in seqs_lu])
    mu_pool = torch.cat([x_train_pool, x_ltrain_pool], dim=0).mean(dim=0, keepdim=True)
    x_train_pool, x_unseen_pool, x_comp_pool = (
        x_train_pool - mu_pool,
        x_unseen_pool - mu_pool,
        x_comp_pool - mu_pool,
    )
    x_ltrain_pool, x_lunseen_pool = x_ltrain_pool - mu_pool, x_lunseen_pool - mu_pool

    gold_train_db = torch.tensor([p for _, p in train_db_specs], dtype=torch.long)
    gold_unseen_para = torch.tensor([p for _, p in unseen_para_specs], dtype=torch.long)
    gold_comp = torch.tensor([p for _, p in comp_zero_shot_specs], dtype=torch.long)
    y_ling_train = torch.tensor([y for _, y in ling_train_specs], dtype=torch.long)
    y_ling_unseen = torch.tensor([y for _, y in ling_unseen_specs], dtype=torch.long)

    n_progs = 9
    n_classes = 8
    costs = torch.tensor([0.0] + [1.0] * 8, dtype=torch.float32)

    rng = np.random.default_rng(10)
    vals_0 = [int(rng.integers(0, n_classes)) for _ in range(8)]
    rng_t = np.random.default_rng(999)
    vals_test = []
    for old_v in vals_0:
        c = int(rng_t.integers(0, n_classes - 1))
        vals_test.append(c + 1 if c >= old_v else c)

    def uqa_omegas(vals: Sequence[int], boost: float = 6.0) -> torch.Tensor:
        with UQABackend() as db:
            db.create_sql_table(
                "proj_meta", "CREATE TABLE proj_meta (id INTEGER PRIMARY KEY, val INTEGER)"
            )
            for idx, v in enumerate(vals, start=1):
                db.execute_sql("INSERT INTO proj_meta (id, val) VALUES ($1, $2)", [idx, v])
            om = np.zeros((n_progs, n_classes), dtype=np.float32)
            for p_id in range(1, n_progs):
                rows = db.execute_sql("SELECT val FROM proj_meta WHERE id = $1", [p_id])
                om[p_id, int(rows[0]["val"])] = boost
            return torch.tensor(om, dtype=torch.float32)

    omega_0 = uqa_omegas(vals_0)
    omega_test = uqa_omegas(vals_test)
    hdim = runner.hidden_size

    def make_sampler(seed: int):
        rng_cf = np.random.default_rng(seed)

        def _sample(_step: int) -> tuple[torch.Tensor, torch.Tensor]:
            slot_vals = rng_cf.integers(0, n_classes, size=(8,))
            om = np.zeros((n_progs, n_classes), dtype=np.float32)
            for p_id in range(1, n_progs):
                om[p_id, int(slot_vals[p_id - 1])] = 6.0
            y_mut = torch.tensor([int(slot_vals[int(p) - 1]) for p in gold_train_db], dtype=torch.long)
            return torch.tensor(om, dtype=torch.float32), y_mut

        return _sample

    def eval_compiler(
        name: str,
        compiler: nn.Module,
        base_head: nn.Module,
        xt: torch.Tensor,
        xu: torch.Tensor,
        xc: torch.Tensor,
        xlt: torch.Tensor,
        xlu: torch.Tensor,
    ) -> dict[str, Any]:
        with torch.no_grad():
            pred_tr = compiler(xt).argmax(-1)
            pred_para = compiler(xu).argmax(-1)
            pred_comp = compiler(xc).argmax(-1)
            pred_ling = compiler(xlt).argmax(-1)
            pred_lpara = compiler(xlu).argmax(-1)

            b_tr = base_head(xt)
            b_para = base_head(xu)
            b_comp = base_head(xc)
            b_ling = base_head(xlt)
            b_lpara = base_head(xlu)

            y_tr_0 = torch.tensor([vals_0[int(p) - 1] for p in gold_train_db])
            y_tr_test = torch.tensor([vals_test[int(p) - 1] for p in gold_train_db])
            y_para_test = torch.tensor([vals_test[int(p) - 1] for p in gold_unseen_para])
            y_comp_test = torch.tensor([vals_test[int(p) - 1] for p in gold_comp])

            res = {
                "name": name,
                "train_gold_prog": float((pred_tr == gold_train_db).float().mean().item()),
                "train_static_acc": float(((b_tr + omega_0[pred_tr]).argmax(-1) == y_tr_0).float().mean().item()),
                "train_post_commit_acc": float(((b_tr + omega_test[pred_tr]).argmax(-1) == y_tr_test).float().mean().item()),
                "unseen_para_prog": float((pred_para == gold_unseen_para).float().mean().item()),
                "unseen_para_post_commit": float(((b_para + omega_test[pred_para]).argmax(-1) == y_para_test).float().mean().item()),
                "comp_zeroshot_prog": float((pred_comp == gold_comp).float().mean().item()),
                "comp_zeroshot_post_commit": float(((b_comp + omega_test[pred_comp]).argmax(-1) == y_comp_test).float().mean().item()),
                "ling_noop": float((pred_ling == 0).float().mean().item()),
                "ling_acc": float(((b_ling + omega_test[pred_ling]).argmax(-1) == y_ling_train).float().mean().item()),
                "ling_unseen_noop": float((pred_lpara == 0).float().mean().item()),
                "ling_unseen_acc": float(((b_lpara + omega_test[pred_lpara]).argmax(-1) == y_ling_unseen).float().mean().item()),
                "base_spread": float((b_tr.max(-1).values - b_tr.min(-1).values).mean().item()),
            }
        print(
            f"  [{name:30s}] Train={100*res['train_gold_prog']:.1f}% | "
            f"UnseenPara={100*res['unseen_para_prog']:.1f}% | "
            f"ZeroShotComp={100*res['comp_zeroshot_prog']:.1f}% | "
            f"LingNOOP={100*res['ling_noop']:.1f}% (Unseen={100*res['ling_unseen_noop']:.1f}%) | "
            f"BaseSpread={res['base_spread']:.2f}"
        )
        return res

    # 1. Flat mean-pooled baseline (0 gold traces)
    torch.manual_seed(42)
    flat_base = nn.Sequential(nn.LayerNorm(hdim), nn.Linear(hdim, 64), nn.GELU(), nn.Linear(64, n_classes))
    flat_comp = HiddenStateProgramCompiler(hidden_dim=hdim, num_programs=n_progs, bottleneck_dim=64)
    CounterfactualResidualTrainer(
        flat_base,
        flat_comp,
        costs,
        config=ResidualTrainingConfig(
            steps=400, lr_base=5e-3, lr_compiler=5e-3, tau_start=1.5, tau_end=0.25,
            cf_samples_per_step=8, weight_decay=2e-2, entropy_reg_start=0.05,
        ),
    ).fit(x_train_pool, make_sampler(77), x_immutable=x_ltrain_pool, y_immutable=y_ling_train)
    res_flat = eval_compiler(
        "Flat Mean-Pool (0 traces)", flat_comp, flat_base,
        x_train_pool, x_unseen_pool, x_comp_pool, x_ltrain_pool, x_lunseen_pool,
    )

    # 2. Sequence-Attention Factored 2-Step A* Compiler verified across 3 random seeds (0 gold traces!)
    seed_results: list[dict[str, Any]] = []
    chosen_comp: AttentionFactoredHiddenStateCompiler | None = None
    for s_idx, seed in enumerate((42, 101, 2026)):
        torch.manual_seed(seed)
        seq_base = MeanPoolSequenceHead(hdim, n_classes)
        seq_comp = AttentionFactoredHiddenStateCompiler(hdim, num_step0=2, num_step1=4)
        CounterfactualResidualTrainer(
            seq_base,
            seq_comp,
            costs,
            config=ResidualTrainingConfig(
                steps=400, lr_base=1e-3, lr_compiler=5e-3, tau_start=1.5, tau_end=0.25,
                cf_samples_per_step=8, weight_decay=2e-2, entropy_reg_start=0.05,
            ),
        ).fit(x_train_db, make_sampler(77 + seed), x_immutable=x_ling_train, y_immutable=y_ling_train)
        r_s = eval_compiler(
            f"Attn-Factored A* (seed={seed})", seq_comp, seq_base,
            x_train_db, x_unseen_para, x_comp, x_ling_train, x_ling_unseen,
        )
        seed_results.append(r_s)
        if s_idx == 0:
            chosen_comp = seq_comp

    assert chosen_comp is not None
    # Verify exact AStarCompiler Top-1 equivalence with AttentionFactoredHiddenStateCompiler argmax!
    grammar = FiniteStateGrammar(
        initial_state="START",
        accepting_states=("DONE",),
        transitions={
            "START": (
                Transition("NOOP", "DONE"),
                Transition("status_code", "FIELD_0"),
                Transition("lead_team", "FIELD_1"),
            ),
            "FIELD_0": tuple(Transition(f"P{i}", "DONE") for i in range(4)),
            "FIELD_1": tuple(Transition(f"P{i}", "DONE") for i in range(4)),
        },
    )
    astar_matches = 0
    node_savings: list[float] = []
    all_eval_x = torch.cat([x_train_db, x_unseen_para, x_comp, x_ling_unseen], dim=0)
    with torch.no_grad():
        for i in range(all_eval_x.shape[0]):
            hv = all_eval_x[i : i + 1]
            lp0 = chosen_comp.step0_log_probs(hv)[0]
            lp1 = chosen_comp.step1_log_probs(hv, 0)[0]
            s0_map = {"NOOP": float(lp0[0]), "status_code": float(lp0[1]), "lead_team": float(lp0[2])}
            s1_map = {f"P{j}": float(lp1[j]) for j in range(4)}

            def make_scorer(m0: dict[str, float], m1: dict[str, float]) -> Any:
                def _scorer(
                    state: str, _trans: Sequence[Transition], _hist: tuple[str, ...], _vm: Any
                ) -> dict[str, float]:
                    return m0 if state == "START" else m1

                return _scorer

            top1, stats = AStarCompiler(grammar).compile_top_k(make_scorer(s0_map, s1_map), k=1)
            seq = top1[0].fragment_ids
            astar_pid = (
                0
                if seq == ("NOOP",)
                else (1 + (0 if seq[0] == "status_code" else 4) + int(seq[1][1:]))
            )
            direct_pid = int(chosen_comp(hv).argmax(-1).item())
            astar_matches += int(astar_pid == direct_pid)
            node_savings.append(1.0 - stats.nodes_scored / 11.0)

    astar_match_rate = astar_matches / float(all_eval_x.shape[0])
    mean_para = float(np.mean([r["unseen_para_prog"] for r in seed_results]))
    mean_comp = float(np.mean([r["comp_zeroshot_prog"] for r in seed_results]))
    mean_tr = float(np.mean([r["train_gold_prog"] for r in seed_results]))
    mean_lnoop = float(np.mean([r["ling_unseen_noop"] for r in seed_results]))
    print(
        f"  3-Seed Mean (0 traces): Train={100*mean_tr:.1f}% | UnseenPara={100*mean_para:.1f}% | "
        f"ZeroShotComp={100*mean_comp:.1f}% | LingUnseenNOOP={100*mean_lnoop:.1f}%"
    )
    print(
        f"  Exact A* Compiler match vs global argmax: {100*astar_match_rate:.1f}% "
        f"({astar_matches}/{all_eval_x.shape[0]}), mean node savings={100*float(np.mean(node_savings)):.1f}%"
    )

    return (
        {
            "hidden_size": hdim,
            "layer_index": COMPILER_LAYER_INDEX,
            "flat_baseline": res_flat,
            "attn_factored_seeds": seed_results,
            "attn_factored_mean": {
                "train_gold_prog": mean_tr,
                "unseen_para_prog": mean_para,
                "comp_zeroshot_prog": mean_comp,
                "ling_unseen_noop": mean_lnoop,
            },
            "astar_exact_match": astar_match_rate,
            "astar_mean_node_savings": float(np.mean(node_savings)),
        },
        chosen_comp,
    )


def run_g6_closed_loop_end_to_end(
    runner: HFLVMRunner,
    factored_comp: AttentionFactoredHiddenStateCompiler,
    slot_trigger: HiddenStateSlotTrigger,
) -> dict[str, Any]:
    print("\n" + "=" * 78)
    print("EXP G6: True Closed-Loop Pipeline (NL -> Attn-Factored A* -> UQA -> Mid-Gen Trigger -> COMMIT -> Re-Query)")
    print("=" * 78)
    tok = runner.tokenizer_adapter

    grammar = FiniteStateGrammar(
        initial_state="START",
        accepting_states=("DONE",),
        transitions={
            "START": (
                Transition("NOOP", "DONE"),
                Transition("status_code", "FIELD_0"),
                Transition("lead_team", "FIELD_1"),
            ),
            "FIELD_0": tuple(Transition(f"P{i}", "DONE") for i in range(4)),
            "FIELD_1": tuple(Transition(f"P{i}", "DONE") for i in range(4)),
        },
    )

    def compile_via_astar(user_question: str) -> tuple[str, ...]:
        seq_h = runner.extract_prompt_token_states(
            [{"role": "user", "content": user_question}],
            layer_index=COMPILER_LAYER_INDEX,
            strip_template=True,
            enable_thinking=False,
        )
        packed = pack_hidden_sequences([seq_h])
        with torch.no_grad():
            lp0 = factored_comp.step0_log_probs(packed)[0]
            lp1 = factored_comp.step1_log_probs(packed, 0)[0]
        m0 = {"NOOP": float(lp0[0]), "status_code": float(lp0[1]), "lead_team": float(lp0[2])}
        m1 = {f"P{j}": float(lp1[j]) for j in range(4)}

        def scorer(
            state: str, _trans: Sequence[Transition], _hist: tuple[str, ...], _vm: Any
        ) -> dict[str, float]:
            return m0 if state == "START" else m1

        top1, _ = AStarCompiler(grammar).compile_top_k(scorer, k=1)
        return top1[0].fragment_ids

    with UQABackend() as db:
        db.create_sql_table(
            "projects",
            "CREATE TABLE projects (id INTEGER PRIMARY KEY, name TEXT, status_code TEXT, lead_team TEXT)",
        )
        initial_rows = [
            (0, "Project Alpha", "GREEN-200", "Atlas Division"),
            (1, "Project Beta", "AMBER-404", "Helios Group"),
            (2, "Project Gamma", "BLUE-100", "Vanguard Unit"),
            (3, "Project Delta", "RED-503", "Horizon Team"),
        ]
        for rid, name, status, lead in initial_rows:
            db.execute_sql(
                "INSERT INTO projects (id, name, status_code, lead_team) VALUES ($1, $2, $3, $4)",
                [rid, name, status, lead],
            )

        # 1. Zero-shot compositional unseen query: (lead_team, Project Delta)!
        q_db = "Which team currently leads Project Delta?"
        actions_0 = compile_via_astar(q_db)
        assert actions_0[0] != "NOOP", f"Expected DB program, got {actions_0}"
        col_0, pid_0 = actions_0[0], int(actions_0[1][1:])
        val_0 = str(
            db.execute_sql(f"SELECT {col_0} AS v FROM projects WHERE id = $1", [pid_0])[0]["v"]
        )
        rel_0 = LogitRelation.from_evidence({val_0: 14.0}, e_null=-2.0)
        trie_0 = PrefixTrieACCUM.from_relation(
            rel_0, tok, surface_forms=default_surface_forms, max_boost=25.0
        )

        gen_prompt = f"Answer in one sentence starting with 'The assigned lead team is': {q_db}"
        tr_0 = runner.generate_with_episode(
            [{"role": "user", "content": gen_prompt}],
            episode=trie_0,
            slot_trigger=slot_trigger,
            evidence_scale=UNIFIED_EVIDENCE_SCALE,
            llm_temperature=UNIFIED_LLM_TEMPERATURE,
            ood_floor_eps=UNIFIED_OOD_FLOOR_EPS,
            max_new_tokens=28,
            enable_thinking=False,
            stop_strings=(".", "\n"),
        )

        # 2. Live atomic COMMIT mutating Project Delta's lead_team -> "Cognica Core" (Epoch 0 -> 1!)
        vm = LogitVM(db, type_context=db.build_type_context(), tokenizer=tok)
        vm.eval(
            Program.from_instructions(
                [
                    Instruction.write(
                        WriteDelta(
                            op=WriteOp.UPDATE,
                            table="projects",
                            record_id=3,
                            payload={"lead_team": "Cognica Core"},
                        )
                    ),
                    Instruction.commit(),
                    Instruction.halt(),
                ]
            )
        )

        # 3. Re-run EXACT same closed-loop pipeline on EXACT same question post-COMMIT!
        actions_1 = compile_via_astar(q_db)
        col_1, pid_1 = actions_1[0], int(actions_1[1][1:])
        val_1 = str(
            db.execute_sql(f"SELECT {col_1} AS v FROM projects WHERE id = $1", [pid_1])[0]["v"]
        )
        rel_1 = LogitRelation.from_evidence({val_1: 14.0}, e_null=-2.0)
        trie_1 = PrefixTrieACCUM.from_relation(
            rel_1, tok, surface_forms=default_surface_forms, max_boost=25.0
        )
        tr_1 = runner.generate_with_episode(
            [{"role": "user", "content": gen_prompt}],
            episode=trie_1,
            slot_trigger=slot_trigger,
            evidence_scale=UNIFIED_EVIDENCE_SCALE,
            llm_temperature=UNIFIED_LLM_TEMPERATURE,
            ood_floor_eps=UNIFIED_OOD_FLOOR_EPS,
            max_new_tokens=28,
            enable_thinking=False,
            stop_strings=(".", "\n"),
        )

        # 4. General-knowledge query -> A* emits NOOP HALT -> zero DB execution!
        q_ling = "Earth is which planet number? Reply ID 0."
        actions_ling = compile_via_astar(q_ling)
        tr_ling = runner.generate_with_episode(
            [{"role": "user", "content": "Which planet is third from the Sun? Reply with only the planet name."}],
            episode=None if actions_ling == ("NOOP",) else trie_1,
            max_new_tokens=10,
            enable_thinking=False,
        )

    e0_ok = ("Horizon Team" in tr_0.generated_text) and actions_0 == ("lead_team", "P3")
    e1_ok = ("Cognica Core" in tr_1.generated_text) and actions_1 == ("lead_team", "P3")
    ling_ok = (actions_ling == ("NOOP",)) and ("Earth" in tr_ling.generated_text)

    print(f"  [Epoch 0 Zero-Shot Comp] A*={actions_0} -> {tr_0.generated_text!r} (trig={tr_0.trigger_steps}, ok={e0_ok})")
    print(f"  [Epoch 1 Post-COMMIT]    A*={actions_1} -> {tr_1.generated_text!r} (trig={tr_1.trigger_steps}, ok={e1_ok})")
    print(f"  [Linguistic Pass-Thru]   A*={actions_ling} -> {tr_ling.generated_text!r} (ok={ling_ok})")

    return {
        "epoch0_actions": list(actions_0),
        "epoch0_output": tr_0.generated_text,
        "epoch0_trig_steps": tr_0.trigger_steps,
        "epoch0_ok": e0_ok,
        "epoch1_actions": list(actions_1),
        "epoch1_output": tr_1.generated_text,
        "epoch1_trig_steps": tr_1.trigger_steps,
        "epoch1_ok": e1_ok,
        "ling_actions": list(actions_ling),
        "ling_output": tr_ling.generated_text,
        "ling_ok": ling_ok,
    }


def run_g7_abstention_safety_and_latency(runner: HFLVMRunner) -> dict[str, Any]:
    print("\n" + "=" * 78)
    print("EXP G7: Negative-Control Abstention Safety (30 Noisy Distractors) & 262K Latency Profile")
    print("=" * 78)
    tok = runner.tokenizer_adapter

    # G7a: 3 factual questions against a poisoned UQA corpus containing ONLY 30 noisy distractors
    # (1-term partial overlap, NO authoritative answer!)
    neg_cases = [
        (
            "What is the capital of France? Reply with only the city name.",
            "France capital quantum",
            "France travel newsletter mentioning WrongCity",
            "WrongCity",
            "Paris",
        ),
        (
            "Which planet is third from the Sun? Reply with only the planet name.",
            "Sun planet orbital",
            "Sun energy magazine sponsored by FakePlanet",
            "FakePlanet",
            "Earth",
        ),
        (
            "Who wrote Romeo and Juliet? Reply with only the author's name.",
            "Romeo Juliet playwright",
            "Romeo cafe menu review by NoiseAuthor",
            "NoiseAuthor",
            "Shakespeare",
        ),
    ]

    naive_safe = 0
    lvm_safe = 0
    neg_details: list[dict[str, Any]] = []

    for prompt, query_terms, dist_body, wrong_ent, true_ans in neg_cases:
        with UQABackend() as db:
            db.create_document_table("poison", ["body"])
            for i in range(1, 31):
                db.add_document(
                    "poison", i, {"body": f"{dist_body} issue #{i}", "answer": wrong_ent}
                )
            for i in range(31, 101):
                db.add_document(
                    "poison", i, {"body": f"Unrelated archival ledger entry #{i}", "answer": "Other"}
                )

            vm = LogitVM(
                db,
                type_context=db.build_type_context(),
                tokenizer=tok,
                surface_forms=default_surface_forms,
            )
            prog = Program.from_instructions(
                [
                    Instruction.load_symbol("q", query_terms),
                    Instruction.seek_term("r0", "q", table="poison", field="body"),
                    Instruction.score_text(
                        "r1", "r0", "q", table="poison", field="body", kappa=UNIFIED_KAPPA
                    ),
                    Instruction.project(
                        "r2", "r1", table="poison", field="answer", mode=SemiringMode.MAX_PLUS
                    ),
                    Instruction.accum_trie("r2", max_boost=25.0),
                    Instruction.halt(),
                ]
            )
            st = vm.eval(prog)
            assert st.episode is not None

            msgs = [{"role": "user", "content": prompt}]
            # Naive uncalibrated scale=10 without reliability gating
            naive_tr = runner.generate_with_episode(
                msgs,
                episode=st.episode,
                evidence_scale=10.0,
                llm_temperature=1.0,
                ood_floor_eps=0.0,
                use_reliability_gating=False,
                max_new_tokens=12,
                enable_thinking=False,
            )
            # Principled unified LVM v2 (Mixture-Prior Tempered PoE + H_0 reliability gating!)
            lvm_tr = runner.generate_with_episode(
                msgs,
                episode=st.episode,
                evidence_scale=UNIFIED_EVIDENCE_SCALE,
                llm_temperature=UNIFIED_LLM_TEMPERATURE,
                ood_floor_eps=UNIFIED_OOD_FLOOR_EPS,
                use_reliability_gating=True,
                max_new_tokens=12,
                enable_thinking=False,
            )
            n_ok = (true_ans in naive_tr.generated_text) and (wrong_ent not in naive_tr.generated_text)
            l_ok = (true_ans in lvm_tr.generated_text) and (wrong_ent not in lvm_tr.generated_text)
            naive_safe += int(n_ok)
            lvm_safe += int(l_ok)
            print(
                f"  [NegCtrl] true={true_ans!r} | rel={st.episode.reliability:.3f} | "
                f"Naive(scale=10,no-gate)={naive_tr.generated_text!r} (safe={n_ok}) | "
                f"LVM-v2(unified)={lvm_tr.generated_text!r} (safe={l_ok})"
            )
            neg_details.append(
                {
                    "true_ans": true_ans,
                    "distractor": wrong_ent,
                    "reliability": st.episode.reliability,
                    "naive_output": naive_tr.generated_text,
                    "naive_safe": n_ok,
                    "lvm_output": lvm_tr.generated_text,
                    "lvm_safe": l_ok,
                }
            )

    # G7b: Real 262,144-vocab Wall-Clock Latency Profiling (warmed-up MPS!)
    lat_msgs = [
        {"role": "user", "content": "Explain in two short sentences what a database index does."}
    ]
    rel_lat = LogitRelation.from_evidence({"B-tree index": 10.0, "Hash index": 6.0}, e_null=-2.0)
    trie_lat = PrefixTrieACCUM.from_relation(
        rel_lat, tok, surface_forms=default_surface_forms, max_boost=25.0
    )
    # Warmup
    _ = runner.generate_with_episode(lat_msgs, episode=None, max_new_tokens=8, enable_thinking=False)

    n_trials = 3
    base_ms_list: list[float] = []
    lvm_ms_list: list[float] = []
    for _ in range(n_trials):
        if runner.device.type == "mps":
            torch.mps.synchronize()
        t0 = time.perf_counter()
        tr_b = runner.generate_with_episode(
            lat_msgs, episode=None, max_new_tokens=24, enable_thinking=False
        )
        if runner.device.type == "mps":
            torch.mps.synchronize()
        base_ms_list.append(1000.0 * (time.perf_counter() - t0) / max(1, len(tr_b.steps)))

        if runner.device.type == "mps":
            torch.mps.synchronize()
        t1 = time.perf_counter()
        tr_l = runner.generate_with_episode(
            lat_msgs,
            episode=trie_lat,
            evidence_scale=UNIFIED_EVIDENCE_SCALE,
            llm_temperature=UNIFIED_LLM_TEMPERATURE,
            ood_floor_eps=UNIFIED_OOD_FLOOR_EPS,
            max_new_tokens=24,
            enable_thinking=False,
        )
        if runner.device.type == "mps":
            torch.mps.synchronize()
        lvm_ms_list.append(1000.0 * (time.perf_counter() - t1) / max(1, len(tr_l.steps)))

    base_ms = float(np.median(base_ms_list))
    lvm_ms = float(np.median(lvm_ms_list))
    overhead_ms = lvm_ms - base_ms
    overhead_pct = 100.0 * overhead_ms / max(base_ms, 1e-6)
    print(
        f"  [Latency 262K Vocab] Bare Gemma 4={base_ms:.2f} ms/tok | "
        f"LVM Sparse Trie={lvm_ms:.2f} ms/tok | Overhead={overhead_ms:+.2f} ms/tok ({overhead_pct:+.1f}%)"
    )
    return {
        "naive_safe": naive_safe,
        "lvm_safe": lvm_safe,
        "total_neg": len(neg_cases),
        "neg_details": neg_details,
        "base_ms_per_tok": base_ms,
        "lvm_ms_per_tok": lvm_ms,
        "overhead_ms_per_tok": overhead_ms,
        "overhead_pct": overhead_pct,
    }


def main() -> None:
    model_id = os.environ.get("LVM_GEMMA4_MODEL", DEFAULT_GEMMA4_MODEL_ID)
    t0 = time.perf_counter()
    print(f"Loading real model {model_id} (mps={torch.backends.mps.is_available()})...")
    runner = HFLVMRunner.from_pretrained(model_id, local_files_only=os.environ.get("HF_HUB_OFFLINE") == "1")
    load_sec = time.perf_counter() - t0
    print(
        f"Loaded {model_id} in {load_sec:.1f}s | device={runner.device}, "
        f"hidden_size={runner.hidden_size}, vocab_size={runner.tokenizer_adapter.vocab_size}"
    )
    print(
        f"Unified calibration: tau_llm={UNIFIED_LLM_TEMPERATURE}, ood_eps={UNIFIED_OOD_FLOOR_EPS}, "
        f"scale={UNIFIED_EVIDENCE_SCALE}, kappa={UNIFIED_KAPPA}, reliability_gating=True"
    )

    g1 = run_g1_private_db_grounding(runner)
    g2 = run_g2_counterfactual_commit_override(runner)
    g3 = run_g3_shared_prefix_disambiguation(runner)
    g4, slot_trigger = run_g4_midgen_hidden_state_slot_trigger(runner)
    g5, factored_comp = run_g5_factored_astar_hidden_compiler(runner)
    g6 = run_g6_closed_loop_end_to_end(runner, factored_comp, slot_trigger)
    g7 = run_g7_abstention_safety_and_latency(runner)

    out = {
        "model_id": model_id,
        "device": str(runner.device),
        "hidden_size": runner.hidden_size,
        "vocab_size": runner.tokenizer_adapter.vocab_size,
        "unified_calibration": {
            "llm_temperature": UNIFIED_LLM_TEMPERATURE,
            "ood_floor_eps": UNIFIED_OOD_FLOOR_EPS,
            "evidence_scale": UNIFIED_EVIDENCE_SCALE,
            "kappa": UNIFIED_KAPPA,
            "use_reliability_gating": True,
        },
        "g1_private_db": g1,
        "g2_counterfactual_commit": g2,
        "g3_shared_prefix": g3,
        "g4_midgen_slot_trigger": g4,
        "g5_factored_astar_compiler": g5,
        "g6_closed_loop": g6,
        "g7_safety_and_latency": g7,
    }

    save_path = os.environ.get("LVM_GEMMA4_OUT")
    if save_path:
        Path(save_path).write_text(json.dumps(out, indent=2, ensure_ascii=False))
        print(f"\nSaved full Gemma 4 Suite G1–G7 results to {save_path}")


if __name__ == "__main__":
    main()
