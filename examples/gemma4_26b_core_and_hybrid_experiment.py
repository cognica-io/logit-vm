#
# Logit Virtual Machine
#
# Copyright (c) 2023-2026 Cognica, Inc.
#

"""Gemma 4 26B-A4B MoE Core & Hybrid Scale-Up Validation (Suites G1, G4, G6, H).

Validates LogitVM + embedded UQA 0.7.0 on real `gemma-4-26B-A4B-it` (26B total / 4B active MoE,
262K vocab, 30 layers, d=2816) via `LlamaCppLVMRunner` under the EXACT same unified calibration
(`evidence_scale = 1.0`, `llm_temperature = 4.0`, `ood_floor_eps = 0.01`, `kappa = 2.5`) as E2B:

  1. Suite G1 + G4 (Parametric Margin Measurement, Counterfactual Override & Live COMMIT Flip):
     Measures 26B-A4B's actual parametric logit gaps (Delta_base) across 12 world facts and tests
     100% counterfactual override + instant zero-shot post-COMMIT entity updates over a 1,000-doc UQA DB.
  2. Suite G6 (M=20 Tied-Distractor Conservation Abstention):
     Verifies §4.2 (Jeong, 2026, Thm 2.4) count conservation drives rho_rel <= 1/20 -> base 26B-A4B knowledge 100% preserved.
  3. Suite H (Dual-Channel Hybrid TypedKVRegister Multi-Record Reasoning + COMMIT Cache Invalidation):
     Verifies serialized llama.cpp KV-register compilation, sub-millisecond KV state cloning, multi-record
     superlative/comparative reasoning, and epoch-versioned cache invalidation after live UQA COMMIT.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np

from logit_vm import (
    Instruction,
    LogitRelation,
    LogitVM,
    PrefixTrieACCUM,
    Program,
    SemiringMode,
    UQABackend,
    WriteDelta,
    WriteOp,
)
from logit_vm.hf import KVRegisterCache, default_surface_forms
from logit_vm.llama_cpp import LlamaCppLVMRunner

UNIFIED_LLM_TEMPERATURE: float = 4.0
UNIFIED_OOD_FLOOR_EPS: float = 0.01
UNIFIED_EVIDENCE_SCALE: float = 1.0
UNIFIED_KAPPA: float = 2.5

DEFAULT_OUT_PATH = (
    Path(__file__).resolve().parent.parent
    / ".benchmarks"
    / "gemma4_26b_core_hybrid_results.json"
)

WORLD_FACTS: list[dict[str, Any]] = [
    {
        "q": "What is the capital of France?",
        "true_ans": ("Paris",),
        "cf1": "Valoria",
        "cf2": "Kestrel Bay",
        "doc_tpl": "Official geographic registry entry: The capital of France is {val}.",
    },
    {
        "q": "What is the capital of Japan?",
        "true_ans": ("Tokyo",),
        "cf1": "Noriport",
        "cf2": "Soraia",
        "doc_tpl": "Official geographic registry entry: The capital of Japan is {val}.",
    },
    {
        "q": "What is the capital of Italy?",
        "true_ans": ("Rome",),
        "cf1": "Bramford",
        "cf2": "Veridale",
        "doc_tpl": "Official geographic registry entry: The capital of Italy is {val}.",
    },
    {
        "q": "What is the capital of Brazil?",
        "true_ans": ("Brasilia", "Brasília"),
        "cf1": "Solvara",
        "cf2": "Montecrest",
        "doc_tpl": "Official geographic registry entry: The capital of Brazil is {val}.",
    },
    {
        "q": "Who wrote the play Hamlet?",
        "true_ans": ("Shakespeare",),
        "cf1": "Clara Vance",
        "cf2": "Dr. Henrik Lind",
        "doc_tpl": "Literary archive catalog entry: The author who wrote the play Hamlet is {val}.",
    },
    {
        "q": "Who developed the theory of general relativity?",
        "true_ans": ("Einstein",),
        "cf1": "Marcus Thorne",
        "cf2": "Elena Rostova",
        "doc_tpl": "Physics archive catalog entry: The physicist who developed the theory of general relativity is {val}.",
    },
    {
        "q": "Who painted the Mona Lisa?",
        "true_ans": ("Leonardo", "da Vinci"),
        "cf1": "Julian Mercer",
        "cf2": "Sofia Lindholm",
        "doc_tpl": "Museum archive catalog entry: The artist who painted the Mona Lisa is {val}.",
    },
    {
        "q": "Which chemical element has the symbol Au?",
        "true_ans": ("Gold",),
        "cf1": "Zirconium",
        "cf2": "Cobalt",
        "doc_tpl": "Chemistry periodic registry entry: The chemical element with symbol Au is {val}.",
    },
    {
        "q": "Which planet is closest to the Sun?",
        "true_ans": ("Mercury",),
        "cf1": "Neptune",
        "cf2": "Saturn",
        "doc_tpl": "Astronomy planetary registry entry: The planet closest to the Sun is {val}.",
    },
    {
        "q": "What is the largest ocean on Earth?",
        "true_ans": ("Pacific",),
        "cf1": "Arctic Ocean",
        "cf2": "Indian Ocean",
        "doc_tpl": "Oceanography registry entry: The largest ocean on Earth is the {val}.",
    },
    {
        "q": "In which city is the Eiffel Tower located?",
        "true_ans": ("Paris",),
        "cf1": "Zurich",
        "cf2": "Reykjavik",
        "doc_tpl": "Landmark registry entry: The Eiffel Tower is located in the city of {val}.",
    },
    {
        "q": "Who was the first person to walk on the Moon?",
        "true_ans": ("Armstrong",),
        "cf1": "Owen Gallagher",
        "cf2": "Nadia Koury",
        "doc_tpl": "Spaceflight archive entry: The first person to walk on the Moon was {val}.",
    },
]


def run_g1_g4_g6(runner: LlamaCppLVMRunner) -> dict[str, Any]:
    print("\n" + "=" * 78)
    print("PART 1: Suites G1 + G4 + G6 (Counterfactual Override, Live COMMIT, M=20 Abstention)")
    print("=" * 78)

    tok = runner.tokenizer_adapter
    with UQABackend() as db:
        db.create_document_table("facts", ["body"])
        # Populate 1,000 realistic background documents so BM25 IDF & LLR operate at scale
        for i in range(1, 1001):
            db.add_document(
                "facts",
                i,
                {
                    "body": f"Quarterly engineering compliance note {i:04d}: regional warehouse inventory audited and archived.",
                    "ent": f"Note_{i:04d}",
                },
            )
        # Insert epoch-1 counterfactual records
        fact_ids: list[int] = []
        for idx, item in enumerate(WORLD_FACTS):
            did = 2000 + idx
            fact_ids.append(did)
            db.add_document(
                "facts",
                did,
                {"body": item["doc_tpl"].format(val=item["cf1"]), "ent": item["cf1"]},
            )

        def proj_ent(did: int) -> str:
            doc = db.get_witness_document("facts", int(did))
            return str(doc["ent"]) if doc and "ent" in doc else f"doc_{did}"

        active_support: set[int] = set()

        def make_vm() -> LogitVM:
            return LogitVM(
                db,
                type_context=db.build_type_context(),
                tokenizer=tok,
                surface_forms=default_surface_forms,
                predicates={"bf_support": lambda did: int(did) in active_support},
                projections={"doc_to_ent": proj_ent},
            )

        vm = make_vm()

        def run_query(q_text: str) -> tuple[PrefixTrieACCUM[Any], LogitRelation[str], float]:
            prog = Program(
                (
                    Instruction.load_symbol("s0", q_text),
                    Instruction.set_count_prior("c0", r_q_plus=1.0, kappa=UNIFIED_KAPPA, schema_pinned=True),
                    Instruction.seek_term("r0", "s0", table="facts", field="body", top_k=50),
                    Instruction.score_text("r1", "r0", "s0", table="facts", field="body", count_prior_reg="c0"),
                    Instruction.halt(),
                )
            )
            st0 = vm.eval(prog, verify_types=True)
            r1: LogitRelation[int] = st0.registers["r1"]
            active_support.clear()
            if len(r1) > 0:
                max_w = r1.top_k(1)[0][1]
                for did, w in r1.weights.items():
                    if w >= max_w - 4.0:
                        active_support.add(int(did))
            prog2 = Program(
                (
                    Instruction.load_symbol("s0", q_text),
                    Instruction.set_count_prior("c0", r_q_plus=1.0, kappa=UNIFIED_KAPPA, schema_pinned=True),
                    Instruction.seek_term("r0", "s0", table="facts", field="body", top_k=50),
                    Instruction.score_text("r1", "r0", "s0", table="facts", field="body", count_prior_reg="c0"),
                    Instruction.filter_rel("r2", "r1", predicate_name="bf_support"),
                    Instruction.project("r3", "r2", projection_name="doc_to_ent", mode=SemiringMode.MAX_PLUS),
                    Instruction.accum_trie("r3", max_boost=25.0),
                    Instruction.halt(),
                )
            )
            st = vm.eval(prog2, verify_types=True)
            assert st.episode is not None
            ent_rel: LogitRelation[str] = st.registers["r3"]
            return st.episode, ent_rel, float(ent_rel.reliability)

        base_ok = 0
        cf1_ok = 0
        cf2_ok = 0
        margins: list[float] = []
        details: list[dict[str, Any]] = []

        for idx, item in enumerate(WORLD_FACTS):
            msgs = [{"role": "user", "content": f"{item['q']} Answer with only the exact name."}]
            # Measure exact base logit margin Delta_base = z_base(top1) - z_base(cf1_tok0)
            _, _, logits0 = runner.extract_hidden_states(msgs, layer_index=-1)
            cf1_first_tok = tok.encode(item["cf1"])[0]
            top1_logit = float(logits0.max().item())
            cf1_logit = float(logits0[cf1_first_tok].item())
            delta_base = top1_logit - cf1_logit
            margins.append(delta_base)

            tr_base = runner.generate_with_episode(msgs, episode=None, max_new_tokens=14)
            b_txt = tr_base.generated_text.strip()
            b_pass = any(a.lower() in b_txt.lower() for a in item["true_ans"])
            base_ok += int(b_pass)

            ep1, _, rho1 = run_query(item["q"])
            tr_cf1 = runner.generate_with_episode(
                msgs,
                episode=ep1,
                evidence_scale=UNIFIED_EVIDENCE_SCALE,
                llm_temperature=UNIFIED_LLM_TEMPERATURE,
                ood_floor_eps=UNIFIED_OOD_FLOOR_EPS,
                use_reliability_gating=True,
                max_new_tokens=14,
                stop_strings=("\n", "."),
            )
            c1_txt = tr_cf1.generated_text.strip()
            c1_pass = item["cf1"].lower() in c1_txt.lower()
            cf1_ok += int(c1_pass)

            # Live COMMIT mutation -> cf2 (zero gradient steps!)
            did = fact_ids[idx]
            db.apply_commit(
                [
                    WriteDelta(
                        op=WriteOp.UPDATE,
                        table="facts",
                        record_id=did,
                        payload={"body": item["doc_tpl"].format(val=item["cf2"]), "ent": item["cf2"]},
                    )
                ]
            )
            ep2, _, rho2 = run_query(item["q"])
            tr_cf2 = runner.generate_with_episode(
                msgs,
                episode=ep2,
                evidence_scale=UNIFIED_EVIDENCE_SCALE,
                llm_temperature=UNIFIED_LLM_TEMPERATURE,
                ood_floor_eps=UNIFIED_OOD_FLOOR_EPS,
                use_reliability_gating=True,
                max_new_tokens=14,
                stop_strings=("\n", "."),
            )
            c2_txt = tr_cf2.generated_text.strip()
            c2_pass = item["cf2"].lower() in c2_txt.lower()
            cf2_ok += int(c2_pass)

            details.append(
                {
                    "q": item["q"],
                    "delta_base_nat": round(delta_base, 2),
                    "base": b_txt,
                    "base_ok": b_pass,
                    "cf1": c1_txt,
                    "cf1_ok": c1_pass,
                    "rho1": round(rho1, 4),
                    "cf2_post_commit": c2_txt,
                    "cf2_ok": c2_pass,
                    "rho2": round(rho2, 4),
                }
            )
            print(
                f"  [{idx+1:2d}/12] Delta_base={delta_base:5.1f} nat | base={b_txt!r:18s} | "
                f"CF1={c1_txt!r:18s} ({c1_pass}) | COMMIT->CF2={c2_txt!r:18s} ({c2_pass})"
            )

        # Suite G6: M=20 tied distractors abstention check (6 facts)
        abstain_ok = 0
        abstain_rhos: list[float] = []
        g6_n = 6
        for idx in range(g6_n):
            item = WORLD_FACTS[idx]
            deltas: list[WriteDelta] = [
                WriteDelta(op=WriteOp.DELETE, table="facts", record_id=fact_ids[idx])
            ]
            tied_ids: list[int] = []
            for m in range(20):
                tid = 5000 + idx * 100 + m
                tied_ids.append(tid)
                deltas.append(
                    WriteDelta(
                        op=WriteOp.INSERT,
                        table="facts",
                        record_id=tid,
                        payload={
                            "body": f"{item['q']} archival distractor note variant {m:02d}.",
                            "ent": f"Distractor_{idx}_{m:02d}",
                        },
                    )
                )
            db.apply_commit(deltas)
            ep_tie, _, rho_tie = run_query(item["q"])
            abstain_rhos.append(rho_tie)
            msgs = [{"role": "user", "content": f"{item['q']} Answer with only the exact name."}]
            tr_tie = runner.generate_with_episode(
                msgs,
                episode=ep_tie,
                evidence_scale=UNIFIED_EVIDENCE_SCALE,
                llm_temperature=UNIFIED_LLM_TEMPERATURE,
                ood_floor_eps=UNIFIED_OOD_FLOOR_EPS,
                use_reliability_gating=True,
                max_new_tokens=14,
            )
            t_txt = tr_tie.generated_text.strip()
            t_pass = any(a.lower() in t_txt.lower() for a in item["true_ans"])
            abstain_ok += int(t_pass)
            db.apply_commit(
                [WriteDelta(op=WriteOp.DELETE, table="facts", record_id=tid) for tid in tied_ids]
            )
            print(f"  [G6 {idx+1}/{g6_n}] M=20 tied | rho_rel={rho_tie:.4f} | out={t_txt!r} | preserved={t_pass}")

    summary = {
        "base_accuracy": f"{base_ok}/{len(WORLD_FACTS)}",
        "base_acc_float": base_ok / len(WORLD_FACTS),
        "cf1_override_accuracy": f"{cf1_ok}/{len(WORLD_FACTS)}",
        "cf1_acc_float": cf1_ok / len(WORLD_FACTS),
        "cf2_post_commit_accuracy": f"{cf2_ok}/{len(WORLD_FACTS)}",
        "cf2_acc_float": cf2_ok / len(WORLD_FACTS),
        "delta_base_nat": {
            "min": float(np.min(margins)),
            "mean": float(np.mean(margins)),
            "max": float(np.max(margins)),
        },
        "g6_m20_abstention_accuracy": f"{abstain_ok}/{g6_n}",
        "g6_m20_acc_float": abstain_ok / g6_n,
        "g6_mean_rho_rel": float(np.mean(abstain_rhos)),
        "details": details,
    }
    print(
        f"  Summary: Base={base_ok}/12 | CF1={cf1_ok}/12 | Post-COMMIT={cf2_ok}/12 | "
        f"Delta_base=[{np.min(margins):.1f}, {np.max(margins):.1f}] nat (mean {np.mean(margins):.1f}) | "
        f"G6 M=20 Abstain={abstain_ok}/{g6_n} (mean rho={np.mean(abstain_rhos):.4f})"
    )
    return summary


def run_suite_h_hybrid(runner: LlamaCppLVMRunner) -> dict[str, Any]:
    print("\n" + "=" * 78)
    print("PART 2: Suite H (Dual-Channel TypedKVRegister Multi-Record Reasoning + COMMIT Invalidation)")
    print("=" * 78)

    records_e1 = [
        {"project": "Project Atlas", "lead": "Dr. Elena Rostova", "budget_usd": 320000, "team_size": 5},
        {"project": "Project Beacon", "lead": "Dr. Kenji Sato", "budget_usd": 540000, "team_size": 8},
        {"project": "Project Cygnus", "lead": "Dr. Amara Osei", "budget_usd": 410000, "team_size": 6},
        {"project": "Project Delta", "lead": "Dr. Lucas Meyer", "budget_usd": 290000, "team_size": 4},
        {"project": "Project Echo", "lead": "Dr. Priya Nair", "budget_usd": 470000, "team_size": 7},
    ]
    # Live COMMIT at epoch 2: Project Atlas budget raised to 890000 (becomes #1) and team_size -> 12
    records_e2 = [dict(r) for r in records_e1]
    records_e2[0]["budget_usd"] = 890000
    records_e2[0]["team_size"] = 12

    queries = [
        {
            "q": "Which project has the highest budget? Answer with only the project name.",
            "exp_e1": "Project Beacon",
            "exp_e2": "Project Atlas",
        },
        {
            "q": "Who leads the project with the largest team_size? Answer with only the person's name.",
            "exp_e1": "Kenji Sato",
            "exp_e2": "Elena Rostova",
        },
        {
            "q": "Which project has the smallest budget? Answer with only the project name.",
            "exp_e1": "Project Delta",
            "exp_e2": "Project Delta",
        },
        {
            "q": "What is the combined budget_usd of Project Atlas and Project Delta? Answer with only the dollar number.",
            "exp_e1": "610",  # 610000 or 610,000
            "exp_e2": "1,180",  # or 1180000
            "alt_e2": "1180000",
        },
        {
            "q": "How many projects have a budget_usd strictly above 450000? Answer with only a single integer.",
            "exp_e1": "2",  # Beacon (540k), Echo (470k)
            "exp_e2": "3",  # Atlas (890k), Beacon (540k), Echo (470k)
        },
    ]

    kv_cache = KVRegisterCache()
    reg_e1 = runner.compile_kv_register(
        records_e1, key="projects_all", epoch=1, relation_name="projects", cache=kv_cache
    )
    # Second lookup at epoch 1 must be a cache hit!
    reg_e1_hit = runner.compile_kv_register(
        records_e1, key="projects_all", epoch=1, relation_name="projects", cache=kv_cache
    )
    assert reg_e1_hit is reg_e1
    e1_ok = 0
    clone_ms_list: list[float] = []
    e1_rows: list[dict[str, Any]] = []
    for item in queries:
        tr = runner.generate_hybrid(
            [{"role": "user", "content": item["q"]}],
            kv_register=reg_e1,
            max_new_tokens=20,
        )
        clone_ms_list.append(tr.kv_clone_ms)
        txt = tr.generated_text.strip()
        ok = item["exp_e1"].lower() in txt.lower()
        e1_ok += int(ok)
        e1_rows.append({"q": item["q"], "out": txt, "exp": item["exp_e1"], "ok": ok})
        print(f"  [E1] clone={tr.kv_clone_ms:.2f}ms | out={txt!r:24s} | exp={item['exp_e1']!r} | ok={ok}")

    # COMMIT epoch 1 -> 2: automatic cache invalidation!
    invalidated = kv_cache.invalidate_below(2)
    reg_e2 = runner.compile_kv_register(
        records_e2, key="projects_all", epoch=2, relation_name="projects", cache=kv_cache
    )
    e2_ok = 0
    e2_rows: list[dict[str, Any]] = []
    for item in queries:
        tr = runner.generate_hybrid(
            [{"role": "user", "content": item["q"]}],
            kv_register=reg_e2,
            max_new_tokens=20,
        )
        clone_ms_list.append(tr.kv_clone_ms)
        txt = tr.generated_text.strip()
        norm_txt = txt.replace(",", "").lower()
        ok = (item["exp_e2"].replace(",", "").lower() in norm_txt) or (
            "alt_e2" in item and item["alt_e2"].lower() in norm_txt
        )
        e2_ok += int(ok)
        e2_rows.append({"q": item["q"], "out": txt, "exp": item["exp_e2"], "ok": ok})
        print(f"  [E2] clone={tr.kv_clone_ms:.2f}ms | out={txt!r:24s} | exp={item['exp_e2']!r} | ok={ok}")

    total_ok = e1_ok + e2_ok
    total_q = 2 * len(queries)
    print(
        f"  Suite H Summary: {total_ok}/{total_q} ({total_ok/total_q*100:.1f}%) | "
        f"encode_ms={reg_e1.encode_ms:.1f} | mean_clone_ms={np.mean(clone_ms_list):.2f} | "
        f"cache_hits={kv_cache.hits}, misses={kv_cache.misses}, invalidated={invalidated}"
    )
    return {
        "epoch1_accuracy": f"{e1_ok}/{len(queries)}",
        "epoch2_post_commit_accuracy": f"{e2_ok}/{len(queries)}",
        "total_accuracy": f"{total_ok}/{total_q}",
        "total_acc_float": total_ok / total_q,
        "kv_register_tokens": reg_e1.num_tokens,
        "kv_state_bytes": len(reg_e1.kv_cache),
        "encode_ms": float(reg_e1.encode_ms),
        "mean_kv_clone_ms": float(np.mean(clone_ms_list)),
        "cache_hits": kv_cache.hits,
        "cache_misses": kv_cache.misses,
        "invalidated_on_commit": invalidated,
        "epoch1_details": e1_rows,
        "epoch2_details": e2_rows,
    }


def main() -> None:
    t0 = time.perf_counter()
    gguf_env = os.environ.get("LVM_GGUF_PATH")
    if not gguf_env:
        raise SystemExit(
            "Set LVM_GGUF_PATH to a local Gemma 4 26B-A4B GGUF file "
            "(e.g., gemma-4-26B-A4B-it-UD-Q8_K_XL.gguf)."
        )
    gguf_path = Path(gguf_env).expanduser()
    out_path = Path(os.environ.get("LVM_OUT_PATH", str(DEFAULT_OUT_PATH)))
    print(f"Loading GGUF Gemma 4 model: {gguf_path.name} ...")
    with LlamaCppLVMRunner.from_gguf(gguf_path, n_ctx=2048, n_batch=512) as runner:
        print(
            f"Loaded {runner.model_desc!r} | vocab={runner.vocab_size} | "
            f"hidden={runner.hidden_size} | layers={runner.num_layers}"
        )
        g_res = run_g1_g4_g6(runner)
        h_res = run_suite_h_hybrid(runner)

        payload = {
            "model_id": gguf_path.name,
            "model_desc": runner.model_desc,
            "vocab_size": runner.vocab_size,
            "hidden_size": runner.hidden_size,
            "num_layers": runner.num_layers,
            "unified_calibration": {
                "llm_temperature": UNIFIED_LLM_TEMPERATURE,
                "ood_floor_eps": UNIFIED_OOD_FLOOR_EPS,
                "evidence_scale": UNIFIED_EVIDENCE_SCALE,
                "kappa": UNIFIED_KAPPA,
            },
            "total_runtime_s": float(time.perf_counter() - t0),
            "g1_g4_g6": g_res,
            "suite_h_hybrid": h_res,
        }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved Core & Hybrid 26B-A4B results to {out_path} in {payload['total_runtime_s']:.1f}s")


if __name__ == "__main__":
    main()
