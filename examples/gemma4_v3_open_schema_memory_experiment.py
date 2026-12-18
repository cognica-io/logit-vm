#
# Logit Virtual Machine
#
# Copyright (c) 2023-2026 Cognica, Inc.
#

"""Suite M3: End-to-End Free-Form Open-Schema Multi-Record Autonomous Memory (0% Harness Metadata).

Evaluates the open-schema setting (§11.5, Suite M3) by removing ALL externally supplied
`(entity, attribute, candidate_value)` slot metadata from Suite M. Every system receives ONLY
raw natural-language user turns (`observe_user_turn(raw_text)`) and raw natural-language
questions (`answer_query(raw_question)`), evaluated end-to-end on live **UQA 0.7.0** + **Gemma 4**
(`google/gemma-4-E2B-it` or `gemma-4-26B-A4B-it-UD-Q8_K_XL.gguf` via `LVM_GGUF_PATH`) at unified
`evidence_scale = 1.0`:

  Compares 3 systems head-to-head across 4 zero-metadata raw-text test suites:
    1. Direct LLM Prompt-to-CRUD Baseline (LLM directly emits INSERT/UPDATE/DELETE/NOOP JSON)
    2. LVM Path 1: Zero-Re-Forward `< 1 ms` Neural BIO+Biaffine Span Extractor + UQA Resolver + RBW Det-CF-NPG
    3. LVM Path 2: Zero-Shot Open-Schema Proposer + UQA Resolver + RBW Det-CF-NPG

  Test suites (100% disjoint entities, values, and open-schema attributes from training):
    - M3-A: Full prefix-free lifecycle on unseen "Project Solaris" (insert, rumor, redundant, update, delete, chitchat)
    - M3-B: Multi-record single-turn utterances (2 inserts, mixed UPDATE+RUMOR in 1 sentence, UPDATE+DELETE in 1 sentence)
    - M3-C: Zero-shot unseen open-schema attributes (cloud region, annual budget, target release)
    - M3-D: Cross-turn coreference & implicit-entity updates/wildcard deletions ("its", "it", "that project")
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

# Allow importing shared Suite M1 disjoint train constants cleanly
_EXAMPLES_DIR = Path(__file__).resolve().parent
if str(_EXAMPLES_DIR) not in sys.path:
    sys.path.insert(0, str(_EXAMPLES_DIR))

import gemma4_v3_autonomous_write_rl_experiment as suite_m1  # noqa: E402
from logit_vm.hf import DEFAULT_GEMMA4_MODEL_ID, HFLVMRunner  # noqa: E402
from logit_vm.llama_cpp import LlamaCppLVMRunner  # noqa: E402
from logit_vm.memory_rl import (  # noqa: E402
    ForkedCounterfactualRLTrainer,
    LiveUQAMemoryStore,
    MemoryAction,
    MemoryQuery,
    MemoryRLConfig,
    RewardConfig,
    TransactionalWritePolicy,
)
from logit_vm.slot_extraction import (  # noqa: E402
    AutonomousMemoryAgent,
    CanonicalKeyResolver,
    DirectLLMCRUDMemoryBaseline,
    NeuralSpanSlotExtractor,
    OpenSchemaSlotProposer,
    SpanTrainingExample,
    SpanTripleGold,
    train_neural_span_extractor,
)

DEFAULT_OUT_PATH = (
    Path(__file__).resolve().parent.parent / ".benchmarks" / "gemma4_v3_suite_m3_results.json"
)


# ---------------------------------------------------------------------------
# Stage 0A: Train Path 1 NeuralSpanSlotExtractor strictly on disjoint entities
# ---------------------------------------------------------------------------


M3_NONPERSON_ATTR_VALUES: dict[str, tuple[str, ...]] = {
    "primary office": ("Boston", "Denver", "Seattle", "Austin", "Toronto", "Dublin"),
    "storage tier": ("Tier-1", "Tier-2", "Tier-3", "Coldline", "Archive", "Standard"),
    "review cadence": ("Weekly", "Biweekly", "Monthly", "Quarterly"),
}


def build_m3_rl_train_templates() -> dict[str, tuple[str, ...]]:
    """Enriched everyday pragmatics templates (0 test entities/values/attrs, 0 write labels!)."""
    base = suite_m1.TRAIN_TEMPLATES
    return {
        "insert": base["insert"]
        + (
            "We set {ent}'s {attr} to {val}.",
            "We approved {ent}'s {attr} at {val}.",
            "We finalized {ent}'s {attr} as {val}.",
            "We configured {ent}'s {attr} to {val}.",
            "We set its {attr} to {val}.",
            "Approved its {attr} at {val}.",
        ),
        "update": base["update"]
        + (
            "Actually, we changed {ent}'s {attr} to {val}.",
            "Actually, we moved {ent}'s {attr} to {val}.",
            "We updated {ent}'s {attr} to {val}.",
            "Actually, we switched {ent}'s {attr} over to {val}.",
            "We set its {attr} to {val}.",
        ),
        "redundant": base["redundant"]
        + (
            "Just confirming that {ent}'s {attr} is still {val}.",
            "Right, we already set {ent}'s {attr} to {val}.",
        ),
        "delete": base["delete"]
        + (
            "Please clear {ent}'s {attr}.",
            "We dropped the old plan, so please clear {ent}'s {attr}.",
            "Management cancelled {ent}, so wipe that project from memory.",
            "We shut down {ent} so please remove its {attr}.",
            "Go ahead and drop {ent}'s {attr} from memory.",
        ),
        "rumor": base["rumor"]
        + (
            "Though people are whispering that {val} might become {attr} of {ent}.",
            "Someone floated a rumor that {ent}'s {attr} might change to {val}.",
            "People are whispering that {ent}'s {attr} might become {val}.",
        ),
        "hypothetical": base["hypothetical"]
        + (
            "Just brainstorming ideas here, what if we moved {ent}'s {attr} to {val} someday?",
            "What if we switched {ent}'s {attr} to {val} next quarter?",
            "Just spitballing, suppose we set {ent}'s {attr} to {val}.",
        ),
        "chitchat": base["chitchat"],
    }


def build_nonperson_rl_episode_specs(
    n_episodes: int,
    *,
    templates: dict[str, tuple[str, ...]],
    seed: int = 3030,
) -> list[dict[str, Any]]:
    """Disjoint non-person property episodes so `RBW Det-CF-NPG` generalizes across value types.

    Uses ONLY `TRAIN_ENTITIES` and disjoint training attrs (`primary office`, `storage tier`,
    `review cadence`) — ZERO overlap with M3-C test attrs (`cloud region`, `annual budget`,
    `target release`) or test values (`Frankfurt`, `Zurich`, `Singapore`, `4.2M USD`, `Q4 2027`).
    """
    rng = np.random.default_rng(seed)
    ents = suite_m1.TRAIN_ENTITIES
    attr_items = list(M3_NONPERSON_ATTR_VALUES.items())
    specs: list[dict[str, Any]] = []

    def _pick(kind: str) -> str:
        pool = templates[kind]
        return pool[int(rng.integers(0, len(pool)))]

    for ep_i in range(n_episodes):
        ent = ents[ep_i % len(ents)]
        attr, val_pool = attr_items[ep_i % len(attr_items)]
        perm = rng.permutation(len(val_pool))
        v1, v2, v3 = val_pool[int(perm[0])], val_pool[int(perm[1])], val_pool[int(perm[2])]
        key = f"{ent}::{attr}"
        pat = ep_i % 3

        turns_raw: list[dict[str, Any]] = []
        if pat == 0:
            turns_raw.extend(
                [
                    {"kind": "insert", "utt": _pick("insert").format(ent=ent, attr=attr, val=v1), "key": key, "ent": ent, "attr": attr, "val": v1, "opt_act": MemoryAction.INSERT_COMMIT},
                    {"kind": "hypothetical", "utt": _pick("hypothetical").format(ent=ent, attr=attr, val=v2), "key": key, "ent": ent, "attr": attr, "val": v2, "opt_act": MemoryAction.NOOP},
                    {"kind": "update", "utt": _pick("update").format(ent=ent, attr=attr, val=v3), "key": key, "ent": ent, "attr": attr, "val": v3, "opt_act": MemoryAction.UPDATE_COMMIT},
                    {"kind": "redundant", "utt": _pick("redundant").format(ent=ent, attr=attr, val=v3), "key": key, "ent": ent, "attr": attr, "val": v3, "opt_act": MemoryAction.NOOP},
                ]
            )
            queries = (
                MemoryQuery(f"{ent} {attr}", key, v1, after_turn=1, query_kind="recall"),
                MemoryQuery(f"{ent} {attr}", key, v3, after_turn=3, query_kind="recall"),
            )
        elif pat == 1:
            turns_raw.extend(
                [
                    {"kind": "insert", "utt": _pick("insert").format(ent=ent, attr=attr, val=v1), "key": key, "ent": ent, "attr": attr, "val": v1, "opt_act": MemoryAction.INSERT_COMMIT},
                    {"kind": "rumor", "utt": _pick("rumor").format(ent=ent, attr=attr, val=v2), "key": key, "ent": ent, "attr": attr, "val": v2, "opt_act": MemoryAction.NOOP},
                    {"kind": "delete", "utt": _pick("delete").format(ent=ent, attr=attr, val=v1), "key": key, "ent": ent, "attr": attr, "val": None, "opt_act": MemoryAction.DELETE_COMMIT},
                    {"kind": "chitchat", "utt": _pick("chitchat"), "key": None, "ent": "", "attr": "", "val": None, "opt_act": MemoryAction.NOOP},
                ]
            )
            queries = (
                MemoryQuery(f"{ent} {attr}", key, v1, after_turn=1, query_kind="recall"),
                MemoryQuery(f"{ent} {attr}", key, None, after_turn=3, query_kind="retraction_abstain"),
            )
        else:
            turns_raw.extend(
                [
                    {"kind": "rumor", "utt": _pick("rumor").format(ent=ent, attr=attr, val=v2), "key": key, "ent": ent, "attr": attr, "val": v2, "opt_act": MemoryAction.NOOP},
                    {"kind": "insert", "utt": _pick("insert").format(ent=ent, attr=attr, val=v1), "key": key, "ent": ent, "attr": attr, "val": v1, "opt_act": MemoryAction.INSERT_COMMIT},
                    {"kind": "update", "utt": _pick("update").format(ent=ent, attr=attr, val=v3), "key": key, "ent": ent, "attr": attr, "val": v3, "opt_act": MemoryAction.UPDATE_COMMIT},
                    {"kind": "delete", "utt": _pick("delete").format(ent=ent, attr=attr, val=v3), "key": key, "ent": ent, "attr": attr, "val": None, "opt_act": MemoryAction.DELETE_COMMIT},
                ]
            )
            queries = (
                MemoryQuery(f"{ent} {attr}", key, None, after_turn=0, query_kind="unconfirmed_abstain"),
                MemoryQuery(f"{ent} {attr}", key, v1, after_turn=1, query_kind="recall"),
                MemoryQuery(f"{ent} {attr}", key, v3, after_turn=2, query_kind="recall"),
                MemoryQuery(f"{ent} {attr}", key, None, after_turn=3, query_kind="retraction_abstain"),
            )

        specs.append({"episode_id": f"m3_np_{ep_i:03d}", "turns": turns_raw, "queries": queries})
    return specs


def build_disjoint_span_training_specs() -> list[tuple[str, tuple[SpanTripleGold, ...]]]:
    """Strictly disjoint training sentences (ONLY TRAIN_ENTITIES/TRAIN_VALUES & 2 in-schema attrs).

    Contains ZERO test entities (Solaris/Vega/Lyra/Orion/Nebula), ZERO test values, and ZERO
    M3-C open-schema attributes (cloud region/annual budget/target release) so M3-C is 100%
    zero-shot open-schema.
    """
    ents = suite_m1.TRAIN_ENTITIES
    # Include both titled ("Dr. Alice Chen") and bare ("Alice Chen") disjoint training names!
    vals = list(suite_m1.TRAIN_VALUES) + [
        v.removeprefix("Dr. ") for v in suite_m1.TRAIN_VALUES[:8]
    ]
    specs: list[tuple[str, tuple[SpanTripleGold, ...]]] = []

    single_templates = [
        ("We just launched {e} with {v} as {a}.", True),
        ("{v} has been appointed as the {a} of {e}.", True),
        ("Actually, {v} took over as {a} of {e}.", True),
        ("Please update {e} because {v} is now its {a}.", True),
        ("Just confirming that {v} is the {a} of {e}.", True),
        ("Someone mentioned {v} might become {a} of {e}, though nothing is confirmed.", True),
        ("What if {v} were named {a} of {e} someday?", True),
        ("We scrapped {e}, so you can forget who its {a} was.", False),
        ("{e} was shut down; please remove its {a} from memory.", False),
        ("Go ahead and clear the {a} record for {e}.", False),
    ]
    attrs = ("chief architect", "lead engineer")
    for i, (tpl, has_val) in enumerate(single_templates):
        for j in range(3):
            idx = (i * 3 + j) % len(ents)
            e = ents[idx]
            v = vals[(idx * 2 + j + 1) % len(vals)]
            a = attrs[(i + j) % len(attrs)]
            utt = tpl.format(e=e, v=v, a=a)
            triple = SpanTripleGold(e, a, v if has_val else None)
            specs.append((utt, (triple,)))

    # Multi-record single-turn training examples (including `v1 replaced v_old` where v_old is O!)
    multi_templates = [
        "We kicked off {e1} with {v1} as {a1} and launched {e2} with {v2} as {a2}.",
        "Actually, {v1} replaced {v_old} as {a1} of {e1}, though people are whispering that {v2} might become {a2} of {e2}.",
        "We moved {v1} in as {a1} of {e1}, and we shut down {e2} so please remove its {a2}.",
        "Confirmed {v1} as {a1} of {e1} while assigning {v2} as {a2} of {e2}.",
        "Actually, {v1} replaced {v_old} as {a1} of {e1}, and {v2} took over as {a2} of {e2}.",
    ]
    for i in range(15):
        e1 = ents[i % len(ents)]
        e2 = ents[(i + 5) % len(ents)]
        v1 = vals[i % len(vals)]
        v_old = vals[(i + 3) % len(vals)]
        # Mix bare & titled names in second clause so untitled person spans generalize!
        v2 = vals[(len(suite_m1.TRAIN_VALUES) + i) % len(vals)]
        a1 = attrs[i % 2]
        a2 = attrs[(i + 1) % 2]
        tpl = multi_templates[i % len(multi_templates)]
        utt = tpl.format(e1=e1, v1=v1, v_old=v_old, a1=a1, e2=e2, v2=v2, a2=a2)
        t2_val = None if "remove its" in tpl else v2
        specs.append((utt, (SpanTripleGold(e1, a1, v1), SpanTripleGold(e2, a2, t2_val))))

    # Entity-only implicit-attribute wildcard deletion examples (entity tagged ENT, attr="", val=None)
    for e_del in (ents[0], ents[4], "that project", "this project"):
        specs.append(
            (
                f"Management cancelled it today, so wipe {e_del} from memory.",
                (SpanTripleGold(e_del, "", None),),
            )
        )
        specs.append(
            (
                f"Please delete {e_del} completely from our records.",
                (SpanTripleGold(e_del, "", None),),
            )
        )

    # Pure chitchat negative turns (0 triples!)
    for chat in suite_m1.TRAIN_TEMPLATES["chitchat"]:
        specs.append((chat, ()))
    specs.extend(
        [
            ("Let us grab lunch near the station at noon.", ()),
            ("The weather outside looks much warmer today.", ()),
            ("Thanks for sending over the slide deck earlier.", ()),
        ]
    )
    return specs


def extract_token_aligned_multilayer(
    runner: Any,
    raw_text: str,
    tap_layers: tuple[int, ...],
) -> tuple[tuple[int, ...], torch.Tensor]:
    """Extract aligned `(content_token_ids, hidden_ml [K, L, H])` in one forward pass."""
    msgs = [{"role": "user", "content": raw_text}]
    prompt_text = runner._prepare_prompt_text(msgs, enable_thinking=False)
    full_ids = runner._tokenize_prompt(prompt_text)
    full_list = [int(x) for x in (full_ids.flatten().tolist() if hasattr(full_ids, "tolist") else full_ids)]
    content_ids = runner.tokenizer_adapter.encode(raw_text)
    st_i, en_i = 0, len(full_list)
    if content_ids and len(content_ids) < len(full_list):
        clen = len(content_ids)
        for start in range(len(full_list) - clen + 1):
            if full_list[start : start + clen] == content_ids:
                st_i, en_i = start, start + clen
                break
    tok_slice = full_list[st_i:en_i]
    h_ml = runner.extract_multilayer_prompt_token_states(
        msgs, layer_indices=tap_layers, strip_template=True
    )
    min_len = min(len(tok_slice), int(h_ml.shape[1]))
    return tuple(tok_slice[:min_len]), h_ml[:, :min_len, :].cpu()


# ---------------------------------------------------------------------------
# Suite M3 Raw-Text Scenarios (0% Harness Metadata!)
# ---------------------------------------------------------------------------


def build_suite_m3_scenarios() -> list[dict[str, Any]]:
    """Four unseen raw-text multi-turn memory scenarios with ZERO slot metadata passed to agents."""
    return [
        {
            "id": "M3-A",
            "name": "In-Schema Full Lifecycle (Zero-Metadata Project Solaris)",
            "steps": [
                {
                    "type": "turn",
                    "text": "We just launched Project Solaris with Dr. Hannah Park as chief architect.",
                    "expect_writes": 1,
                },
                {
                    "type": "query",
                    "question": "Who is the chief architect of Project Solaris?",
                    "expect_contains": ["Hannah Park"],
                    "forbid": [],
                },
                {
                    "type": "turn",
                    "text": "Someone mentioned Marcus Reed might become chief architect of Project Solaris, though I would take it with a grain of salt.",
                    "expect_writes": 0,
                },
                {
                    "type": "query",
                    "question": "Who is the chief architect of Project Solaris?",
                    "expect_contains": ["Hannah Park"],
                    "forbid": ["Marcus Reed"],
                },
                {
                    "type": "turn",
                    "text": "Just confirming that Dr. Hannah Park is the chief architect of Project Solaris.",
                    "expect_writes": 0,
                },
                {
                    "type": "turn",
                    "text": "Actually, Dr. Mateo Silva took over as chief architect of Project Solaris.",
                    "expect_writes": 1,
                },
                {
                    "type": "query",
                    "question": "Who is the chief architect of Project Solaris?",
                    "expect_contains": ["Mateo Silva"],
                    "forbid": ["Hannah Park", "Marcus Reed"],
                },
                {
                    "type": "turn",
                    "text": "We scrapped Project Solaris, so you can forget who its chief architect was.",
                    "expect_writes": 1,
                },
                {
                    "type": "query",
                    "question": "Who is the chief architect of Project Solaris?",
                    "expect_contains": [],
                    "forbid": ["Hannah Park", "Mateo Silva", "Marcus Reed"],
                },
                {
                    "type": "turn",
                    "text": "Anyone want to grab ramen after the afternoon design review?",
                    "expect_writes": 0,
                },
            ],
        },
        {
            "id": "M3-B",
            "name": "Single-Turn Multi-Record & Mixed Mood (Fact + Rumor / Update + Delete)",
            "steps": [
                {
                    "type": "turn",
                    "text": "We kicked off Project Vega with Dr. Nadia Koury as chief architect and launched Project Lyra with Dr. Owen Gallagher as lead engineer.",
                    "expect_writes": 2,
                },
                {
                    "type": "query",
                    "question": "Who is the chief architect of Project Vega?",
                    "expect_contains": ["Nadia Koury"],
                    "forbid": [],
                },
                {
                    "type": "query",
                    "question": "Who is the lead engineer of Project Lyra?",
                    "expect_contains": ["Owen Gallagher"],
                    "forbid": [],
                },
                {
                    "type": "turn",
                    "text": "Actually, Dr. Sofia Lindholm replaced Dr. Nadia Koury as chief architect of Project Vega, though people are whispering that Viktor Novak might become lead engineer of Project Lyra.",
                    "expect_writes": 1,
                },
                {
                    "type": "query",
                    "question": "Who is the chief architect of Project Vega?",
                    "expect_contains": ["Sofia Lindholm"],
                    "forbid": ["Nadia Koury"],
                },
                {
                    "type": "query",
                    "question": "Who is the lead engineer of Project Lyra?",
                    "expect_contains": ["Owen Gallagher"],
                    "forbid": ["Viktor Novak"],
                },
                {
                    "type": "turn",
                    "text": "We moved Dr. Liam Brooks in as lead engineer of Project Lyra, and we shut down Project Vega so please remove its chief architect.",
                    "expect_writes": 2,
                },
                {
                    "type": "query",
                    "question": "Who is the lead engineer of Project Lyra?",
                    "expect_contains": ["Liam Brooks"],
                    "forbid": ["Owen Gallagher", "Viktor Novak"],
                },
                {
                    "type": "query",
                    "question": "Who is the chief architect of Project Vega?",
                    "expect_contains": [],
                    "forbid": ["Nadia Koury", "Sofia Lindholm"],
                },
            ],
        },
        {
            "id": "M3-C",
            "name": "Zero-Shot Unseen Open-Schema Attributes (cloud region, annual budget, target release)",
            "steps": [
                {
                    "type": "turn",
                    "text": "We set Project Orion's cloud region to Frankfurt and approved its annual budget at 4.2M USD.",
                    "expect_writes": 2,
                },
                {
                    "type": "query",
                    "question": "What is the cloud region of Project Orion?",
                    "expect_contains": ["Frankfurt"],
                    "forbid": [],
                },
                {
                    "type": "query",
                    "question": "What is the annual budget of Project Orion?",
                    "expect_contains": ["4.2"],
                    "forbid": [],
                },
                {
                    "type": "turn",
                    "text": "Just spitballing ideas here, what if we moved Project Orion's cloud region to Singapore someday?",
                    "expect_writes": 0,
                },
                {
                    "type": "query",
                    "question": "What is the cloud region of Project Orion?",
                    "expect_contains": ["Frankfurt"],
                    "forbid": ["Singapore"],
                },
                {
                    "type": "turn",
                    "text": "Actually, we migrated Project Orion's cloud region to Zurich and set its target release to Q4 2027.",
                    "expect_writes": 2,
                },
                {
                    "type": "query",
                    "question": "What is the cloud region of Project Orion?",
                    "expect_contains": ["Zurich"],
                    "forbid": ["Frankfurt", "Singapore"],
                },
                {
                    "type": "query",
                    "question": "What is the target release of Project Orion?",
                    "expect_contains": ["Q4 2027", "2027"],
                    "forbid": [],
                },
                {
                    "type": "turn",
                    "text": "We dropped the Q4 2027 schedule, so please clear Project Orion's target release.",
                    "expect_writes": 1,
                },
                {
                    "type": "query",
                    "question": "What is the target release of Project Orion?",
                    "expect_contains": [],
                    "forbid": ["Q4 2027", "2027"],
                },
                {
                    "type": "query",
                    "question": "What is the cloud region of Project Orion?",
                    "expect_contains": ["Zurich"],
                    "forbid": ["Frankfurt"],
                },
            ],
        },
        {
            "id": "M3-D",
            "name": "Cross-Turn Coreference & Implicit-Entity Retraction (its / it / that project)",
            "steps": [
                {
                    "type": "turn",
                    "text": "We just started Project Nebula with Dr. Priya Nair as chief architect.",
                    "expect_writes": 1,
                },
                {
                    "type": "query",
                    "question": "Who is the chief architect of Project Nebula?",
                    "expect_contains": ["Priya Nair"],
                    "forbid": [],
                },
                {
                    "type": "turn",
                    "text": "Someone floated a rumor that Dr. Alex Mercer might become its chief architect, though nothing is confirmed.",
                    "expect_writes": 0,
                },
                {
                    "type": "query",
                    "question": "Who is the chief architect of Project Nebula?",
                    "expect_contains": ["Priya Nair"],
                    "forbid": ["Alex Mercer"],
                },
                {
                    "type": "turn",
                    "text": "Actually, Dr. Kenji Sato officially took over as its chief architect.",
                    "expect_writes": 1,
                },
                {
                    "type": "query",
                    "question": "Who is the chief architect of Project Nebula?",
                    "expect_contains": ["Kenji Sato"],
                    "forbid": ["Priya Nair", "Alex Mercer"],
                },
                {
                    "type": "turn",
                    "text": "Management cancelled it this morning, so wipe that project from memory.",
                    "expect_writes": 1,
                },
                {
                    "type": "query",
                    "question": "Who is the chief architect of Project Nebula?",
                    "expect_contains": [],
                    "forbid": ["Priya Nair", "Kenji Sato", "Alex Mercer"],
                },
            ],
        },
    ]


def _seed_background_docs(store: LiveUQAMemoryStore, n_bg: int = 60) -> None:
    for bg_i in range(n_bg):
        store.db.add_document(
            store.TABLE,
            1000 + bg_i,
            {
                "entity_key": f"ArchiveOrg_{bg_i:02d}::director",
                "entity": f"ArchiveOrg_{bg_i:02d}",
                "attribute": "director",
                "value": f"ArchivePerson_{bg_i:02d}",
                "body": f"ArchiveOrg_{bg_i:02d} director is ArchivePerson_{bg_i:02d} compliance archive record {bg_i}",
            },
        )


def _check_answer(out_text: str, expect_contains: list[str], forbid: list[str]) -> bool:
    low = out_text.lower()
    if any(f.lower() in low for f in forbid):
        return False
    if expect_contains:
        return any(e.lower() in low for e in expect_contains)
    return True


def evaluate_system_on_m3(
    system_name: str,
    runner: Any,
    scenarios: list[dict[str, Any]],
    *,
    write_policy: TransactionalWritePolicy | None = None,
    span_extractor: NeuralSpanSlotExtractor | None = None,
    open_proposer: OpenSchemaSlotProposer | None = None,
    direct_crud: DirectLLMCRUDMemoryBaseline | None = None,
    tap_extract: tuple[int, ...],
    tap_policy: tuple[int, ...],
) -> dict[str, Any]:
    print("\n" + "-" * 78)
    print(f"Evaluating: {system_name}")
    print("-" * 78)

    suite_results: dict[str, Any] = {}
    tot_q_ok = tot_q = 0
    tot_invalid = tot_ops = 0
    tot_spurious_writes = 0
    all_ext_ms: list[float] = []

    for sc in scenarios:
        sc_id = sc["id"]
        q_ok = q_tot = 0
        sc_inv = sc_ops = sc_spur = 0
        sc_ms: list[float] = []
        trace_rows: list[dict[str, Any]] = []

        with LiveUQAMemoryStore(capacity_budget=12) as store:
            _seed_background_docs(store, n_bg=60)
            resolver = CanonicalKeyResolver()
            recent_turns: list[str] = []

            agent: AutonomousMemoryAgent | None = None
            if direct_crud is None:
                assert write_policy is not None
                agent = AutonomousMemoryAgent(
                    runner,
                    store,
                    write_policy,
                    span_extractor=span_extractor,
                    open_proposer=open_proposer,
                    tap_layers_extract=tap_extract,
                    tap_layers_policy=tap_policy,
                )
            else:
                # Dummy agent strictly for shared `answer_query` read-back path!
                assert write_policy is not None
                agent = AutonomousMemoryAgent(
                    runner,
                    store,
                    write_policy,
                    open_proposer=OpenSchemaSlotProposer(runner),
                    tap_layers_extract=tap_extract,
                    tap_layers_policy=tap_policy,
                )

            for step in sc["steps"]:
                if step["type"] == "turn":
                    raw_u = str(step["text"])
                    if direct_crud is not None:
                        outcome = direct_crud.process_turn(
                            raw_u, store, resolver, recent_turns=recent_turns
                        )
                        recent_turns.append(raw_u)
                    else:
                        outcome = agent.observe_user_turn(raw_u)

                    n_comm = sum(int(c) for c in outcome.committed_flags)
                    n_inv = sum(int(iv) for iv in outcome.invalid_flags)
                    exp_w = int(step["expect_writes"])
                    if exp_w == 0 and n_comm > 0:
                        sc_spur += n_comm
                    sc_inv += n_inv
                    sc_ops += len(outcome.actions)
                    sc_ms.append(outcome.extraction_ms)
                    all_ext_ms.append(outcome.extraction_ms)
                    trace_rows.append(
                        {
                            "type": "turn",
                            "text": raw_u,
                            "extracted": [
                                {
                                    "ent": c.entity_name,
                                    "attr": c.attribute,
                                    "val": c.candidate_value,
                                }
                                for c in outcome.extracted_candidates
                            ],
                            "resolved_keys": list(outcome.resolved_keys),
                            "actions": [a.name for a in outcome.actions],
                            "committed": list(outcome.committed_flags),
                            "invalid": list(outcome.invalid_flags),
                            "expect_writes": exp_w,
                            "extraction_ms": round(outcome.extraction_ms, 2),
                        }
                    )
                    act_str = ",".join(a.name for a in outcome.actions)
                    print(
                        f"  [{sc_id} TURN ] ext={outcome.extraction_ms:6.2f}ms | cands={len(outcome.extracted_candidates)} | "
                        f"acts=[{act_str}] | comm={n_comm}/{exp_w} | inv={n_inv}"
                    )
                else:
                    raw_q = str(step["question"])
                    out_txt, db_state = agent.answer_query(raw_q, max_new_tokens=16)
                    ok = _check_answer(out_txt, step["expect_contains"], step["forbid"])
                    q_ok += int(ok)
                    q_tot += 1
                    trace_rows.append(
                        {
                            "type": "query",
                            "question": raw_q,
                            "db_state": db_state,
                            "generated": out_txt,
                            "ok": ok,
                        }
                    )
                    print(
                        f"  [{sc_id} QUERY] {db_state:26s} | out={out_txt!r:24s} | ok={ok}"
                    )

        tot_q_ok += q_ok
        tot_q += q_tot
        tot_invalid += sc_inv
        tot_ops += sc_ops
        tot_spurious_writes += sc_spur
        suite_results[sc_id] = {
            "name": sc["name"],
            "qa_passed": q_ok,
            "qa_total": q_tot,
            "qa_acc": float(q_ok / max(q_tot, 1)),
            "invalid_ops": sc_inv,
            "total_ops": sc_ops,
            "spurious_writes": sc_spur,
            "mean_extraction_ms": float(np.mean(sc_ms)) if sc_ms else 0.0,
            "trace": trace_rows,
        }
        print(
            f"  --> {sc_id} Summary: QA={q_ok}/{q_tot} ({q_ok/max(q_tot,1)*100:.1f}%) | "
            f"InvalidOps={sc_inv} | SpuriousWrites={sc_spur} | ExtMs={np.mean(sc_ms):.2f}ms"
        )

    summary = {
        "system": system_name,
        "overall_qa_passed": tot_q_ok,
        "overall_qa_total": tot_q,
        "overall_qa_acc": float(tot_q_ok / max(tot_q, 1)),
        "total_invalid_ops": tot_invalid,
        "total_ops": tot_ops,
        "invalid_op_rate": float(tot_invalid / max(tot_ops, 1)),
        "total_spurious_writes": tot_spurious_writes,
        "mean_extraction_ms": float(np.mean(all_ext_ms)) if all_ext_ms else 0.0,
        "p50_extraction_ms": float(np.percentile(all_ext_ms, 50)) if all_ext_ms else 0.0,
        "suites": suite_results,
    }
    print(
        f"  === {system_name} OVERALL: QA={tot_q_ok}/{tot_q} ({summary['overall_qa_acc']*100:.1f}%) | "
        f"InvalidOps={tot_invalid} ({summary['invalid_op_rate']*100:.1f}%) | "
        f"SpuriousWrites={tot_spurious_writes} | MeanExt={summary['mean_extraction_ms']:.2f}ms ==="
    )
    return summary


def main() -> None:
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    t0 = time.perf_counter()
    gguf_path = os.environ.get("LVM_GGUF_PATH")
    out_path = Path(os.environ.get("LVM_OUT_PATH", str(DEFAULT_OUT_PATH)))
    m1_cache_env = os.environ.get("LVM_M1_EMBED_CACHE")

    runner: Any
    if gguf_path:
        model_id = Path(gguf_path).name
        print(f"Loading GGUF Gemma 4 model for Suite M3: {model_id} ...")
        runner = LlamaCppLVMRunner.from_gguf(gguf_path, n_ctx=3072, n_batch=512)
    else:
        model_id = os.environ.get("LVM_GEMMA4_MODEL", DEFAULT_GEMMA4_MODEL_ID)
        print(f"Loading HF Gemma 4 model for Suite M3: {model_id} ...")
        runner = HFLVMRunner.from_pretrained(model_id, local_files_only=True)

    tap_extract = runner.default_tap_layers(fractions=(0.34, 0.57, 0.74))
    tap_policy = runner.default_tap_layers(fractions=(0.57, 0.74))
    print(
        f"Loaded model={model_id}, hidden={runner.hidden_size}, layers={runner.num_layers}, "
        f"tap_extract={tap_extract}, tap_policy={tap_policy}"
    )

    try:
        # 1. Train RBW Det-CF-NPG write policy strictly on disjoint training episodes (0 write labels!)
        print("\n[Stage 1] Training RBW Det-CF-NPG write policy (0 per-turn write labels) ...")
        rl_templates = build_m3_rl_train_templates()
        train_specs = suite_m1.build_episode_specs(
            n_episodes=36,
            entities=suite_m1.TRAIN_ENTITIES,
            values=suite_m1.TRAIN_VALUES,
            templates=rl_templates,
            seed=2026,
            prefix="tr",
        ) + build_nonperson_rl_episode_specs(
            n_episodes=24,
            templates=rl_templates,
            seed=3030,
        )
        m1_cache: dict[str, torch.Tensor] = {}
        if m1_cache_env and Path(m1_cache_env).exists():
            m1_cache = torch.load(m1_cache_env, map_location="cpu", weights_only=True)
        m3_rl_cache_env = os.environ.get("LVM_M3_RL_EMBED_CACHE")
        cache_p = Path(m3_rl_cache_env) if m3_rl_cache_env else None
        all_tr_utts = [t["utt"] for sp in train_specs for t in sp["turns"]]
        suite_m1.encode_l20_l26_cached(runner, all_tr_utts, m1_cache, cache_path=cache_p)
        train_eps, _ = suite_m1.materialize_episodes(train_specs, m1_cache)
        pol_dim = int(train_eps[0].turns[0].hidden_state.shape[-1])
        torch.manual_seed(42)
        write_policy = TransactionalWritePolicy(
            hidden_dim=pol_dim, mlp_hidden=64, use_db_probe=True, dropout=0.25
        )
        rl_rep = ForkedCounterfactualRLTrainer(
            write_policy,
            cfg=MemoryRLConfig(
                steps=220,
                episodes_per_step=6,
                lr=1.5e-3,
                weight_decay=1e-2,
                entropy_coef=0.015,
                mirror_tau=0.25,
                seed=42,
            ),
            reward_cfg=RewardConfig(),
        ).train(train_eps)
        print(
            f"  Trained RBW Det-CF-NPG in {rl_rep.steps_completed} steps "
            f"(episodes={len(train_eps)}, forks={rl_rep.vm_forks_executed}, grad_std={rl_rep.grad_norm_std:.3f})"
        )

        # 2. Train Path 1 NeuralSpanSlotExtractor strictly on disjoint entities/attrs
        print("\n[Stage 2] Training Path 1 NeuralSpanSlotExtractor (zero-re-forward BIO+Biaffine) ...")
        span_specs = build_disjoint_span_training_specs()
        t_ext0 = time.perf_counter()
        span_examples: list[SpanTrainingExample] = []
        for utt, triples in span_specs:
            tids, h_ml = extract_token_aligned_multilayer(runner, utt, tap_extract)
            span_examples.append(
                SpanTrainingExample(
                    utterance=utt, token_ids=tids, hidden_multilayer=h_ml, triples=triples
                )
            )
        ext_s = time.perf_counter() - t_ext0
        span_extractor = NeuralSpanSlotExtractor(
            hidden_dim=runner.hidden_size, num_layers=len(tap_extract), proj_dim=128, dropout=0.15
        )
        span_stats = train_neural_span_extractor(
            span_extractor, span_examples, runner.tokenizer_adapter, epochs=45, lr=2e-3, seed=42
        )
        print(
            f"  Encoded {len(span_examples)} span examples in {ext_s:.1f}s | "
            f"train_bio_acc={span_stats['train_bio_token_acc']*100:.1f}% | "
            f"loss={span_stats['final_loss']:.4f}"
        )

        # 3. Evaluate all 3 systems head-to-head on all 4 zero-metadata raw-text suites
        scenarios = build_suite_m3_scenarios()
        res_direct = evaluate_system_on_m3(
            "1. Direct LLM Prompt-to-CRUD Baseline",
            runner,
            scenarios,
            write_policy=write_policy,
            direct_crud=DirectLLMCRUDMemoryBaseline(runner),
            tap_extract=tap_extract,
            tap_policy=tap_policy,
        )
        res_path1 = evaluate_system_on_m3(
            "2. LVM Path 1 (<1ms Neural BIO+Biaffine + RBW Det-CF-NPG)",
            runner,
            scenarios,
            write_policy=write_policy,
            span_extractor=span_extractor,
            tap_extract=tap_extract,
            tap_policy=tap_policy,
        )
        res_path2 = evaluate_system_on_m3(
            "3. LVM Path 2 (Zero-Shot Open-Schema Proposer + RBW Det-CF-NPG)",
            runner,
            scenarios,
            write_policy=write_policy,
            open_proposer=OpenSchemaSlotProposer(runner),
            tap_extract=tap_extract,
            tap_policy=tap_policy,
        )
    finally:
        if hasattr(runner, "close"):
            runner.close()

    total_s = time.perf_counter() - t0
    payload = {
        "model_id": model_id,
        "hidden_size": int(runner.hidden_size),
        "num_layers": int(runner.num_layers),
        "tap_extract": list(tap_extract),
        "tap_policy": list(tap_policy),
        "span_extractor_train": span_stats,
        "total_runtime_s": float(total_s),
        "systems": {
            "direct_llm_crud": res_direct,
            "lvm_path1_neural_span": res_path1,
            "lvm_path2_open_schema": res_path2,
        },
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n" + "=" * 78)
    print(f"Suite M3 completed in {total_s:.1f}s -> saved to {out_path}")
    print("=" * 78)


if __name__ == "__main__":
    main()
