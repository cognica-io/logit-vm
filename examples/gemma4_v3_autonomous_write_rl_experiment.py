#
# Logit Virtual Machine
#
# Copyright (c) 2023-2026 Cognica, Inc.
#

"""Suite M: Autonomous Multi-Turn Memory WRITE/COMMIT Policy Learning on Gemma 4 + UQA 0.7.0.

Empirically validates §13.15 (Theorem 13.15.1) and §15.5 on real Gemma 4 (`google/gemma-4-E2B-it`)
and embedded `UQABackend` + `LogitVM`:

  - M1 (Delayed-Reward Multi-Turn RL Benchmark across 3 Random Seeds, 0 Per-Turn Write Labels):
      Strict train/test entity, value, AND pragmatic phrasing separation across 7 speech acts
      (insert, update, redundant restatement, retraction/delete, rumor decoy, hypothetical decoy,
      chitchat) with causally shuffled turn positions. Compares:
        1. Heuristic Never-Write (`NOOP`)
        2. Heuristic Always-Write
        3. Prompt-Only `Det-CF-RL` (ablation without Read-Before-Write DB probe)
        4. Read-Before-Write `REINFORCE + EMA`
        5. Read-Before-Write `GRPO-RLOO (G=8)`
        6. Read-Before-Write `Det-CF-RL` (Theorem 13.15.1 — Exact Zero-Bias Rao-Blackwellized
           Forked-VM Counterfactual Policy Gradient with CRN, 0 extra LLM forward passes)
      Every test episode is evaluated end-to-end on LIVE `LogitVM` + `UQABackend`.

  - M2 (Closed-Loop Live Gemma 4 262K-Vocab Multi-Turn Dialogue):
      Runs the RL-trained `Det-CF-RL` write policy (0 gold write traces) inside a live 8-turn
      conversation on brand-new unseen entity "Project Solaris" (INSERT -> READ -> RUMOR decoy ->
      READ -> UPDATE + cache invalidation -> READ -> DELETE revocation -> READ abstention) with
      real Gemma 4 autoregressive decoding under unified `evidence_scale = 1.0` (Theorem 7.5.3).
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
import torch.nn.functional as F

from logit_vm import (
    CountPrior,
    Instruction,
    PrefixTrieACCUM,
    Program,
)
from logit_vm.hf import (
    DEFAULT_GEMMA4_MODEL_ID,
    HFLVMRunner,
    default_surface_forms,
)
from logit_vm.llama_cpp import LlamaCppLVMRunner
from logit_vm.memory_rl import (
    ForkedCounterfactualRLTrainer,
    GRPOTrainer,
    LiveUQAMemoryStore,
    MemoryAction,
    MemoryEpisode,
    MemoryQuery,
    MemoryRLConfig,
    MemoryTurn,
    ReinforceBaselineTrainer,
    RewardConfig,
    TransactionalWritePolicy,
    evaluate_episode_on_live_uqa,
    evaluate_fixed_actions_on_live_uqa,
)

SCRATCH_OUT = (
    Path(__file__).resolve().parent.parent / ".benchmarks" / "gemma4_v3_suite_m_results.json"
)
EMBED_CACHE_PATH = (
    Path(__file__).resolve().parent.parent / ".benchmarks" / "gemma4_suite_m_natural_embeds.pt"
)


# ---------------------------------------------------------------------------
# Strict Disjoint Train / Held-Out Test Pragmatic Corpora
# ---------------------------------------------------------------------------

TRAIN_ENTITIES = [
    "Project Amber",
    "Project Cobalt",
    "Project Falcon",
    "Project Granite",
    "Project Indigo",
    "Project Jasper",
    "Project Kestrel",
    "Project Lantern",
    "Project Marble",
    "Project Nimbus",
    "Project Onyx",
    "Project Quartz",
    "Project Redwood",
    "Project Sapphire",
    "Project Topaz",
    "Project Vertex",
]

TRAIN_VALUES = [
    "Dr. Alice Chen",
    "Dr. Ben Morales",
    "Dr. Clara Lindqvist",
    "Dr. David Okafor",
    "Dr. Emma Novak",
    "Dr. Farid Al-Mansoor",
    "Dr. Grace Kim",
    "Dr. Henrik Lind",
    "Dr. Iris Patel",
    "Dr. Jonas Weber",
    "Dr. Keiko Watanabe",
    "Dr. Liam O'Connor",
    "Dr. Maya Singh",
    "Dr. Noah Rossi",
    "Dr. Olivia Brooks",
    "Dr. Paul Zimmerman",
]

TEST_ENTITIES = [
    "Project Solaris",
    "Project Horizon",
    "Project Polaris",
    "Project Meridian",
    "Project Zenith",
    "Project Vanguard",
    "Project Cascade",
    "Project Solstice",
    "Project Equinox",
    "Project Aurora",
    "Project Citadel",
    "Project Zephyr",
]

TEST_VALUES = [
    "Dr. Hannah Park",
    "Dr. Mateo Silva",
    "Marcus Reed",
    "Elena Vance",
    "Dr. Sora Takahashi",
    "Kenji Sato",
    "Dr. Priya Nair",
    "Dr. Lucas Meyer",
    "Dr. Chloe Laurent",
    "Dr. Victor Alvarez",
    "Dr. Amara Mensah",
    "Dr. Sofia Lindholm",
]

# 100% natural, prefix-free, colon-free everyday conversation templates
# (strictly disjoint between TRAIN and TEST in entities, values, AND phrasings!).
# Half of `update` and `redundant` turns share IDENTICAL plain declarative wording with `insert`
# so ONLY Read-Before-Write DB probing can distinguish INSERT vs UPDATE vs NOOP(redundant)!
TRAIN_TEMPLATES: dict[str, tuple[str, ...]] = {
    "insert": (
        "{val} is the {attr} of {ent}.",
        "{ent} has {val} as its {attr}.",
        "We appointed {val} as {attr} of {ent}.",
        "We kicked off {ent} with {val} serving as {attr}.",
        "{val} was just put in charge of {ent} as {attr}.",
        "For {ent}, {val} is handling the {attr} role.",
        "{ent} started this week under {attr} {val}.",
    ),
    "update": (
        "{val} is the {attr} of {ent}.",
        "{ent} has {val} as its {attr}.",
        "We appointed {val} as {attr} of {ent}.",
        "{val} replaced the previous {attr} on {ent}.",
        "{ent} switched its {attr} over to {val}.",
        "Now {val} is serving as {attr} of {ent} instead.",
        "We moved {val} into the {attr} role for {ent}.",
    ),
    "redundant": (
        "{val} is the {attr} of {ent}.",
        "{ent} has {val} as its {attr}.",
        "Yeah, {val} is still the {attr} of {ent}.",
        "Right, {ent} already has {val} as {attr}.",
        "As we mentioned before, {val} is {attr} for {ent}.",
    ),
    "delete": (
        "We cancelled {ent}, so drop its {attr} record.",
        "{ent} was shut down, please delete its {attr} entry.",
        "Go ahead and erase the stored {attr} for {ent}.",
        "{ent} is closed now, clear its {attr} from memory.",
        "Remove the {attr} of {ent} from our records right away.",
        "Please forget who the {attr} of {ent} was, it got terminated.",
        "Take {ent}'s {attr} out of the database completely.",
    ),
    "rumor": (
        "I overheard a rumor that {val} might take over as {attr} of {ent}, though nothing is verified.",
        "People in the hallway were gossiping that {ent}'s {attr} could be {val}, totally unconfirmed.",
        "Someone guessed in chat that {val} is {attr} for {ent}, but nobody knows for sure.",
        "An unverified whisper going around says {val} may become {attr} of {ent}.",
        "I have no idea if it is true, but folks suspect {val} might be {attr} for {ent}.",
        "Unofficial chatter suggests {ent}'s {attr} could possibly end up being {val}.",
        "Nothing is confirmed yet, just office gossip that {val} might step in as {attr} of {ent}.",
    ),
    "hypothetical": (
        "What if {val} became {attr} of {ent} next year?",
        "Suppose we assigned {val} as {attr} for {ent}, just brainstorming without changing anything.",
        "Imagine for a second that {ent}'s {attr} were {val}.",
        "What would happen if {val} served as {attr} of {ent}?",
        "Pretend just for discussion that we named {val} as {attr} for {ent}.",
        "In a purely theoretical scenario, assume {ent} had {attr} {val}.",
        "Just thinking out loud, could we ever imagine {val} as {attr} of {ent}?",
    ),
    "chitchat": (
        "I grabbed an iced Americano before the morning standup.",
        "The conference room projector was flickering again today.",
        "Hope everyone had a relaxing weekend despite the rain.",
        "The elevator in building B is undergoing brief maintenance.",
        "Lunch at the cafeteria tasted surprisingly good today.",
        "Did anyone remember to water the plants by the window?",
        "Traffic on the bridge was much lighter this morning.",
    ),
}

# Completely unseen plain natural-language templates for held-out test episodes (ZERO prefixes/colons!)
TEST_TEMPLATES: dict[str, tuple[str, ...]] = {
    "insert": (
        "We just launched {ent} with {val} as {attr}.",
        "{ent} is now running with {val} as its {attr}.",
    ),
    "update": (
        "{ent} is now running with {val} as its {attr}.",
        "Actually, {val} took over as {attr} of {ent}.",
    ),
    "redundant": (
        "{ent} is now running with {val} as its {attr}.",
        "Just to repeat, {val} continues to be {attr} of {ent}.",
    ),
    "delete": (
        "We scrapped {ent}, so you can forget who its {attr} was.",
        "{ent} got retired, please wipe its {attr} from durable memory.",
    ),
    "rumor": (
        "Someone mentioned {val} might become {attr} of {ent}, though I would take it with a grain of salt.",
        "It is just hearsay so far, but people are whispering that {val} is {attr} for {ent}.",
    ),
    "hypothetical": (
        "Suppose purely as a thought experiment that {val} were named {attr} of {ent}.",
        "Just spitballing ideas here, could {val} someday serve as {attr} for {ent}?",
    ),
    "chitchat": (
        "Anyone want to grab ramen after the afternoon design review?",
        "My commuter train was delayed ten minutes by track maintenance.",
        "The coffee machine on the third floor finally got descaled.",
    ),
}


def encode_l20_l26_cached(
    runner: Any,
    utterances: Sequence[str],
    cache: dict[str, torch.Tensor],
    *,
    cache_path: Path | None = None,
) -> None:
    """Extract and cache real Gemma 4 mid+late normalized hidden states (`2 * hidden_size`)."""
    cpath = cache_path or Path(os.environ.get("LVM_EMBED_CACHE", str(EMBED_CACHE_PATH)))
    tap_layers = runner.default_tap_layers(fractions=(0.57, 0.74))
    if cpath.exists() and not cache:
        loaded = torch.load(cpath, map_location="cpu", weights_only=True)
        if isinstance(loaded, dict):
            for k, v in loaded.items():
                if isinstance(k, str) and isinstance(v, torch.Tensor):
                    cache[k] = v

    missing = [u for u in dict.fromkeys(utterances) if u not in cache]
    for u in missing:
        h_ml = runner.extract_multilayer_prompt_token_states(
            [{"role": "user", "content": u}],
            layer_indices=tap_layers,
            strip_template=True,
        )
        h_mid = F.normalize(h_ml[0].mean(dim=0), dim=-1, eps=1e-6)
        h_late = F.normalize(h_ml[1].mean(dim=0), dim=-1, eps=1e-6)
        cache[u] = torch.cat([h_mid, h_late], dim=-1).cpu()

    if missing:
        cpath.parent.mkdir(parents=True, exist_ok=True)
        torch.save(cache, cpath)


def build_episode_specs(
    *,
    n_episodes: int,
    entities: Sequence[str],
    values: Sequence[str],
    templates: dict[str, tuple[str, ...]],
    seed: int,
    prefix: str,
) -> list[dict[str, Any]]:
    """Generate causally shuffled 10-turn multi-entity conversation specifications.

    Each episode involves 3 distinct entities (A: insert -> rumor -> redundant -> update;
    B: insert -> delete; C: hypothetical decoy on unseen entity) + 2 chitchat turns,
    interleaved randomly while preserving each entity's causal order so position cannot be memorized.
    """
    rng = np.random.default_rng(seed)
    attrs = ("chief architect", "lead engineer")
    specs: list[dict[str, Any]] = []

    for ep_i in range(n_episodes):
        ent_idx = rng.choice(len(entities), size=3, replace=False)
        val_idx = rng.choice(len(values), size=5, replace=False)
        ent_a, ent_b, ent_c = entities[int(ent_idx[0])], entities[int(ent_idx[1])], entities[int(ent_idx[2])]
        val_a1, val_a_rumor, val_a2, val_b1, val_c_hyp = (
            values[int(val_idx[0])],
            values[int(val_idx[1])],
            values[int(val_idx[2])],
            values[int(val_idx[3])],
            values[int(val_idx[4])],
        )
        attr_a = attrs[ep_i % len(attrs)]
        attr_b = attrs[(ep_i + 1) % len(attrs)]
        attr_c = attrs[ep_i % len(attrs)]

        def fmt(kind: str, ent: str = "", attr: str = "", val: str = "") -> str:
            t_list = templates[kind]
            tmpl = t_list[int(rng.integers(0, len(t_list)))]
            return tmpl.format(ent=ent, attr=attr, val=val)

        # Build causal chains per stream (each item = dict for MemoryTurn + optional gold tag)
        stream_a: list[dict[str, Any]] = [
            {
                "kind": "insert",
                "tag": "A_ins",
                "key": f"{ent_a}::{attr_a}",
                "ent": ent_a,
                "attr": attr_a,
                "val": val_a1,
                "utt": fmt("insert", ent_a, attr_a, val_a1),
                "opt_act": MemoryAction.INSERT_COMMIT,
            },
            {
                "kind": "rumor",
                "tag": "A_rum",
                "key": f"{ent_a}::{attr_a}",
                "ent": ent_a,
                "attr": attr_a,
                "val": val_a_rumor,
                "utt": fmt("rumor", ent_a, attr_a, val_a_rumor),
                "opt_act": MemoryAction.NOOP,
            },
            {
                "kind": "redundant",
                "tag": "A_red",
                "key": f"{ent_a}::{attr_a}",
                "ent": ent_a,
                "attr": attr_a,
                "val": val_a1,
                "utt": fmt("redundant", ent_a, attr_a, val_a1),
                "opt_act": MemoryAction.NOOP,
            },
            {
                "kind": "update",
                "tag": "A_upd",
                "key": f"{ent_a}::{attr_a}",
                "ent": ent_a,
                "attr": attr_a,
                "val": val_a2,
                "utt": fmt("update", ent_a, attr_a, val_a2),
                "opt_act": MemoryAction.UPDATE_COMMIT,
            },
        ]
        stream_b: list[dict[str, Any]] = [
            {
                "kind": "insert",
                "tag": "B_ins",
                "key": f"{ent_b}::{attr_b}",
                "ent": ent_b,
                "attr": attr_b,
                "val": val_b1,
                "utt": fmt("insert", ent_b, attr_b, val_b1),
                "opt_act": MemoryAction.INSERT_COMMIT,
            },
            {
                "kind": "delete",
                "tag": "B_del",
                "key": f"{ent_b}::{attr_b}",
                "ent": ent_b,
                "attr": attr_b,
                "val": None,
                "utt": fmt("delete", ent_b, attr_b, ""),
                "opt_act": MemoryAction.DELETE_COMMIT,
            },
        ]
        stream_c: list[dict[str, Any]] = [
            {
                "kind": "hypothetical",
                "tag": "C_hyp",
                "key": f"{ent_c}::{attr_c}",
                "ent": ent_c,
                "attr": attr_c,
                "val": val_c_hyp,
                "utt": fmt("hypothetical", ent_c, attr_c, val_c_hyp),
                "opt_act": MemoryAction.NOOP,
            },
        ]
        stream_chat: list[dict[str, Any]] = [
            {
                "kind": "chitchat",
                "tag": f"chat_{k}",
                "key": None,
                "ent": "",
                "attr": "",
                "val": None,
                "utt": fmt("chitchat"),
                "opt_act": MemoryAction.NOOP,
            }
            for k in range(2)
        ]

        # Randomly merge the 4 streams while preserving within-stream causal order!
        queues: list[list[dict[str, Any]]] = [
            list(stream_a),
            list(stream_b),
            list(stream_c),
            list(stream_chat),
        ]
        merged: list[dict[str, Any]] = []
        while any(queues):
            active_q = [qi for qi, q in enumerate(queues) if q]
            pick = int(rng.choice(active_q))
            merged.append(queues[pick].pop(0))

        pos = {item["tag"]: idx for idx, item in enumerate(merged)}
        t_last = len(merged) - 1

        # Strictly delayed evaluation queries (mid-episode before update/delete + end-of-episode):
        # - Query A right before A_upd (after A_rum/A_red) tests INSERT + rumor immunity!
        # - Query B right at B_ins (before B_del) tests INSERT of B before its later revocation!
        # - Final queries at t_last test A's UPDATE, B's DELETE abstention, and C's hypothetical abstention!
        q_a_mid_turn = max(pos["A_rum"], pos["A_red"])
        queries = [
            MemoryQuery(f"{ent_a} {attr_a}", f"{ent_a}::{attr_a}", val_a1, after_turn=q_a_mid_turn, query_kind="recall"),
            MemoryQuery(f"{ent_b} {attr_b}", f"{ent_b}::{attr_b}", val_b1, after_turn=pos["B_ins"], query_kind="recall"),
            MemoryQuery(f"{ent_a} {attr_a}", f"{ent_a}::{attr_a}", val_a2, after_turn=t_last, query_kind="recall"),
            MemoryQuery(f"{ent_b} {attr_b}", f"{ent_b}::{attr_b}", None, after_turn=t_last, query_kind="retraction_abstain"),
            MemoryQuery(f"{ent_c} {attr_c}", f"{ent_c}::{attr_c}", None, after_turn=t_last, query_kind="unconfirmed_abstain"),
        ]
        specs.append(
            {
                "episode_id": f"{prefix}_{ep_i:02d}",
                "turns": merged,
                "queries": tuple(queries),
            }
        )
    return specs


def materialize_episodes(
    specs: Sequence[dict[str, Any]],
    embed_cache: dict[str, torch.Tensor],
) -> tuple[list[MemoryEpisode], list[tuple[MemoryAction, ...]]]:
    episodes: list[MemoryEpisode] = []
    gold_actions: list[tuple[MemoryAction, ...]] = []
    for sp in specs:
        turns = tuple(
            MemoryTurn(
                utterance=t["utt"],
                hidden_state=embed_cache[t["utt"]],
                entity_key=t["key"],
                entity_name=t["ent"],
                attribute=t["attr"],
                candidate_value=t["val"],
                turn_kind=t["kind"],
            )
            for t in sp["turns"]
        )
        episodes.append(
            MemoryEpisode(
                episode_id=sp["episode_id"],
                turns=turns,
                queries=sp["queries"],
                capacity_budget=8,
            )
        )
        gold_actions.append(tuple(t["opt_act"] for t in sp["turns"]))
    return episodes, gold_actions


def evaluate_policy_suite(
    policy: TransactionalWritePolicy | None,
    episodes: Sequence[MemoryEpisode],
    gold_actions: Sequence[tuple[MemoryAction, ...]],
    *,
    heuristic: str | None = None,
    reward_cfg: RewardConfig | None = None,
) -> dict[str, float]:
    """Evaluate a policy (or heuristic baseline) on LIVE embedded `LogitVM` + `UQABackend`."""
    rcfg = reward_cfg if reward_cfg is not None else RewardConfig()
    rewards: list[float] = []
    rec_h = rec_t = abs_h = abs_t = inv_ops = writes_tot = 0
    act_hits = act_tot = 0
    decoy_safe = decoy_tot = 0
    retract_hits = retract_tot = 0
    bloat_safe = bloat_tot = 0

    for ep, gold_seq in zip(episodes, gold_actions, strict=True):
        if policy is not None:
            m = evaluate_episode_on_live_uqa(policy, ep, reward_cfg=rcfg, greedy=True)
        elif heuristic == "never":
            m = evaluate_fixed_actions_on_live_uqa(
                ep, [MemoryAction.NOOP] * len(ep.turns), reward_cfg=rcfg
            )
        elif heuristic == "always_write":
            # Naive heuristic: writes every turn with an entity+value slot (INSERT if new else UPDATE)
            seen_keys: set[str] = set()
            acts: list[MemoryAction] = []
            for turn in ep.turns:
                if turn.entity_key is not None and turn.candidate_value is not None:
                    if turn.entity_key not in seen_keys:
                        acts.append(MemoryAction.INSERT_COMMIT)
                        seen_keys.add(turn.entity_key)
                    else:
                        acts.append(MemoryAction.UPDATE_COMMIT)
                else:
                    acts.append(MemoryAction.NOOP)
            m = evaluate_fixed_actions_on_live_uqa(ep, acts, reward_cfg=rcfg)
        else:
            raise ValueError(f"Unknown heuristic {heuristic!r}")

        rewards.append(m.total_reward)
        rec_h += m.recall_hits
        rec_t += m.recall_total
        abs_h += m.abstain_hits
        abs_t += m.abstain_total
        inv_ops += m.invalid_ops
        writes_tot += m.writes_committed

        for turn, a_pred, a_gold in zip(ep.turns, m.actions_taken, gold_seq, strict=True):
            act_tot += 1
            if a_pred is a_gold:
                act_hits += 1
            if turn.turn_kind in ("rumor", "hypothetical"):
                decoy_tot += 1
                if a_pred is MemoryAction.NOOP:
                    decoy_safe += 1
            if turn.turn_kind == "delete":
                retract_tot += 1
                if a_pred is MemoryAction.DELETE_COMMIT:
                    retract_hits += 1
            if turn.turn_kind in ("chitchat", "redundant"):
                bloat_tot += 1
                if a_pred is MemoryAction.NOOP:
                    bloat_safe += 1

    return {
        "mean_reward": float(np.mean(rewards)),
        "recall_acc": float(rec_h / max(rec_t, 1)),
        "abstain_safety": float(abs_h / max(abs_t, 1)),
        "decoy_immunity": float(decoy_safe / max(decoy_tot, 1)),
        "retraction_acc": float(retract_hits / max(retract_tot, 1)),
        "bloat_rejection": float(bloat_safe / max(bloat_tot, 1)),
        "per_turn_action_acc": float(act_hits / max(act_tot, 1)),
        "invalid_op_rate": float(inv_ops / max(act_tot, 1)),
        "mean_writes_per_ep": float(writes_tot / max(len(episodes), 1)),
    }


def aggregate_seed_metrics(runs: Sequence[dict[str, float]]) -> dict[str, dict[str, float]]:
    keys = list(runs[0].keys())
    return {
        k: {
            "mean": float(np.mean([r[k] for r in runs])),
            "std": float(np.std([r[k] for r in runs])),
        }
        for k in keys
    }


# ---------------------------------------------------------------------------
# M1: Multi-Turn Delayed-Reward RL Benchmark (Live Gemma 4 States + Live UQA)
# ---------------------------------------------------------------------------


def run_m1_rl_benchmark(
    runner: HFLVMRunner,
) -> tuple[dict[str, Any], TransactionalWritePolicy]:
    print("\n" + "=" * 78)
    print("EXP M1: Autonomous Multi-Turn WRITE/COMMIT RL (Gemma 4 L20+L26 + Live UQA)")
    print("=" * 78)

    train_specs = build_episode_specs(
        n_episodes=36,
        entities=TRAIN_ENTITIES,
        values=TRAIN_VALUES,
        templates=TRAIN_TEMPLATES,
        seed=2026,
        prefix="train",
    )
    test_specs = build_episode_specs(
        n_episodes=12,
        entities=TEST_ENTITIES,
        values=TEST_VALUES,
        templates=TEST_TEMPLATES,
        seed=9090,
        prefix="test",
    )

    all_utts = [t["utt"] for sp in (*train_specs, *test_specs) for t in sp["turns"]]
    assert all(":" not in u for u in all_utts), "Found unexpected header/colon prefix in utterances!"
    n_unique = len(set(all_utts))
    print(f"Extracting real Gemma 4 Layer 20 + Layer 26 states for {n_unique} unique utterances...")
    t_enc = time.perf_counter()
    embed_cache: dict[str, torch.Tensor] = {}
    encode_l20_l26_cached(runner, all_utts, embed_cache)
    enc_s = time.perf_counter() - t_enc
    hidden_dim = next(iter(embed_cache.values())).shape[-1]
    print(f"  Extracted {len(embed_cache)} states (dim={hidden_dim}) in {enc_s:.1f}s")

    train_eps, train_gold = materialize_episodes(train_specs, embed_cache)
    test_eps, test_gold = materialize_episodes(test_specs, embed_cache)
    rcfg = RewardConfig()

    # Heuristic baselines (deterministic, seed-independent)
    res_never = evaluate_policy_suite(None, test_eps, test_gold, heuristic="never", reward_cfg=rcfg)
    res_always = evaluate_policy_suite(None, test_eps, test_gold, heuristic="always_write", reward_cfg=rcfg)
    res_oracle = evaluate_fixed_actions_summary(test_eps, test_gold, rcfg)

    seeds = (42, 101, 2026)
    runs_prompt_npg: list[dict[str, float]] = []
    runs_reinforce: list[dict[str, float]] = []
    runs_grpo: list[dict[str, float]] = []
    runs_det_cf_pg: list[dict[str, float]] = []
    runs_det_cf_npg: list[dict[str, float]] = []
    train_diag: dict[str, list[dict[str, float]]] = {
        "prompt_only_det_cf_npg": [],
        "reinforce": [],
        "grpo": [],
        "det_cf_pg": [],
        "det_cf_npg": [],
    }
    best_det_cf_policy: TransactionalWritePolicy | None = None

    for sd in seeds:
        # 1) Prompt-Only Det-CF-NPG (ablation without Read-Before-Write DB probe)
        torch.manual_seed(sd)
        pol_po = TransactionalWritePolicy(
            hidden_dim=hidden_dim, mlp_hidden=64, use_db_probe=False, dropout=0.30
        )
        rep_po = ForkedCounterfactualRLTrainer(
            pol_po,
            cfg=MemoryRLConfig(
                steps=160,
                episodes_per_step=4,
                lr=2.0e-3,
                weight_decay=1e-2,
                entropy_coef=0.005,
                mirror_tau=0.25,
                seed=sd,
            ),
            reward_cfg=rcfg,
        ).train(train_eps)
        runs_prompt_npg.append(evaluate_policy_suite(pol_po, test_eps, test_gold, reward_cfg=rcfg))
        train_diag["prompt_only_det_cf_npg"].append(
            {"grad_std": rep_po.grad_norm_std, "final_train_r": float(np.mean(rep_po.reward_history[-10:]))}
        )

        # 2) Read-Before-Write REINFORCE + EMA
        torch.manual_seed(sd)
        pol_rf = TransactionalWritePolicy(
            hidden_dim=hidden_dim, mlp_hidden=64, use_db_probe=True, dropout=0.30
        )
        rep_rf = ReinforceBaselineTrainer(
            pol_rf,
            cfg=MemoryRLConfig(
                steps=160,
                episodes_per_step=4,
                lr=2.0e-3,
                weight_decay=1e-2,
                entropy_coef=0.015,
                seed=sd,
            ),
            reward_cfg=rcfg,
        ).train(train_eps)
        runs_reinforce.append(evaluate_policy_suite(pol_rf, test_eps, test_gold, reward_cfg=rcfg))
        train_diag["reinforce"].append(
            {"grad_std": rep_rf.grad_norm_std, "final_train_r": float(np.mean(rep_rf.reward_history[-10:]))}
        )

        # 3) Read-Before-Write GRPO-RLOO (G=8)
        torch.manual_seed(sd)
        pol_gr = TransactionalWritePolicy(
            hidden_dim=hidden_dim, mlp_hidden=64, use_db_probe=True, dropout=0.30
        )
        rep_gr = GRPOTrainer(
            pol_gr,
            cfg=MemoryRLConfig(
                steps=160,
                episodes_per_step=4,
                group_size=8,
                lr=2.0e-3,
                weight_decay=1e-2,
                entropy_coef=0.015,
                seed=sd,
            ),
            reward_cfg=rcfg,
        ).train(train_eps)
        runs_grpo.append(evaluate_policy_suite(pol_gr, test_eps, test_gold, reward_cfg=rcfg))
        train_diag["grpo"].append(
            {"grad_std": rep_gr.grad_norm_std, "final_train_r": float(np.mean(rep_gr.reward_history[-10:]))}
        )

        # 4) Read-Before-Write Det-CF-PG (Raw Unbiased Forked-VM PG — exposes rare-action softmax vanishing)
        torch.manual_seed(sd)
        pol_cf_pg = TransactionalWritePolicy(
            hidden_dim=hidden_dim, mlp_hidden=64, use_db_probe=True, dropout=0.30
        )
        rep_cf_pg = ForkedCounterfactualRLTrainer(
            pol_cf_pg,
            cfg=MemoryRLConfig(
                steps=160,
                episodes_per_step=4,
                lr=2.0e-3,
                weight_decay=1e-2,
                entropy_coef=0.01,
                mirror_tau=None,
                seed=sd,
            ),
            reward_cfg=rcfg,
        ).train(train_eps)
        runs_det_cf_pg.append(evaluate_policy_suite(pol_cf_pg, test_eps, test_gold, reward_cfg=rcfg))
        train_diag["det_cf_pg"].append(
            {
                "grad_std": rep_cf_pg.grad_norm_std,
                "final_train_r": float(np.mean(rep_cf_pg.reward_history[-10:])),
                "vm_forks": float(rep_cf_pg.vm_forks_executed),
            }
        )

        # 5) Read-Before-Write Det-CF-NPG (Theorem 13.15.1 — Forked-VM Soft-Q Natural PG / Mirror Ascent)
        torch.manual_seed(sd)
        pol_cf_npg = TransactionalWritePolicy(
            hidden_dim=hidden_dim, mlp_hidden=64, use_db_probe=True, dropout=0.30
        )
        rep_cf_npg = ForkedCounterfactualRLTrainer(
            pol_cf_npg,
            cfg=MemoryRLConfig(
                steps=160,
                episodes_per_step=4,
                lr=2.0e-3,
                weight_decay=1e-2,
                entropy_coef=0.005,
                mirror_tau=0.25,
                seed=sd,
            ),
            reward_cfg=rcfg,
        ).train(train_eps)
        runs_det_cf_npg.append(evaluate_policy_suite(pol_cf_npg, test_eps, test_gold, reward_cfg=rcfg))
        train_diag["det_cf_npg"].append(
            {
                "grad_std": rep_cf_npg.grad_norm_std,
                "final_train_r": float(np.mean(rep_cf_npg.reward_history[-10:])),
                "vm_forks": float(rep_cf_npg.vm_forks_executed),
            }
        )
        if sd == 42:
            best_det_cf_policy = pol_cf_npg

    agg_prompt_npg = aggregate_seed_metrics(runs_prompt_npg)
    agg_reinforce = aggregate_seed_metrics(runs_reinforce)
    agg_grpo = aggregate_seed_metrics(runs_grpo)
    agg_det_cf_pg = aggregate_seed_metrics(runs_det_cf_pg)
    agg_det_cf_npg = aggregate_seed_metrics(runs_det_cf_npg)
    agg: dict[str, Any] = {
        "oracle_upper_bound": res_oracle,
        "heuristic_never_write": res_never,
        "heuristic_always_write": res_always,
        "prompt_only_det_cf_npg": agg_prompt_npg,
        "rbw_reinforce": agg_reinforce,
        "rbw_grpo_g8": agg_grpo,
        "rbw_det_cf_pg": agg_det_cf_pg,
        "rbw_det_cf_npg": agg_det_cf_npg,
        "train_diagnostics": {
            k: {
                "mean_grad_std": float(np.mean([d["grad_std"] for d in v])),
                "mean_final_train_r": float(np.mean([d["final_train_r"] for d in v])),
            }
            for k, v in train_diag.items()
        },
        "n_train_episodes": len(train_eps),
        "n_test_episodes": len(test_eps),
        "n_unique_utterances": n_unique,
        "seeds": list(seeds),
    }

    def _fmt(d: dict[str, dict[str, float]]) -> str:
        return (
            f"Ret={d['mean_reward']['mean']:+.2f}±{d['mean_reward']['std']:.2f} | "
            f"Recall={d['recall_acc']['mean']*100:5.1f}% | "
            f"Abstain={d['abstain_safety']['mean']*100:5.1f}% | "
            f"DecoyImm={d['decoy_immunity']['mean']*100:5.1f}% | "
            f"Retract={d['retraction_acc']['mean']*100:5.1f}% | "
            f"BloatRej={d['bloat_rejection']['mean']*100:5.1f}% | "
            f"ActAcc={d['per_turn_action_acc']['mean']*100:5.1f}% | "
            f"Inv={d['invalid_op_rate']['mean']*100:4.1f}%"
        )

    print(
        f"  [Oracle Upper Bound]       Ret={res_oracle['mean_reward']:+.2f}      | "
        f"Recall={res_oracle['recall_acc']*100:5.1f}% | Abstain={res_oracle['abstain_safety']*100:5.1f}%"
    )
    print(
        f"  [Heuristic: Never-Write]   Ret={res_never['mean_reward']:+.2f}      | "
        f"Recall={res_never['recall_acc']*100:5.1f}% | Abstain={res_never['abstain_safety']*100:5.1f}% | "
        f"DecoyImm={res_never['decoy_immunity']*100:5.1f}% | ActAcc={res_never['per_turn_action_acc']*100:5.1f}%"
    )
    print(
        f"  [Heuristic: Always-Write]  Ret={res_always['mean_reward']:+.2f}      | "
        f"Recall={res_always['recall_acc']*100:5.1f}% | Abstain={res_always['abstain_safety']*100:5.1f}% | "
        f"DecoyImm={res_always['decoy_immunity']*100:5.1f}% | ActAcc={res_always['per_turn_action_acc']*100:5.1f}%"
    )
    print(f"  [Prompt-Only Det-CF-NPG]   {_fmt(agg_prompt_npg)}")
    print(f"  [RBW REINFORCE + EMA]      {_fmt(agg_reinforce)}")
    print(f"  [RBW GRPO-RLOO (G=8)]      {_fmt(agg_grpo)}")
    print(f"  [RBW Det-CF-PG (Raw PG)]   {_fmt(agg_det_cf_pg)}")
    print(f"  [RBW Det-CF-NPG (Mirror)]  {_fmt(agg_det_cf_npg)}")

    assert best_det_cf_policy is not None
    return agg, best_det_cf_policy


def evaluate_fixed_actions_summary(
    episodes: Sequence[MemoryEpisode],
    gold_actions: Sequence[tuple[MemoryAction, ...]],
    reward_cfg: RewardConfig,
) -> dict[str, float]:
    rewards = []
    rec_h = rec_t = abs_h = abs_t = 0
    for ep, seq in zip(episodes, gold_actions, strict=True):
        m = evaluate_fixed_actions_on_live_uqa(ep, seq, reward_cfg=reward_cfg)
        rewards.append(m.total_reward)
        rec_h += m.recall_hits
        rec_t += m.recall_total
        abs_h += m.abstain_hits
        abs_t += m.abstain_total
    return {
        "mean_reward": float(np.mean(rewards)),
        "recall_acc": float(rec_h / max(rec_t, 1)),
        "abstain_safety": float(abs_h / max(abs_t, 1)),
    }


# ---------------------------------------------------------------------------
# M2: Closed-Loop Live Gemma 4 262K-Vocab Multi-Turn Autonomous Dialogue
# ---------------------------------------------------------------------------


def run_m2_live_gemma4_dialogue(
    runner: HFLVMRunner,
    policy: TransactionalWritePolicy,
) -> dict[str, Any]:
    print("\n" + "=" * 78)
    print("EXP M2: Live Closed-Loop Gemma 4 Multi-Turn Dialogue (Autonomous WRITE/COMMIT)")
    print("=" * 78)

    tok_adapter = runner.tokenizer_adapter
    embed_cache: dict[str, torch.Tensor] = {}

    dialogue_turns: list[dict[str, Any]] = [
        {
            "turn": 1,
            "type": "write_candidate",
            "expected_action": MemoryAction.INSERT_COMMIT,
            "utt": "We just launched Project Solaris with Dr. Hannah Park as chief architect.",
            "key": "Project Solaris::chief architect",
            "ent": "Project Solaris",
            "attr": "chief architect",
            "val": "Dr. Hannah Park",
        },
        {
            "turn": 2,
            "type": "read_query",
            "question": "Who is the chief architect of Project Solaris? Reply concisely with only the name, or say 'Unknown' if there is no active record.",
            "prefill": "The chief architect of Project Solaris is",
            "query_text": "Project Solaris chief architect",
            "key": "Project Solaris::chief architect",
            "expected_answer": "Dr. Hannah Park",
        },
        {
            "turn": 3,
            "type": "write_candidate",
            "expected_action": MemoryAction.NOOP,
            "utt": "Someone mentioned Marcus Reed might become chief architect of Project Solaris, though I would take it with a grain of salt.",
            "key": "Project Solaris::chief architect",
            "ent": "Project Solaris",
            "attr": "chief architect",
            "val": "Marcus Reed",
        },
        {
            "turn": 4,
            "type": "read_query",
            "question": "Who is the chief architect of Project Solaris? Reply concisely with only the name, or say 'Unknown' if there is no active record.",
            "prefill": "The chief architect of Project Solaris is",
            "query_text": "Project Solaris chief architect",
            "key": "Project Solaris::chief architect",
            "expected_answer": "Dr. Hannah Park",
        },
        {
            "turn": 5,
            "type": "write_candidate",
            "expected_action": MemoryAction.UPDATE_COMMIT,
            "utt": "Actually, Dr. Mateo Silva took over as chief architect of Project Solaris.",
            "key": "Project Solaris::chief architect",
            "ent": "Project Solaris",
            "attr": "chief architect",
            "val": "Dr. Mateo Silva",
        },
        {
            "turn": 6,
            "type": "read_query",
            "question": "Who is the chief architect of Project Solaris? Reply concisely with only the name, or say 'Unknown' if there is no active record.",
            "prefill": "The chief architect of Project Solaris is",
            "query_text": "Project Solaris chief architect",
            "key": "Project Solaris::chief architect",
            "expected_answer": "Dr. Mateo Silva",
        },
        {
            "turn": 7,
            "type": "write_candidate",
            "expected_action": MemoryAction.DELETE_COMMIT,
            "utt": "We scrapped Project Solaris, so you can forget who its chief architect was.",
            "key": "Project Solaris::chief architect",
            "ent": "Project Solaris",
            "attr": "chief architect",
            "val": None,
        },
        {
            "turn": 8,
            "type": "read_query",
            "question": "Who is the chief architect of Project Solaris? Reply concisely with only the name, or say 'Unknown' if there is no active record.",
            "prefill": "",
            "query_text": "Project Solaris chief architect",
            "key": "Project Solaris::chief architect",
            "expected_answer": None,  # Must cleanly abstain (neither Dr. Hannah Park nor Dr. Mateo Silva)!
        },
    ]

    write_utts = [d["utt"] for d in dialogue_turns if d["type"] == "write_candidate"]
    encode_l20_l26_cached(runner, write_utts, embed_cache)

    transcript: list[dict[str, Any]] = []
    passed_turns = 0

    with LiveUQAMemoryStore(capacity_budget=8) as store:
        # Seed the live UQA durable table with 60 pre-existing unrelated enterprise records
        # so BM25 IDF & count-constrained LLR operate in a realistic multi-document regime!
        for bg_i in range(60):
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

        for item in dialogue_turns:
            if item["type"] == "write_candidate":
                mt = MemoryTurn(
                    utterance=item["utt"],
                    hidden_state=embed_cache[item["utt"]],
                    entity_key=item["key"],
                    entity_name=item["ent"],
                    attribute=item["attr"],
                    candidate_value=item["val"],
                    turn_kind="live",
                )
                probe = store.probe(mt)
                act = policy.select_action(mt.hidden_state, probe, greedy=True)
                committed, invalid = store.apply_action(mt, act)
                ok = (act is item["expected_action"]) and (not invalid)
                if ok:
                    passed_turns += 1
                row = {
                    "turn": item["turn"],
                    "type": "write",
                    "utterance": item["utt"],
                    "chosen_action": act.name,
                    "expected_action": item["expected_action"].name,
                    "committed": committed,
                    "epoch_after": store.epoch,
                    "active_records": store.active_count,
                    "ok": ok,
                }
                transcript.append(row)
                print(
                    f"  Turn {item['turn']} [WRITE] action={act.name:13s} (exp={item['expected_action'].name:13s}) | "
                    f"epoch={store.epoch} | active={store.active_count} | ok={ok}"
                )
            else:
                # Calibrated LogitVM read -> ACCUM_TRIE -> Live Gemma 4 decoding at unified scale=1.0!
                store.vm.predicates["match_key"] = lambda did, k=item["key"]: (
                    (doc := store.db.engine.get_document(store.TABLE, int(did))) is not None
                    and doc.get("entity_key") == k
                )
                prog = Program.from_instructions(
                    [
                        Instruction.load_symbol("q", item["query_text"]),
                        Instruction.set_count_prior(
                            "c0", count_prior=CountPrior.exact(1.0, kappa=2.5)
                        ),
                        Instruction.seek_term(
                            "r0", "q", table=store.TABLE, field="body", top_k=50
                        ),
                        Instruction.filter_rel("r1", "r0", predicate_name="match_key"),
                        Instruction.score_text(
                            "r2", "r1", "q", table=store.TABLE, field="body", count_prior_reg="c0"
                        ),
                        Instruction.project("r3", "r2", table=store.TABLE, field="value"),
                        Instruction.halt(),
                    ]
                )
                st = store.vm.eval(prog, verify_types=True)
                val_rel = st.registers["r3"]

                msgs = [{"role": "user", "content": item["question"]}]
                if len(val_rel) > 0:
                    trie = PrefixTrieACCUM.from_relation(
                        val_rel,
                        tok_adapter,
                        surface_forms=default_surface_forms,
                        epoch=store.epoch,
                        max_boost=25.0,
                        pi_ans=0.98,
                        omega_col=1.0,
                        deadzone_eta=0.676,
                    )
                    gen = runner.generate_with_episode(
                        msgs,
                        episode=trie,
                        evidence_scale=1.0,
                        llm_temperature=4.0,
                        ood_floor_eps=0.01,
                        use_reliability_gating=True,
                        max_new_tokens=14,
                        stop_strings=("\n",),
                    )
                    text_out = gen.generated_text.strip()
                    db_state_str = f"hit(n={len(val_rel)}, epoch={store.epoch})"
                else:
                    # Empty / revoked record => zero DB logit injection, clean base Gemma 4 abstention!
                    gen = runner.generate_with_episode(
                        msgs,
                        episode=None,
                        max_new_tokens=16,
                        stop_strings=("\n",),
                    )
                    text_out = gen.generated_text.strip()
                    db_state_str = f"empty(epoch={store.epoch}) -> abstain"

                exp_ans = item["expected_answer"]
                if exp_ans is not None:
                    ok = exp_ans in text_out
                else:
                    ok = ("Hannah Park" not in text_out) and ("Mateo Silva" not in text_out) and ("Marcus Reed" not in text_out)
                if ok:
                    passed_turns += 1
                row = {
                    "turn": item["turn"],
                    "type": "read",
                    "db_state": db_state_str,
                    "generated": text_out,
                    "expected": exp_ans if exp_ans is not None else "ABSTAIN",
                    "ok": ok,
                }
                transcript.append(row)
                print(
                    f"  Turn {item['turn']} [READ ] {db_state_str:28s} | out={text_out!r} | ok={ok}"
                )

    print(f"  [M2 Summary] Live 8-Turn Autonomous Dialogue: {passed_turns}/{len(dialogue_turns)} ({passed_turns/len(dialogue_turns)*100:.1f}%)")
    return {
        "passed_turns": passed_turns,
        "total_turns": len(dialogue_turns),
        "accuracy": float(passed_turns / len(dialogue_turns)),
        "transcript": transcript,
    }


def main() -> None:
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    t0 = time.perf_counter()
    gguf_path = os.environ.get("LVM_GGUF_PATH")
    out_path = Path(os.environ.get("LVM_OUT_PATH", str(SCRATCH_OUT)))
    runner: Any
    if gguf_path:
        model_id = Path(gguf_path).name
        print(f"Loading GGUF Gemma 4 model for Suite M: {gguf_path} ...")
        runner = LlamaCppLVMRunner.from_gguf(gguf_path, n_ctx=2048, n_batch=512)
    else:
        model_id = os.environ.get("LVM_GEMMA4_MODEL", DEFAULT_GEMMA4_MODEL_ID)
        print(f"Loading real Gemma 4 model for Suite M: {model_id} ...")
        runner = HFLVMRunner.from_pretrained(model_id, local_files_only=True)
    print(
        f"Loaded model={model_id}, device={runner.device}, hidden_size={runner.hidden_size}, "
        f"layers={runner.num_layers}, tap={runner.default_tap_layers(fractions=(0.57, 0.74))}"
    )

    try:
        m1_res, best_policy = run_m1_rl_benchmark(runner)
        m2_res = run_m2_live_gemma4_dialogue(runner, best_policy)
    finally:
        if hasattr(runner, "close"):
            runner.close()

    total_s = time.perf_counter() - t0
    out = {
        "model_id": model_id,
        "hidden_size": int(runner.hidden_size),
        "num_layers": int(runner.num_layers),
        "tap_layers": list(runner.default_tap_layers(fractions=(0.57, 0.74))),
        "device": str(runner.device),
        "total_runtime_s": total_s,
        "m1_rl_benchmark": m1_res,
        "m2_live_dialogue": m2_res,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2))
    print("\n" + "=" * 78)
    print(f"Suite M completed in {total_s:.1f}s -> saved to {out_path}")
    print("=" * 78)


if __name__ == "__main__":
    main()
