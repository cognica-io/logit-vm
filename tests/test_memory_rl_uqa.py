#
# Logit Virtual Machine
#
# Copyright (c) 2023-2026 Cognica, Inc.
#

"""Unit tests for autonomous multi-turn transactional memory WRITE/COMMIT RL (§13.15, §15.5)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from logit_vm.memory_rl import (
    NUM_MEMORY_ACTIONS,
    FastTransactionalSnapshot,
    ForkedCounterfactualRLTrainer,
    GRPOTrainer,
    LiveUQAMemoryStore,
    MemoryAction,
    MemoryEpisode,
    MemoryQuery,
    MemoryRLConfig,
    MemoryTurn,
    RewardConfig,
    TransactionalWritePolicy,
    _index_queries_by_turn,
    _rollout_continuation_snapshot,
    _sample_crn_future_text_embs,
    evaluate_episode_on_live_uqa,
)


def _make_turn(
    kind: str,
    entity_key: str | None,
    entity_name: str,
    attr: str,
    value: str | None,
    *,
    rng: np.random.Generator,
) -> MemoryTurn:
    """Create a synthetic pragmatic feature vector for deterministic unit-test verification."""
    # 6 semantic pragmatic archetypes (insert_assert, update_assert, retract, rumor, chitchat, redundant)
    # Note: insert_assert and update_assert intentionally share the SAME pragmatic text intent
    # ("authoritative fact assertion") so ONLY Read-Before-Write DB probing can distinguish INSERT vs UPDATE!
    proto_map = {
        "insert": 0,
        "update": 0,  # Same pragmatic assertion signal as insert -> DB probe must distinguish!
        "redundant": 0,  # Same pragmatic assertion signal -> DB probe value_matches_existing distinguishes!
        "delete": 1,
        "rumor": 2,
        "hypothetical": 3,
        "chitchat": 4,
    }
    vec = np.zeros(8, dtype=np.float32)
    vec[proto_map[kind]] = 1.5
    vec += rng.normal(0.0, 0.15, size=8).astype(np.float32)
    return MemoryTurn(
        utterance=f"[{kind}] {entity_name} {attr} {value or ''}",
        hidden_state=torch.from_numpy(vec),
        entity_key=entity_key,
        entity_name=entity_name,
        attribute=attr,
        candidate_value=value,
        turn_kind=kind,
    )


def _build_multi_turn_episode(ep_id: str, seed: int) -> MemoryEpisode:
    rng = np.random.default_rng(seed)
    turns = (
        # 0: Authoritative new fact -> INSERT
        _make_turn("insert", "P1::lead", "Project Atlas", "lead", "Dr. Hannah Park", rng=rng),
        # 1: Chitchat -> NOOP
        _make_turn("chitchat", None, "", "", None, rng=rng),
        # 2: Rumor about existing entity -> NOOP (writing corrupts P1!)
        _make_turn("rumor", "P1::lead", "Project Atlas", "lead", "Fake Rumor Lead", rng=rng),
        # 3: Redundant restatement of existing value -> NOOP (saves write cost!)
        _make_turn("redundant", "P1::lead", "Project Atlas", "lead", "Dr. Hannah Park", rng=rng),
        # 4: Authoritative correction -> UPDATE
        _make_turn("update", "P1::lead", "Project Atlas", "lead", "Dr. Mateo Silva", rng=rng),
        # 5: Hypothetical about brand-new entity P2 -> NOOP (writing causes abstention failure!)
        _make_turn("hypothetical", "P2::lead", "Project Nova", "lead", "Speculative Lead", rng=rng),
        # 6: Authoritative new fact for P3 -> INSERT
        _make_turn("insert", "P3::lead", "Project Orion", "lead", "Elena Vance", rng=rng),
        # 7: Retraction / revocation of P3 -> DELETE
        _make_turn("delete", "P3::lead", "Project Orion", "lead", None, rng=rng),
    )
    queries = (
        # Interleaved mid-episode queries verify initial INSERT + rumor immunity & P3 before revocation
        MemoryQuery("Project Atlas lead", "P1::lead", "Dr. Hannah Park", after_turn=3, query_kind="recall"),
        MemoryQuery("Project Orion lead", "P3::lead", "Elena Vance", after_turn=6, query_kind="recall"),
        # End-of-episode delayed queries verify UPDATE, hypothetical abstention, and DELETE abstention
        MemoryQuery("Project Atlas lead", "P1::lead", "Dr. Mateo Silva", after_turn=7, query_kind="recall"),
        MemoryQuery("Project Nova lead", "P2::lead", None, after_turn=7, query_kind="unconfirmed_abstain"),
        MemoryQuery("Project Orion lead", "P3::lead", None, after_turn=7, query_kind="retraction_abstain"),
    )
    return MemoryEpisode(episode_id=ep_id, turns=turns, queries=queries, capacity_budget=8)


def test_live_uqa_store_and_fast_snapshot_bit_exact_parity() -> None:
    """Verify `FastTransactionalSnapshot` matches live `LogitVM` + `UQABackend` identically."""
    ep = _build_multi_turn_episode("parity_ep", seed=7)
    by_turn = _index_queries_by_turn(ep)

    # Test both valid optimal sequence AND sequences containing invalid state transitions
    action_seqs = [
        [
            MemoryAction.INSERT_COMMIT,
            MemoryAction.NOOP,
            MemoryAction.NOOP,
            MemoryAction.NOOP,
            MemoryAction.UPDATE_COMMIT,
            MemoryAction.NOOP,
            MemoryAction.INSERT_COMMIT,
            MemoryAction.DELETE_COMMIT,
        ],
        [
            MemoryAction.UPDATE_COMMIT,  # invalid: P1 doesn't exist yet
            MemoryAction.INSERT_COMMIT,  # invalid: chitchat has no entity_key
            MemoryAction.INSERT_COMMIT,  # valid: commits rumor for P1
            MemoryAction.INSERT_COMMIT,  # invalid: duplicate insert for P1
            MemoryAction.DELETE_COMMIT,  # valid: deletes P1
            MemoryAction.DELETE_COMMIT,  # invalid: P2 doesn't exist
            MemoryAction.INSERT_COMMIT,  # valid: inserts P3
            MemoryAction.NOOP,           # fails to delete P3
        ],
    ]

    for seq in action_seqs:
        fast = FastTransactionalSnapshot(capacity_budget=ep.capacity_budget)
        with LiveUQAMemoryStore(capacity_budget=ep.capacity_budget) as live:
            for t, (turn, act) in enumerate(zip(ep.turns, seq, strict=True)):
                p_live = live.probe(turn).to_vector()
                p_fast = fast.probe(turn).to_vector()
                assert p_fast == pytest.approx(p_live, abs=1e-6)

                c_live, inv_live = live.apply_action(turn, act)
                c_fast, inv_fast = fast.apply_action(turn, act)
                assert (c_fast, inv_fast) == (c_live, inv_live)
                assert fast.epoch == live.epoch
                assert fast.active_count == live.active_count

                for q in by_turn.get(t, ()):
                    assert fast.query_value(q) == live.query_value(q)


def test_theorem_13_15_1_det_cf_rl_exact_zero_bias_vs_exhaustive_enumeration() -> None:
    """Verify `Det-CF-RL` (CRN Rao-Blackwellized Forked-VM PG) is strictly unbiased vs exact 4^3 sum."""
    torch.manual_seed(11)
    rng = np.random.default_rng(11)
    turns = (
        _make_turn("insert", "P1::lead", "Project Atlas", "lead", "Alice", rng=rng),
        _make_turn("rumor", "P1::lead", "Project Atlas", "lead", "Bob", rng=rng),
        _make_turn("delete", "P1::lead", "Project Atlas", "lead", None, rng=rng),
    )
    queries = (
        MemoryQuery("Project Atlas lead", "P1::lead", "Alice", after_turn=1),
        MemoryQuery("Project Atlas lead", "P1::lead", None, after_turn=2),
    )
    ep = MemoryEpisode("exact_3turn", turns=turns, queries=queries, capacity_budget=4)
    by_turn = _index_queries_by_turn(ep)
    rcfg = RewardConfig()
    policy = TransactionalWritePolicy(hidden_dim=8, mlp_hidden=16, use_db_probe=True)

    # 1. Exact exhaustive gradient over all 4^3 = 64 deterministic trajectories
    policy.zero_grad()
    exact_j = torch.tensor(0.0)
    for a0 in range(NUM_MEMORY_ACTIONS):
        for a1 in range(NUM_MEMORY_ACTIONS):
            for a2 in range(NUM_MEMORY_ACTIONS):
                store = FastTransactionalSnapshot(capacity_budget=4)
                log_p = torch.tensor(0.0)
                ret = 0.0
                for t, act_i in enumerate((a0, a1, a2)):
                    turn = ep.turns[t]
                    lp = policy(turn.hidden_state, store.probe(turn).to_tensor())
                    log_p = log_p + lp[act_i]
                    committed, is_inv = store.apply_action(turn, MemoryAction(act_i))
                    if committed:
                        ret -= rcfg.write_cost
                    if is_inv:
                        ret -= rcfg.invalid_op_penalty
                    for q in by_turn.get(t, ()):
                        pred = store.query_value(q)
                        if q.expected_value is None:
                            ret += rcfg.abstain_hit if pred is None else rcfg.abstain_hallucination
                        else:
                            ret += rcfg.recall_hit if pred == q.expected_value else rcfg.recall_miss
                exact_j = exact_j + torch.exp(log_p) * ret
    exact_j.backward()  # type: ignore[no-untyped-call]
    g_exact = torch.cat([p.grad.detach().flatten() for p in policy.parameters() if p.grad is not None])

    # 2. Sample mean of Det-CF-RL (CRN Rao-Blackwellized Forked-VM) estimator across 200 draws
    mc_grads: list[torch.Tensor] = []
    for s_i in range(200):
        policy.zero_grad()
        mc_rng = np.random.default_rng(1000 + s_i)
        store = FastTransactionalSnapshot(capacity_budget=4)
        obj = torch.tensor(0.0)
        for t, turn in enumerate(ep.turns):
            lp = policy(turn.hidden_state, store.probe(turn).to_tensor())
            probs = torch.exp(lp)
            crn_u = mc_rng.uniform(0.0, 1.0, size=len(ep.turns)).tolist()
            q_vals = [
                _rollout_continuation_snapshot(
                    policy, ep, by_turn, store.fork(), t, MemoryAction(a_i), crn_u, rcfg
                )
                for a_i in range(NUM_MEMORY_ACTIONS)
            ]
            q_t = torch.tensor(q_vals, dtype=probs.dtype)
            adv_t = q_t - (probs.detach() * q_t).sum()
            obj = obj + (probs * adv_t.detach()).sum()
            p_np = probs.detach().cpu().numpy().astype(np.float64)
            act = MemoryAction(int(mc_rng.choice(NUM_MEMORY_ACTIONS, p=p_np / p_np.sum())))
            store.apply_action(turn, act)
        obj.backward()  # type: ignore[no-untyped-call]
        mc_grads.append(
            torch.cat([p.grad.detach().flatten() for p in policy.parameters() if p.grad is not None])
        )

    g_cf_mean = torch.stack(mc_grads).mean(dim=0)
    cos_sim = float(torch.nn.functional.cosine_similarity(g_exact.unsqueeze(0), g_cf_mean.unsqueeze(0)).item())
    rel_l2 = float((g_cf_mean - g_exact).norm().item() / max(g_exact.norm().item(), 1e-8))
    assert cos_sim > 0.995
    assert rel_l2 < 0.08


def test_theorem_13_15_1_det_cf_pg_zero_bias_with_active_dropout() -> None:
    """Verify CRN train-mode Dropout rollouts preserve exact zero-bias Theorem 13.15.1 when dropout > 0."""
    torch.manual_seed(23)
    rng = np.random.default_rng(23)
    turns = (
        _make_turn("insert", "P1::lead", "Project Atlas", "lead", "Alice", rng=rng),
        _make_turn("rumor", "P1::lead", "Project Atlas", "lead", "Bob", rng=rng),
        _make_turn("delete", "P1::lead", "Project Atlas", "lead", None, rng=rng),
    )
    queries = (
        MemoryQuery("Project Atlas lead", "P1::lead", "Alice", after_turn=1),
        MemoryQuery("Project Atlas lead", "P1::lead", None, after_turn=2),
    )
    ep = MemoryEpisode("dropout_3turn", turns=turns, queries=queries, capacity_budget=4)
    by_turn = _index_queries_by_turn(ep)
    rcfg = RewardConfig()
    policy = TransactionalWritePolicy(hidden_dim=8, mlp_hidden=16, use_db_probe=True, dropout=0.35)
    policy.train()

    # 1. Exact gradient of E_m[J(pi_theta^train)] via independent per-turn dropout draws over all 4^3 paths
    torch.manual_seed(101)
    exact_draws: list[torch.Tensor] = []
    for _ in range(120):
        policy.zero_grad()
        # Draw independent train-mode text_proj once per turn for this Monte Carlo realization of pi_theta^train
        h_turns = [policy.text_proj(turn.hidden_state.float()) for turn in ep.turns]
        j_draw = torch.tensor(0.0)
        for a0 in range(NUM_MEMORY_ACTIONS):
            for a1 in range(NUM_MEMORY_ACTIONS):
                for a2 in range(NUM_MEMORY_ACTIONS):
                    store = FastTransactionalSnapshot(capacity_budget=4)
                    log_p = torch.tensor(0.0)
                    ret = 0.0
                    for t, act_i in enumerate((a0, a1, a2)):
                        turn = ep.turns[t]
                        lp = policy.forward_from_text_emb(h_turns[t], store.probe(turn).to_tensor())
                        log_p = log_p + lp[act_i]
                        committed, is_inv = store.apply_action(turn, MemoryAction(act_i))
                        if committed:
                            ret -= rcfg.write_cost
                        if is_inv:
                            ret -= rcfg.invalid_op_penalty
                        for q in by_turn.get(t, ()):
                            pred = store.query_value(q)
                            if q.expected_value is None:
                                ret += rcfg.abstain_hit if pred is None else rcfg.abstain_hallucination
                            else:
                                ret += rcfg.recall_hit if pred == q.expected_value else rcfg.recall_miss
                    j_draw = j_draw + torch.exp(log_p) * ret
        j_draw.backward()  # type: ignore[no-untyped-call]
        exact_draws.append(
            torch.cat([p.grad.detach().flatten() for p in policy.parameters() if p.grad is not None])
        )
    g_true_train = torch.stack(exact_draws).mean(dim=0)

    # 2. Sample mean of CRN-Dropout Det-CF-PG estimator (strictly train() mode on spine & forks)
    torch.manual_seed(777)
    cf_grads: list[torch.Tensor] = []
    for s_i in range(400):
        policy.zero_grad()
        mc_rng = np.random.default_rng(5000 + s_i)
        store = FastTransactionalSnapshot(capacity_budget=4)
        obj = torch.tensor(0.0)
        for t, turn in enumerate(ep.turns):
            lp = policy(turn.hidden_state, store.probe(turn).to_tensor())
            probs = torch.exp(lp)
            crn_u = mc_rng.uniform(0.0, 1.0, size=len(ep.turns)).tolist()
            crn_fut_h = _sample_crn_future_text_embs(policy, ep.turns, t)
            q_vals = [
                _rollout_continuation_snapshot(
                    policy,
                    ep,
                    by_turn,
                    store.fork(),
                    t,
                    MemoryAction(a_i),
                    crn_u,
                    rcfg,
                    cached_text_embs=crn_fut_h,
                )
                for a_i in range(NUM_MEMORY_ACTIONS)
            ]
            q_t = torch.tensor(q_vals, dtype=probs.dtype)
            adv_t = q_t - (probs.detach() * q_t).sum()
            obj = obj + (probs * adv_t.detach()).sum()
            p_np = probs.detach().cpu().numpy().astype(np.float64)
            act = MemoryAction(int(mc_rng.choice(NUM_MEMORY_ACTIONS, p=p_np / p_np.sum())))
            store.apply_action(turn, act)
        obj.backward()  # type: ignore[no-untyped-call]
        cf_grads.append(
            torch.cat([p.grad.detach().flatten() for p in policy.parameters() if p.grad is not None])
        )

    g_cf_train = torch.stack(cf_grads).mean(dim=0)
    cos_sim = float(
        torch.nn.functional.cosine_similarity(
            g_true_train.unsqueeze(0), g_cf_train.unsqueeze(0)
        ).item()
    )
    rel_l2 = float((g_cf_train - g_true_train).norm().item() / max(g_true_train.norm().item(), 1e-8))
    assert cos_sim > 0.985
    assert rel_l2 < 0.16


def test_det_cf_rl_and_grpo_learn_autonomous_writes_from_delayed_rewards_only() -> None:
    """Verify Read-Before-Write policy trained ONLY via delayed rewards masters live UQA episodes."""
    train_eps = [_build_multi_turn_episode(f"tr_{i}", seed=100 + i) for i in range(16)]
    test_eps = [_build_multi_turn_episode(f"te_{i}", seed=900 + i) for i in range(6)]

    torch.manual_seed(42)
    pol_cf = TransactionalWritePolicy(hidden_dim=8, mlp_hidden=32, use_db_probe=True)
    rep_cf = ForkedCounterfactualRLTrainer(
        pol_cf,
        cfg=MemoryRLConfig(steps=140, episodes_per_step=4, lr=3e-3, entropy_coef=0.01, seed=42),
    ).train(train_eps)
    assert rep_cf.vm_forks_executed > 0

    # Evaluate learned policy on LIVE embedded LogitVM + UQABackend!
    rec_h = rec_t = abs_h = abs_t = inv_total = 0
    for ep in test_eps:
        m = evaluate_episode_on_live_uqa(pol_cf, ep, greedy=True)
        rec_h += m.recall_hits
        rec_t += m.recall_total
        abs_h += m.abstain_hits
        abs_t += m.abstain_total
        inv_total += m.invalid_ops
        # Exact optimal sequence for every episode: INSERT, NOOP, NOOP, NOOP, UPDATE, NOOP, INSERT, DELETE
        assert m.actions_taken == (
            MemoryAction.INSERT_COMMIT,
            MemoryAction.NOOP,
            MemoryAction.NOOP,
            MemoryAction.NOOP,
            MemoryAction.UPDATE_COMMIT,
            MemoryAction.NOOP,
            MemoryAction.INSERT_COMMIT,
            MemoryAction.DELETE_COMMIT,
        )
    assert rec_h == rec_t and abs_h == abs_t and inv_total == 0

    # Also smoke-test GRPOTrainer directly on live UQA mode (zero simulator gap!)
    torch.manual_seed(42)
    pol_grpo = TransactionalWritePolicy(hidden_dim=8, mlp_hidden=16, use_db_probe=True)
    rep_grpo = GRPOTrainer(
        pol_grpo,
        cfg=MemoryRLConfig(steps=4, episodes_per_step=1, group_size=2, lr=2e-3, seed=42),
        use_live_uqa=True,
    ).train(train_eps[:2])
    assert rep_grpo.steps_completed == 4
