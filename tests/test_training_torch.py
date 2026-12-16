#
# Logit Virtual Machine
#
# Copyright (c) 2023-2026 Cognica, Inc.
#

"""Tests for PyTorch CounterfactualResidualTrainer and StateConditionedSlotTrigger on UQA."""

from __future__ import annotations

import numpy as np
import pytest
import torch
import torch.nn as nn

from logit_vm import PrefixTrieACCUM, SimpleTokenizer, UQABackend, fuse_logits, stable_argmax
from logit_vm.training import (
    CounterfactualResidualTrainer,
    FactoredLogSoftmaxCompiler,
    ResidualTrainingConfig,
    StateConditionedSlotTrigger,
    train_slot_trigger,
)


def _build_uqa_fact_omegas(
    seed: int,
    *,
    mutate_from: dict[tuple[int, int], int] | None = None,
    n_ent: int = 8,
    n_rel: int = 4,
    boost: float = 6.0,
) -> tuple[dict[tuple[int, int], int], torch.Tensor]:
    rng = np.random.default_rng(seed)
    facts: dict[tuple[int, int], int] = {}
    for ent in range(n_ent):
        for rel in range(n_rel):
            if mutate_from is None:
                facts[(ent, rel)] = int(rng.integers(0, n_ent))
            else:
                old = mutate_from[(ent, rel)]
                c = int(rng.integers(0, n_ent - 1))
                facts[(ent, rel)] = c + 1 if c >= old else c

    with UQABackend() as db:
        db.create_sql_table(
            "facts",
            "CREATE TABLE facts (entity_id INTEGER, rel_id INTEGER, target_id INTEGER)",
        )
        for (ent, rel), tgt in facts.items():
            db.execute_sql(
                "INSERT INTO facts (entity_id, rel_id, target_id) VALUES ($1, $2, $3)",
                [ent, rel, tgt],
            )
        n_progs = 1 + n_ent * n_rel
        omegas = np.zeros((n_progs, n_ent), dtype=np.float32)
        for k in range(n_ent * n_rel):
            ent, rel = k // n_rel, k % n_rel
            rows = db.execute_sql(
                "SELECT target_id FROM facts WHERE entity_id = $1 AND rel_id = $2", [ent, rel]
            )
            for row in rows:
                omegas[1 + k, int(row["target_id"])] += boost
    return facts, torch.tensor(omegas, dtype=torch.float32)


def test_counterfactual_residual_trainer_cold_start_survives_uqa_commit() -> None:
    """Cold-start (0 gold traces) training achieves 100% causal gold program & 100% post-COMMIT."""
    torch.manual_seed(42)
    n_ent, n_rel = 8, 4
    n_progs = 1 + n_ent * n_rel  # 33: 0=NOOP, 1..32=DB lookup
    in_dim = n_ent + n_rel + 1

    f0, omega_0 = _build_uqa_fact_omegas(seed=10, n_ent=n_ent, n_rel=n_rel)
    f_mut, omega_mut = _build_uqa_fact_omegas(seed=99, mutate_from=f0, n_ent=n_ent, n_rel=n_rel)

    x_db, y_db0, y_db_mut, gold_p = [], [], [], []
    for ent in range(n_ent):
        for rel in range(n_rel):
            vec = np.zeros(in_dim, dtype=np.float32)
            vec[ent] = 1.0
            vec[n_ent + rel] = 1.0
            x_db.append(vec)
            y_db0.append(f0[(ent, rel)])
            y_db_mut.append(f_mut[(ent, rel)])
            gold_p.append(1 + ent * n_rel + rel)

    x_ling, y_ling = [], []
    for ent in range(n_ent):
        vec = np.zeros(in_dim, dtype=np.float32)
        vec[ent] = 1.0
        vec[-1] = 1.0
        x_ling.append(vec)
        y_ling.append((ent + 3) % n_ent)

    x_db_t = torch.tensor(np.array(x_db))
    y_db0_t = torch.tensor(y_db0, dtype=torch.long)
    y_db_mut_t = torch.tensor(y_db_mut, dtype=torch.long)
    gold_t = torch.tensor(gold_p, dtype=torch.long)
    x_ling_t = torch.tensor(np.array(x_ling))
    y_ling_t = torch.tensor(y_ling, dtype=torch.long)

    base_net = nn.Sequential(nn.Linear(in_dim, 48), nn.ReLU(), nn.Linear(48, n_ent))
    comp_net = FactoredLogSoftmaxCompiler(in_dim, n_ent, n_rel, hidden_dim=48)
    costs = torch.tensor([0.0] + [1.0] * (n_progs - 1), dtype=torch.float32)

    rng_cf = np.random.default_rng(777)

    def sample_cf(_step: int) -> tuple[torch.Tensor, torch.Tensor]:
        targets = rng_cf.integers(0, n_ent, size=(n_ent * n_rel,))
        om = np.zeros((n_progs, n_ent), dtype=np.float32)
        for k, t in enumerate(targets):
            om[1 + k, int(t)] = 6.0
        return torch.tensor(om, dtype=torch.float32), torch.tensor(targets, dtype=torch.long)

    trainer = CounterfactualResidualTrainer(
        base_net,
        comp_net,
        costs,
        config=ResidualTrainingConfig(steps=350, bootstrap_steps=0, stop_grad_base=True),
    )
    report = trainer.fit(
        x_db_t,
        sample_cf,
        x_immutable=x_ling_t,
        y_immutable=y_ling_t,
    )
    assert report.steps_completed == 350

    with torch.no_grad():
        pred_db = comp_net(x_db_t).argmax(dim=-1)
        pred_ling = comp_net(x_ling_t).argmax(dim=-1)
        b_db = base_net(x_db_t)
        b_ling = base_net(x_ling_t)

        gold_prog_acc = float((pred_db == gold_t).float().mean().item())
        static_acc = float(((b_db + omega_0[pred_db]).argmax(-1) == y_db0_t).float().mean().item())
        post_commit_acc = float(
            ((b_db + omega_mut[pred_db]).argmax(-1) == y_db_mut_t).float().mean().item()
        )
        ling_noop_rate = float((pred_ling == 0).float().mean().item())
        ling_acc = float(((b_ling + omega_mut[pred_ling]).argmax(-1) == y_ling_t).float().mean().item())
        mutable_spread = float((b_db.max(dim=-1).values - b_db.min(dim=-1).values).mean().item())

    assert gold_prog_acc == pytest.approx(1.0)
    assert static_acc == pytest.approx(1.0)
    assert post_commit_acc == pytest.approx(1.0)
    assert ling_noop_rate == pytest.approx(1.0)
    assert ling_acc == pytest.approx(1.0)
    assert mutable_spread < 1.5


def test_state_conditioned_slot_trigger_disambiguates_heldout_templates() -> None:
    torch.manual_seed(42)
    vocab = [
        "<BOS>", ".", "The", " founder", " is", "Answer", ":", " It", " was", " by",
        " Mark", " Zuck", "er", "berg", " Kevin", " Sy", "strom", " Cog", "nica",
    ]
    tok = SimpleTokenizer(vocab)

    # Ambiguous pair: ["Answer", ":"] -> entity vs ["Answer", ":", " It", " was", " by"] -> entity
    train_specs = [
        (["The", " founder", " is"], " Mark Zuckerberg"),
        (["Answer", ":"], " Mark Zuckerberg"),
        ([" It", " was", " by"], " Kevin Systrom"),
        ([], " Mark Zuckerberg"),
    ]
    heldout_pref = ["Answer", ":", " It", " was", " by"]

    def lm_step_probs(gen: list[str], pref: list[str], ent_toks: list[str]) -> np.ndarray:
        logits = np.full(tok.vocab_size, -3.0)
        t = len(gen)
        if t < len(pref):
            logits[tok.token_to_id(pref[t])] = 8.5
        elif t == len(pref):
            logits[tok.token_to_id(" Kevin")] = 6.0  # entity slot!
        elif t < len(pref) + len(ent_toks):
            logits[tok.token_to_id(ent_toks[t - len(pref)])] = 4.0
        else:
            logits[tok.token_to_id(".")] = 8.5
        ex = np.exp(logits - np.max(logits))
        return ex / np.sum(ex)

    seqs, states, labels = [], [], []
    for pref, ent_str in train_specs:
        etoks = [tok.id_to_token(i) for i in tok.encode(ent_str)]
        full = pref + etoks + ["."]
        ids = [tok.token_to_id("<BOS>")] + [tok.token_to_id(x) for x in full[:-1]]
        st = [lm_step_probs(full[:t], pref, etoks) for t in range(len(ids))]
        lbl = [1.0 if t == len(pref) else 0.0 for t in range(len(ids))]
        seqs.append(ids)
        states.append(st)
        labels.append(lbl)

    max_len = max(len(s) for s in seqs)
    x_t = torch.zeros((len(seqs), max_len), dtype=torch.long)
    s_t = torch.zeros((len(seqs), max_len, tok.vocab_size), dtype=torch.float32)
    y_t = torch.zeros((len(seqs), max_len), dtype=torch.float32)
    m_t = torch.zeros((len(seqs), max_len), dtype=torch.float32)
    for i, (sq, st, lb) in enumerate(zip(seqs, states, labels, strict=True)):
        x_t[i, : len(sq)] = torch.tensor(sq)
        s_t[i, : len(st)] = torch.tensor(np.array(st), dtype=torch.float32)
        y_t[i, : len(lb)] = torch.tensor(lb)
        m_t[i, : len(lb)] = 1.0

    trig = StateConditionedSlotTrigger(tok.vocab_size, embed_dim=24, use_state=True)
    train_slot_trigger(trig, x_t, y_t, m_t, lm_states=s_t, steps=250, lr=0.02)

    # Zero-shot heldout template + unseen brand-new entity " Cognica"
    from logit_vm import LogitRelation

    trie = PrefixTrieACCUM.from_relation(
        LogitRelation.from_evidence({" Cognica": 12.0}, e_null=0.0), tok
    )
    gen: list[str] = []
    hist_states: list[np.ndarray] = []
    ent_toks = [" Cog", "nica"]
    for _ in range(10):
        probs = lm_step_probs(gen, heldout_pref, ent_toks)
        hist_states.append(probs)
        seq_in = torch.tensor([[tok.token_to_id("<BOS>")] + [tok.token_to_id(x) for x in gen]])
        st_in = torch.tensor(np.array([hist_states]), dtype=torch.float32)
        fired = trig.predict(seq_in, st_in)
        lm = np.log(probs + 1e-9)
        tid = stable_argmax(fuse_logits(lm, trie.omega_at_step(slot_triggered=fired)))
        gen.append(tok.id_to_token(tid))
        trie.observe_token(tid, slot_triggered=fired)
        if gen[-1] == ".":
            break

    assert "".join(gen) == "Answer: It was by Cognica."


def test_implicit_count_calibration_ift_exact_finite_diff_dilute_and_bandgap() -> None:
    from logit_vm.calibration import solve_count_constrained_newton
    from logit_vm.hf import IntensiveCountPriorHead
    from logit_vm.training import implicit_count_posteriors, solve_count_calibration_implicit

    # 1. Exact central finite-difference verification of IFT backward (both omega=1.0 and ceiling omega=0.65!)
    scores = torch.tensor([8.5, 7.2, 6.4, 5.1, 3.8, 2.9, 1.5, 0.8], dtype=torch.float64)
    labels = torch.tensor([1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=torch.float64)
    alpha_q = 0.9
    n_unmatched = 500
    eps_fd = 1e-5

    for omega_col in (1.0, 0.65):
        eta = torch.tensor(0.3, dtype=torch.float64, requires_grad=True)
        r_base = 2.5
        r_q = r_base * torch.exp(eta)
        probs, _ = implicit_count_posteriors(
            r_q, scores, alpha_q=alpha_q, n_unmatched=n_unmatched, omega_col=omega_col, v_floor_eps=0.0
        )
        loss = torch.nn.functional.binary_cross_entropy(probs, labels)
        loss.backward()  # type: ignore[no-untyped-call]
        assert eta.grad is not None
        grad_ift = float(eta.grad.item())

        def eval_loss(eta_val: float, om: float = omega_col, rb: float = r_base) -> float:
            r_v = rb * float(np.exp(eta_val))
            c_q, _, _ = solve_count_constrained_newton(
                scores.numpy(), alpha_q=alpha_q, n_unmatched=n_unmatched, expected_relevant=r_v, omega_col=om
            )
            p_v = om * (1.0 / (1.0 + np.exp(-(alpha_q * scores.numpy() - c_q))))
            return float(-np.mean(labels.numpy() * np.log(p_v) + (1.0 - labels.numpy()) * np.log(1.0 - p_v)))

        grad_fd = (eval_loss(0.3 + eps_fd) - eval_loss(0.3 - eps_fd)) / (2.0 * eps_fd)
        rel_err = abs(grad_ift - grad_fd) / max(abs(grad_fd), 1e-9)
        assert rel_err < 1e-5, f"IFT mismatch at omega={omega_col}: ift={grad_ift}, fd={grad_fd}"

    # 2. Dilute-regime O(1) cancellation check (Corollary 3.8): R_q / (omega * V_q) -> 1 across 2 decades!
    s_dilute = np.linspace(0.5, 2.0, 200, dtype=np.float64)
    for r_test in (0.5, 5.0, 50.0):
        _, v_q, _ = solve_count_constrained_newton(
            s_dilute, alpha_q=0.5, n_unmatched=50_000, expected_relevant=r_test, omega_col=0.8
        )
        ratio = r_test / (0.8 * v_q)
        assert 0.98 <= ratio <= 1.05, f"Dilute cancellation drifted at R_q={r_test}: {ratio}"

    # 3. Fermi-Dirac band-gap blowup clamp (Remark 3.9): sharp score cliff with R_q = k=3 drives V_q -> 0
    s_gap = torch.tensor([10.0, 10.0, 10.0, 0.0, 0.0, 0.0], dtype=torch.float64)
    _, v_gap, _ = solve_count_constrained_newton(
        s_gap.numpy(), alpha_q=3.5, n_unmatched=100, expected_relevant=3.0, omega_col=1.0
    )
    assert v_gap < 1e-4  # genuinely inside the Fermi-Dirac band gap!
    r_gap = torch.tensor(3.0, dtype=torch.float64, requires_grad=True)
    c_gap = solve_count_calibration_implicit(
        r_gap, s_gap, alpha_q=3.5, n_unmatched=100, omega_col=1.0, v_floor_eps=0.05
    )
    c_gap.backward()  # type: ignore[no-untyped-call]
    assert r_gap.grad is not None
    assert np.isfinite(float(r_gap.grad.item()))
    # Clamped magnitude <= 1 / (0.05 * 3.0) = 6.67 (instead of > 10,000 without clamp!)
    assert abs(float(r_gap.grad.item())) <= (1.0 / (0.05 * 3.0)) + 1e-6

    # 4. IntensiveCountPriorHead learns exact log-multiplier via IFT pool-BCE with 0 gold count labels!
    torch.manual_seed(11)
    head = IntensiveCountPriorHead(hidden_dim=8, bottleneck_dim=16)
    opt = torch.optim.Adam(head.parameters(), lr=5e-2)
    h_in = torch.ones((1, 8))
    # True count is 6.0 while catalog baseline is 2.0 -> true intensive multiplier = 3.0x!
    s_train = torch.tensor([9.0, 8.8, 8.6, 8.5, 8.4, 8.2, 2.0, 1.5, 1.0, 0.5], dtype=torch.float32)
    y_train = torch.tensor([1.0] * 6 + [0.0] * 4, dtype=torch.float32)
    for _ in range(80):
        opt.zero_grad()
        r_pred = head.predict_r_q(h_in, r_base=2.0).squeeze(0)
        p_pred, _ = implicit_count_posteriors(r_pred, s_train, alpha_q=1.2, n_unmatched=200)
        loss_bce = torch.nn.functional.binary_cross_entropy(p_pred.clamp(1e-6, 1.0 - 1e-6), y_train)
        loss_bce.backward()  # type: ignore[no-untyped-call]
        opt.step()
    learned_r = float(head.predict_r_q(h_in, r_base=2.0).item())
    assert 4.5 <= learned_r <= 7.5, f"Expected IFT-learned R_q ~ 6.0, got {learned_r:.3f}"

    # 5. Revised §4.2 / Theorem 10.2.2 boundary contract: infeasible counts carry zero interior-root derivative
    s_small = torch.tensor([5.0, 2.0], dtype=torch.float64)
    for bad_r, bad_unm, om in ((0.0, 8, 1.0), (-1.0, 8, 1.0), (6.5, 8, 0.6), (1.0, 0, 1.0)):
        r_bad = torch.tensor(bad_r, dtype=torch.float64, requires_grad=True)
        sc = torch.empty(0, dtype=torch.float64) if bad_unm == 0 else s_small
        c_bad = solve_count_calibration_implicit(r_bad, sc, alpha_q=1.0, n_unmatched=bad_unm, omega_col=om)
        c_bad.backward()  # type: ignore[no-untyped-call]
        assert r_bad.grad is not None
        assert float(r_bad.grad.item()) == 0.0

