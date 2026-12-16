#
# Logit Virtual Machine
#
# Copyright (c) 2023-2026 Cognica, Inc.
#

"""Independent regression probes for witness consistency, count fitting and gradients."""

import pytest
import torch

from logit_vm import (
    CountPrior,
    Instruction,
    LogitRelation,
    LogitVM,
    UQABackend,
    fit_exponential_tilt_llr,
    pool_evidence,
    relation_filter,
    score_relation_llr,
)
from logit_vm.training import implicit_count_posteriors


def test_pool_tie_uses_same_witness_as_top_k() -> None:
    ev, _ = score_relation_llr(
        LogitRelation.boolean_embedding([1, 2]), {1: 10.0, 2: 10.0}, corpus_size=1000
    )
    pooled = pool_evidence([ev, ev])
    assert pooled.diag is not None
    assert (pooled.diag.top_witness_id, pooled.diag.xmodal_agree) == (pooled.top_k(1)[0][0], 1.0)


def test_verify_witness_does_not_return_filtered_out_document() -> None:
    ev, _ = score_relation_llr(
        LogitRelation.boolean_embedding([1, 2]), {1: 10.0, 2: 1.0}, corpus_size=1000
    )
    remaining = relation_filter(ev, lambda key: key == 2)
    with UQABackend() as db:
        vm = LogitVM(db)
        state = vm.initial_state({"r": remaining})
        vm.step(state, Instruction.verify_witness("v", "r"))
        witness = state.registers["v"].witness_id
    # Recompute the witness or invalidate it if its features cannot be recovered.
    assert witness is None or witness in remaining


def test_corpus_fit_accounts_for_all_actual_bm25_matches() -> None:
    with UQABackend() as db:
        db.create_document_table("mem", ["body"])
        for i in range(1, 11):
            db.add_document("mem", i, {"body": "quantum" if i <= 4 else "other"})
        hits = db.engine.search("mem", "body", "quantum", top_k=10, scoring="bm25")
        assert len(hits) == 4
        candidates = db.seek_term("mem", "body", "quantum", top_k=1)
        db.score_text(candidates, "mem", "body", "quantum", count_prior=CountPrior.exact(1))
        fit = db.stats.query_calibrations[("mem", "body:quantum")]
        actual = sum(fit.cond_posterior(hit["score"]) for hit in hits) + 6 * fit.cond_posterior(0.0)
        assert actual == pytest.approx(1.0)


def test_count_gradient_accepts_singleton_head_output() -> None:
    # A batch of one from IntensiveCountPriorHead.predict_r_q has shape [1].
    count = torch.tensor([1.0], dtype=torch.float64, requires_grad=True)
    scores = torch.tensor([2.0, 1.0], dtype=torch.float64)
    p, _ = implicit_count_posteriors(count, scores, alpha_q=1.0, n_unmatched=2)
    p.sum().backward()
    assert count.grad is not None and count.grad.shape == count.shape
    assert 0.0 < count.grad.item() < 1.0


def test_zero_count_does_not_assign_unit_probability_to_large_score() -> None:
    count = torch.tensor(0.0, dtype=torch.float64, requires_grad=True)
    p, _ = implicit_count_posteriors(count, torch.tensor([80.0, 1.0]), alpha_q=1.0, n_unmatched=1)
    assert p.sum().item() == pytest.approx(0.0, abs=1e-12)


def test_tilt_llr_rescaling_does_not_change_evidence() -> None:
    _, normal = fit_exponential_tilt_llr({1: 1.0, 2: 0.5}, corpus_size=1000)
    _, rescaled = fit_exponential_tilt_llr({1: 1e-10, 2: 5e-11}, corpus_size=1000)
    assert rescaled == pytest.approx(normal)
