#
# Logit Virtual Machine
#
# Copyright (c) 2023-2026 Cognica, Inc.
#

"""Tests for Prefix-Conditional Finite-State ACCUM_TRIE (Proposition 4.10.3)."""

from __future__ import annotations

import numpy as np
import pytest

from logit_vm import (
    EpisodePhase,
    LogitRelation,
    LVMTypeError,
    PrefixTrieACCUM,
    SimpleTokenizer,
    fuse_logits,
    stable_argmax,
)


def _make_tokenizer() -> SimpleTokenizer:
    vocab = [
        "<EOS>", ".", "The", " founder", " is",
        " Mark", " Zuck", "er", "berg",
        " Cub", "an",
        " Kevin", " Sy", "strom",
        " Cog", "nica", " Labs",
    ]
    return SimpleTokenizer(vocab)


def test_prefix_trie_rejects_raw_bool_relation() -> None:
    tok = _make_tokenizer()
    bool_rel = LogitRelation.boolean_embedding([" Mark Zuckerberg"])
    with pytest.raises(LVMTypeError, match="Typing Rule 2.3.1"):
        PrefixTrieACCUM.from_relation(bool_rel, tok)


def test_prefix_trie_shared_prefix_disambiguation_and_zero_loops() -> None:
    tok = _make_tokenizer()
    rel = LogitRelation.from_evidence(
        {" Mark Zuckerberg": 12.0, " Mark Cuban": 5.0},
        e_null=-2.0,
    )
    trie = PrefixTrieACCUM.from_relation(rel, tok, max_boost=15.0)
    assert trie.phase is EpisodePhase.ARMED
    assert trie.max_depth == 4  # [" Mark", " Zuck", "er", "berg"]

    # Discourse prefix steps: slot_triggered=False -> omega is strictly 0
    assert np.all(trie.omega_at_step(slot_triggered=False) == 0.0)
    trie.observe_token(tok.token_to_id("The"), slot_triggered=False)
    assert trie.phase is EpisodePhase.ARMED

    # Slot opens: only root subword " Mark" receives evidence (not " Zuck"/"er"/"berg"!)
    sparse_root = trie.sparse_omega_at_step(slot_triggered=True)
    assert set(sparse_root.keys()) == {tok.token_to_id(" Mark")}
    assert sparse_root[tok.token_to_id(" Mark")] == pytest.approx(14.0)

    # Strong wrong base LM prefers " Kevin" (+7.0) over " Mark" (-3.0)
    lm0 = np.full(tok.vocab_size, -3.0)
    lm0[tok.token_to_id(" Kevin")] = 7.0
    t0 = stable_argmax(fuse_logits(lm0, trie.omega_at_step(slot_triggered=True)))
    assert tok.id_to_token(t0) == " Mark"
    assert trie.observe_token(t0, slot_triggered=True) is EpisodePhase.ACTIVE

    # Branching step: base LM wrongly prefers " Cub" (+4.0) over " Zuck" (-1.0),
    # yet trie resolves " Zuck" (+14.0) over " Cub" (+7.0)!
    lm1 = np.full(tok.vocab_size, -3.0)
    lm1[tok.token_to_id(" Cub")] = 4.0
    lm1[tok.token_to_id(" Zuck")] = -1.0
    t1 = stable_argmax(fuse_logits(lm1, trie.omega_at_step(slot_triggered=False)))
    assert tok.id_to_token(t1) == " Zuck"
    assert trie.observe_token(t1, slot_triggered=False) is EpisodePhase.ACTIVE

    # Remaining continuations "er", "berg" -> transitions irreversibly to CONSUMED!
    t2 = stable_argmax(trie.omega_at_step(slot_triggered=False))
    assert tok.id_to_token(t2) == "er"
    assert trie.observe_token(t2, slot_triggered=False) is EpisodePhase.ACTIVE

    t3 = stable_argmax(trie.omega_at_step(slot_triggered=False))
    assert tok.id_to_token(t3) == "berg"
    assert trie.observe_token(t3, slot_triggered=False) is EpisodePhase.CONSUMED

    # Once CONSUMED, omega is strictly 0 even if slot_triggered=True -> zero repetition loops!
    assert np.all(trie.omega_at_step(slot_triggered=True) == 0.0)


def test_prefix_trie_zero_shot_brand_new_entity() -> None:
    tok = _make_tokenizer()
    # Brand-new entity with zero learned parameters
    rel = LogitRelation.from_evidence({" Cognica Labs": 10.0}, e_null=0.0)
    trie = PrefixTrieACCUM.from_relation(rel, tok)

    emitted: list[int] = []
    for step in range(6):
        lm = np.full(tok.vocab_size, -2.0)
        lm[tok.token_to_id(".")] = 5.0
        omega = trie.omega_at_step(slot_triggered=(step == 0))
        tid = stable_argmax(fuse_logits(lm, omega))
        emitted.append(tid)
        trie.observe_token(tid, slot_triggered=(step == 0))
        if tok.id_to_token(tid) == ".":
            break

    assert tok.decode(emitted) == " Cognica Labs."
    assert trie.phase is EpisodePhase.CONSUMED


def test_prefix_trie_off_trie_token_on_triggered_armed_step_consumes_episode() -> None:
    """Proposition 4.3.2: a failed match on a triggered root step consumes the episode immediately."""
    tok = _make_tokenizer()
    rel = LogitRelation.from_evidence({" Mark Zuckerberg": 6.0}, e_null=0.0)
    trie = PrefixTrieACCUM.from_relation(rel, tok)

    # Triggered root step emits deltas, then base model overrides with an off-trie token ("The")
    delta = trie.sparse_omega_at_step(slot_triggered=True)
    assert tok.token_to_id(" Mark") in delta
    phase_after = trie.observe_token(tok.token_to_id("The"), slot_triggered=True)
    assert phase_after is EpisodePhase.CONSUMED
    # Episode must never re-fire on subsequent steps even if slot_triggered=True
    assert trie.sparse_omega_at_step(slot_triggered=True) == {}

    # Empty trie emits no deltas and remains harmless
    empty_trie = PrefixTrieACCUM.from_relation(LogitRelation.from_evidence({}, e_null=0.0), tok)
    assert empty_trie.sparse_omega_at_step(slot_triggered=True) == {}

