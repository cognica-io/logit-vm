#
# Logit Virtual Machine
#
# Copyright (c) 2023-2026 Cognica, Inc.
#

"""Memory regressions. Run against an in-memory UQA database without a model."""

import json
from types import SimpleNamespace

import pytest
import torch

from logit_vm import LVMExecutionError, WriteDelta, WriteOp
from logit_vm.memory_rl import (
    FastTransactionalSnapshot,
    LiveUQAMemoryStore,
    MemoryAction,
    MemoryQuery,
    MemoryTurn,
)
from logit_vm.slot_extraction import AutonomousMemoryAgent, OpenSchemaSlotProposer


def _fact(attribute="lead", value="Alice"):
    return MemoryTurn(
        f"Atlas {attribute} is {value}",
        torch.zeros(2),
        f"Atlas::{attribute}",
        "Atlas",
        attribute,
        value,
        "insert",
    )


def test_failed_delete_keeps_live_key_index(monkeypatch):
    """A rolled back DELETE must leave the record addressable by the same key."""
    with LiveUQAMemoryStore() as live:
        assert live.apply_action(_fact(), MemoryAction.INSERT_COMMIT) == (True, False)
        original = live.db.apply_commit
        original_ids = live.active_doc_ids()
        epoch = live.epoch

        def fail_second_write(deltas):
            # Trigger a real UQA rollback after the DELETE.
            return original([*deltas, WriteDelta(WriteOp.INSERT, "missing", 2, {})])

        with monkeypatch.context() as m:
            m.setattr(live.db, "apply_commit", fail_second_write)
            with pytest.raises(LVMExecutionError):
                live.apply_action(_fact(value=None), MemoryAction.DELETE_COMMIT)
        assert live.epoch == epoch
        assert live.db.engine.get_document(live.TABLE, original_ids[0])["value"] == "Alice"
        assert live.active_doc_ids() == original_ids
        assert live.get_record("Atlas::lead")["value"] == "Alice"


def test_snapshot_paraphrase_matches_live_recall():
    """A resolved key and a paraphrase must produce the same RL reward in both stores."""
    with LiveUQAMemoryStore() as live:
        fast = FastTransactionalSnapshot()
        for store in (live, fast):
            assert store.apply_action(_fact(), MemoryAction.INSERT_COMMIT) == (True, False)
        q = MemoryQuery("Who manages it?", "Atlas::lead", "Alice", after_turn=0)
        assert fast.query_value(q) == live.query_value(q)


def _proposer(attribute, value):
    payload = json.dumps([{"entity": "Atlas", "attribute": attribute, "value": value}])
    runner = SimpleNamespace(
        generate_with_episode=lambda *a, **kw: SimpleNamespace(generated_text=payload)
    )
    return OpenSchemaSlotProposer(runner)


def test_retracting_status_preserves_other_attributes():
    """Deleting one explicit property must not request deletion of the other properties."""
    with LiveUQAMemoryStore() as live:
        for turn in (_fact("status", "green"), _fact()):
            assert live.apply_action(turn, MemoryAction.INSERT_COMMIT) == (True, False)
        # Isolate the expansion step from model behavior. Approve the requested retraction.
        policy = SimpleNamespace(select_action=lambda *a, **kw: MemoryAction.DELETE_COMMIT)
        agent = AutonomousMemoryAgent(
            object(),
            live,
            policy,
            open_proposer=_proposer("status", None),
            tap_layers_extract=(1, 2, 3),
            tap_layers_policy=(2, 3),
            extract_policy_hidden_fn=lambda _: torch.zeros(2),
        )
        result = agent.observe_user_turn("Please forget only the status of Atlas.")
        assert live.get_record("Atlas::status") is None
        assert live.get_record("Atlas::lead") is not None, result.resolved_keys
        assert result.resolved_keys == ("Atlas::status",)


def test_korean_attribute_is_not_discarded():
    """A valid structured Korean attribute should survive the open-schema proposer."""
    candidates, _ = _proposer("담당자", "민지").propose("Atlas 담당자는 민지입니다.")
    assert [(c.attribute, c.candidate_value) for c in candidates] == [("담당자", "민지")]
