#
# Logit Virtual Machine
#
# Copyright (c) 2023-2026 Cognica, Inc.
#

"""Unit tests for end-to-end free-form open-schema multi-record slot extraction (Path 1 & Path 2)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import torch

from logit_vm.memory_rl import (
    LiveUQAMemoryStore,
    MemoryAction,
    MemoryTurn,
    TransactionalWritePolicy,
)
from logit_vm.slot_extraction import (
    BIO_B_ATTR,
    BIO_B_ENT,
    BIO_B_VAL,
    BIO_O,
    AutonomousMemoryAgent,
    CanonicalKeyResolver,
    ExtractedSlotCandidate,
    NeuralSpanSlotExtractor,
    OpenSchemaSlotProposer,
    SpanTrainingExample,
    SpanTripleGold,
    _parse_json_array_robust,
    align_spans_to_bio_and_links,
    decode_bio_spans,
    normalize_attribute_name,
    train_neural_span_extractor,
)


class _WordTokenizer:
    """Minimal whitespace word tokenizer for deterministic BIO span unit tests."""

    def __init__(self, words: Sequence[str]) -> None:
        self._w2i: dict[str, int] = {}
        self._i2w: list[str] = []
        for w in words:
            if w not in self._w2i:
                self._w2i[w] = len(self._i2w)
                self._i2w.append(w)

    @property
    def vocab_size(self) -> int:
        return len(self._i2w)

    def encode(self, text: str) -> list[int]:
        ids: list[int] = []
        for tok in text.strip().split():
            if tok not in self._w2i:
                self._w2i[tok] = len(self._i2w)
                self._i2w.append(tok)
            ids.append(self._w2i[tok])
        return ids

    def decode(self, token_ids: Sequence[int], *, skip_special_tokens: bool = False) -> str:
        del skip_special_tokens
        return " ".join(self._i2w[int(i)] for i in token_ids)


def test_align_spans_and_neural_span_extractor_multi_record_and_null_value() -> None:
    """Path 1 (`NeuralSpanSlotExtractor`) learns 0-, 1-, and 2-record turns + null-value deletions."""
    tok = _WordTokenizer([])
    raw_examples = [
        (
            "launched Project Alpha with Alice as chief architect",
            (SpanTripleGold("Project Alpha", "chief architect", "Alice"),),
        ),
        (
            "launched Project Beta with Bob as lead engineer",
            (SpanTripleGold("Project Beta", "lead engineer", "Bob"),),
        ),
        (
            "assigned Project Gamma chief architect to Carol and set Project Delta cloud region to Frankfurt",
            (
                SpanTripleGold("Project Gamma", "chief architect", "Carol"),
                SpanTripleGold("Project Delta", "cloud region", "Frankfurt"),
            ),
        ),
        (
            "scrapped Project Alpha please forget chief architect",
            (SpanTripleGold("Project Alpha", "chief architect", None),),
        ),
        (
            "anyone want coffee after the afternoon meeting",
            (),
        ),
    ]

    # Build deterministic role-structured token features across 3 layers [3, L, 16]
    # so the neural BIO+biaffine architecture is verified end-to-end without LLM weights.
    torch.manual_seed(7)
    role_proto = torch.randn(7, 16) * 2.5
    clause_proto = torch.randn(2, 16) * 1.5
    train_exs: list[SpanTrainingExample] = []

    for utt, triples in raw_examples:
        ids = tok.encode(utt)
        bio, ent_s, attr_s, val_s, links = align_spans_to_bio_and_links(ids, tok, triples)
        if triples:
            assert len(links) == len(triples)
        else:
            assert all(t == BIO_O for t in bio)
        # Verify BIO decode round-trip
        assert decode_bio_spans(bio, BIO_B_ENT, BIO_B_ENT + 1) == ent_s
        assert decode_bio_spans(bio, BIO_B_ATTR, BIO_B_ATTR + 1) == attr_s
        assert decode_bio_spans(bio, BIO_B_VAL, BIO_B_VAL + 1) == val_s

        seq_len = len(ids)
        h_ml = torch.zeros(3, seq_len, 16)
        for i, tag in enumerate(bio):
            clause_id = 0 if i < seq_len // 2 else 1
            vec = role_proto[tag] + (clause_proto[clause_id] if len(triples) > 1 else 0.0)
            h_ml[0, i] = vec + 0.1 * torch.randn(16)
            h_ml[1, i] = vec + 0.1 * torch.randn(16)
            h_ml[2, i] = vec + 0.1 * torch.randn(16)
        train_exs.append(
            SpanTrainingExample(
                utterance=utt,
                token_ids=tuple(ids),
                hidden_multilayer=h_ml,
                triples=triples,
            )
        )

    ext = NeuralSpanSlotExtractor(hidden_dim=16, num_layers=3, proj_dim=32, dropout=0.0)
    stats = train_neural_span_extractor(ext, train_exs, tok, epochs=60, lr=5e-3, seed=7)
    assert stats["train_bio_token_acc"] == 1.0

    # 1. Verify multi-record 2-triple turn extraction
    cands_multi, ms_multi = ext.extract(
        train_exs[2].hidden_multilayer, train_exs[2].token_ids, tok, raw_text=train_exs[2].utterance
    )
    assert ms_multi < 50.0
    got_multi = {(c.entity_name, c.attribute, c.candidate_value) for c in cands_multi}
    assert got_multi == {
        ("Project Gamma", "chief architect", "Carol"),
        ("Project Delta", "cloud region", "Frankfurt"),
    }

    # 2. Verify null-value deletion extraction
    cands_del, _ = ext.extract(
        train_exs[3].hidden_multilayer, train_exs[3].token_ids, tok, raw_text=train_exs[3].utterance
    )
    assert len(cands_del) == 1
    assert (cands_del[0].entity_name, cands_del[0].attribute, cands_del[0].candidate_value) == (
        "Project Alpha",
        "chief architect",
        None,
    )

    # 3. Verify 0-record chitchat extraction
    cands_chat, _ = ext.extract(
        train_exs[4].hidden_multilayer, train_exs[4].token_ids, tok, raw_text=train_exs[4].utterance
    )
    assert cands_chat == []


def test_canonical_key_resolver_aliases_open_schema_and_coreference_on_live_uqa() -> None:
    """Resolver maps aliases, inflected attribute names, and pronouns onto live UQA keys."""
    assert normalize_attribute_name("Chief_Architect role") == "chief architect"
    assert normalize_attribute_name("Cloud-Region location") == "cloud region"

    with LiveUQAMemoryStore(capacity_budget=8) as store:
        resolver = CanonicalKeyResolver()
        # Insert initial record for Project Solaris
        mt0 = MemoryTurn(
            utterance="We launched Project Solaris with Dr. Hannah Park as chief architect.",
            hidden_state=torch.zeros(4),
            entity_key="Project Solaris::chief architect",
            entity_name="Project Solaris",
            attribute="chief architect",
            candidate_value="Dr. Hannah Park",
            turn_kind="insert",
        )
        committed, inv = store.apply_action(mt0, MemoryAction.INSERT_COMMIT)
        assert committed and not inv
        resolver.note_entity("Project Solaris")

        # 1. Alias ("Solaris") + attribute variant ("chief architect position") -> exact active key
        k1, e1, a1, v1 = resolver.resolve_candidate(
            ExtractedSlotCandidate("Solaris", "chief architect position", "Dr. Mateo Silva", ""),
            store,
        )
        assert (k1, e1, a1, v1) == (
            "Project Solaris::chief architect",
            "Project Solaris",
            "chief architect",
            "Dr. Mateo Silva",
        )

        # 2. Cross-turn pronoun ("its") + open-schema new attribute ("cloud_region")
        k2, e2, a2, v2 = resolver.resolve_candidate(
            ExtractedSlotCandidate("its", "cloud_region", "Zurich", ""),
            store,
        )
        assert (k2, e2, a2, v2) == (
            "Project Solaris::cloud region",
            "Project Solaris",
            "cloud region",
            "Zurich",
        )


def test_open_schema_proposer_json_parsing_and_deduplication() -> None:
    """Path 2 (`OpenSchemaSlotProposer`) robustly parses fenced/trailing-comma multi-record JSON."""
    raw = (
        '```json\n[\n'
        '  {"entity": "Project Solaris", "attribute": "chief_architect", "value": "Dr. Hannah Park", '
        '"clause": "launched Project Solaris with Dr. Hannah Park"},\n'
        '  {"entity": "Project Solaris", "attribute": "cloud_region", "value": "Frankfurt", '
        '"clause": "set its cloud region to Frankfurt"},\n'
        '  {"entity": "Project Orion", "attribute": "lead engineer", "value": null, '
        '"clause": "retired Project Orion lead engineer"},\n'
        ']\n```'
    )
    parsed = _parse_json_array_robust(raw)
    assert len(parsed) == 3

    @dataclass
    class _FakeTrace:
        generated_text: str

    class _FakeRunner:
        def generate_with_episode(self, *_args: Any, **_kwargs: Any) -> _FakeTrace:
            return _FakeTrace(generated_text=raw)

    proposer = OpenSchemaSlotProposer(_FakeRunner())
    cands, ms = proposer.propose("multi-record turn", active_keys=["Project Orion::lead engineer"])
    assert ms >= 0.0
    assert len(cands) == 3
    assert cands[0].entity_name == "Project Solaris" and cands[0].attribute == "chief architect"
    assert cands[1].attribute == "cloud region" and cands[1].candidate_value == "Frankfurt"
    assert cands[2].entity_name == "Project Orion" and cands[2].candidate_value is None


def test_neural_span_clause_boundary_partition_and_entity_only_wildcard_deletion() -> None:
    """Path 1 cleanly separates mixed-mood clauses and supports entity-only wildcard deletion."""
    tok = _WordTokenizer([])
    utt_mixed = (
        "Actually Project Gamma chief architect Carol , though rumor Project Delta cloud region Frankfurt"
    )
    triples_mixed = (
        SpanTripleGold("Project Gamma", "chief architect", "Carol"),
        SpanTripleGold("Project Delta", "cloud region", "Frankfurt"),
    )
    utt_del = "Management cancelled it so wipe that project from memory"
    triples_del = (SpanTripleGold("that project", "", None),)

    ids_m = tok.encode(utt_mixed)
    bio_m, _, _, _, links_m = align_spans_to_bio_and_links(ids_m, tok, triples_mixed)
    assert len(links_m) == 2

    ids_d = tok.encode(utt_del)
    bio_d, ent_d, attr_d, val_d, links_d = align_spans_to_bio_and_links(ids_d, tok, triples_del)
    assert len(ent_d) == 1 and not attr_d and not val_d and not links_d

    torch.manual_seed(11)
    role_proto = torch.randn(7, 16) * 2.5
    clause_proto = torch.randn(2, 16) * 1.5

    def _feat(bio: list[int], split_clause: bool) -> torch.Tensor:
        seq_len = len(bio)
        h = torch.zeros(3, seq_len, 16)
        for i, tag in enumerate(bio):
            cid = 0 if i < seq_len // 2 else 1
            v = role_proto[tag] + (clause_proto[cid] if split_clause else 0.0)
            h[:, i] = v
        return h

    exs = [
        SpanTrainingExample(utt_mixed, tuple(ids_m), _feat(bio_m, True), triples_mixed),
        SpanTrainingExample(utt_del, tuple(ids_d), _feat(bio_d, False), triples_del),
    ]
    ext = NeuralSpanSlotExtractor(hidden_dim=16, num_layers=3, proj_dim=32, dropout=0.0)
    train_neural_span_extractor(ext, exs, tok, epochs=60, lr=5e-3, seed=11)

    cands_m, _ = ext.extract(exs[0].hidden_multilayer, exs[0].token_ids, tok, raw_text=utt_mixed)
    assert len(cands_m) == 2
    assert "though" not in cands_m[0].clause_text.lower()
    assert "though" in cands_m[1].clause_text.lower()

    cands_d, _ = ext.extract(exs[1].hidden_multilayer, exs[1].token_ids, tok, raw_text=utt_del)
    assert len(cands_d) == 1
    assert cands_d[0].entity_name == "that project"
    assert cands_d[0].attribute == "" and cands_d[0].candidate_value is None


def test_answer_query_filtered_scope_prevents_multi_record_mass_dilution() -> None:
    """Co-resident active records must NOT dilute `max_p_cond` / reliability during `answer_query`."""
    tok = _WordTokenizer([])
    captured_episodes: list[Any] = []

    @dataclass
    class _FakeGen:
        generated_text: str

    class _StubRunner:
        tokenizer_adapter = tok

        def default_tap_layers(self, fractions: tuple[float, ...] = (0.57, 0.74)) -> tuple[int, ...]:
            return tuple(range(len(fractions)))

        def generate_with_episode(
            self,
            _msgs: Any,
            *,
            episode: Any = None,
            **_kwargs: Any,
        ) -> _FakeGen:
            captured_episodes.append(episode)
            return _FakeGen(generated_text="stub" if episode is not None else "Unknown")

    with LiveUQAMemoryStore(capacity_budget=12) as store:
        for i in range(25):
            store.db.add_document(
                store.TABLE,
                1000 + i,
                {
                    "entity_key": f"ArchiveOrg_{i:02d}::director",
                    "entity": f"ArchiveOrg_{i:02d}",
                    "attribute": "director",
                    "value": f"ArchivePerson_{i:02d}",
                    "body": f"ArchiveOrg_{i:02d} director is ArchivePerson_{i:02d} archive record",
                },
            )
        for ent, attr, val in (
            ("Project Vega", "chief architect", "Dr. Nadia Koury"),
            ("Project Lyra", "lead engineer", "Dr. Owen Gallagher"),
            ("Project Orion", "cloud region", "Frankfurt"),
            ("Project Orion", "annual budget", "4.2M USD"),
        ):
            tok.encode(val)
            mt = MemoryTurn(
                utterance=f"{ent} {attr} is {val}",
                hidden_state=torch.zeros(4),
                entity_key=f"{ent}::{attr}",
                entity_name=ent,
                attribute=attr,
                candidate_value=val,
                turn_kind="insert",
            )
            ok, inv = store.apply_action(mt, MemoryAction.INSERT_COMMIT)
            assert ok and not inv

        policy = TransactionalWritePolicy(hidden_dim=4, mlp_hidden=8, use_db_probe=True, dropout=0.0)
        runner = _StubRunner()
        agent = AutonomousMemoryAgent(
            runner,
            store,
            policy,
            open_proposer=OpenSchemaSlotProposer(runner),
            tap_layers_extract=(0, 1, 2),
            tap_layers_policy=(1, 2),
        )

        for q in (
            "Who is the chief architect of Project Vega?",
            "Who is the lead engineer of Project Lyra?",
            "What is the cloud region of Project Orion?",
            "What is the annual budget of Project Orion?",
        ):
            _, db_state = agent.answer_query(q)
            assert db_state.startswith("hit(n=1")
            ep = captured_episodes[-1]
            assert ep is not None
            assert ep.reliability > 0.90, f"Mass dilution detected for {q!r}: rel={ep.reliability}"
            assert max(ep._edge_scores[0].values()) > 5.0

        # Non-existent entity must cleanly pass episode=None (abstain)
        _, db_state_miss = agent.answer_query("Who is the chief architect of Project Nonexistent?")
        assert "empty" in db_state_miss
        assert captured_episodes[-1] is None
