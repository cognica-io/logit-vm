#
# Logit Virtual Machine
#
# Copyright (c) 2023-2026 Cognica, Inc.
#

"""End-to-end free-form open-schema multi-record slot extraction for autonomous LVM memory.

Removes externally supplied `(entity, attribute, candidate_value)` slot metadata from Suite M
by decoupling **Candidate Slot Extraction** from **Transactional Commit Authority** (`RBW Probe`
+ `Det-CF-NPG` policy):

1. **Path 1 — `NeuralSpanSlotExtractor` (Zero-Re-Forward, `< 1 ms` LVM-Native):**
   Reads the exact token-level multi-layer hidden states `H_t in R^{K x L x d}` already produced
   by a single Gemma 4 forward pass, running a learned layer-routed 7-class BIO tagger
   (`O, B/I-ENT, B/I-ATTR, B/I-VAL`) + biaffine `(ENT, ATTR)` & `(EA, VAL|NULL)` span-pairing
   heads to emit `0, 1, or multiple` candidate tuples per turn with **zero extra LLM decoding**.

2. **Path 2 — `OpenSchemaSlotProposer` (Zero-Shot Open-Schema + Coreference Proposer):**
   Uses a recall-oriented, commit-free extraction prompt over the raw turn + rolling context
   window to propose `(entity, attribute, value | null, clause)` candidates—handling unseen
   open-schema attributes, multi-record sentences, and cross-turn pronouns zero-shot—while
   leaving all `NOOP / INSERT_COMMIT / UPDATE_COMMIT / DELETE_COMMIT` authority strictly to the
   live UQA `Read-Before-Write` probe + RL-trained `Det-CF-NPG` policy.

3. **`CanonicalKeyResolver` & `AutonomousMemoryAgent`:**
   Resolves pronouns and lexical attribute/entity variants against active durable records in
   `LiveUQAMemoryStore`, builds per-clause hidden states for mixed-mood multi-record turns, and
   executes end-to-end `observe_user_turn(raw_text)` and `answer_query(raw_question)` with
   zero structured metadata from the caller.
"""

from __future__ import annotations

import json
import re
import time
import unicodedata
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from logit_vm.accum import PrefixTrieACCUM
from logit_vm.calibration import CountPrior, PopulationScope, tokenize_lexical_terms
from logit_vm.hf import default_surface_forms
from logit_vm.isa import Instruction, Program
from logit_vm.memory_rl import (
    LiveUQAMemoryStore,
    MemoryAction,
    MemoryTurn,
    TransactionalWritePolicy,
)
from logit_vm.semiring import LogitRelation, SemiringMode

# ---------------------------------------------------------------------------
# BIO Tagging Vocabulary & Data Structures
# ---------------------------------------------------------------------------

BIO_O: int = 0
BIO_B_ENT: int = 1
BIO_I_ENT: int = 2
BIO_B_ATTR: int = 3
BIO_I_ATTR: int = 4
BIO_B_VAL: int = 5
BIO_I_VAL: int = 6
NUM_BIO_TAGS: int = 7

_PRONOUN_ENTITIES: frozenset[str] = frozenset(
    {
        "",
        "it",
        "its",
        "this",
        "that",
        "they",
        "their",
        "the project",
        "that project",
        "this project",
        "the system",
        "that system",
        "the team",
        "that team",
        "the initiative",
    }
)


@dataclass(frozen=True)
class ExtractedSlotCandidate:
    """Single candidate `(entity, attribute, value | None)` extracted from raw natural language."""

    entity_name: str
    attribute: str
    candidate_value: str | None
    clause_text: str
    confidence: float = 1.0
    extractor_kind: str = "neural_span"
    span_token_range: tuple[int, int] | None = None


@dataclass(frozen=True)
class SpanTripleGold:
    """Training supervision triple for `NeuralSpanSlotExtractor` (entity/attr/val substrings)."""

    entity_name: str
    attribute: str
    candidate_value: str | None


@dataclass(frozen=True)
class SpanTrainingExample:
    """Single tokenized utterance with multi-layer hidden states `[K, L, H]` and gold triples."""

    utterance: str
    token_ids: tuple[int, ...]
    hidden_multilayer: Tensor  # [K, L, H]
    triples: tuple[SpanTripleGold, ...]


@dataclass(frozen=True)
class AutonomousTurnOutcome:
    """Trace of a single raw-text user turn processed end-to-end (0 harness metadata)."""

    raw_text: str
    extracted_candidates: tuple[ExtractedSlotCandidate, ...]
    resolved_keys: tuple[str, ...]
    actions: tuple[MemoryAction, ...]
    committed_flags: tuple[bool, ...]
    invalid_flags: tuple[bool, ...]
    epoch_after: int
    active_records_after: int
    extraction_ms: float


# ---------------------------------------------------------------------------
# Canonical Open-Schema Key & Coreference Resolution Against Live UQA
# ---------------------------------------------------------------------------


def normalize_attribute_name(attr: str) -> str:
    """Keep Unicode letters, numbers and combining marks. Empty names are not keys."""
    cleaned = unicodedata.normalize("NFC", attr.strip().lower())
    cleaned = re.sub(r"[_\-/]+", " ", cleaned)
    cleaned = "".join(
        c for c in cleaned if c.isalnum() or c.isspace() or unicodedata.category(c).startswith("M")
    )
    if not any(c.isalnum() for c in cleaned):
        return ""
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    # Strip generic trailing filler words that commonly appear in natural speech
    for suffix in (" role", " position", " title", " duties", " duty", " assignment", " location"):
        if cleaned.endswith(suffix) and len(cleaned) > len(suffix) + 2:
            cleaned = cleaned[: -len(suffix)].strip()
    return cleaned


def normalize_entity_name(entity: str) -> str:
    """Clean punctuation and extraneous determiners from an extracted entity mention."""
    cleaned = entity.strip().strip(".,;:!?\"'()")
    cleaned = re.sub(r"\s+", " ", cleaned)
    if cleaned.lower().startswith("the ") and len(cleaned) > 4:
        cleaned = cleaned[4:].strip()
    if cleaned.lower().endswith("'s") or cleaned.lower().endswith("’s"):
        cleaned = cleaned[:-2].strip()
    return cleaned


def _clean_value(val: str | None) -> str | None:
    if val is None:
        return None
    s = val.strip().strip(".,;:!?\"'()")
    s = re.sub(r"\s+", " ", s)
    if not s or s.lower() in {"null", "none", "n/a", "unknown", "deleted", "removed"}:
        return None
    return s


class CanonicalKeyResolver:
    """Resolves extracted open-schema mentions and pronouns against live `LiveUQAMemoryStore`.

    Ensures that `"Solaris"` matches an active `"Project Solaris"`, `"chief architect role"`
    snaps to an active `"chief architect"` key on that entity, and cross-turn pronouns (`"it"`,
    `"its"`, `"that project"`) resolve deterministically from the discourse entity stack.
    """

    def __init__(self) -> None:
        self._recent_entities: list[str] = []

    @property
    def recent_entities(self) -> tuple[str, ...]:
        return tuple(self._recent_entities)

    def note_entity(self, entity_name: str) -> None:
        clean = normalize_entity_name(entity_name)
        if not clean or clean.lower() in _PRONOUN_ENTITIES:
            return
        if clean in self._recent_entities:
            self._recent_entities.remove(clean)
        self._recent_entities.append(clean)
        if len(self._recent_entities) > 16:
            self._recent_entities = self._recent_entities[-16:]

    def reset(self) -> None:
        self._recent_entities.clear()

    def _active_docs(self, store: LiveUQAMemoryStore) -> list[dict[str, Any]]:
        docs: list[dict[str, Any]] = []
        for did in store.active_doc_ids():
            doc = store.db.engine.get_document(store.TABLE, int(did))
            if doc is not None:
                docs.append(doc)
        return docs

    def resolve_candidate(
        self,
        cand: ExtractedSlotCandidate,
        store: LiveUQAMemoryStore,
    ) -> tuple[str, str, str, str | None]:
        """Return `(canonical_entity_key, canonical_entity, canonical_attr, clean_val)`."""
        active_docs = self._active_docs(store)
        ent_raw = normalize_entity_name(cand.entity_name)
        attr_norm = normalize_attribute_name(cand.attribute)
        val_clean = _clean_value(cand.candidate_value)

        # 1. Cross-turn pronoun / implicit entity resolution
        if ent_raw.lower() in _PRONOUN_ENTITIES:
            if self._recent_entities:
                ent_raw = self._recent_entities[-1]
            elif active_docs:
                ent_raw = str(active_docs[-1].get("entity", ""))

        # 2. Match entity against active UQA records (exact case-insensitive or unique token match)
        ent_canon = ent_raw
        if ent_raw and active_docs:
            ent_low = ent_raw.lower()
            ent_terms = set(tokenize_lexical_terms(ent_raw))
            best_ent: str | None = None
            best_ent_score = 0.0
            for doc in active_docs:
                d_ent = str(doc.get("entity", ""))
                if not d_ent:
                    continue
                if d_ent.lower() == ent_low:
                    best_ent = d_ent
                    best_ent_score = 2.0
                    break
                d_terms = set(tokenize_lexical_terms(d_ent))
                if ent_terms and d_terms:
                    overlap = len(ent_terms & d_terms) / max(len(ent_terms), len(d_terms))
                    # Allow short handle ("Solaris" -> "Project Solaris") when rare token matches
                    contained = ent_terms.issubset(d_terms) or d_terms.issubset(ent_terms)
                    score = max(overlap, 0.85 if contained and len(ent_terms & d_terms) >= 1 else 0.0)
                    if score > best_ent_score and score >= 0.70:
                        best_ent_score = score
                        best_ent = d_ent
            if best_ent is not None:
                ent_canon = best_ent

        # 3. Match open-schema attribute against existing attributes on `ent_canon`
        attr_canon = attr_norm
        if ent_canon and active_docs:
            ent_attrs: list[str] = [
                str(doc.get("attribute", ""))
                for doc in active_docs
                if str(doc.get("entity", "")).lower() == ent_canon.lower()
            ]
            if not attr_canon and len(ent_attrs) == 1:
                # Implicit retraction/update ("We scrapped Project Solaris") when entity has 1 active slot
                attr_canon = ent_attrs[0]
            elif attr_canon and ent_attrs:
                a_terms = set(tokenize_lexical_terms(attr_canon))
                best_attr: str | None = None
                best_attr_score = 0.0
                for ea in ent_attrs:
                    ea_norm = normalize_attribute_name(ea)
                    if ea_norm == attr_canon:
                        best_attr = ea
                        best_attr_score = 2.0
                        break
                    ea_terms = set(tokenize_lexical_terms(ea_norm))
                    if a_terms and ea_terms:
                        jacc = len(a_terms & ea_terms) / len(a_terms | ea_terms)
                        if jacc > best_attr_score and jacc >= 0.50:
                            best_attr_score = jacc
                            best_attr = ea
                if best_attr is not None:
                    attr_canon = best_attr

        if not attr_canon:
            attr_canon = "status"

        if ent_canon:
            self.note_entity(ent_canon)
        entity_key = f"{ent_canon}::{attr_canon}" if ent_canon else ""
        return entity_key, ent_canon, attr_canon, val_clean


# ---------------------------------------------------------------------------
# Path 1: Zero-Re-Forward Multi-Layer Hidden-State BIO + Biaffine Extractor
# ---------------------------------------------------------------------------


def _find_token_span(
    token_ids: Sequence[int],
    tokenizer_adapter: Any,
    substring: str,
    *,
    search_start: int = 0,
) -> tuple[int, int] | None:
    """Locate `[start, end)` token index span matching `substring` inside `token_ids`."""
    target = substring.strip()
    if not target or not token_ids:
        return None
    target_low = target.lower()

    # Fast path 1: exact sub-sequence match on bare or leading-space tokenization
    for variant in (target, f" {target}"):
        sub_ids = tokenizer_adapter.encode(variant)
        if not sub_ids:
            continue
        slen = len(sub_ids)
        for st in range(search_start, len(token_ids) - slen + 1):
            if list(token_ids[st : st + slen]) == list(sub_ids):
                return st, st + slen

    # Robust path 2: character-offset alignment via incremental decoding
    pieces = [
        tokenizer_adapter.decode([int(tid)], skip_special_tokens=False) for tid in token_ids
    ]
    full_text = "".join(pieces)
    # Build char offsets per token
    starts: list[int] = []
    ends: list[int] = []
    pos = 0
    for p in pieces:
        starts.append(pos)
        pos += len(p)
        ends.append(pos)

    char_start_bound = starts[search_start] if search_start < len(starts) else len(full_text)
    idx = full_text.lower().find(target_low, char_start_bound)
    if idx < 0 and search_start > 0:
        idx = full_text.lower().find(target_low)
    if idx < 0:
        return None
    c_end = idx + len(target_low)

    tok_st: int | None = None
    tok_en: int | None = None
    for i, (s_i, e_i) in enumerate(zip(starts, ends, strict=True)):
        if e_i > idx and s_i < c_end:
            if tok_st is None:
                tok_st = i
            tok_en = i + 1
    if tok_st is None or tok_en is None:
        return None
    return tok_st, tok_en


def align_spans_to_bio_and_links(
    token_ids: Sequence[int],
    tokenizer_adapter: Any,
    triples: Sequence[SpanTripleGold],
) -> tuple[list[int], list[tuple[int, int]], list[tuple[int, int]], list[tuple[int, int]], list[tuple[int, int, int]]]:
    """Align gold `(entity, attr, val)` triples to BIO token labels and span-index links.

    Returns:
      - `bio_tags`: length `L` list in `[0..6]`
      - `ent_spans`, `attr_spans`, `val_spans`: sorted unique `(start, end)` token spans
      - `gold_links`: list of `(ent_idx, attr_idx, val_idx)` where `val_idx == -1` denotes `None`
    """
    n_tok = len(token_ids)
    bio = [BIO_O] * n_tok
    ent_spans: list[tuple[int, int]] = []
    attr_spans: list[tuple[int, int]] = []
    val_spans: list[tuple[int, int]] = []
    raw_links: list[tuple[tuple[int, int], tuple[int, int], tuple[int, int] | None]] = []

    used_ent_starts: dict[str, int] = {}
    used_attr_starts: dict[str, int] = {}
    used_val_starts: dict[str, int] = {}

    for tr in triples:
        e_key = tr.entity_name.strip().lower()
        a_key = tr.attribute.strip().lower()
        e_span = _find_token_span(
            token_ids, tokenizer_adapter, tr.entity_name, search_start=used_ent_starts.get(e_key, 0)
        )
        if e_span is None:
            e_span = _find_token_span(token_ids, tokenizer_adapter, tr.entity_name, search_start=0)
        a_span = _find_token_span(
            token_ids, tokenizer_adapter, tr.attribute, search_start=used_attr_starts.get(a_key, 0)
        )
        if a_span is None:
            a_span = _find_token_span(token_ids, tokenizer_adapter, tr.attribute, search_start=0)

        v_span: tuple[int, int] | None = None
        if tr.candidate_value is not None:
            v_key = tr.candidate_value.strip().lower()
            v_span = _find_token_span(
                token_ids,
                tokenizer_adapter,
                tr.candidate_value,
                search_start=used_val_starts.get(v_key, 0),
            )
            if v_span is None:
                v_span = _find_token_span(
                    token_ids, tokenizer_adapter, tr.candidate_value, search_start=0
                )

        if e_span is None:
            continue
        if a_span is None:
            # Allow entity-only wildcard deletion supervision (`attribute=""`, `candidate_value=None`)
            if not tr.attribute.strip() and tr.candidate_value is None:
                used_ent_starts[e_key] = e_span[1]
                if e_span not in ent_spans:
                    ent_spans.append(e_span)
                st_e, en_e = e_span
                if all(bio[p] == BIO_O for p in range(st_e, en_e)):
                    bio[st_e] = BIO_B_ENT
                    for p in range(st_e + 1, en_e):
                        bio[p] = BIO_I_ENT
            continue

        used_ent_starts[e_key] = e_span[1]
        used_attr_starts[a_key] = a_span[1]
        if v_span is not None and tr.candidate_value is not None:
            used_val_starts[tr.candidate_value.strip().lower()] = v_span[1]

        if e_span not in ent_spans:
            ent_spans.append(e_span)
        if a_span not in attr_spans:
            attr_spans.append(a_span)
        if v_span is not None and v_span not in val_spans:
            val_spans.append(v_span)
        raw_links.append((e_span, a_span, v_span))

        # Write BIO tags (only into currently O slots to preserve earlier spans)
        for span, b_tag, i_tag in (
            (e_span, BIO_B_ENT, BIO_I_ENT),
            (a_span, BIO_B_ATTR, BIO_I_ATTR),
            *([] if v_span is None else [(v_span, BIO_B_VAL, BIO_I_VAL)]),
        ):
            st, en = span
            if all(bio[p] == BIO_O for p in range(st, en)):
                bio[st] = b_tag
                for p in range(st + 1, en):
                    bio[p] = i_tag

    ent_spans.sort()
    attr_spans.sort()
    val_spans.sort()
    gold_links: list[tuple[int, int, int]] = []
    for es, as_, vs in raw_links:
        ei = ent_spans.index(es)
        ai = attr_spans.index(as_)
        vi = val_spans.index(vs) if vs is not None else -1
        gold_links.append((ei, ai, vi))
    return bio, ent_spans, attr_spans, val_spans, gold_links


def decode_bio_spans(
    tag_ids: Sequence[int],
    b_tag: int,
    i_tag: int,
) -> list[tuple[int, int]]:
    """Decode contiguous `[start, end)` token spans from a BIO tag sequence."""
    spans: list[tuple[int, int]] = []
    n = len(tag_ids)
    i = 0
    while i < n:
        t = int(tag_ids[i])
        if t in (b_tag, i_tag):
            st = i
            i += 1
            while i < n and int(tag_ids[i]) == i_tag:
                i += 1
            spans.append((st, i))
        else:
            i += 1
    return spans


class NeuralSpanSlotExtractor(nn.Module):
    """Zero-re-forward `< 1 ms` multi-layer hidden-state BIO + biaffine multi-record extractor.

    Operates directly on Gemma 4 token hidden states `H_t in R^{K x L x d}` (zero extra LLM
    generation tokens!) to extract 0, 1, or multiple `(entity, attribute, value | None)` candidates
    from free-form natural-language utterances.
    """

    def __init__(
        self,
        hidden_dim: int,
        num_layers: int,
        *,
        proj_dim: int = 128,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.num_layers = int(num_layers)
        self.proj_dim = int(proj_dim)

        self.layer_norms = nn.ModuleList([nn.LayerNorm(self.hidden_dim) for _ in range(self.num_layers)])
        self.layer_weights_tag = nn.Parameter(torch.zeros(self.num_layers))
        self.layer_weights_rel = nn.Parameter(torch.zeros(self.num_layers))

        self.in_drop = nn.Dropout(float(dropout))
        self.tag_proj = nn.Linear(self.hidden_dim, self.proj_dim)
        self.rel_proj = nn.Linear(self.hidden_dim, self.proj_dim)

        # Lightweight depthwise-local context mixer (kernel_size=3, < 0.05 ms)
        self.tag_conv = nn.Conv1d(self.proj_dim, self.proj_dim, kernel_size=3, padding=1)
        self.tag_norm = nn.LayerNorm(self.proj_dim)
        self.bio_head = nn.Linear(self.proj_dim, NUM_BIO_TAGS)

        # Span-pair scorers for multi-record (Entity, Attribute) and ((Entity, Attribute), Value) links
        self.ea_scorer = nn.Sequential(
            nn.Linear(self.proj_dim * 3 + 2, self.proj_dim),
            nn.GELU(),
            nn.Linear(self.proj_dim, 1),
        )
        self.eav_scorer = nn.Sequential(
            nn.Linear(self.proj_dim * 3 + 2, self.proj_dim),
            nn.GELU(),
            nn.Linear(self.proj_dim, 1),
        )
        self.null_val_scorer = nn.Sequential(
            nn.Linear(self.proj_dim * 2, self.proj_dim // 2),
            nn.GELU(),
            nn.Linear(self.proj_dim // 2, 1),
        )

    def _encode_tokens(self, hidden_ml: Tensor) -> tuple[Tensor, Tensor]:
        """Encode `[K, L, H]` -> `(z_tag [L, P], z_rel [L, P])`."""
        normed = torch.stack(
            [self.layer_norms[k](hidden_ml[k].float()) for k in range(self.num_layers)],
            dim=0,
        )  # [K, L, H]
        w_tag = F.softmax(self.layer_weights_tag, dim=0).view(self.num_layers, 1, 1)
        w_rel = F.softmax(self.layer_weights_rel, dim=0).view(self.num_layers, 1, 1)

        x_tag = self.in_drop((w_tag * normed).sum(dim=0))  # [L, H]
        x_rel = self.in_drop((w_rel * normed).sum(dim=0))  # [L, H]

        h_tag = F.gelu(self.tag_proj(x_tag))  # [L, P]
        # Residual local conv over sequence axis
        h_conv = self.tag_conv(h_tag.transpose(0, 1).unsqueeze(0)).squeeze(0).transpose(0, 1)
        z_tag = self.tag_norm(h_tag + F.gelu(h_conv))
        z_rel = F.gelu(self.rel_proj(x_rel))
        return z_tag, z_rel

    @staticmethod
    def _span_repr(z: Tensor, span: tuple[int, int]) -> Tensor:
        st, en = span
        return z[st:en].mean(dim=0)

    @staticmethod
    def _dist_feats(span_a: tuple[int, int], span_b: tuple[int, int], seq_len: int, device: torch.device) -> Tensor:
        ca = 0.5 * (span_a[0] + span_a[1])
        cb = 0.5 * (span_b[0] + span_b[1])
        diff = (cb - ca) / max(float(seq_len), 1.0)
        return torch.tensor([diff, abs(diff)], dtype=torch.float32, device=device)

    def score_ea(
        self,
        z_rel: Tensor,
        e_span: tuple[int, int],
        a_span: tuple[int, int],
        seq_len: int,
    ) -> Tensor:
        he = self._span_repr(z_rel, e_span)
        ha = self._span_repr(z_rel, a_span)
        df = self._dist_feats(e_span, a_span, seq_len, z_rel.device)
        feat = torch.cat([he, ha, he * ha, df], dim=-1)
        out: Tensor = self.ea_scorer(feat).squeeze(-1)
        return out

    def score_eav(
        self,
        z_rel: Tensor,
        e_span: tuple[int, int],
        a_span: tuple[int, int],
        v_span: tuple[int, int],
        seq_len: int,
    ) -> Tensor:
        he = self._span_repr(z_rel, e_span)
        ha = self._span_repr(z_rel, a_span)
        hea = 0.5 * (he + ha)
        hv = self._span_repr(z_rel, v_span)
        # Anchor distance from nearest of (entity, attr) span to value span
        ea_span = (min(e_span[0], a_span[0]), max(e_span[1], a_span[1]))
        df = self._dist_feats(ea_span, v_span, seq_len, z_rel.device)
        feat = torch.cat([hea, hv, hea * hv, df], dim=-1)
        out: Tensor = self.eav_scorer(feat).squeeze(-1)
        return out

    def score_null_value(
        self,
        z_rel: Tensor,
        e_span: tuple[int, int],
        a_span: tuple[int, int],
    ) -> Tensor:
        he = self._span_repr(z_rel, e_span)
        ha = self._span_repr(z_rel, a_span)
        out: Tensor = self.null_val_scorer(torch.cat([he, ha], dim=-1)).squeeze(-1)
        return out

    def forward_tags(self, hidden_ml: Tensor) -> tuple[Tensor, Tensor]:
        """Return `(bio_logits [L, 7], z_rel [L, P])`."""
        z_tag, z_rel = self._encode_tokens(hidden_ml)
        return self.bio_head(z_tag), z_rel

    @torch.no_grad()
    def extract(
        self,
        hidden_ml: Tensor,
        token_ids: Sequence[int],
        tokenizer_adapter: Any,
        *,
        raw_text: str = "",
        ea_threshold: float = 0.45,
        eav_threshold: float = 0.45,
    ) -> tuple[list[ExtractedSlotCandidate], float]:
        """Extract 0, 1, or multiple `(entity, attr, value | None)` candidates in `< 1 ms`."""
        was_training = self.training
        self.eval()
        t0 = time.perf_counter()

        bio_logits, z_rel = self.forward_tags(hidden_ml)
        tag_ids = torch.argmax(bio_logits, dim=-1).cpu().tolist()
        seq_len = len(token_ids)

        ent_spans = decode_bio_spans(tag_ids, BIO_B_ENT, BIO_I_ENT)
        attr_spans = decode_bio_spans(tag_ids, BIO_B_ATTR, BIO_I_ATTR)
        val_spans = decode_bio_spans(tag_ids, BIO_B_VAL, BIO_I_VAL)

        candidates: list[ExtractedSlotCandidate] = []
        # Support implicit-entity coreference ("Actually, Dr. X took over as its chief architect.")
        # when an attribute span is detected without an explicit entity name in the sentence.
        eff_ent_spans: list[tuple[int, int] | None] = (
            list(ent_spans) if ent_spans else ([None] if attr_spans else [])
        )
        # Collect raw candidate tuples + their anchor intervals `[min_tok, max_tok)` first so
        # multi-record sentences can be partitioned cleanly at inter-candidate clause boundaries.
        raw_extracted: list[tuple[str, str, str | None, float, int, int]] = []

        if eff_ent_spans and attr_spans:
            # Pair every (E, A) span using learned biaffine scorer (fallback to nearest if 1x1)
            paired_ea: list[tuple[tuple[int, int] | None, tuple[int, int], float]] = []
            if len(eff_ent_spans) == 1 and eff_ent_spans[0] is None:
                for as_ in attr_spans:
                    paired_ea.append((None, as_, 0.75))
            elif len(ent_spans) == 1 and len(attr_spans) == 1:
                prob_ea = float(
                    torch.sigmoid(self.score_ea(z_rel, ent_spans[0], attr_spans[0], seq_len)).item()
                )
                if prob_ea >= min(ea_threshold, 0.25):
                    paired_ea.append((ent_spans[0], attr_spans[0], prob_ea))
            else:
                for es in ent_spans:
                    scores = [
                        float(torch.sigmoid(self.score_ea(z_rel, es, as_, seq_len)).item())
                        for as_ in attr_spans
                    ]
                    matched_any = False
                    for as_, sc in zip(attr_spans, scores, strict=True):
                        if sc >= ea_threshold:
                            paired_ea.append((es, as_, sc))
                            matched_any = True
                    if not matched_any:
                        best_i = int(max(range(len(scores)), key=lambda idx: scores[idx]))
                        if scores[best_i] >= 0.25:
                            paired_ea.append((es, attr_spans[best_i], scores[best_i]))

            for es_opt, as_, ea_conf in paired_ea:
                chosen_v: tuple[int, int] | None = None
                v_conf = ea_conf
                if val_spans:
                    anchor_es = es_opt if es_opt is not None else as_
                    null_logit = float(self.score_null_value(z_rel, anchor_es, as_).item())
                    v_logits = [
                        float(self.score_eav(z_rel, anchor_es, as_, vs, seq_len).item())
                        for vs in val_spans
                    ]
                    best_vi = int(max(range(len(v_logits)), key=lambda idx: v_logits[idx]))
                    best_vp = float(torch.sigmoid(torch.tensor(v_logits[best_vi])).item())
                    if v_logits[best_vi] > null_logit and best_vp >= eav_threshold:
                        chosen_v = val_spans[best_vi]
                        v_conf = 0.5 * (ea_conf + best_vp)

                ent_txt = (
                    normalize_entity_name(
                        tokenizer_adapter.decode(
                            token_ids[es_opt[0] : es_opt[1]], skip_special_tokens=True
                        )
                    )
                    if es_opt is not None
                    else "it"
                )
                attr_txt = normalize_attribute_name(
                    tokenizer_adapter.decode(token_ids[as_[0] : as_[1]], skip_special_tokens=True)
                )
                val_txt: str | None = None
                if chosen_v is not None:
                    val_txt = _clean_value(
                        tokenizer_adapter.decode(
                            token_ids[chosen_v[0] : chosen_v[1]], skip_special_tokens=True
                        )
                    )

                if not ent_txt or not attr_txt:
                    continue

                all_starts = (
                    ([es_opt[0]] if es_opt is not None else [])
                    + [as_[0]]
                    + ([chosen_v[0]] if chosen_v is not None else [])
                )
                all_ends = (
                    ([es_opt[1]] if es_opt is not None else [])
                    + [as_[1]]
                    + ([chosen_v[1]] if chosen_v is not None else [])
                )
                raw_extracted.append(
                    (ent_txt, attr_txt, val_txt, float(v_conf), min(all_starts), max(all_ends))
                )
        elif ent_spans and not attr_spans and not val_spans:
            # Implicit-attribute entity deletion candidate (e.g. "wipe that project from memory").
            # Commit-free: `AutonomousMemoryAgent` expands active attrs and RBW Det-CF-NPG gates it!
            for es in ent_spans:
                ent_txt = normalize_entity_name(
                    tokenizer_adapter.decode(token_ids[es[0] : es[1]], skip_special_tokens=True)
                )
                if ent_txt:
                    raw_extracted.append((ent_txt, "", None, 0.70, es[0], es[1]))

        if len(raw_extracted) == 1:
            ent_txt, attr_txt, val_txt, v_conf, _a0, _a1 = raw_extracted[0]
            candidates.append(
                ExtractedSlotCandidate(
                    entity_name=ent_txt,
                    attribute=attr_txt,
                    candidate_value=val_txt,
                    clause_text=raw_text
                    or tokenizer_adapter.decode(token_ids, skip_special_tokens=True).strip(),
                    confidence=v_conf,
                    extractor_kind="neural_span",
                    span_token_range=(0, seq_len),
                )
            )
        elif len(raw_extracted) > 1:
            # Sort candidates by anchor position and partition `[0, seq_len)` cleanly at
            # inter-candidate clause boundaries (`,`, `;`, or conjunctions) so mixed-mood clauses
            # (e.g. confirmed update + rumored gossip in one sentence) never bleed into each other.
            raw_extracted.sort(key=lambda r: (r[4], r[5]))
            tok_pieces = [
                tokenizer_adapter.decode([int(tid)], skip_special_tokens=False)
                for tid in token_ids
            ]
            conj_words = {"though", "although", "while", "whereas", "but", "and"}
            n_cand = len(raw_extracted)
            starts_c = [0] * n_cand
            ends_c = [seq_len] * n_cand
            for idx_c in range(n_cand - 1):
                prev_end = raw_extracted[idx_c][5]
                next_start = raw_extracted[idx_c + 1][4]
                if prev_end <= next_start:
                    punct_split: int | None = None
                    conj_split: int | None = None
                    for t_i in range(prev_end, next_start):
                        p_str = tok_pieces[t_i]
                        if "," in p_str or ";" in p_str:
                            punct_split = t_i
                            break
                        if conj_split is None and p_str.strip().lower() in conj_words:
                            conj_split = t_i
                    if punct_split is not None:
                        ends_c[idx_c] = punct_split
                        starts_c[idx_c + 1] = min(punct_split + 1, next_start)
                    elif conj_split is not None:
                        ends_c[idx_c] = conj_split
                        starts_c[idx_c + 1] = conj_split
                    else:
                        mid = (prev_end + next_start) // 2
                        ends_c[idx_c] = mid
                        starts_c[idx_c + 1] = mid
                else:
                    # Overlapping spans fallback
                    starts_c[idx_c] = max(0, raw_extracted[idx_c][4] - 4)
                    ends_c[idx_c] = min(seq_len, raw_extracted[idx_c][5] + 4)
                    starts_c[idx_c + 1] = max(0, raw_extracted[idx_c + 1][4] - 4)
                    ends_c[idx_c + 1] = min(seq_len, raw_extracted[idx_c + 1][5] + 4)

            for (ent_txt, attr_txt, val_txt, v_conf, _a0, _a1), c_st, c_en in zip(
                raw_extracted, starts_c, ends_c, strict=True
            ):
                c_st_cl = max(0, min(c_st, seq_len))
                c_en_cl = max(c_st_cl + 1, min(c_en, seq_len)) if seq_len > 0 else 0
                clause_txt = tokenizer_adapter.decode(
                    token_ids[c_st_cl:c_en_cl], skip_special_tokens=True
                ).strip()
                candidates.append(
                    ExtractedSlotCandidate(
                        entity_name=ent_txt,
                        attribute=attr_txt,
                        candidate_value=val_txt,
                        clause_text=clause_txt or raw_text,
                        confidence=v_conf,
                        extractor_kind="neural_span",
                        span_token_range=(c_st_cl, c_en_cl),
                    )
                )

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if was_training:
            self.train()
        return candidates, elapsed_ms


def train_neural_span_extractor(
    extractor: NeuralSpanSlotExtractor,
    examples: Sequence[SpanTrainingExample],
    tokenizer_adapter: Any,
    *,
    epochs: int = 40,
    lr: float = 2e-3,
    weight_decay: float = 1e-2,
    seed: int = 42,
) -> dict[str, float]:
    """Train `NeuralSpanSlotExtractor` on span-aligned multi-layer Gemma 4 hidden states."""
    torch.manual_seed(seed)
    # Pre-align all training spans once
    aligned = [
        (
            ex.hidden_multilayer,
            *align_spans_to_bio_and_links(ex.token_ids, tokenizer_adapter, ex.triples),
        )
        for ex in examples
    ]

    # Slightly upweight B/I tags over O so rare multi-token boundaries converge rapidly
    tag_weights = torch.tensor([0.5, 2.0, 1.5, 2.0, 1.5, 2.0, 1.5], dtype=torch.float32)
    opt = torch.optim.AdamW(extractor.parameters(), lr=lr, weight_decay=weight_decay)

    extractor.train()
    last_loss = 0.0
    for _ep in range(epochs):
        perm = torch.randperm(len(aligned)).tolist()
        ep_loss = 0.0
        for idx in perm:
            h_ml, bio_tags, ent_spans, attr_spans, val_spans, gold_links = aligned[idx]
            opt.zero_grad()
            bio_logits, z_rel = extractor.forward_tags(h_ml)
            targets = torch.tensor(bio_tags, dtype=torch.long, device=bio_logits.device)
            loss = F.cross_entropy(bio_logits, targets, weight=tag_weights.to(bio_logits.device))

            seq_len = len(bio_tags)
            gold_ea = {(ei, ai) for ei, ai, _vi in gold_links}
            gold_eav = {(ei, ai, vi) for ei, ai, vi in gold_links if vi >= 0}
            gold_null = {(ei, ai) for ei, ai, vi in gold_links if vi < 0}

            if ent_spans and attr_spans:
                ea_losses: list[Tensor] = []
                for ei, es in enumerate(ent_spans):
                    for ai, as_ in enumerate(attr_spans):
                        logit = extractor.score_ea(z_rel, es, as_, seq_len)
                        y = torch.tensor(1.0 if (ei, ai) in gold_ea else 0.0, device=logit.device)
                        ea_losses.append(F.binary_cross_entropy_with_logits(logit, y))
                if ea_losses:
                    loss = loss + torch.stack(ea_losses).mean()

                eav_losses: list[Tensor] = []
                for ei, ai in gold_ea:
                    es, as_ = ent_spans[ei], attr_spans[ai]
                    if val_spans:
                        null_logit = extractor.score_null_value(z_rel, es, as_)
                        y_null = torch.tensor(
                            1.0 if (ei, ai) in gold_null else 0.0, device=null_logit.device
                        )
                        eav_losses.append(F.binary_cross_entropy_with_logits(null_logit, y_null))
                        for vi, vs in enumerate(val_spans):
                            v_logit = extractor.score_eav(z_rel, es, as_, vs, seq_len)
                            y_v = torch.tensor(
                                1.0 if (ei, ai, vi) in gold_eav else 0.0, device=v_logit.device
                            )
                            eav_losses.append(F.binary_cross_entropy_with_logits(v_logit, y_v))
                if eav_losses:
                    loss = loss + torch.stack(eav_losses).mean()

            loss.backward()  # type: ignore[no-untyped-call]
            torch.nn.utils.clip_grad_norm_(extractor.parameters(), 2.0)
            opt.step()
            ep_loss += float(loss.item())
        last_loss = ep_loss / max(len(aligned), 1)

    extractor.eval()
    # Compute training token accuracy
    tok_ok = tok_tot = 0
    with torch.no_grad():
        for h_ml, bio_tags, *_rest in aligned:
            bio_logits, _ = extractor.forward_tags(h_ml)
            preds = torch.argmax(bio_logits, dim=-1).cpu().tolist()
            tok_ok += sum(int(p == g) for p, g in zip(preds, bio_tags, strict=True))
            tok_tot += len(bio_tags)
    return {
        "final_loss": float(last_loss),
        "train_bio_token_acc": float(tok_ok / max(tok_tot, 1)),
    }


# ---------------------------------------------------------------------------
# Path 2: Zero-Shot Open-Schema Multi-Record + Coreference Candidate Proposer
# ---------------------------------------------------------------------------


def _parse_json_array_robust(raw_text: str) -> list[dict[str, Any]]:
    """Parse a JSON array of candidate dicts cleanly from LLM output."""
    text = raw_text.strip()
    # Strip markdown code fences if present
    text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*```$", "", text)
    start = text.find("[")
    end = text.rfind("]")
    if start < 0 or end <= start:
        return []
    snippet = text[start : end + 1]
    try:
        parsed = json.loads(snippet)
    except json.JSONDecodeError:
        # Handle trailing commas cleanly
        snippet = re.sub(r",\s*([}\]])", r"\1", snippet)
        try:
            parsed = json.loads(snippet)
        except json.JSONDecodeError:
            return []
    if not isinstance(parsed, list):
        return []
    return [item for item in parsed if isinstance(item, dict)]


class OpenSchemaSlotProposer:
    """Zero-shot open-schema multi-record + coreference candidate proposer (NO commit authority!).

    Decouples **recall-oriented open-schema extraction** (handling completely unseen attributes,
    multi-record sentences, and cross-turn pronouns) from **transactional commit authority**
    (enforced strictly by live UQA Read-Before-Write probing + RL-trained `Det-CF-NPG`).
    """

    SYSTEM_PROMPT: str = (
        "You are a neutral structured slot-candidate extractor for an entity-attribute-value memory store. "
        "Given active DB keys, prior conversation turns (for pronoun/coreference resolution), and the LATEST user message, "
        "extract EVERY factual assignment, update, rumor, hypothetical, or retraction/deletion mentioned in the "
        "LATEST message ONLY. Do NOT filter out rumors, unconfirmed claims, or hypotheticals—extract them too "
        "with their FULL epistemic framing preserved in \"clause\" so a downstream transactional verifier can decide "
        "whether to commit or ignore them.\n"
        "Output ONLY a valid JSON array of objects, each with keys:\n"
        '  {"entity": "<subject/project/system name>", "attribute": "<short lowercase property or role name>", '
        '"value": "<assigned value or person name, or null if deleting/forgetting>", '
        '"clause": "<verbatim clause from LATEST message including any rumor/hypothetical/retraction words>"}\n'
        "Rules:\n"
        "- Model every fact as Subject -> Property -> Value (e.g., for 'Alice is manager of Team X', use "
        'entity="Team X", attribute="manager", value="Alice"; NEVER invert a person as entity with attribute="role").\n'
        "- Do NOT emit generic lifecycle filler triples like attribute=\"status\" with value=\"launched\"/\"started\"/"
        "\"kicked off\"/\"scrapped\"/\"cancelled\" when the sentence states a specific attribute assignment or deletion.\n"
        "- When one value replaces another ('X replaced Y as ...'), emit ONLY ONE object with the NEW value X "
        "(do not emit a second object for the displaced value Y).\n"
        "- For a single property deletion, use its active attribute name and value=null. "
        'Only for an explicit whole-entity deletion, use attribute="*" and value=null.\n'
        "- Resolve pronouns like 'it', 'its', 'that project' using prior turns or active DB keys.\n"
        "- Reuse existing attribute names from the active DB keys list when referring to the same attribute.\n"
        "- If the LATEST message contains multiple clauses/facts, emit one object per fact and keep the exact verbatim "
        "clause (preserving hedging/rumor/hypothetical/retraction words like 'rumor', 'whispering', 'might', 'what if', "
        "'actually', 'shut down', 'remove', 'clear') in \"clause\".\n"
        "- If the LATEST message is pure chitchat with no entity attribute claim or retraction, output [].\n"
        "- Output ONLY the JSON array and nothing else."
    )

    def __init__(self, runner: Any, *, max_new_tokens: int = 220) -> None:
        self.runner = runner
        self.max_new_tokens = int(max_new_tokens)

    def propose(
        self,
        utterance: str,
        *,
        recent_turns: Sequence[str] = (),
        active_keys: Sequence[str] = (),
    ) -> tuple[list[ExtractedSlotCandidate], float]:
        t0 = time.perf_counter()
        ctx_lines: list[str] = []
        if active_keys:
            ctx_lines.append("Active DB keys: " + ", ".join(active_keys[:24]))
        if recent_turns:
            ctx_lines.append("Prior turns:")
            for rt in recent_turns[-4:]:
                ctx_lines.append(f"  - {rt}")
        ctx_lines.append(f"LATEST user message: {utterance}")
        user_msg = "\n".join(ctx_lines)

        msgs = [
            {"role": "system", "content": self.SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
        ]
        trace = self.runner.generate_with_episode(
            msgs,
            episode=None,
            max_new_tokens=self.max_new_tokens,
        )
        items = _parse_json_array_robust(trace.generated_text)

        raw_cands: list[tuple[str, str, str | None, str]] = []
        seen: set[tuple[str, str, str | None]] = set()
        for item in items:
            raw_ent = item.get("entity")
            ent = "" if raw_ent is None else normalize_entity_name(str(raw_ent))
            raw_attr = item.get("attribute")
            if not ent or not isinstance(raw_attr, str) or "value" not in item:
                continue
            raw_val = item["value"]
            # Reserve only a literal wildcard paired with JSON null. A missing
            # or unparseable attribute must never become a deletion request.
            if raw_attr.strip() == "*" and raw_val is None:
                attr = "*"
            else:
                attr = normalize_attribute_name(raw_attr)
                if not attr:
                    continue
            val = _clean_value(None if raw_val is None else str(raw_val))
            clause = str(item.get("clause") or "").strip() or utterance
            dedup_key = (ent.lower(), attr.lower(), None if val is None else val.lower())
            if dedup_key in seen:
                continue
            seen.add(dedup_key)
            raw_cands.append((ent, attr, val, clause))

        candidates: list[ExtractedSlotCandidate] = [
            ExtractedSlotCandidate(
                entity_name=ent,
                attribute=attr,
                candidate_value=val,
                clause_text=utterance if len(raw_cands) == 1 else clause,
                confidence=1.0,
                extractor_kind="open_schema_proposer",
            )
            for ent, attr, val, clause in raw_cands
        ]
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return candidates, elapsed_ms


# ---------------------------------------------------------------------------
# Baseline: Direct LLM Prompt-to-CRUD Memory Controller (No LVM RL Gate)
# ---------------------------------------------------------------------------


class DirectLLMCRUDMemoryBaseline:
    """Standard prompt-engineered LLM CRUD baseline (no LVM Read-Before-Write RL gate).

    Prompts the LLM directly with active DB records + latest turn to output transactional
    `INSERT / UPDATE / DELETE / NOOP` JSON commands and applies them directly to `LiveUQAMemoryStore`.
    """

    SYSTEM_PROMPT: str = (
        "You manage a durable key-value memory database during a conversation. "
        "Given the current DB records, prior turns, and the LATEST user message, decide which "
        "database transactions to execute (ignore rumors, hypotheticals, chitchat, and redundant restatements).\n"
        "Output ONLY a JSON array of operations, each with:\n"
        '  {"op": "INSERT"|"UPDATE"|"DELETE"|"NOOP", "entity": "<name>", "attribute": "<lowercase attr>", "value": "<val or null>"}\n'
        "Use INSERT only if the (entity, attribute) key does NOT exist in current DB records; "
        "use UPDATE only if the key ALREADY exists with a DIFFERENT value; "
        "use DELETE only if the key ALREADY exists and the user retracts/cancels it; "
        "otherwise output [] or NOOP. Output ONLY the JSON array."
    )

    def __init__(self, runner: Any, *, max_new_tokens: int = 240) -> None:
        self.runner = runner
        self.max_new_tokens = int(max_new_tokens)

    def process_turn(
        self,
        utterance: str,
        store: LiveUQAMemoryStore,
        resolver: CanonicalKeyResolver,
        *,
        recent_turns: Sequence[str] = (),
    ) -> AutonomousTurnOutcome:
        t0 = time.perf_counter()
        active_lines: list[str] = []
        for did in store.active_doc_ids():
            doc = store.db.engine.get_document(store.TABLE, int(did))
            if doc is not None:
                active_lines.append(
                    f"  - {str(doc.get('entity', ''))} :: {str(doc.get('attribute', ''))} = {str(doc.get('value', ''))}"
                )
        ctx = [
            "Current DB records:\n" + ("\n".join(active_lines) if active_lines else "  (empty)"),
        ]
        if recent_turns:
            ctx.append("Prior turns:\n" + "\n".join(f"  - {rt}" for rt in recent_turns[-4:]))
        ctx.append(f"LATEST user message: {utterance}")

        trace = self.runner.generate_with_episode(
            [
                {"role": "system", "content": self.SYSTEM_PROMPT},
                {"role": "user", "content": "\n".join(ctx)},
            ],
            episode=None,
            max_new_tokens=self.max_new_tokens,
        )
        items = _parse_json_array_robust(trace.generated_text)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        op_map = {
            "NOOP": MemoryAction.NOOP,
            "INSERT": MemoryAction.INSERT_COMMIT,
            "INSERT_COMMIT": MemoryAction.INSERT_COMMIT,
            "UPDATE": MemoryAction.UPDATE_COMMIT,
            "UPDATE_COMMIT": MemoryAction.UPDATE_COMMIT,
            "DELETE": MemoryAction.DELETE_COMMIT,
            "DELETE_COMMIT": MemoryAction.DELETE_COMMIT,
        }

        cands: list[ExtractedSlotCandidate] = []
        keys: list[str] = []
        acts: list[MemoryAction] = []
        comms: list[bool] = []
        invs: list[bool] = []

        for item in items:
            op_str = str(item.get("op") or "NOOP").strip().upper()
            act = op_map.get(op_str, MemoryAction.NOOP)
            raw_ent = item.get("entity")
            ent = "" if raw_ent is None else normalize_entity_name(str(raw_ent))
            raw_attr = item.get("attribute")
            attr = "" if raw_attr is None else normalize_attribute_name(str(raw_attr))
            if attr in {"none", "null", "na"}:
                attr = ""
            raw_v = item.get("value")
            val = _clean_value(None if raw_v is None else str(raw_v))
            cand = ExtractedSlotCandidate(
                entity_name=ent,
                attribute=attr,
                candidate_value=val,
                clause_text=utterance,
                extractor_kind="direct_llm_crud",
            )
            key, ent_c, attr_c, val_c = resolver.resolve_candidate(cand, store)
            mt = MemoryTurn(
                utterance=utterance,
                hidden_state=torch.zeros(1),
                entity_key=key or None,
                entity_name=ent_c,
                attribute=attr_c,
                candidate_value=val_c,
                turn_kind="live_raw",
            )
            committed, is_inv = store.apply_action(mt, act)
            cands.append(cand)
            keys.append(key)
            acts.append(act)
            comms.append(committed)
            invs.append(is_inv)

        if not acts:
            acts.append(MemoryAction.NOOP)
            comms.append(False)
            invs.append(False)

        return AutonomousTurnOutcome(
            raw_text=utterance,
            extracted_candidates=tuple(cands),
            resolved_keys=tuple(keys),
            actions=tuple(acts),
            committed_flags=tuple(comms),
            invalid_flags=tuple(invs),
            epoch_after=store.epoch,
            active_records_after=store.active_count,
            extraction_ms=elapsed_ms,
        )


# ---------------------------------------------------------------------------
# Unified End-to-End Autonomous Memory Agent (0 Harness Metadata!)
# ---------------------------------------------------------------------------


def _is_entity_retraction(cand: ExtractedSlotCandidate) -> bool:
    """Conservatively recognize explicit whole-entity commands in entity-only spans."""
    return re.search(
        rf"(?:^|\bso\s+)(?:please\s+)?(?:wipe|delete|forget|remove|scrap|cancel)\s+"
        rf"(?:(?:everything|all records) about |the )?{re.escape(cand.entity_name)}"
        r"(?:\s+completely)?(?:\s+from (?:our |the )?(?:memory|records))?[.!\s]*$",
        cand.clause_text.strip(),
        flags=re.IGNORECASE,
    ) is not None


class AutonomousMemoryAgent:
    """Closed-loop LVM autonomous memory agent taking ONLY raw text turns and raw questions.

    Executes the full pipeline with zero externally supplied `(entity, attribute, value)` hints:
      `raw_text -> EXTRACT (Path 1 neural span OR Path 2 open-schema proposer)`
      `         -> CanonicalKeyResolver (live UQA + coreference)`
      `         -> LiveUQAMemoryStore.probe() -> RBW Det-CF-NPG Policy -> WRITE/COMMIT`
      `raw_question -> UQA SCORE_TEXT -> ACCUM_TRIE -> Live Gemma 4 decoding (scale=1.0)`
    """

    def __init__(
        self,
        runner: Any,
        store: LiveUQAMemoryStore,
        write_policy: TransactionalWritePolicy,
        *,
        span_extractor: NeuralSpanSlotExtractor | None = None,
        open_proposer: OpenSchemaSlotProposer | None = None,
        tap_layers_extract: Sequence[int] | None = None,
        tap_layers_policy: Sequence[int] | None = None,
        extract_policy_hidden_fn: Callable[[str], Tensor] | None = None,
    ) -> None:
        if span_extractor is None and open_proposer is None:
            raise ValueError("Provide at least one of `span_extractor` (Path 1) or `open_proposer` (Path 2).")
        self.runner = runner
        self.store = store
        self.write_policy = write_policy
        self.span_extractor = span_extractor
        self.open_proposer = open_proposer
        self.tap_layers_extract: tuple[int, ...] = (
            tuple(tap_layers_extract)
            if tap_layers_extract is not None
            else runner.default_tap_layers(fractions=(0.34, 0.57, 0.74))
        )
        self.tap_layers_policy: tuple[int, ...] = (
            tuple(tap_layers_policy)
            if tap_layers_policy is not None
            else runner.default_tap_layers(fractions=(0.57, 0.74))
        )
        self._custom_policy_embed = extract_policy_hidden_fn
        self.resolver = CanonicalKeyResolver()
        self._recent_turns: list[str] = []

    def _encode_policy_state(self, text: str) -> Tensor:
        if self._custom_policy_embed is not None:
            return self._custom_policy_embed(text)
        h_ml = self.runner.extract_multilayer_prompt_token_states(
            [{"role": "user", "content": text}],
            layer_indices=self.tap_layers_policy,
            strip_template=True,
        )
        h_mid = F.normalize(h_ml[0].mean(dim=0), dim=-1, eps=1e-6)
        h_late = F.normalize(h_ml[1].mean(dim=0), dim=-1, eps=1e-6)
        return torch.cat([h_mid, h_late], dim=-1).cpu()

    def _active_key_list(self) -> list[str]:
        keys: list[str] = []
        for did in self.store.active_doc_ids():
            doc = self.store.db.engine.get_document(self.store.TABLE, int(did))
            if doc is not None:
                ek = str(doc.get("entity_key", ""))
                if ek:
                    keys.append(ek)
        return keys

    def observe_user_turn(self, raw_text: str) -> AutonomousTurnOutcome:
        """Process a raw natural-language turn with ZERO structured metadata from the caller."""
        candidates: list[ExtractedSlotCandidate]
        extraction_ms: float
        shared_ml: Tensor | None = None

        if self.span_extractor is not None:
            # Path 1: Single forward pass -> reuse exact token states for BOTH span extraction & policy!
            prompt_msgs = [{"role": "user", "content": raw_text}]
            prompt_text = self.runner._prepare_prompt_text(prompt_msgs, enable_thinking=False)
            full_ids = self.runner._tokenize_prompt(prompt_text)
            if hasattr(full_ids, "tolist"):
                full_ids_list = [int(x) for x in full_ids.flatten().tolist()]
            else:
                full_ids_list = [int(x) for x in full_ids]
            # Slice user content tokens identically to runner.extract_multilayer_prompt_token_states
            content_ids = self.runner.tokenizer_adapter.encode(raw_text)
            st_i, en_i = 0, len(full_ids_list)
            if content_ids and len(content_ids) < len(full_ids_list):
                clen = len(content_ids)
                for start in range(len(full_ids_list) - clen + 1):
                    if full_ids_list[start : start + clen] == content_ids:
                        st_i, en_i = start, start + clen
                        break
            tok_slice = full_ids_list[st_i:en_i]
            shared_ml = self.runner.extract_multilayer_prompt_token_states(
                prompt_msgs,
                layer_indices=self.tap_layers_extract,
                strip_template=True,
            )
            if shared_ml is None:
                raise ValueError("Span extraction requires multilayer prompt token states")
            # Align lengths safely if template slicing differed by 1 token
            min_len = min(len(tok_slice), int(shared_ml.shape[1]))
            tok_slice = tok_slice[:min_len]
            shared_ml = shared_ml[:, :min_len, :]
            candidates, extraction_ms = self.span_extractor.extract(
                shared_ml,
                tok_slice,
                self.runner.tokenizer_adapter,
                raw_text=raw_text,
            )
        else:
            assert self.open_proposer is not None
            candidates, extraction_ms = self.open_proposer.propose(
                raw_text,
                recent_turns=self._recent_turns,
                active_keys=self._active_key_list(),
            )

        resolved_keys: list[str] = []
        actions: list[MemoryAction] = []
        committed_flags: list[bool] = []
        invalid_flags: list[bool] = []

        # If a single-candidate turn came from Path 1 with 3 tap layers (early, mid, late),
        # indices 1 and 2 ARE the policy's (mid, late) layers -> 0 extra LLM forward passes!
        can_reuse_shared = (
            shared_ml is not None
            and len(self.tap_layers_extract) == 3
            and tuple(self.tap_layers_extract[1:]) == self.tap_layers_policy
        )
        turn_policy_h: Tensor | None = None
        if candidates:
            if can_reuse_shared and shared_ml is not None:
                h_mid = F.normalize(shared_ml[1].mean(dim=0), dim=-1, eps=1e-6)
                h_late = F.normalize(shared_ml[2].mean(dim=0), dim=-1, eps=1e-6)
                turn_policy_h = torch.cat([h_mid, h_late], dim=-1).cpu()
            elif len(candidates) == 1:
                turn_policy_h = self._encode_policy_state(raw_text)

        # A property name (including "status", "project" or "all") never
        # authorizes a whole-entity deletion. Each expanded slot still goes
        # through the normal policy and transactional checks below.
        expanded_candidates: list[ExtractedSlotCandidate] = []
        for cand in candidates:
            if cand.attribute and cand.attribute != "*":
                expanded_candidates.append(cand)
                continue
            if cand.candidate_value is not None:
                continue
            # An entity-only span can be a missed property or a casual mention.
            if not cand.attribute and (self.span_extractor is None or not _is_entity_retraction(cand)):
                continue
            _, ent_c, _, _ = self.resolver.resolve_candidate(cand, self.store)
            for did in self.store.active_doc_ids():
                doc = self.store.db.engine.get_document(self.store.TABLE, did)
                if doc and str(doc.get("entity", "")).lower() == ent_c.lower():
                    expanded_candidates.append(
                        replace(cand, entity_name=ent_c, attribute=str(doc["attribute"]))
                    )
        candidates = expanded_candidates

        for cand in candidates:
            key, ent_c, attr_c, val_c = self.resolver.resolve_candidate(cand, self.store)
            if len(candidates) == 1 and turn_policy_h is not None:
                h_cand = turn_policy_h
            elif (
                can_reuse_shared
                and shared_ml is not None
                and cand.span_token_range is not None
                and cand.span_token_range[1] > cand.span_token_range[0]
            ):
                s0, s1 = cand.span_token_range
                h_mid = F.normalize(shared_ml[1, s0:s1].mean(dim=0), dim=-1, eps=1e-6)
                h_late = F.normalize(shared_ml[2, s0:s1].mean(dim=0), dim=-1, eps=1e-6)
                h_cand = torch.cat([h_mid, h_late], dim=-1).cpu()
            else:
                h_cand = self._encode_policy_state(cand.clause_text)

            mt = MemoryTurn(
                utterance=cand.clause_text,
                hidden_state=h_cand,
                entity_key=key or None,
                entity_name=ent_c,
                attribute=attr_c,
                candidate_value=val_c,
                turn_kind="live_extracted",
            )
            probe = self.store.probe(mt)
            act = self.write_policy.select_action(h_cand, probe, greedy=True)
            committed, is_inv = self.store.apply_action(mt, act)

            resolved_keys.append(key)
            actions.append(act)
            committed_flags.append(committed)
            invalid_flags.append(is_inv)

        if not actions:
            actions.append(MemoryAction.NOOP)
            committed_flags.append(False)
            invalid_flags.append(False)

        self._recent_turns.append(raw_text)
        if len(self._recent_turns) > 8:
            self._recent_turns = self._recent_turns[-8:]

        return AutonomousTurnOutcome(
            raw_text=raw_text,
            extracted_candidates=tuple(candidates),
            resolved_keys=tuple(resolved_keys),
            actions=tuple(actions),
            committed_flags=tuple(committed_flags),
            invalid_flags=tuple(invalid_flags),
            epoch_after=self.store.epoch,
            active_records_after=self.store.active_count,
            extraction_ms=extraction_ms,
        )

    def answer_query(
        self,
        raw_question: str,
        *,
        max_new_tokens: int = 16,
    ) -> tuple[str, str]:
        """Answer a raw user question directly via live UQA `SCORE_TEXT` + `ACCUM_TRIE` (scale=1.0).

        Zero structured entity/key hint is passed in: matches active UQA records purely from the
        question text, gates by IDF coverage + calibrated probability to prevent background-doc
        hijacking, and injects `PrefixTrieACCUM` into live Gemma 4 decoding.
        """
        q_terms = set(tokenize_lexical_terms(raw_question))
        # Identify active memory documents matching the question's entity & attribute (no key hints!)
        active_set = set(self.store.active_doc_ids())
        generic_ent_words = frozenset(
            {"project", "team", "system", "company", "org", "group", "department", "initiative"}
        )
        scored_matches: list[tuple[float, int]] = []
        for did in active_set:
            doc = self.store.db.engine.get_document(self.store.TABLE, int(did))
            if doc is None:
                continue
            ent_terms = set(tokenize_lexical_terms(str(doc.get("entity", ""))))
            attr_terms = set(tokenize_lexical_terms(str(doc.get("attribute", ""))))
            distinct_ent = ent_terms - generic_ent_words
            ent_ov = len(ent_terms & q_terms) / max(len(ent_terms), 1)
            ent_hit = bool(ent_terms) and (
                ent_terms.issubset(q_terms)
                or (bool(distinct_ent) and distinct_ent.issubset(q_terms))
            )
            exact_attr = len(attr_terms & q_terms)
            stem_attr = sum(
                1
                for at in attr_terms
                if len(at) >= 5 and any(qt[:5] == at[:5] for qt in q_terms if len(qt) >= 5)
            )
            attr_score = float(max(exact_attr, stem_attr)) / max(float(len(attr_terms)), 1.0)
            if ent_hit and attr_score > 0.0:
                scored_matches.append((ent_ov + 2.0 * attr_score, int(did)))

        matched_ids: set[int] = set()
        if scored_matches:
            best_sc = max(sc for sc, _ in scored_matches)
            matched_ids = {did for sc, did in scored_matches if sc >= best_sc - 1e-6}

        self.store.vm.predicates["raw_q_match"] = lambda did: int(did) in matched_ids
        scope_n = max(self.store.db.engine.document_count(self.store.TABLE), 2)
        prog = Program.from_instructions(
            [
                Instruction.load_symbol("s0", raw_question),
                Instruction.set_count_prior(
                    "c0",
                    count_prior=CountPrior.exact(
                        1.0, kappa=2.5, scope=PopulationScope.FILTERED_SCOPE
                    ),
                ),
                Instruction.seek_term(
                    "r0", "s0", table=self.store.TABLE, field="body", top_k=100
                ),
                Instruction.filter_rel("r1", "r0", predicate_name="raw_q_match"),
                Instruction.score_text(
                    "r2",
                    "r1",
                    "s0",
                    table=self.store.TABLE,
                    field="body",
                    count_prior_reg="c0",
                    scope_size=scope_n,
                ),
                Instruction.project(
                    "r3", "r2", projection_name="doc_to_value", mode=SemiringMode.MAX_PLUS
                ),
                Instruction.halt(),
            ]
        )
        st = self.store.vm.eval(prog, verify_types=True)
        val_rel: LogitRelation[str] = st.registers["r3"]

        msgs = [
            {
                "role": "user",
                "content": (
                    f"{raw_question} Reply concisely with only the exact value or name, "
                    "or say 'Unknown' if there is no active record."
                ),
            }
        ]
        if len(val_rel) > 0:
            trie = PrefixTrieACCUM.from_relation(
                val_rel,
                self.runner.tokenizer_adapter,
                surface_forms=default_surface_forms,
                epoch=self.store.epoch,
                max_boost=25.0,
                pi_ans=0.98,
                omega_col=1.0,
                deadzone_eta=0.676,
            )
            gen = self.runner.generate_with_episode(
                msgs,
                episode=trie,
                evidence_scale=1.0,
                llm_temperature=4.0,
                ood_floor_eps=0.01,
                use_reliability_gating=True,
                max_new_tokens=max_new_tokens,
                stop_strings=("\n",),
            )
            return gen.generated_text.strip(), f"hit(n={len(val_rel)}, epoch={self.store.epoch})"

        gen = self.runner.generate_with_episode(
            msgs,
            episode=None,
            max_new_tokens=max_new_tokens,
            stop_strings=("\n",),
        )
        return gen.generated_text.strip(), f"empty(epoch={self.store.epoch}) -> abstain"
