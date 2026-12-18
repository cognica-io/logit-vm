#
# Logit Virtual Machine
#
# Copyright (c) 2023-2026 Cognica, Inc.
#

"""HuggingFace Transformers & Gemma 4 integration for Logit Virtual Machines (§4.3, §6, §11.1).

Provides:
- `HFTokenizerAdapter`: production `TokenizerProtocol` wrapper for Gemma 4's 262K SentencePiece/BPE
  tokenizer (`AutoProcessor` / `AutoTokenizer`), with SentencePiece whitespace-variant helpers.
- `HiddenStateSlotTrigger` & `HiddenStateProgramCompiler`: lightweight PyTorch probes operating on
  real Transformer last-layer hidden states `h_t` (not synthetic one-hots).
- `PrefixTrieLogitsProcessor`: O(|out(u)|) sparse logit fusion processor compatible with
  262K-vocabulary GPU/MPS/CPU decoding.
- `HFLVMRunner`: KV-cached autoregressive runner for Gemma 4 (`google/gemma-4-E2B-it`, `E4B-it`,
  etc.) and general HuggingFace CausalLMs with real hidden-state extraction and `LogitVM` execution.
"""

from __future__ import annotations

import contextlib
import copy
import inspect
import math
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.special import erf
from torch import Tensor

from logit_vm.accum import EpisodePhase, PrefixTrieACCUM
from logit_vm.calibration import (
    AnswerabilityVerdict,
    CountPrior,
    PopulationScope,
    calibrate_deadzone_threshold,
    calibrate_verifier_platt,
    calibrate_verifier_temperature,
)
from logit_vm.fusion import (
    answerability_coupled_gamma,
    answerability_coupled_params,
    correlation_tempering,
)
from logit_vm.semiring import DiagBundle

DEFAULT_GEMMA4_MODEL_ID: str = "google/gemma-4-E2B-it"


class TokenizerAdapterProtocol(Protocol):
    """Minimal structural protocol satisfied by both HFTokenizerAdapter and LlamaCppTokenizerAdapter."""

    @property
    def vocab_size(self) -> int: ...

    @property
    def eos_token_ids(self) -> frozenset[int]: ...

    def encode(self, text: str) -> list[int]: ...

    def decode(self, token_ids: Sequence[int], *, skip_special_tokens: bool = False) -> str: ...

    def format_chat_prompt(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        enable_thinking: bool = False,
        add_generation_prompt: bool = True,
    ) -> str: ...


def _prompt_content_indices(
    ids: list[int],
    prompt_or_messages: str | Sequence[Mapping[str, Any]],
    strip_template: bool,
    tokenizer: TokenizerAdapterProtocol,
) -> slice | list[int]:
    """Locate user turns in order, excluding repeated text in other roles."""
    if not strip_template or isinstance(prompt_or_messages, str) or not prompt_or_messages:
        return slice(None)

    # Work back from the generation prompt. Each turn bounds the search for
    # the preceding one, even when multiple speakers use identical text.
    end = len(ids)
    spans: list[range] = []
    first_user = next(
        (i for i, m in enumerate(prompt_or_messages) if m.get("role") == "user"),
        len(prompt_or_messages),
    )
    for message in reversed(prompt_or_messages[first_user:]):
        text = str(message.get("content", "")).strip()
        # A template space may be merged with the first token. Prefer the
        # latest match across both forms, not an earlier bare occurrence.
        match: range | None = None
        for form in default_surface_forms(text):
            try:
                content = tokenizer.encode(form)
            except KeyError:
                continue  # Fixed vocabularies may lack one of the two forms.
            if not content:
                continue
            size = len(content)
            lower = match.start if match is not None else -1
            for start in range(end - size, lower, -1):
                if ids[start] == content[0] and ids[start : start + size] == content:
                    match = range(start, start + size)
                    break
        if match is not None:
            if message.get("role") == "user":
                spans.append(match)
            end = match.start

    if not spans:
        # Preserve the previous fallback for tokenizers that merge template
        # delimiters with message content.
        return slice(2, -3) if len(ids) > 6 else slice(None)
    if len(spans) == 1:
        return slice(spans[0].start, spans[0].stop)
    return [index for span in reversed(spans) for index in span]


def depth_tap_layers(
    num_layers: int,
    fractions: Sequence[float] = (0.34, 0.57, 0.74, 0.91),
) -> tuple[int, ...]:
    """Map fractional transformer depths to valid `hidden_states` indices in `[1, num_layers]`."""
    n = max(1, int(num_layers))
    out: list[int] = []
    for frac in fractions:
        idx = max(1, min(n, int(round(frac * n))))
        out.append(idx)
    return tuple(out)


def default_surface_forms(
    entity: Any,
    *,
    include_leading_space: bool = True,
) -> tuple[str, ...]:
    """Generate SentencePiece/BPE-safe surface form variants for an entity string.

    In SentencePiece/BPE tokenizers (including Gemma 4's 262K tokenizer), `"Mark Zuckerberg"`
    tokenizes differently at start-of-turn vs. immediately after `"is"` (no trailing space).
    Including both `"Entity"` and `" Entity"` guarantees prefix-trie matching in both contexts.
    """
    text = str(entity)
    if not text:
        return ()
    if not include_leading_space:
        return (text,)
    stripped = text.lstrip(" ")
    if not stripped:
        return (text,)
    variants: list[str] = [stripped]
    spaced = f" {stripped}"
    if spaced not in variants:
        variants.append(spaced)
    if text not in variants:
        variants.append(text)
    return tuple(variants)


class HFTokenizerAdapter:
    """Adapter wrapping a HuggingFace tokenizer or multimodal processor (e.g., Gemma 4 AutoProcessor).

    Implements `logit_vm.accum.TokenizerProtocol` with `add_special_tokens=False` so
    `PrefixTrieACCUM` encodes exact continuation subwords without stray `<bos>` tokens.
    """

    def __init__(self, tokenizer_or_processor: Any, *, vocab_size_override: int | None = None) -> None:
        self._processor = tokenizer_or_processor
        self._tokenizer = getattr(tokenizer_or_processor, "tokenizer", tokenizer_or_processor)
        if vocab_size_override is not None:
            self._vocab_size = int(vocab_size_override)
        else:
            base_v = int(getattr(self._tokenizer, "vocab_size", 0))
            try:
                len_v = len(self._tokenizer)
            except TypeError:
                len_v = base_v
            self._vocab_size = max(base_v, len_v)

    @property
    def processor(self) -> Any:
        return self._processor

    @property
    def tokenizer(self) -> Any:
        return self._tokenizer

    @property
    def vocab_size(self) -> int:
        return self._vocab_size

    @property
    def eos_token_ids(self) -> frozenset[int]:
        ids: set[int] = set()
        raw_eos = getattr(self._tokenizer, "eos_token_id", None)
        if isinstance(raw_eos, int):
            ids.add(raw_eos)
        elif isinstance(raw_eos, Sequence):
            ids.update(int(x) for x in raw_eos if isinstance(x, int))
        # Gemma 4 / Gemma turn terminator (<turn|> or <end_of_turn>)
        for special in ("<turn|>", "<end_of_turn>"):
            with contextlib.suppress(Exception):
                tid = self._tokenizer.convert_tokens_to_ids(special)
                if isinstance(tid, int) and tid >= 0:
                    unk = getattr(self._tokenizer, "unk_token_id", None)
                    if unk is None or tid != unk:
                        ids.add(tid)
        return frozenset(ids)

    def encode(self, text: str) -> list[int]:
        encoded = self._tokenizer.encode(text, add_special_tokens=False)
        return [int(x) for x in encoded]

    def decode(self, token_ids: Sequence[int], *, skip_special_tokens: bool = False) -> str:
        return str(self._tokenizer.decode(list(token_ids), skip_special_tokens=skip_special_tokens))

    def format_chat_prompt(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        enable_thinking: bool = False,
        add_generation_prompt: bool = True,
    ) -> str:
        """Apply chat template (supporting Gemma 4 `enable_thinking=False` cleanly)."""
        target = (
            self._processor
            if hasattr(self._processor, "apply_chat_template")
            else self._tokenizer
        )
        if not hasattr(target, "apply_chat_template"):
            return "\n".join(f"{m['role']}: {m['content']}" for m in messages) + "\nassistant: "

        fn = target.apply_chat_template
        kwargs: dict[str, Any] = {
            "tokenize": False,
            "add_generation_prompt": add_generation_prompt,
        }
        try:
            sig = inspect.signature(fn)
            if "enable_thinking" in sig.parameters or any(
                p.kind is inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
            ):
                kwargs["enable_thinking"] = enable_thinking
            return str(fn(list(messages), **kwargs))
        except TypeError:
            kwargs.pop("enable_thinking", None)
            return str(fn(list(messages), **kwargs))


# ---------------------------------------------------------------------------
# Real Transformer Hidden-State Trigger & Compiler Modules (§6.1, §10)
# ---------------------------------------------------------------------------


class HiddenStateSlotTrigger(nn.Module):
    """State-conditioned slot trigger Trigger_theta(h_t[, h_t - h_{t-1}]) over real Transformer hidden states (§6.1).

    Takes the last-layer hidden representation `h_t` of shape `(..., hidden_dim)`. When
    `use_delta=True`, concatenates `[LayerNorm(h_t), LayerNorm(h_t - h_{t-1})]` so the
    temporal difference cancels global user-instruction prompt shifts during free-form
    mid-generation decoding (§11.1).
    """

    def __init__(
        self,
        hidden_dim: int,
        *,
        extra_features: int = 0,
        bottleneck_dim: int = 64,
        use_delta: bool = False,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.use_delta = use_delta
        self.norm_h = nn.LayerNorm(hidden_dim)
        self.norm_dh = nn.LayerNorm(hidden_dim) if use_delta else None
        in_dim = (2 * hidden_dim if use_delta else hidden_dim) + extra_features
        self.net = nn.Sequential(
            nn.Linear(in_dim, bottleneck_dim),
            nn.GELU(),
            nn.Linear(bottleneck_dim, 1),
        )

    def _featurize(
        self,
        hidden_state: Tensor,
        prev_hidden: Tensor | None = None,
        extra: Tensor | None = None,
    ) -> Tensor:
        h = self.norm_h(hidden_state.float())
        parts: list[Tensor] = [h]
        if self.use_delta:
            assert self.norm_dh is not None
            dh = (
                hidden_state.float() - prev_hidden.float()
                if prev_hidden is not None
                else torch.zeros_like(hidden_state.float())
            )
            parts.append(self.norm_dh(dh))
        if extra is not None:
            parts.append(extra.float())
        return torch.cat(parts, dim=-1) if len(parts) > 1 else parts[0]

    def forward(
        self,
        hidden_state: Tensor,
        extra: Tensor | None = None,
        *,
        prev_hidden: Tensor | None = None,
    ) -> Tensor:
        x = self._featurize(hidden_state, prev_hidden=prev_hidden, extra=extra)
        out: Tensor = self.net(x).squeeze(-1)
        return out

    @torch.no_grad()
    def predict(
        self,
        hidden_state: Tensor,
        extra: Tensor | None = None,
        *,
        prev_hidden: Tensor | None = None,
        threshold: float = 0.5,
    ) -> bool:
        prob = float(
            torch.sigmoid(self.forward(hidden_state, extra, prev_hidden=prev_hidden)).item()
        )
        return prob >= threshold


class HiddenStateProgramCompiler(nn.Module):
    """Normalized log_softmax typed compiler reading real Transformer prompt hidden states (§5.1, §10.1)."""

    def __init__(
        self,
        hidden_dim: int,
        num_programs: int,
        *,
        bottleneck_dim: int = 128,
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, bottleneck_dim),
            nn.GELU(),
            nn.Linear(bottleneck_dim, num_programs),
        )

    def forward(self, prompt_hidden: Tensor) -> Tensor:
        """Return exact normalized log_softmax program scores <= 0 of shape (batch, num_programs)."""
        return F.log_softmax(self.net(prompt_hidden.float()), dim=-1)


class FactoredHiddenStateCompiler(nn.Module):
    """Two-step normalized log_softmax hierarchical compiler over real Transformer hidden states (§5.1, §10.1).

    Factorizes program selection into:
      Step 0: NOOP (index 0) vs. branch a in {0..num_step0-1} (e.g. field / query template)
      Step 1: argument b in {0..num_step1-1} (e.g. entity / project)
    Every step emits normalized log_softmax scores <= 0, supporting exact Best-First A* compilation
    via `step0_log_probs` / `step1_log_probs` and compositional zero-shot generalization when
    `independent_step1=True`.
    """

    def __init__(
        self,
        hidden_dim: int,
        num_step0: int,
        num_step1: int,
        *,
        bottleneck_dim: int = 64,
        independent_step1: bool = True,
    ) -> None:
        super().__init__()
        self.num_step0 = num_step0
        self.num_step1 = num_step1
        self.independent_step1 = independent_step1
        self.enc0 = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, bottleneck_dim),
            nn.GELU(),
        )
        self.enc1 = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, bottleneck_dim),
            nn.GELU(),
        )
        self.head0 = nn.Linear(bottleneck_dim, 1 + num_step0)
        head1_in = bottleneck_dim if independent_step1 else bottleneck_dim + num_step0
        self.head1 = nn.Linear(head1_in, num_step1)

    def step0_log_probs(self, prompt_hidden: Tensor) -> Tensor:
        """Return normalized log_softmax over [NOOP, branch_0, ..., branch_{S0-1}]."""
        return F.log_softmax(self.head0(self.enc0(prompt_hidden.float())), dim=-1)

    def step1_log_probs(self, prompt_hidden: Tensor, branch_idx: int) -> Tensor:
        """Return normalized log_softmax over step-1 arguments for `branch_idx`."""
        h1 = self.enc1(prompt_hidden.float())
        if self.independent_step1:
            return F.log_softmax(self.head1(h1), dim=-1)
        one_hot = torch.zeros(
            (*h1.shape[:-1], self.num_step0), device=h1.device, dtype=h1.dtype
        )
        one_hot[..., branch_idx] = 1.0
        return F.log_softmax(self.head1(torch.cat([h1, one_hot], dim=-1)), dim=-1)

    def forward(self, prompt_hidden: Tensor) -> Tensor:
        """Return exact normalized log_softmax over all (1 + S0 * S1) typed programs."""
        lp0 = self.step0_log_probs(prompt_hidden)
        parts: list[Tensor] = [lp0[..., 0:1]]
        if self.independent_step1:
            lp1 = self.step1_log_probs(prompt_hidden, 0)
            for b in range(self.num_step0):
                parts.append(lp0[..., 1 + b : 2 + b] + lp1)
        else:
            for b in range(self.num_step0):
                lp1 = self.step1_log_probs(prompt_hidden, b)
                parts.append(lp0[..., 1 + b : 2 + b] + lp1)
        return torch.cat(parts, dim=-1)


def pack_hidden_sequences(sequences: Sequence[Tensor], *, max_len: int | None = None) -> Tensor:
    """Pack variable-length token hidden sequences `[L_i, H]` into `[B, L_max, H + 1]`.

    The final channel holds `1.0` for valid prompt tokens and `0.0` for padding, enabling
    drop-in compatibility with `CounterfactualResidualTrainer` and
    `AttentionFactoredHiddenStateCompiler`.
    """
    if not sequences:
        raise ValueError("pack_hidden_sequences requires at least one sequence")
    hdim = int(sequences[0].shape[-1])
    mlen = max(int(s.shape[0]) for s in sequences) if max_len is None else int(max_len)
    packed = torch.zeros((len(sequences), mlen, hdim + 1), dtype=torch.float32)
    for i, seq in enumerate(sequences):
        cur_len = min(int(seq.shape[0]), mlen)
        packed[i, :cur_len, :-1] = seq[:cur_len].float()
        packed[i, :cur_len, -1] = 1.0
    return packed


class AttentionFactoredHiddenStateCompiler(nn.Module):
    """Per-step attention-pooled 2-step normalized log_softmax compiler over token hidden sequences (§5.1, §10.1).

    Consumes packed prompt token hidden sequences `[B, L, H + 1]` (from `pack_hidden_sequences`).
    Each compiler step learns its own attention query (`q0` for Step 0 NOOP/field, `q1` for Step 1
    entity/argument), preventing mean-pooling dilution of single entity tokens and enabling both
    unseen-paraphrase generalization and zero-shot compositional `(field, entity)` generalization
    under exact Best-First A* compilation (§11.1).
    """

    def __init__(
        self,
        hidden_dim: int,
        num_step0: int,
        num_step1: int,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_step0 = num_step0
        self.num_step1 = num_step1
        self.norm = nn.LayerNorm(hidden_dim)
        self.q0 = nn.Parameter(torch.randn(hidden_dim) * 0.02)
        self.head0 = nn.Linear(hidden_dim, 1 + num_step0)
        self.q1 = nn.Parameter(torch.randn(hidden_dim) * 0.02)
        self.head1 = nn.Linear(hidden_dim, num_step1)

    def _attn_pool(self, h_seq: Tensor, mask: Tensor, query: Tensor) -> Tensor:
        scores = torch.einsum("bld,d->bl", h_seq, query) / math.sqrt(float(self.hidden_dim))
        scores = scores.masked_fill(~mask, -1e9)
        attn = F.softmax(scores, dim=-1)
        out: Tensor = torch.einsum("bl,bld->bd", attn, h_seq)
        return out

    def step0_log_probs(self, packed: Tensor) -> Tensor:
        """Return normalized log_softmax <= 0 over [NOOP, branch_0, ..., branch_{S0-1}]."""
        h = self.norm(packed[..., :-1].float())
        mask = packed[..., -1] > 0.5
        z0 = self._attn_pool(h, mask, self.q0)
        return F.log_softmax(self.head0(z0), dim=-1)

    def step1_log_probs(self, packed: Tensor, _branch_idx: int = 0) -> Tensor:
        """Return normalized log_softmax <= 0 over step-1 arguments."""
        h = self.norm(packed[..., :-1].float())
        mask = packed[..., -1] > 0.5
        z1 = self._attn_pool(h, mask, self.q1)
        return F.log_softmax(self.head1(z1), dim=-1)

    def forward(self, packed: Tensor) -> Tensor:
        """Return exact normalized log_softmax <= 0 over all (1 + S0 * S1) typed programs."""
        lp0 = self.step0_log_probs(packed)
        lp1 = self.step1_log_probs(packed, 0)
        parts: list[Tensor] = [lp0[..., 0:1]]
        for b in range(self.num_step0):
            parts.append(lp0[..., 1 + b : 2 + b] + lp1)
        return torch.cat(parts, dim=-1)


def pack_multilayer_sequences(
    sequences: Sequence[Tensor],
    *,
    max_len: int | None = None,
    layer_normalize: bool = True,
) -> Tensor:
    """Pack variable-length multi-layer token hidden sequences `[K, L_i, H]` into `[B, L_max, K*H + 1]`.

    Each layer is independently layer-normalized (when `layer_normalize=True`) so per-step
    layer routing compares layers on an equal scale; the final channel holds `1.0` for valid
    prompt tokens and `0.0` for padding.
    """
    if not sequences:
        raise ValueError("pack_multilayer_sequences requires at least one sequence")
    k_layers, _, hdim = sequences[0].shape
    mlen = max(int(s.shape[1]) for s in sequences) if max_len is None else int(max_len)
    packed = torch.zeros((len(sequences), mlen, k_layers * hdim + 1), dtype=torch.float32)
    for i, seq in enumerate(sequences):
        cur_len = min(int(seq.shape[1]), mlen)
        s = seq[:, :cur_len, :].float()
        if layer_normalize:
            s = F.layer_norm(s, (hdim,))
        packed[i, :cur_len, :-1] = s.permute(1, 0, 2).reshape(cur_len, k_layers * hdim)
        packed[i, :cur_len, -1] = 1.0
    return packed


class MultiStepAttentionCompiler(nn.Module):
    """D-step hierarchical sequence-attention normalized log_softmax compiler (§5.1, §10.1, §11.1).

    Scales typed neural compilation to large multi-table schemas of size `1 + prod(branch_sizes)`:
      - Index 0: NOOP HALT
      - Indices `1..prod(branch_sizes)`: structured D-step tuples `(a_0, a_1, ..., a_{D-1})`
        with `a_d in {0..branch_sizes[d]-1}` (e.g. `OP -> TABLE -> FIELD -> ENTITY`).

    Supports both single-layer (`num_layers=1`) and per-step Layer-Routed Multi-Layer Attention
    (`num_layers > 1`), where each compiler step `d` learns both a layer-mixing distribution
    `softmax(layer_logits[d] / layer_temp)` across tapped Transformer layers (e.g. L12 for
    lexical entities vs. L26 for abstract operation intent) and its own token attention query
    `q_d`, emitting exact normalized `log_softmax <= 0` scores for `AStarCompiler`.
    """

    def __init__(
        self,
        hidden_dim: int,
        branch_sizes: Sequence[int],
        *,
        num_layers: int = 1,
        layer_temp: float = 0.25,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if not branch_sizes or any(s <= 0 for s in branch_sizes):
            raise ValueError(f"branch_sizes must be non-empty positive ints, got {branch_sizes!r}")
        if num_layers <= 0:
            raise ValueError(f"num_layers must be positive, got {num_layers}")
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.layer_temp = float(layer_temp)
        self.branch_sizes: tuple[int, ...] = tuple(int(s) for s in branch_sizes)
        self.depth = len(self.branch_sizes)
        self.num_db_programs = math.prod(self.branch_sizes)
        self.num_programs = 1 + self.num_db_programs

        self.norm = nn.LayerNorm(hidden_dim)
        self.drop = nn.Dropout(dropout)
        self.layer_logits = (
            nn.Parameter(torch.zeros(self.depth, num_layers)) if num_layers > 1 else None
        )
        self.queries = nn.ParameterList(
            [nn.Parameter(torch.randn(hidden_dim) * 0.02) for _ in range(self.depth)]
        )
        heads: list[nn.Linear] = [nn.Linear(hidden_dim, 1 + self.branch_sizes[0])]
        for s in self.branch_sizes[1:]:
            heads.append(nn.Linear(hidden_dim, s))
        self.heads = nn.ModuleList(heads)

    def layer_routing_weights(self) -> Tensor:
        """Return `[depth, num_layers]` softmax routing probabilities across tapped layers."""
        if self.layer_logits is None:
            return torch.ones((self.depth, 1), dtype=torch.float32)
        return F.softmax(self.layer_logits / self.layer_temp, dim=-1)

    def _attn_pool(self, h_seq: Tensor, mask: Tensor, query: Tensor) -> Tensor:
        scores = torch.einsum("bld,d->bl", h_seq, query) / math.sqrt(float(self.hidden_dim))
        scores = scores.masked_fill(~mask, -1e9)
        attn = F.softmax(scores, dim=-1)
        out: Tensor = torch.einsum("bl,bld->bd", attn, h_seq)
        return out

    def step_log_probs(self, packed: Tensor, step_idx: int) -> Tensor:
        """Return normalized log_softmax <= 0 for grammar depth `step_idx`."""
        batch_n, seq_len, _ = packed.shape
        mask = packed[..., -1] > 0.5
        if self.num_layers == 1:
            h = self.norm(packed[..., :-1].float())
        else:
            assert self.layer_logits is not None
            h_k = packed[..., :-1].float().view(batch_n, seq_len, self.num_layers, self.hidden_dim)
            w = F.softmax(self.layer_logits[step_idx] / self.layer_temp, dim=-1)
            h = self.norm(torch.einsum("blkh,k->blh", h_k, w))
        z = self.drop(self._attn_pool(h, mask, self.queries[step_idx]))
        return F.log_softmax(self.heads[step_idx](z), dim=-1)

    def encode_program_index(self, step_indices: Sequence[int]) -> int:
        """Map D-step tuple `(a_0, ..., a_{D-1})` to flat program ID in `[1, num_programs - 1]`."""
        if len(step_indices) != self.depth:
            raise ValueError(f"Expected {self.depth} step indices, got {len(step_indices)}")
        flat = 0
        for idx, size in zip(step_indices, self.branch_sizes, strict=True):
            if not (0 <= idx < size):
                raise ValueError(f"Step index {idx} out of range [0, {size})")
            flat = flat * size + idx
        return 1 + flat

    def decode_program_index(self, program_id: int) -> tuple[int, ...] | None:
        """Map flat program ID back to D-step tuple (or None for NOOP index 0)."""
        if program_id == 0:
            return None
        if not (1 <= program_id < self.num_programs):
            raise ValueError(f"program_id {program_id} out of range [0, {self.num_programs})")
        rem = program_id - 1
        coords: list[int] = []
        for size in reversed(self.branch_sizes):
            coords.append(rem % size)
            rem //= size
        coords.reverse()
        return tuple(coords)

    def forward(self, packed: Tensor) -> Tensor:
        """Return exact normalized log_softmax <= 0 over all `1 + prod(branch_sizes)` programs."""
        lp0 = self.step_log_probs(packed, 0)
        batch_n = packed.shape[0]
        noop_lp = lp0[:, 0:1]
        db_lp = lp0[:, 1:]  # [B, S0]
        for d in range(1, self.depth):
            lpd = self.step_log_probs(packed, d)  # [B, Sd]
            db_lp = (db_lp.unsqueeze(-1) + lpd.unsqueeze(1)).reshape(batch_n, -1)
        return torch.cat([noop_lp, db_lp], dim=-1)


class MeanPoolSequenceHead(nn.Module):
    """Lightweight masked mean-pool linear head consuming packed `[B, L, K*H + 1]` sequences."""

    def __init__(self, hidden_dim: int, num_classes: int, *, num_layers: int = 1) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.net = nn.Sequential(nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, num_classes))

    def forward(self, packed: Tensor) -> Tensor:
        batch_n, seq_len, _ = packed.shape
        m = (packed[..., -1] > 0.5).float().unsqueeze(-1)
        if self.num_layers == 1:
            h = packed[..., :-1].float()
        else:
            h = (
                packed[..., :-1]
                .float()
                .view(batch_n, seq_len, self.num_layers, self.hidden_dim)
                .mean(dim=2)
            )
        pooled = (h * m).sum(dim=1) / m.sum(dim=1).clamp_min(1.0)
        out: Tensor = self.net(pooled)
        return out


# ---------------------------------------------------------------------------
# LVM v3 Pre-Execution SET_COUNT_PRIOR & Post-Seek VERIFY_WITNESS Modules
# ---------------------------------------------------------------------------


class CountPriorHead(nn.Module):
    """Neural conditional cardinality head predicting R_q^+ from prompt hidden states (§3, §5.2, §11.3).

    Operates on Layer 20/26 prompt hidden vectors (where query intent and plurality are sharpest),
    predicting a distribution over discrete cardinality buckets (e.g. `(1.0, 3.0, 8.0)`) and
    respecting schema-imposed functional-dependency bounds `[min_count, max_count]`.
    """

    def __init__(
        self,
        hidden_dim: int,
        buckets: Sequence[float] = (1.0, 2.0, 3.0, 5.0, 8.0, 12.0, 20.0),
        *,
        bottleneck_dim: int = 64,
    ) -> None:
        super().__init__()
        self.buckets: tuple[float, ...] = tuple(float(b) for b in buckets)
        self.net = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, bottleneck_dim),
            nn.GELU(),
            nn.Linear(bottleneck_dim, len(self.buckets)),
        )

    def forward(self, prompt_hidden: Tensor) -> Tensor:
        """Return logits over discrete R_q^+ cardinality buckets."""
        out: Tensor = self.net(prompt_hidden.float())
        return out

    @torch.no_grad()
    def predict_count_prior(
        self,
        prompt_hidden: Tensor,
        *,
        kappa: float = 2.5,
        omega_col: float = 1.0,
        schema_max_count: float | None = None,
    ) -> CountPrior:
        """Deterministic inference-time SET_COUNT_PRIOR prediction respecting schema bounds."""
        if schema_max_count is not None and schema_max_count <= 1.0:
            return CountPrior(r_q_plus=1.0, kappa=kappa, omega_col=omega_col, schema_pinned=True)
        probs = F.softmax(self.forward(prompt_hidden), dim=-1)
        bucket_t = torch.tensor(self.buckets, device=probs.device, dtype=torch.float32)
        # Expected conditional count under bucket posterior (smooth & deterministic)
        est = float((probs * bucket_t).sum(dim=-1).item())
        if schema_max_count is not None:
            est = min(est, float(schema_max_count))
        return CountPrior(
            r_q_plus=max(1.0, est),
            kappa=kappa,
            omega_col=omega_col,
            schema_pinned=False,
        )


class IntensiveCountPriorHead(nn.Module):
    """Intensive log-multiplier cardinality head R_q(tau) = R_base(T_tau) * exp(eta(h_q)) (§5.2, §10.2).

    Predicts a bounded intensive log-multiplier `eta in [-max_log_mult, +max_log_mult]` over an
    epoch-maintained catalog baseline (either a 1:N `CATALOG_FANOUT` or a `RATE * N_scope(T_tau)`).
    Benefits:
      1. Zero calibration rot across COMMIT growth (all extensivity stays inside `EpochStats`).
      2. Exact O(1) dilute-regime gradient cancellation `R_q / (omega * V_q) -> 1` when trained
         via `ImplicitCountCalibrationFn` (`solve_count_calibration_implicit`).
    """

    def __init__(
        self,
        hidden_dim: int,
        *,
        bottleneck_dim: int = 48,
        max_log_mult: float = 3.5,
    ) -> None:
        super().__init__()
        self.max_log_mult = float(max_log_mult)
        self.net = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, bottleneck_dim),
            nn.GELU(),
            nn.Linear(bottleneck_dim, 1),
        )

    def forward(self, prompt_hidden: Tensor) -> Tensor:
        """Return bounded intensive log-multiplier eta in [-max_log_mult, +max_log_mult]."""
        raw: Tensor = self.net(prompt_hidden.float()).squeeze(-1)
        return self.max_log_mult * torch.tanh(raw / max(self.max_log_mult, 1e-3))

    def predict_r_q(self, prompt_hidden: Tensor, r_base: float | Tensor) -> Tensor:
        """Differentiable R_q = R_base * exp(eta(h_q)) for IFT training via `implicit_count_posteriors`."""
        eta = self.forward(prompt_hidden)
        base_t = (
            r_base.to(dtype=eta.dtype, device=eta.device)
            if isinstance(r_base, Tensor)
            else torch.tensor(float(r_base), dtype=eta.dtype, device=eta.device)
        )
        return base_t * torch.exp(eta)

    @torch.no_grad()
    def predict_catalog_prior(
        self,
        prompt_hidden: Tensor,
        *,
        relation_key: str | None = None,
        base_rate: float | None = None,
        kappa: float = 2.5,
        omega_col: float = 1.0,
        scope: PopulationScope = PopulationScope.CORPUS,
        schema_unique: bool = False,
    ) -> CountPrior:
        """Emit a typed intensive CountPrior (`CATALOG_FANOUT` or `RATE`) resolved against `T_tau`."""
        if schema_unique:
            return CountPrior.exact(1.0, kappa=kappa, omega_col=omega_col, schema_pinned=True, scope=scope)
        self.eval()
        hq = prompt_hidden.unsqueeze(0) if prompt_hidden.ndim == 1 else prompt_hidden
        mult = float(torch.exp(self.forward(hq)[0]).item())
        if relation_key is not None:
            return CountPrior.catalog_fanout(
                relation_key, mult=mult, kappa=kappa, omega_col=omega_col, scope=scope
            )
        if base_rate is not None:
            eff_rate = max(1e-6, min(0.95, float(base_rate) * mult))
            return CountPrior.rate(eff_rate, kappa=kappa, omega_col=omega_col, scope=scope)
        return CountPrior.exact(max(1e-4, mult), kappa=kappa, omega_col=omega_col, scope=scope)


class WitnessVerifier(nn.Module):
    """Post-seek <0.1ms deterministic witness verifier VERIFY_WITNESS -> pi_ans in [0, 1] (§5.2, Thm 6.2.3).

    Eliminates 1-doc adversarial false-positive collisions WITHOUT serializing witness text
    into the LLM prompt and WITHOUT an extra Transformer forward pass. Combines:
      1. Cosine semantic alignment between query hidden state `h_q` (L12+L26) and pre-indexed
         witness embedding `u_{d*}` (projected into a shared lightweight verification subspace),
      2. The 7 scale-invariant structural diagnostics `phi_diag` from `DiagBundle`,
      3. Held-out calibrated verifier temperature `T_ver` and collection ceiling `omega_col`
         (strictly respecting held-out calibration separation, §10.1, §11.3).
    """

    def __init__(
        self,
        query_dim: int,
        witness_dim: int,
        *,
        diag_dim: int = 7,
        proj_dim: int = 64,
        num_heads: int = 8,
        hidden_dim: int = 48,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if proj_dim % num_heads != 0:
            raise ValueError(f"proj_dim ({proj_dim}) must be divisible by num_heads ({num_heads})")
        self.query_dim = query_dim
        self.witness_dim = witness_dim
        self.diag_dim = diag_dim
        self.proj_dim = proj_dim
        self.num_heads = num_heads
        self.head_dim = proj_dim // num_heads
        self.q_proj = nn.Sequential(
            nn.LayerNorm(query_dim), nn.Dropout(dropout), nn.Linear(query_dim, proj_dim)
        )
        self.w_proj = nn.Sequential(
            nn.LayerNorm(witness_dim), nn.Dropout(dropout), nn.Linear(witness_dim, proj_dim)
        )
        # Input to classifier:
        #   [cos_raw (1), cos_half1 (1), cos_half2 (1), cos_proj_global (1), multi-head cosines (num_heads), diag_feats (7)]
        # Parameter-free half-vector cosines directly expose orthogonal L12 (lexical) and L26 (semantic) similarity!
        clf_in = 4 + num_heads + diag_dim
        self.clf = nn.Sequential(
            nn.LayerNorm(clf_in),
            nn.Linear(clf_in, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )
        self.temperature: float = 1.0
        self.bias: float = 0.0
        self.omega_col: float = 1.0
        self.deadzone_eta: float = 0.0
        self._np_cache: dict[str, Any] | None = None
        self.register_load_state_dict_post_hook(self._clear_loaded_cache)  # type: ignore[no-untyped-call]

    def _clear_loaded_cache(self, _module: nn.Module, _incompatible_keys: Any) -> None:
        # Also runs on nested loads and assign=True, which can replace parameter storage.
        self._np_cache = None

    def train(self, mode: bool = True) -> WitnessVerifier:
        self._np_cache = None
        return super().train(mode)

    def _build_np_cache(self) -> dict[str, Any]:
        """Cache frozen float32 weight views for sub-0.1ms single-query CPU verification."""
        ln_q = self.q_proj[0]
        lin_q = self.q_proj[2]
        ln_w = self.w_proj[0]
        lin_w = self.w_proj[2]
        ln_c = self.clf[0]
        lin_c1 = self.clf[1]
        lin_c2 = self.clf[4]
        assert isinstance(ln_q, nn.LayerNorm) and isinstance(lin_q, nn.Linear)
        assert isinstance(ln_w, nn.LayerNorm) and isinstance(lin_w, nn.Linear)
        assert isinstance(ln_c, nn.LayerNorm) and isinstance(lin_c1, nn.Linear)
        assert isinstance(lin_c2, nn.Linear)
        cache = {
            "lq_w": ln_q.weight.detach().cpu().float().numpy(),
            "lq_b": ln_q.bias.detach().cpu().float().numpy(),
            "wq": lin_q.weight.detach().cpu().float().numpy(),
            "bq": lin_q.bias.detach().cpu().float().numpy(),
            "lw_w": ln_w.weight.detach().cpu().float().numpy(),
            "lw_b": ln_w.bias.detach().cpu().float().numpy(),
            "ww": lin_w.weight.detach().cpu().float().numpy(),
            "bw": lin_w.bias.detach().cpu().float().numpy(),
            "lc_w": ln_c.weight.detach().cpu().float().numpy(),
            "lc_b": ln_c.bias.detach().cpu().float().numpy(),
            "c1_w": lin_c1.weight.detach().cpu().float().numpy(),
            "c1_b": lin_c1.bias.detach().cpu().float().numpy(),
            "c2_w": lin_c2.weight.detach().cpu().float().numpy()[0],
            "c2_b": lin_c2.bias.detach().cpu().float().numpy(),
        }
        self._np_cache = cache
        return cache

    def _verify_fast_1d_cpu(
        self, hq_v: np.ndarray[Any, Any], uw_v: np.ndarray[Any, Any], df_vals: Sequence[float]
    ) -> float:
        c = self._np_cache if self._np_cache is not None else self._build_np_cache()
        if hq_v.shape[0] == uw_v.shape[0]:
            denom = float(np.linalg.norm(hq_v) * np.linalg.norm(uw_v))
            cos_raw = float(np.dot(hq_v, uw_v) / max(denom, 1e-6))
            half = hq_v.shape[0] // 2
            if half > 0 and hq_v.shape[0] == 2 * half:
                h1q, h2q = hq_v[:half], hq_v[half:]
                h1w, h2w = uw_v[:half], uw_v[half:]
                cos_h1 = float(np.dot(h1q, h1w) / max(float(np.linalg.norm(h1q) * np.linalg.norm(h1w)), 1e-6))
                cos_h2 = float(np.dot(h2q, h2w) / max(float(np.linalg.norm(h2q) * np.linalg.norm(h2w)), 1e-6))
            else:
                cos_h1 = cos_raw
                cos_h2 = cos_raw
        else:
            cos_raw = 0.0
            cos_h1 = 0.0
            cos_h2 = 0.0

        qm = float(hq_v.mean())
        q_norm = ((hq_v - qm) / math.sqrt(float(np.mean((hq_v - qm) ** 2)) + 1e-5)) * c["lq_w"] + c["lq_b"]
        qr = c["wq"] @ q_norm + c["bq"]

        wm = float(uw_v.mean())
        w_norm = ((uw_v - wm) / math.sqrt(float(np.mean((uw_v - wm) ** 2)) + 1e-5)) * c["lw_w"] + c["lw_b"]
        wr = c["ww"] @ w_norm + c["bw"]

        cos_g = float(np.dot(qr, wr) / max(float(np.linalg.norm(qr) * np.linalg.norm(wr)), 1e-6))
        qh = qr.reshape(self.num_heads, self.head_dim)
        wh = wr.reshape(self.num_heads, self.head_dim)
        qn = np.maximum(np.linalg.norm(qh, axis=1), 1e-6)
        wn = np.maximum(np.linalg.norm(wh, axis=1), 1e-6)
        hc = np.sum(qh * wh, axis=1) / (qn * wn)

        feats = np.empty(4 + self.num_heads + self.diag_dim, dtype=np.float32)
        feats[0] = cos_raw
        feats[1] = cos_h1
        feats[2] = cos_h2
        feats[3] = cos_g
        feats[4 : 4 + self.num_heads] = hc
        feats[4 + self.num_heads :] = df_vals

        fm = float(feats.mean())
        fn = ((feats - fm) / math.sqrt(float(np.mean((feats - fm) ** 2)) + 1e-5)) * c["lc_w"] + c["lc_b"]
        h = c["c1_w"] @ fn + c["c1_b"]
        h_gelu = 0.5 * h * (1.0 + erf(h * 0.7071067811865476))
        return float(np.dot(c["c2_w"], h_gelu) + c["c2_b"][0])

    def _pair_features(
        self,
        h_q: Tensor,
        u_w: Tensor,
        diag_feats: Tensor,
    ) -> Tensor:
        hq = h_q.float()
        uw = u_w.float()
        df = diag_feats.float()
        if hq.shape[-1] == uw.shape[-1]:
            cos_raw = F.cosine_similarity(hq, uw, dim=-1, eps=1e-6).unsqueeze(-1)
            half = hq.shape[-1] // 2
            if half > 0 and hq.shape[-1] == 2 * half:
                cos_h1 = F.cosine_similarity(hq[..., :half], uw[..., :half], dim=-1, eps=1e-6).unsqueeze(-1)
                cos_h2 = F.cosine_similarity(hq[..., half:], uw[..., half:], dim=-1, eps=1e-6).unsqueeze(-1)
            else:
                cos_h1 = cos_raw
                cos_h2 = cos_raw
        else:
            zeros = torch.zeros((*hq.shape[:-1], 1), device=hq.device, dtype=torch.float32)
            cos_raw, cos_h1, cos_h2 = zeros, zeros, zeros
        q_raw = self.q_proj(hq)
        w_raw = self.w_proj(uw)
        cos_global = (
            F.normalize(q_raw, dim=-1, eps=1e-6) * F.normalize(w_raw, dim=-1, eps=1e-6)
        ).sum(dim=-1, keepdim=True)
        q_heads = F.normalize(
            q_raw.view(*q_raw.shape[:-1], self.num_heads, self.head_dim), dim=-1, eps=1e-6
        )
        w_heads = F.normalize(
            w_raw.view(*w_raw.shape[:-1], self.num_heads, self.head_dim), dim=-1, eps=1e-6
        )
        head_cos = (q_heads * w_heads).sum(dim=-1)
        return torch.cat([cos_raw, cos_h1, cos_h2, cos_global, head_cos, df], dim=-1)

    def forward(self, h_q: Tensor, u_w: Tensor, diag_feats: Tensor) -> Tensor:
        """Return pre-sigmoid raw verification logits of shape `(...,)`."""
        feats = self._pair_features(h_q, u_w, diag_feats)
        out: Tensor = self.clf(feats).squeeze(-1)
        return out

    @torch.no_grad()
    def calibrate(
        self,
        h_q_val: Tensor,
        u_w_val: Tensor,
        diag_val: Tensor,
        labels_val: Tensor,
        *,
        omega_col: float | None = None,
        fit_bias: bool = True,
        fit_deadzone: bool = False,
        min_pos_gate: float = 0.70,
    ) -> float:
        """Calibrate held-out (T_ver, bias[, deadzone_eta]) on a disjoint split (§10.1, §11.3)."""
        self.eval()
        self._np_cache = None
        raw = self.forward(h_q_val, u_w_val, diag_val).cpu().tolist()
        y_list = labels_val.float().cpu().tolist()
        if fit_bias:
            self.temperature, self.bias = calibrate_verifier_platt(raw, y_list)
        else:
            self.temperature = calibrate_verifier_temperature(raw, y_list)
            self.bias = 0.0
        if omega_col is not None:
            self.omega_col = float(omega_col)
        if fit_deadzone:
            cal_probs = [
                1.0 / (1.0 + math.exp(-max(-35.0, min(35.0, (r + self.bias) / max(self.temperature, 1e-3)))))
                for r in raw
            ]
            self.deadzone_eta = calibrate_deadzone_threshold(
                cal_probs, y_list, min_pos_gate=min_pos_gate
            )
        else:
            self.deadzone_eta = 0.0
        return self.temperature

    @torch.inference_mode()
    def verify(
        self,
        h_q: Tensor,
        u_w: Tensor,
        diag: DiagBundle | Tensor,
    ) -> AnswerabilityVerdict:
        """Deterministic <0.1ms post-seek witness verification emitting AnswerabilityVerdict."""
        if self.training:
            self.eval()
        if isinstance(diag, DiagBundle):
            if diag.boundary_status == "missing_witness":
                return AnswerabilityVerdict(
                    pi_ans=0.0, omega_col=self.omega_col, raw_logit=-10.0,
                    deadzone_eta=self.deadzone_eta,
                )
            wid = diag.top_witness_id
            if h_q.ndim == 1 and u_w.ndim == 1 and h_q.device.type == "cpu" and u_w.device.type == "cpu":
                raw_logit = self._verify_fast_1d_cpu(
                    h_q.detach().float().numpy(),
                    u_w.detach().float().numpy(),
                    diag.to_feature_vector(),
                )
            else:
                df = torch.tensor(diag.to_feature_vector(), dtype=torch.float32, device=h_q.device)
                hq_in = h_q.unsqueeze(0) if h_q.ndim == 1 else h_q
                uw_in = u_w.unsqueeze(0) if u_w.ndim == 1 else u_w
                raw_logit = float(self.forward(hq_in, uw_in, df.unsqueeze(0))[0].item())
        else:
            wid = None
            df = diag.float() if diag.device == h_q.device else diag.float().to(h_q.device)
            hq_in = h_q.unsqueeze(0) if h_q.ndim == 1 else h_q
            uw_in = u_w.unsqueeze(0) if u_w.ndim == 1 else u_w
            df_in = df.unsqueeze(0) if df.ndim == 1 else df
            raw_logit = float(self.forward(hq_in, uw_in, df_in)[0].item())
        z = max(-35.0, min(35.0, (raw_logit + self.bias) / max(self.temperature, 1e-3)))
        pi_ans = 1.0 / (1.0 + math.exp(-z))
        return AnswerabilityVerdict(
            pi_ans=pi_ans,
            omega_col=self.omega_col,
            raw_logit=raw_logit,
            witness_id=wid,
            deadzone_eta=self.deadzone_eta,
        )


def train_signed_counterfactual_verifier(
    verifier: WitnessVerifier,
    h_q: Tensor,
    u_w: Tensor,
    diag_feats: Tensor,
    answerable_labels: Tensor,
    *,
    base_margins: Tensor | None = None,
    db_boosts: Tensor | None = None,
    llm_temperature: float = 4.0,
    steps: int = 350,
    lr: float = 5e-3,
    weight_decay: float = 1e-2,
    lam_exec_residual: float = 1.0,
) -> list[float]:
    """Train WitnessVerifier under Signed Counterfactual Snapshots D_cf^{+-} without DB gradients (§10.1).

    Combines:
      1. Binary answerability BCE on positive (M^+) and 1-doc adversarial collision (M^-) snapshots,
      2. Frozen-base residual execution loss L_exec(sg(b_theta)) using the exact answerability-coupled
         superlinear barrier tau_eff(pi_ans) = 1 + pi_ans * (tau_llm - 1) so false-positive 1-doc
         hijacks on known facts incur sharp cross-entropy penalty directly on pi_ans!
    """
    opt = torch.optim.AdamW(verifier.parameters(), lr=lr, weight_decay=weight_decay)
    y = answerable_labels.float()
    losses: list[float] = []
    verifier.train()
    for _ in range(steps):
        opt.zero_grad()
        raw_logits = verifier(h_q, u_w, diag_feats)
        loss_bce = F.binary_cross_entropy_with_logits(raw_logits, y)
        total = loss_bce
        if base_margins is not None and db_boosts is not None and lam_exec_residual > 0.0:
            # Differentiable answerability-coupled execution margin (stop_gradient on base_margins!):
            #   decision_margin = (pi_ans * db_boost) - (base_margin / tau_eff(pi_ans))
            # Positive snapshots (y=1) want DB to win (>0); negative 1-doc collisions (y=0) want base to win (<0)!
            pi_ans = torch.sigmoid(raw_logits)
            tau_eff = 1.0 + pi_ans * (llm_temperature - 1.0)
            bm = base_margins.detach().float()
            db = db_boosts.detach().float()
            eff_margin = pi_ans * db - (bm / tau_eff)
            # Only apply residual execution loss on items where base_margins > 0 (known facts / counterfactuals)
            has_margin = (bm > 0.0).float()
            if float(has_margin.sum().item()) > 0.0:
                res_loss = (
                    F.binary_cross_entropy_with_logits(eff_margin, y, reduction="none") * has_margin
                ).sum() / has_margin.sum().clamp_min(1.0)
                total = total + lam_exec_residual * res_loss
        total.backward()  # type: ignore[no-untyped-call]
        opt.step()
        losses.append(float(total.item()))
    verifier.eval()
    return losses


def train_hidden_state_trigger(
    trigger: HiddenStateSlotTrigger,
    hidden_states: Tensor,
    slot_labels: Tensor,
    *,
    prev_hidden_states: Tensor | None = None,
    steps: int = 250,
    lr: float = 1e-2,
    false_trigger_cost: float = 0.05,
    pos_weight: float = 3.0,
    weight_decay: float = 1e-2,
) -> list[float]:
    """Train HiddenStateSlotTrigger with weighted BCE + false-trigger cost penalty (§6.1, §10)."""
    opt = torch.optim.AdamW(trigger.parameters(), lr=lr, weight_decay=weight_decay)
    pw = torch.tensor(pos_weight, device=hidden_states.device, dtype=torch.float32)
    losses: list[float] = []
    trigger.train()
    for _ in range(steps):
        opt.zero_grad()
        logits = trigger(hidden_states, prev_hidden=prev_hidden_states)
        probs = torch.sigmoid(logits)
        bce = F.binary_cross_entropy_with_logits(
            logits, slot_labels.float(), pos_weight=pw, reduction="none"
        )
        cost_pen = false_trigger_cost * probs * (1.0 - slot_labels.float())
        loss = (bce + cost_pen).mean()
        loss.backward()  # type: ignore[no-untyped-call]
        opt.step()
        losses.append(float(loss.item()))
    trigger.eval()
    return losses


# ---------------------------------------------------------------------------
# Sparse 262K-Vocab Prefix-Trie Logits Processor & Trace Telemetry
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class StepRecord:
    """Per-token execution trace auditing base vs. LVM-fused decoding (§12.1)."""

    step: int
    token_id: int
    token_text: str
    slot_triggered: bool
    phase_before: EpisodePhase
    phase_after: EpisodePhase
    base_top1_id: int
    base_top1_logit: float
    fused_chosen_logit: float
    db_delta_applied: float
    overrode_base: bool


@dataclass
class LVMGenerationTrace:
    """Full auditable generation trace for an LVM-grounded LLM call."""

    prompt_text: str
    generated_text: str
    generated_token_ids: list[int] = field(default_factory=list)
    steps: list[StepRecord] = field(default_factory=list)
    kv_register_tokens: int = 0
    kv_clone_ms: float = 0.0

    @property
    def num_overrides(self) -> int:
        return sum(1 for s in self.steps if s.overrode_base)

    @property
    def trigger_steps(self) -> list[int]:
        return [s.step for s in self.steps if s.slot_triggered]


# ---------------------------------------------------------------------------
# Epoch-Versioned Typed KV Register Memory for Hybrid LVM Execution (Remark 4.3.3, §11.2)
# ---------------------------------------------------------------------------


def format_kv_register_block(
    records: Sequence[Mapping[str, Any]],
    *,
    epoch: int = 0,
    relation_name: str = "vm_reg",
    bos_token: str = "<bos>",
    use_gemma4_chat_turn: bool = True,
) -> str:
    """Deterministically serialize typed DB witness records into a compact KV register block."""
    lines: list[str] = [f"[LVM_KV_REGISTER name={relation_name} epoch={epoch}]"]
    for idx, rec in enumerate(records):
        fields = ", ".join(f"{k}={v!r}" for k, v in rec.items())
        lines.append(f"row({idx}): {fields}")
    lines.append("[/LVM_KV_REGISTER]")
    body = "\n".join(lines)
    if use_gemma4_chat_turn:
        return f"{bos_token}<|turn>system\n{body}<turn|>\n"
    return f"{bos_token}{body}\n"


@dataclass
class TypedKVRegister:
    """Epoch-versioned pre-encoded Transformer KV cache for deep multi-record reasoning (Remark 4.3.3, §11.2).

    Stores live KV tensors computed once per `(key, epoch)` and supports fast copy-on-write
    `.clone_cache()` across queries within the same transaction epoch, while invalidating
    automatically whenever a database `COMMIT` advances `epoch -> epoch + 1`.
    """

    key: str
    epoch: int
    register_text: str
    num_tokens: int
    kv_cache: Any
    encode_ms: float = 0.0

    def clone_cache(self) -> Any:
        """Return an isolated copy-on-write clone of the pre-encoded KV cache."""
        return copy.deepcopy(self.kv_cache)


class KVRegisterCache:
    """Epoch-aware cache of compiled TypedKVRegister blocks (invalidated on COMMIT, §7.1, §11.2)."""

    def __init__(self) -> None:
        self._entries: dict[str, TypedKVRegister] = {}
        self.hits: int = 0
        self.misses: int = 0

    def get(self, key: str, *, current_epoch: int) -> TypedKVRegister | None:
        entry = self._entries.get(key)
        if entry is None or entry.epoch != current_epoch:
            self.misses += 1
            return None
        self.hits += 1
        return entry

    def put(self, register: TypedKVRegister) -> None:
        self._entries[register.key] = register

    def invalidate_below(self, current_epoch: int) -> int:
        stale = [k for k, v in self._entries.items() if v.epoch < current_epoch]
        for k in stale:
            del self._entries[k]
        return len(stale)

    def clear(self) -> None:
        self._entries.clear()


TriggerFn = Callable[[int, Sequence[int], Tensor, Tensor | None], bool]


class PrefixTrieLogitsProcessor:
    """O(|out(u)|) sparse PrefixTrieACCUM logit fusion processor for 262K-vocab LLMs.

    Compatible both with `HFLVMRunner` (with access to `hidden_state`) and with standard
    HuggingFace `model.generate(..., logits_processor=[processor])` via `__call__(input_ids, scores)`.
    """

    def __init__(
        self,
        episode: PrefixTrieACCUM[Any],
        *,
        trigger_fn: TriggerFn | None = None,
        evidence_scale: float = 1.0,
        correlation: float = 0.0,
        llm_temperature: float = 1.0,
        ood_floor_eps: float = 0.0,
        use_reliability_gating: bool = True,
        prompt_length: int | None = None,
        tokenizer_adapter: TokenizerAdapterProtocol | None = None,
        enforce_whitespace_boundary: bool = False,
    ) -> None:
        if not math.isfinite(llm_temperature) or llm_temperature <= 0.0:
            raise ValueError(f"llm_temperature must be finite and > 0, got {llm_temperature!r}")
        if not math.isfinite(ood_floor_eps) or not (0.0 <= ood_floor_eps < 1.0):
            raise ValueError(f"ood_floor_eps must lie in [0, 1), got {ood_floor_eps!r}")
        self.episode = episode
        # Default trigger fires at generation step 0 (direct answer slot)
        self.trigger_fn: TriggerFn = trigger_fn or (lambda step, _ids, _sc, _h: step == 0)
        self.evidence_scale = float(evidence_scale)
        self.correlation = float(correlation)
        self.gamma_eff = correlation_tempering(correlation)
        self.llm_temperature = float(llm_temperature)
        self.ood_floor_eps = float(ood_floor_eps)
        self.use_reliability_gating = use_reliability_gating
        self._prompt_length = prompt_length
        self._tok = tokenizer_adapter
        self.enforce_whitespace_boundary = enforce_whitespace_boundary
        self._step = 0
        self._last_triggered = False
        self._last_edges: dict[int, float] = {}
        self._entity_end = 0

    def reset(self, *, prompt_length: int | None = None) -> None:
        self.episode.reset()
        self._prompt_length = prompt_length
        self._step = 0
        self._last_triggered = False
        self._last_edges = {}
        self._entity_end = 0

    def _filter_root_whitespace(
        self,
        sparse: dict[int, float],
        *,
        prev_text: str | None,
    ) -> dict[int, float]:
        """Select leading-space vs bare trie roots based on preceding whitespace boundary."""
        if (
            not self.enforce_whitespace_boundary
            or self._tok is None
            or prev_text is None
            or self.episode.phase is not EpisodePhase.ARMED
            or len(sparse) <= 1
        ):
            return sparse
        ends_with_space = (
            (not prev_text)
            or prev_text[-1].isspace()
            or prev_text[-1] in "(\"'[:>"
        )
        filtered: dict[int, float] = {}
        for tid, val in sparse.items():
            piece = self._tok.decode([tid], skip_special_tokens=False)
            starts_space = piece.startswith(" ")
            if ends_with_space != starts_space:
                filtered[tid] = val
        return filtered if filtered else sparse

    def apply_step(
        self,
        logits: Tensor,
        *,
        generated_ids: Sequence[int],
        hidden_state: Tensor | None = None,
        prev_text: str | None = None,
    ) -> tuple[Tensor, bool, dict[int, float]]:
        """Fuse sparse trie delta into 1D `logits` tensor of shape (vocab_size,)."""
        slot_triggered = (
            self.episode.phase is EpisodePhase.ARMED
            and bool(self.trigger_fn(self._step, generated_ids, logits, hidden_state))
        )
        sparse = self.episode.sparse_omega_at_step(slot_triggered=slot_triggered)
        self._last_edges = sparse
        if slot_triggered:
            sparse = self._filter_root_whitespace(sparse, prev_text=prev_text)
        self._last_triggered = slot_triggered
        if not sparse or not any(v != 0.0 for v in sparse.values()):
            return logits, slot_triggered, {}

        rel_factor = self.episode.reliability if self.use_reliability_gating else 1.0
        pi_ans = float(self.episode.pi_ans)
        omega_col = float(self.episode.omega_col)
        deadzone_eta = float(self.episode.deadzone_eta)
        tau_eff, eps_eff, rho_v3 = answerability_coupled_params(
            pi_ans,
            llm_temperature=self.llm_temperature,
            ood_floor_eps=self.ood_floor_eps,
            omega_col=omega_col,
            max_p_cond=rel_factor,
            deadzone_eta=deadzone_eta,
        )
        if rho_v3 == 0.0:
            return logits, slot_triggered, {}

        gamma_u = answerability_coupled_gamma(
            pi_ans,
            correlation=self.correlation,
            deadzone_eta=deadzone_eta,
        )
        vocab_n = int(logits.shape[-1])
        if tau_eff != 1.0 or eps_eff > 0.0:
            # Answerability-Coupled Mixture-Prior Tempered PoE (Theorem 6.2.3, eq. 6.3):
            #   tau(u) = 1 + u * (tau_llm - 1), eps(u) = u * eps_ood, gamma(u) = 1 / (1 + u * r)
            #   l_tilde(v) = log((1 - eps(u)) * softmax(l / tau(u))(v) + eps(u) / |V_allowed|)
            # Recovers exact base distribution continuously as u -> 0+.
            # Earlier HF processors may have excluded tokens with -inf.
            excluded = torch.isneginf(logits)
            log_p = F.log_softmax(logits.float() / tau_eff, dim=-1)
            if eps_eff > 0.0:
                allowed_count = (~excluded).sum(dtype=torch.float32).clamp_min(1.0)
                log_floor = math.log(eps_eff) - allowed_count.log()
                log_p = torch.logaddexp(log_p + math.log1p(-eps_eff), log_floor)
            # Restore the mask even when log_softmax had no valid choices.
            fused = log_p.masked_fill(excluded, -torch.inf)
        else:
            fused = logits.clone()

        if gamma_u != 1.0:
            fused = fused * gamma_u
        scale = gamma_u * rho_v3 * self.evidence_scale
        applied: dict[int, float] = {}
        for tid, raw_delta in sparse.items():
            if 0 <= tid < vocab_n:
                dv = scale * raw_delta
                fused[tid] = fused[tid] + dv
                applied[tid] = dv
        return fused, slot_triggered, applied

    def observe_emitted(self, token_id: int) -> EpisodePhase:
        phase = self.episode.observe_token(token_id, slot_triggered=self._last_triggered)
        self._step += 1
        # Both a terminal edge and an off-trie token can enter CONSUMED.
        # Only the former still belongs to the entity.
        if token_id in self._last_edges:
            self._entity_end = self._step
        return phase

    def __call__(self, input_ids: Tensor, scores: Tensor) -> Tensor:
        """HuggingFace `LogitsProcessor` interface (batch size 1)."""
        if input_ids.shape[0] != 1:
            raise ValueError("PrefixTrieLogitsProcessor currently supports batch_size == 1")
        seq_len = int(input_ids.shape[1])
        if self._prompt_length is None:
            self._prompt_length = seq_len
        elif seq_len > self._prompt_length:
            # Advance FSM with the token emitted on the previous HF generate step
            prev_tok = int(input_ids[0, -1].item())
            self.observe_emitted(prev_tok)

        gen_ids = [int(x) for x in input_ids[0, self._prompt_length :].tolist()]
        prev_text = None
        if (
            self.enforce_whitespace_boundary
            and self._tok is not None
            and self.episode.phase is EpisodePhase.ARMED
        ):
            prev_text = self._tok.decode(gen_ids or input_ids[0].tolist(), skip_special_tokens=False)
        fused_1d, _, _ = self.apply_step(scores[0], generated_ids=gen_ids, prev_text=prev_text)
        out = scores.clone()
        out[0] = fused_1d
        return out


def _matches_stop_string(
    stop_strings: Sequence[str],
    generated_ids: list[int],
    token_text: str,
    tokenizer: TokenizerAdapterProtocol,
    processor: PrefixTrieLogitsProcessor | None,
) -> bool:
    """Match across tokens without stopping on punctuation inside an entity."""
    start = processor._entity_end if processor is not None else 0
    if not stop_strings or start == len(generated_ids):
        return False
    # Decode together for tokenizers where individual pieces do not concatenate.
    suffix = tokenizer.decode(generated_ids[start:], skip_special_tokens=True)
    return any(s in token_text or s in suffix for s in stop_strings)


# ---------------------------------------------------------------------------
# Gemma 4 / HuggingFace CausalLM Runner with KV Cache & Hidden States
# ---------------------------------------------------------------------------


class HFLVMRunner:
    """Real Transformer / Gemma 4 runner integrating KV-cached decoding with LogitVM episodes.

    Supports `google/gemma-4-E2B-it`, `google/gemma-4-E4B-it`, `google/gemma-4-26B-A4B-it`,
    `google/gemma-4-31B-it`, and standard HuggingFace CausalLMs.
    """

    def __init__(self, model: Any, processor_or_tokenizer: Any) -> None:
        self.model = model
        self.model.eval()
        # Match adapter vocab_size to the model's actual output head dimension
        out_emb = self.model.get_output_embeddings()
        vocab_override = int(out_emb.weight.shape[0]) if out_emb is not None else None
        self.tokenizer_adapter = HFTokenizerAdapter(
            processor_or_tokenizer, vocab_size_override=vocab_override
        )
        self.eos_ids = self.tokenizer_adapter.eos_token_ids

    @classmethod
    def from_pretrained(
        cls,
        model_id: str = DEFAULT_GEMMA4_MODEL_ID,
        *,
        dtype: str | torch.dtype = "auto",
        device_map: str | Mapping[str, Any] | None = None,
        device: str | None = None,
        local_files_only: bool = False,
        token: str | bool | None = None,
    ) -> HFLVMRunner:
        """Load Gemma 4 (or any HF CausalLM) and its real tokenizer/processor."""
        from transformers import AutoModelForCausalLM, AutoProcessor, AutoTokenizer

        load_kwargs: dict[str, Any] = {"local_files_only": local_files_only}
        if token is not None:
            load_kwargs["token"] = token

        # Transformers releases differ in their annotations for the auto factories.
        load_tokenizer: Callable[..., Any] = AutoTokenizer.from_pretrained
        try:
            proc_or_tok = load_tokenizer(model_id, **load_kwargs)
        except Exception:
            load_processor: Callable[..., Any] = AutoProcessor.from_pretrained
            proc_or_tok = load_processor(model_id, **load_kwargs)

        model_kwargs: dict[str, Any] = dict(load_kwargs)
        # transformers 5.x accepts `dtype=`; fall back cleanly if needed
        chosen_dtype = dtype
        if chosen_dtype == "auto":
            if torch.cuda.is_available() or torch.backends.mps.is_available():
                chosen_dtype = torch.bfloat16
            else:
                chosen_dtype = torch.float32
        model_kwargs["dtype"] = chosen_dtype
        if device_map is not None:
            model_kwargs["device_map"] = device_map

        try:
            model: Any = AutoModelForCausalLM.from_pretrained(model_id, **model_kwargs)
        except TypeError:
            model_kwargs["torch_dtype"] = model_kwargs.pop("dtype")
            model = AutoModelForCausalLM.from_pretrained(model_id, **model_kwargs)

        if device_map is None:
            if device is None:
                if torch.cuda.is_available():
                    device = "cuda"
                elif torch.backends.mps.is_available():
                    device = "mps"
                else:
                    device = "cpu"
            model = model.to(device)

        return cls(model, proc_or_tok)

    @property
    def device(self) -> torch.device:
        param: Tensor = next(self.model.parameters())
        return param.device

    @property
    def hidden_size(self) -> int:
        cfg = self.model.config
        if hasattr(cfg, "text_config") and hasattr(cfg.text_config, "hidden_size"):
            return int(cfg.text_config.hidden_size)
        return int(cfg.hidden_size)

    @property
    def num_layers(self) -> int:
        cfg = self.model.config
        if hasattr(cfg, "text_config") and hasattr(cfg.text_config, "num_hidden_layers"):
            return int(cfg.text_config.num_hidden_layers)
        return int(getattr(cfg, "num_hidden_layers", getattr(cfg, "n_layer", 1)))

    def default_tap_layers(
        self, fractions: Sequence[float] = (0.34, 0.57, 0.74, 0.91)
    ) -> tuple[int, ...]:
        """Return depth-proportional `hidden_states` layer indices (e.g. (12,20,26,32) for 35L, (10,17,22,27) for 30L)."""
        return depth_tap_layers(self.num_layers, fractions=fractions)

    def _prepare_prompt_text(
        self,
        prompt_or_messages: str | Sequence[Mapping[str, Any]],
        *,
        enable_thinking: bool = False,
    ) -> str:
        if isinstance(prompt_or_messages, str):
            return prompt_or_messages
        return self.tokenizer_adapter.format_chat_prompt(
            prompt_or_messages, enable_thinking=enable_thinking
        )

    def _tokenize_prompt(self, prompt_text: str) -> Tensor:
        tok = self.tokenizer_adapter.tokenizer
        bos = getattr(tok, "bos_token", None)
        add_special = not (isinstance(bos, str) and bos and prompt_text.startswith(bos))
        try:
            encoded = tok(prompt_text, return_tensors="pt", add_special_tokens=add_special)
        except TypeError:
            encoded = tok(prompt_text, return_tensors="pt")
        input_ids: Tensor = encoded["input_ids"].to(self.device)
        return input_ids

    @torch.no_grad()
    def extract_hidden_states(
        self,
        prompt_or_messages: str | Sequence[Mapping[str, Any]],
        *,
        layer_index: int = -1,
        enable_thinking: bool = False,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Run one forward pass and return `(input_ids [L], hidden[layer_index] [L, H], last_logits [V])`."""
        prompt_text = self._prepare_prompt_text(
            prompt_or_messages, enable_thinking=enable_thinking
        )
        input_ids = self._tokenize_prompt(prompt_text)
        out = self.model(
            input_ids=input_ids,
            use_cache=False,
            output_hidden_states=True,
            return_dict=True,
        )
        chosen_hidden: Tensor = out.hidden_states[layer_index][0].float().cpu()
        last_logits: Tensor = out.logits[0, -1].float().cpu()
        return input_ids[0].cpu(), chosen_hidden, last_logits

    @torch.no_grad()
    def extract_prompt_token_states(
        self,
        prompt_or_messages: str | Sequence[Mapping[str, Any]],
        *,
        layer_index: int = -1,
        strip_template: bool = True,
        enable_thinking: bool = False,
    ) -> Tensor:
        """Return token-level hidden states `[L_content, H]` at `layer_index`.

        When `strip_template=True` and `prompt_or_messages` is a chat message list, slices
        strictly to the user-content token span (excluding `<bos><|turn>user\\n` and turn-end
        wrapper tokens).
        """
        ids, h_all, _ = self.extract_hidden_states(
            prompt_or_messages, layer_index=layer_index, enable_thinking=enable_thinking
        )
        content = _prompt_content_indices(
            ids.tolist(), prompt_or_messages, strip_template, self.tokenizer_adapter
        )
        return h_all[content]

    @torch.no_grad()
    def extract_multilayer_prompt_token_states(
        self,
        prompt_or_messages: str | Sequence[Mapping[str, Any]],
        *,
        layer_indices: Sequence[int] = (12, 20, 26, 32),
        strip_template: bool = True,
        enable_thinking: bool = False,
    ) -> Tensor:
        """Extract multi-layer token hidden states `[K_layers, L_content, H]` in a single forward pass."""
        prompt_text = self._prepare_prompt_text(
            prompt_or_messages, enable_thinking=enable_thinking
        )
        input_ids = self._tokenize_prompt(prompt_text)
        out = self.model(
            input_ids=input_ids,
            use_cache=False,
            output_hidden_states=True,
            return_dict=True,
        )
        content = _prompt_content_indices(
            input_ids[0].tolist(), prompt_or_messages, strip_template, self.tokenizer_adapter
        )
        layers = [out.hidden_states[idx][0, content].float().cpu() for idx in layer_indices]
        return torch.stack(layers, dim=0)

    @torch.no_grad()
    def extract_prompt_representation(
        self,
        prompt_or_messages: str | Sequence[Mapping[str, Any]],
        *,
        pooling: str = "content_mean",
        layer_index: int = -1,
        enable_thinking: bool = False,
    ) -> Tensor:
        """Extract a fixed-dimensional prompt hidden representation `h_prompt in R^H`."""
        if pooling == "content_mean":
            return self.extract_prompt_token_states(
                prompt_or_messages,
                layer_index=layer_index,
                strip_template=True,
                enable_thinking=enable_thinking,
            ).mean(dim=0)
        _, h_all, _ = self.extract_hidden_states(
            prompt_or_messages, layer_index=layer_index, enable_thinking=enable_thinking
        )
        if pooling == "last":
            return h_all[-1]
        if pooling == "mean":
            return h_all.mean(dim=0)
        raise ValueError(f"Unknown pooling mode {pooling!r}; expected 'content_mean', 'mean', or 'last'")

    @torch.no_grad()
    def compile_kv_register(
        self,
        records: Sequence[Mapping[str, Any]],
        *,
        key: str = "default",
        epoch: int = 0,
        relation_name: str = "vm_reg",
        cache: KVRegisterCache | None = None,
    ) -> TypedKVRegister:
        """Encode typed DB records into an epoch-versioned Transformer KV cache (Remark 4.3.3, §11.2).

        If `cache` already holds a `TypedKVRegister` for `(key, epoch)`, returns it immediately
        without re-running the Transformer prefill pass.
        """
        if cache is not None:
            cached = cache.get(key, current_epoch=epoch)
            if cached is not None:
                return cached

        tok = self.tokenizer_adapter.tokenizer
        bos = getattr(tok, "bos_token", None)
        bos_str = bos if isinstance(bos, str) and bos else ""
        has_gemma4_turn = "<turn|>" in self.tokenizer_adapter.decode(
            list(self.eos_ids), skip_special_tokens=False
        )
        reg_text = format_kv_register_block(
            records,
            epoch=epoch,
            relation_name=relation_name,
            bos_token=bos_str,
            use_gemma4_chat_turn=has_gemma4_turn,
        )
        reg_ids = self._tokenize_prompt(reg_text)
        t0 = time.perf_counter()
        out = self.model(input_ids=reg_ids, use_cache=True, return_dict=True)
        if self.device.type == "mps":
            torch.mps.synchronize()
        elif self.device.type == "cuda":
            torch.cuda.synchronize()
        encode_ms = (time.perf_counter() - t0) * 1000.0
        kv_cache = getattr(out, "cache", None)
        if kv_cache is None:
            kv_cache = getattr(out, "past_key_values", None)
        reg = TypedKVRegister(
            key=key,
            epoch=epoch,
            register_text=reg_text,
            num_tokens=int(reg_ids.shape[1]),
            kv_cache=kv_cache,
            encode_ms=encode_ms,
        )
        if cache is not None:
            cache.put(reg)
        return reg

    def _tokenize_suffix_for_kv_register(self, prompt_text: str) -> Tensor:
        """Tokenize query suffix after a pre-encoded KV register (stripping duplicate BOS)."""
        tok = self.tokenizer_adapter.tokenizer
        bos = getattr(tok, "bos_token", None)
        suffix = prompt_text
        if isinstance(bos, str) and bos and suffix.startswith(bos):
            suffix = suffix[len(bos) :]
        try:
            encoded = tok(suffix, return_tensors="pt", add_special_tokens=False)
        except TypeError:
            encoded = tok(suffix, return_tensors="pt")
        input_ids: Tensor = encoded["input_ids"].to(self.device)
        return input_ids

    @torch.no_grad()
    def generate_with_episode(
        self,
        prompt_or_messages: str | Sequence[Mapping[str, Any]],
        episode: PrefixTrieACCUM[Any] | None = None,
        *,
        kv_register: TypedKVRegister | None = None,
        trigger_fn: TriggerFn | None = None,
        slot_trigger: HiddenStateSlotTrigger | None = None,
        slot_threshold: float = 0.5,
        evidence_scale: float = 1.0,
        correlation: float = 0.0,
        llm_temperature: float = 1.0,
        ood_floor_eps: float = 0.0,
        use_reliability_gating: bool = True,
        max_new_tokens: int = 48,
        enable_thinking: bool = False,
        return_hidden_states: bool = False,
        stop_strings: Sequence[str] = (),
    ) -> LVMGenerationTrace:
        """Deterministic KV-cached greedy decoding with optional LVM KV-Register + PrefixTrieACCUM fusion.

        Supports three execution modes seamlessly:
        - Baseline (`episode=None, kv_register=None`)
        - Output-space grounding (`episode=trie, kv_register=None`)
        - Dual-Channel Hybrid (§11.2: `kv_register=reg` for multi-layer reasoning + `episode=trie`
          for deterministic post-COMMIT entity realization)
        """
        prompt_text = self._prepare_prompt_text(
            prompt_or_messages, enable_thinking=enable_thinking
        )
        kv_clone_ms = 0.0
        kv_reg_tokens = 0
        past_cache: Any = None
        if kv_register is not None:
            t_c0 = time.perf_counter()
            past_cache = kv_register.clone_cache()
            kv_clone_ms = (time.perf_counter() - t_c0) * 1000.0
            kv_reg_tokens = kv_register.num_tokens
            input_ids = self._tokenize_suffix_for_kv_register(prompt_text)
        else:
            input_ids = self._tokenize_prompt(prompt_text)

        prev_h_box: list[Tensor | None] = [None]
        effective_trigger_fn: TriggerFn | None = trigger_fn
        if effective_trigger_fn is None and slot_trigger is not None:
            trig_mod = slot_trigger

            def _auto_trig(
                _step: int,
                _ids: Sequence[int],
                _logits: Tensor,
                h_t: Tensor | None,
            ) -> bool:
                assert h_t is not None
                hc = h_t.cpu()
                prev_h = prev_h_box[0]
                decision = trig_mod.predict(hc, prev_hidden=prev_h, threshold=slot_threshold)
                prev_h_box[0] = hc
                return decision

            effective_trigger_fn = _auto_trig

        processor: PrefixTrieLogitsProcessor | None = None
        if episode is not None:
            episode.reset()
            processor = PrefixTrieLogitsProcessor(
                episode,
                trigger_fn=effective_trigger_fn,
                evidence_scale=evidence_scale,
                correlation=correlation,
                llm_temperature=llm_temperature,
                ood_floor_eps=ood_floor_eps,
                use_reliability_gating=use_reliability_gating,
                prompt_length=int(input_ids.shape[1]) + kv_reg_tokens,
                tokenizer_adapter=self.tokenizer_adapter,
                enforce_whitespace_boundary=True,
            )

        generated_ids: list[int] = []
        steps: list[StepRecord] = []
        cur_input = input_ids
        need_hidden = return_hidden_states or (
            processor is not None and effective_trigger_fn is not None
        )
        fwd_params = inspect.signature(self.model.forward).parameters
        cache_kwarg = "cache" if "cache" in fwd_params else "past_key_values"

        for step_idx in range(max_new_tokens):
            fwd_kwargs: dict[str, Any] = {
                "input_ids": cur_input,
                "use_cache": True,
                "output_hidden_states": need_hidden,
                "return_dict": True,
            }
            if past_cache is not None:
                fwd_kwargs[cache_kwarg] = past_cache
            out = self.model(**fwd_kwargs)
            past_cache = getattr(out, "cache", None)
            if past_cache is None:
                past_cache = getattr(out, "past_key_values", None)
            base_logits: Tensor = out.logits[0, -1].float()
            h_t: Tensor | None = None
            if need_hidden and out.hidden_states:
                last_layer = out.hidden_states[-1][0]
                if step_idx == 0 and slot_trigger is not None and last_layer.shape[0] >= 2:
                    prev_h_box[0] = last_layer[-2].float().cpu()
                h_t = last_layer[-1].float()

            base_top1_val, base_top1_idx = torch.max(base_logits, dim=-1)
            base_top1_id = int(base_top1_idx.item())
            base_top1_logit = float(base_top1_val.item())

            if processor is not None:
                phase_before = processor.episode.phase
                prev_text = (
                    self.tokenizer_adapter.decode(generated_ids, skip_special_tokens=False)
                    if generated_ids
                    else prompt_text
                )
                fused_logits, slot_triggered, applied = processor.apply_step(
                    base_logits,
                    generated_ids=generated_ids,
                    hidden_state=h_t,
                    prev_text=prev_text,
                )
            else:
                phase_before = EpisodePhase.CONSUMED
                fused_logits = base_logits
                slot_triggered = False
                applied = {}

            chosen_val, chosen_idx = torch.max(fused_logits, dim=-1)
            chosen_id = int(chosen_idx.item())
            chosen_logit = float(chosen_val.item())

            if processor is not None:
                phase_after = processor.observe_emitted(chosen_id)
            else:
                phase_after = EpisodePhase.CONSUMED

            tok_text = self.tokenizer_adapter.decode([chosen_id], skip_special_tokens=False)
            steps.append(
                StepRecord(
                    step=step_idx,
                    token_id=chosen_id,
                    token_text=tok_text,
                    slot_triggered=slot_triggered,
                    phase_before=phase_before,
                    phase_after=phase_after,
                    base_top1_id=base_top1_id,
                    base_top1_logit=base_top1_logit,
                    fused_chosen_logit=chosen_logit,
                    db_delta_applied=applied.get(chosen_id, 0.0),
                    overrode_base=(chosen_id != base_top1_id),
                )
            )

            if chosen_id in self.eos_ids:
                break

            generated_ids.append(chosen_id)
            if _matches_stop_string(
                stop_strings, generated_ids, tok_text, self.tokenizer_adapter, processor
            ):
                break

            cur_input = torch.tensor([[chosen_id]], dtype=input_ids.dtype, device=self.device)

        gen_text = self.tokenizer_adapter.decode(generated_ids, skip_special_tokens=True)
        return LVMGenerationTrace(
            prompt_text=prompt_text,
            generated_text=gen_text,
            generated_token_ids=generated_ids,
            steps=steps,
            kv_register_tokens=kv_reg_tokens,
            kv_clone_ms=kv_clone_ms,
        )

    @torch.no_grad()
    def generate_hybrid(
        self,
        prompt_or_messages: str | Sequence[Mapping[str, Any]],
        *,
        kv_register: TypedKVRegister,
        episode: PrefixTrieACCUM[Any] | None = None,
        trigger_fn: TriggerFn | None = None,
        slot_trigger: HiddenStateSlotTrigger | None = None,
        slot_threshold: float = 0.5,
        evidence_scale: float = 1.0,
        correlation: float = 0.0,
        llm_temperature: float = 4.0,
        ood_floor_eps: float = 0.01,
        use_reliability_gating: bool = True,
        max_new_tokens: int = 64,
        enable_thinking: bool = False,
        stop_strings: Sequence[str] = (),
    ) -> LVMGenerationTrace:
        """Convenience wrapper for dual-channel Hybrid LVM execution (KV Register + ACCUM_TRIE, §11.2)."""
        return self.generate_with_episode(
            prompt_or_messages,
            episode=episode,
            kv_register=kv_register,
            trigger_fn=trigger_fn,
            slot_trigger=slot_trigger,
            slot_threshold=slot_threshold,
            evidence_scale=evidence_scale,
            correlation=correlation,
            llm_temperature=llm_temperature,
            ood_floor_eps=ood_floor_eps,
            use_reliability_gating=use_reliability_gating,
            max_new_tokens=max_new_tokens,
            enable_thinking=enable_thinking,
            stop_strings=stop_strings,
        )
