#
# Logit Virtual Machine
#
# Copyright (c) 2023-2026 Cognica, Inc.
#

"""Unit tests for depth-proportional layer tapping, channel-tag whitespace boundaries, and llama.cpp bridge."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from logit_vm import LogitRelation, PrefixTrieACCUM, RelationKind, SimpleTokenizer
from logit_vm.hf import PrefixTrieLogitsProcessor, default_surface_forms, depth_tap_layers
from logit_vm.llama_cpp import (
    _BRIDGE_LIB,
    _BRIDGE_SRC,
    _get_bridge,
    _resolve_bridge_output_path,
    _shared_lib_suffix,
)


def test_depth_tap_layers_maps_e2b_and_26b_proportionally() -> None:
    # Gemma 4 E2B (35 layers) -> exact historical (12, 20, 26, 32)
    assert depth_tap_layers(35) == (12, 20, 26, 32)
    # Gemma 4 26B-A4B (30 layers) -> valid strictly in [1, 30]
    taps_26b = depth_tap_layers(30)
    assert taps_26b == (10, 17, 22, 27)
    assert all(1 <= idx <= 30 for idx in taps_26b)
    # Minimal 1-layer model stays clamped in [1, 1]
    assert depth_tap_layers(1) == (1, 1, 1, 1)


class _FakeAdapter:
    def __init__(self, tok: SimpleTokenizer) -> None:
        self._tok = tok

    @property
    def vocab_size(self) -> int:
        return self._tok.vocab_size

    @property
    def eos_token_ids(self) -> frozenset[int]:
        return frozenset()

    def encode(self, text: str) -> list[int]:
        return list(self._tok.encode(text))

    def decode(self, token_ids: list[int], *, skip_special_tokens: bool = False) -> str:
        del skip_special_tokens
        return self._tok.decode(token_ids)

    def format_chat_prompt(
        self,
        messages: list[dict[str, str]],
        *,
        enable_thinking: bool = False,
        add_generation_prompt: bool = True,
    ) -> str:
        del messages, enable_thinking, add_generation_prompt
        return ""


def test_root_whitespace_boundary_treats_channel_close_as_turn_start() -> None:
    """After Gemma 4 `<|channel>thought\\n<channel|>`, bare entity root (no leading space) is chosen."""
    tok = SimpleTokenizer(["Paris", "Valoria", " Valoria"])
    adapter = _FakeAdapter(tok)
    rel = LogitRelation(
        weights={"Valoria": 10.0},
        kind=RelationKind.EVIDENCE,
        e_null=-1.0,
        reliability=0.99,
    )
    trie = PrefixTrieACCUM.from_relation(rel, tok, surface_forms=default_surface_forms)
    proc = PrefixTrieLogitsProcessor(
        trie,
        evidence_scale=1.0,
        llm_temperature=4.0,
        ood_floor_eps=0.01,
        tokenizer_adapter=adapter,  # type: ignore[arg-type]
        enforce_whitespace_boundary=True,
    )
    logits = torch.zeros(tok.vocab_size, dtype=torch.float32)
    logits[tok.encode("Paris")[0]] = 8.0

    # Turn-start ending with `<channel|>` should select bare `"Valoria"` (not `" Valoria"`)
    _, triggered, applied = proc.apply_step(
        logits,
        generated_ids=[],
        prev_text="<bos><|turn>user\nCapital?<turn|>\n<|turn>model\n<|channel>thought\n<channel|>",
    )
    assert triggered
    bare_id = tok.encode("Valoria")[0]
    spaced_id = tok.encode(" Valoria")[0]
    assert bare_id in applied
    assert spaced_id not in applied


def test_llama_bridge_source_and_symbols() -> None:
    """Verify native C bridge source exists and, if compiled, binds all required ctypes symbols."""
    assert _BRIDGE_SRC.exists()
    if _BRIDGE_LIB.exists():
        lib = _get_bridge()
        for sym in (
            "lvm_llama_open",
            "lvm_llama_close",
            "lvm_llama_tokenize",
            "lvm_llama_decode_tokens",
            "lvm_llama_get_logits_ith",
            "lvm_llama_get_embeddings_ith",
            "lvm_llama_extract_layers",
            "lvm_llama_state_seq_get_data",
            "lvm_llama_state_seq_set_data",
        ):
            assert hasattr(lib, sym), f"Missing C bridge symbol: {sym}"


def test_llama_bridge_suffix_and_readonly_site_packages_cache_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify OS-aware shared library suffix and read-only site-packages cache fallback."""
    assert _shared_lib_suffix("darwin") == ".dylib"
    assert _shared_lib_suffix("linux") == ".so"
    assert _shared_lib_suffix("win32") == ".dll"

    pkg_dir = tmp_path / "ro_site_packages" / "logit_vm"
    pkg_dir.mkdir(parents=True)
    src = pkg_dir / "_llama_bridge.c"
    src.write_text("/* stub */\n", encoding="utf-8")

    # Writable package dir -> builds in-place when no cache override is set
    monkeypatch.delenv("LVM_BRIDGE_CACHE_DIR", raising=False)
    in_place = _resolve_bridge_output_path(src, platform_name="linux")
    assert in_place == pkg_dir / "_llama_bridge.so"

    # Simulate read-only site-packages -> falls back to XDG_CACHE_HOME/logit_vm with content hash
    xdg_dir = tmp_path / "xdg_cache"
    monkeypatch.setenv("XDG_CACHE_HOME", str(xdg_dir))
    real_access = __import__("os").access
    monkeypatch.setattr(
        "logit_vm.llama_cpp.os.access",
        lambda path, mode: False if Path(path) == pkg_dir else real_access(path, mode),
    )
    fallback = _resolve_bridge_output_path(src, platform_name="linux")
    assert fallback.parent == xdg_dir / "logit_vm"
    assert fallback.name.startswith("_llama_bridge_") and fallback.suffix == ".so"

    # Explicit LVM_BRIDGE_CACHE_DIR takes precedence even when package dir is writable
    custom_cache = tmp_path / "custom_cache"
    monkeypatch.setenv("LVM_BRIDGE_CACHE_DIR", str(custom_cache))
    explicit = _resolve_bridge_output_path(src, platform_name="darwin")
    assert explicit.parent == custom_cache and explicit.suffix == ".dylib"

