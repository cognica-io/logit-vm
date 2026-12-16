#
# Logit Virtual Machine
#
# Copyright (c) 2023-2026 Cognica, Inc.
#

"""Native llama.cpp (GGUF / Metal GPU) runner for Logit Virtual Machines.

Provides a drop-in compatible twin of `HFLVMRunner` (`LlamaCppLVMRunner`) backed by
`libllama` via a lightweight C bridge (`_llama_bridge.c` -> `_llama_bridge.dylib`), enabling:
- Full-vocabulary raw logit access (`float32[V]`) at every KV-cached decoding step for
  exact `PrefixTrieACCUM` and Theorem 7.5.3 answerability-coupled logit fusion.
- Single-pass multi-layer prompt hidden-state extraction (native `llama_get_embeddings_layer_inp`
  with transparent `cb_eval` fallback) for neural compilers, `VERIFY_WITNESS`, `CountPrior`,
  and autonomous `WRITE`/`COMMIT` RL policies.
- Serialized sequence KV-cache snapshots for epoch-versioned `TypedKVRegister` (Suite H).
- Running quantized Gemma 4 MoE (`gemma-4-26B-A4B-it-UD-Q8_K_XL.gguf` / `UD-Q4_K_XL.gguf`)
  natively on Apple Silicon Metal GPU without extra model downloads.
"""

from __future__ import annotations

import contextlib
import ctypes
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

# PyTorch and Homebrew libggml each bundle libomp.dylib on macOS; allow coexistence safely.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch import Tensor  # noqa: E402

from logit_vm.accum import EpisodePhase, PrefixTrieACCUM  # noqa: E402
from logit_vm.hf import (  # noqa: E402
    HiddenStateSlotTrigger,
    KVRegisterCache,
    LVMGenerationTrace,
    PrefixTrieLogitsProcessor,
    StepRecord,
    TriggerFn,
    TypedKVRegister,
    depth_tap_layers,
    format_kv_register_block,
)

DEFAULT_GEMMA4_26B_Q4_FILENAME: str = "gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf"
DEFAULT_GEMMA4_26B_Q8_FILENAME: str = "gemma-4-26B-A4B-it-UD-Q8_K_XL.gguf"

def _shared_lib_suffix(platform_name: str | None = None) -> str:
    plat = sys.platform if platform_name is None else platform_name
    if plat == "darwin":
        return ".dylib"
    if plat in ("win32", "cygwin"):
        return ".dll"
    return ".so"


_BRIDGE_SRC = Path(__file__).with_name("_llama_bridge.c")
_BRIDGE_LIB = Path(__file__).with_name(f"_llama_bridge{_shared_lib_suffix()}")
_LOADED_BRIDGE: ctypes.CDLL | None = None


def _resolve_bridge_output_path(
    src_path: Path | None = None,
    *,
    cache_dir: Path | None = None,
    platform_name: str | None = None,
) -> Path:
    """Resolve a writable output path for the JIT-compiled llama.cpp bridge library.

    Uses the in-package directory when writable (standard editable/venv installs) and
    automatically falls back to a content-hashed cache directory (`LVM_BRIDGE_CACHE_DIR`,
    `XDG_CACHE_HOME/logit_vm`, `~/.cache/logit_vm`, or system temp dir) when installed
    into a read-only `site-packages` location.
    """
    src = _BRIDGE_SRC if src_path is None else src_path
    suffix = _shared_lib_suffix(platform_name)
    default_name = f"_llama_bridge{suffix}"

    explicit_cache = cache_dir
    if explicit_cache is None and os.environ.get("LVM_BRIDGE_CACHE_DIR"):
        explicit_cache = Path(os.environ["LVM_BRIDGE_CACHE_DIR"])

    if explicit_cache is None and os.access(src.parent, os.W_OK):
        return src.parent / default_name

    digest = hashlib.sha256(src.read_bytes()).hexdigest()[:12] if src.exists() else "nosrc"
    hashed_name = f"_llama_bridge_{digest}{suffix}"

    candidates: list[Path] = []
    if explicit_cache is not None:
        candidates.append(explicit_cache)
    else:
        xdg = os.environ.get("XDG_CACHE_HOME")
        if xdg:
            candidates.append(Path(xdg) / "logit_vm")
        candidates.append(Path.home() / ".cache" / "logit_vm")
        candidates.append(Path(tempfile.gettempdir()) / "logit_vm")

    for cand_dir in candidates:
        try:
            cand_dir.mkdir(parents=True, exist_ok=True)
            if os.access(cand_dir, os.W_OK):
                return cand_dir / hashed_name
        except OSError:
            continue

    raise PermissionError(
        f"No writable directory found to compile {src.name}; set LVM_BRIDGE_CACHE_DIR."
    )


def _find_c_compiler() -> str:
    env_cc = os.environ.get("CC")
    if env_cc:
        resolved = shutil.which(env_cc)
        if resolved:
            return resolved
        if Path(env_cc).is_file():
            return env_cc
    for name in ("clang", "cc", "gcc"):
        resolved = shutil.which(name)
        if resolved:
            return resolved
    raise FileNotFoundError(
        "Could not locate a C compiler (clang/cc/gcc) to build _llama_bridge.c. Set CC or install clang/gcc."
    )


def _find_llama_prefixes() -> tuple[Path, Path]:
    """Locate llama.cpp and ggml include/lib roots (LLAMA_CPP_PREFIX, Homebrew, or /usr)."""
    env_prefix = os.environ.get("LLAMA_CPP_PREFIX")
    candidates: list[Path] = []
    if env_prefix:
        candidates.append(Path(env_prefix))
    candidates.extend(
        [
            Path("/opt/homebrew/opt/llama.cpp"),
            Path("/usr/local/opt/llama.cpp"),
            Path("/opt/homebrew"),
            Path("/usr/local"),
            Path("/usr"),
        ]
    )
    llama_root: Path | None = None
    for cand in candidates:
        if (cand / "include" / "llama.h").exists() and (cand / "lib").exists():
            llama_root = cand
            break
    if llama_root is None:
        raise FileNotFoundError(
            "Could not locate llama.h / libllama. Install llama.cpp (e.g., `brew install llama.cpp`) "
            "or set LLAMA_CPP_PREFIX."
        )

    ggml_candidates = [
        llama_root,
        Path("/opt/homebrew/opt/ggml"),
        Path("/opt/homebrew"),
        Path("/usr/local/opt/ggml"),
        Path("/usr/local"),
        Path("/usr"),
    ]
    ggml_root: Path | None = None
    for cand in ggml_candidates:
        if (cand / "include" / "ggml.h").exists():
            ggml_root = cand
            break
    if ggml_root is None:
        ggml_root = llama_root
    return llama_root, ggml_root


def build_llama_bridge(*, force: bool = False, cache_dir: Path | None = None) -> Path:
    """Compile `_llama_bridge.c` against the installed `llama.cpp` headers/libraries."""
    if not _BRIDGE_SRC.exists():
        raise FileNotFoundError(f"Missing native C bridge source: {_BRIDGE_SRC}")

    src_mtime = _BRIDGE_SRC.stat().st_mtime
    if (
        not force
        and cache_dir is None
        and not os.environ.get("LVM_BRIDGE_CACHE_DIR")
        and _BRIDGE_LIB.exists()
        and _BRIDGE_LIB.stat().st_mtime >= src_mtime
    ):
        return _BRIDGE_LIB

    out_path = _resolve_bridge_output_path(_BRIDGE_SRC, cache_dir=cache_dir)
    if not force and out_path.exists() and out_path.stat().st_mtime >= src_mtime:
        return out_path

    compiler = _find_c_compiler()
    llama_root, ggml_root = _find_llama_prefixes()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = out_path.with_name(f".{out_path.name}.{os.getpid()}.tmp")
    cmd = [
        compiler,
        "-O2",
        "-std=c11",
        "-Wall",
        "-Wextra",
        "-shared",
        "-fPIC",
        f"-I{llama_root / 'include'}",
        f"-I{ggml_root / 'include'}",
        f"-L{llama_root / 'lib'}",
        f"-L{ggml_root / 'lib'}",
        f"-Wl,-rpath,{llama_root / 'lib'}",
        f"-Wl,-rpath,{ggml_root / 'lib'}",
        "-lllama",
        "-lggml",
        "-lggml-base",
        str(_BRIDGE_SRC),
        "-o",
        str(tmp_out),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        with contextlib.suppress(OSError):
            tmp_out.unlink()
        raise RuntimeError(
            f"Failed to compile {_BRIDGE_SRC.name} (exit {proc.returncode}):\n{proc.stderr}"
        )
    os.replace(tmp_out, out_path)
    return out_path


def _get_bridge() -> ctypes.CDLL:
    """Load and bind ctypes signatures for `_llama_bridge.dylib` (singleton)."""
    global _LOADED_BRIDGE
    if _LOADED_BRIDGE is not None:
        return _LOADED_BRIDGE

    lib_path = build_llama_bridge(force=False)
    lib = ctypes.CDLL(str(lib_path))

    c_void_p = ctypes.c_void_p
    c_char_p = ctypes.c_char_p
    c_int32 = ctypes.c_int32
    c_size_t = ctypes.c_size_t
    c_bool = ctypes.c_bool
    c_float_p = ctypes.POINTER(ctypes.c_float)
    c_int32_p = ctypes.POINTER(ctypes.c_int32)
    c_uint8_p = ctypes.POINTER(ctypes.c_uint8)

    lib.lvm_llama_set_quiet.argtypes = [c_bool]
    lib.lvm_llama_set_quiet.restype = None

    lib.lvm_llama_open.argtypes = [c_char_p, c_int32, c_int32, c_int32, c_int32, c_int32]
    lib.lvm_llama_open.restype = c_void_p

    lib.lvm_llama_close.argtypes = [c_void_p]
    lib.lvm_llama_close.restype = None

    for fn_name in (
        "lvm_llama_n_vocab",
        "lvm_llama_n_embd",
        "lvm_llama_n_embd_out",
        "lvm_llama_n_layer",
        "lvm_llama_n_ctx",
        "lvm_llama_n_batch",
        "lvm_llama_bos",
        "lvm_llama_eos",
        "lvm_llama_eot",
    ):
        fn = getattr(lib, fn_name)
        fn.argtypes = [c_void_p]
        fn.restype = c_int32

    lib.lvm_llama_is_eog.argtypes = [c_void_p, c_int32]
    lib.lvm_llama_is_eog.restype = c_bool

    lib.lvm_llama_is_control.argtypes = [c_void_p, c_int32]
    lib.lvm_llama_is_control.restype = c_bool

    lib.lvm_llama_chat_template.argtypes = [c_void_p]
    lib.lvm_llama_chat_template.restype = c_char_p

    lib.lvm_llama_model_desc.argtypes = [c_void_p, c_char_p, c_int32]
    lib.lvm_llama_model_desc.restype = c_int32

    lib.lvm_llama_tokenize.argtypes = [
        c_void_p,
        c_char_p,
        c_int32,
        c_int32_p,
        c_int32,
        c_bool,
        c_bool,
    ]
    lib.lvm_llama_tokenize.restype = c_int32

    lib.lvm_llama_token_to_piece.argtypes = [c_void_p, c_int32, c_char_p, c_int32, c_bool]
    lib.lvm_llama_token_to_piece.restype = c_int32

    lib.lvm_llama_detokenize.argtypes = [
        c_void_p,
        c_int32_p,
        c_int32,
        c_char_p,
        c_int32,
        c_bool,
        c_bool,
    ]
    lib.lvm_llama_detokenize.restype = c_int32

    lib.lvm_llama_memory_clear.argtypes = [c_void_p]
    lib.lvm_llama_memory_clear.restype = None

    lib.lvm_llama_seq_rm.argtypes = [c_void_p, c_int32, c_int32, c_int32]
    lib.lvm_llama_seq_rm.restype = c_bool

    lib.lvm_llama_seq_cp.argtypes = [c_void_p, c_int32, c_int32, c_int32, c_int32]
    lib.lvm_llama_seq_cp.restype = None

    lib.lvm_llama_state_seq_get_size.argtypes = [c_void_p, c_int32]
    lib.lvm_llama_state_seq_get_size.restype = c_size_t

    lib.lvm_llama_state_seq_get_data.argtypes = [c_void_p, c_uint8_p, c_size_t, c_int32]
    lib.lvm_llama_state_seq_get_data.restype = c_size_t

    lib.lvm_llama_state_seq_set_data.argtypes = [c_void_p, c_uint8_p, c_size_t, c_int32]
    lib.lvm_llama_state_seq_set_data.restype = c_size_t

    lib.lvm_llama_decode_tokens.argtypes = [
        c_void_p,
        c_int32_p,
        c_int32,
        c_int32,
        c_int32,
        c_bool,
        c_bool,
    ]
    lib.lvm_llama_decode_tokens.restype = c_int32

    lib.lvm_llama_get_logits_ith.argtypes = [c_void_p, c_int32]
    lib.lvm_llama_get_logits_ith.restype = c_float_p

    lib.lvm_llama_get_embeddings_ith.argtypes = [c_void_p, c_int32]
    lib.lvm_llama_get_embeddings_ith.restype = c_float_p

    lib.lvm_llama_extract_layers.argtypes = [
        c_void_p,
        c_int32_p,
        c_int32,
        c_int32_p,
        c_int32,
        c_float_p,
        c_float_p,
    ]
    lib.lvm_llama_extract_layers.restype = c_int32

    _LOADED_BRIDGE = lib
    return lib


class LlamaCppTokenizerAdapter:
    """Tokenizer adapter wrapping a loaded `libllama` GGUF vocabulary.

    Satisfies `TokenizerProtocol` and `TokenizerAdapterProtocol` for seamless use with
    `PrefixTrieACCUM` and `PrefixTrieLogitsProcessor`.
    """

    def __init__(self, lib: ctypes.CDLL, handle: int) -> None:
        self._lib = lib
        self._handle = handle
        self._vocab_size = int(lib.lvm_llama_n_vocab(handle))
        self._bos_id = int(lib.lvm_llama_bos(handle))
        self._eos_id = int(lib.lvm_llama_eos(handle))
        self._eot_id = int(lib.lvm_llama_eot(handle))
        raw_tmpl = lib.lvm_llama_chat_template(handle)
        self._chat_template: str = (
            raw_tmpl.decode("utf-8", errors="replace") if raw_tmpl is not None else ""
        )
        self._bos_token: str = (
            self._token_to_piece(self._bos_id, special=True) if self._bos_id >= 0 else ""
        )
        self._eos_ids: frozenset[int] = self._discover_eog_ids()

    def _discover_eog_ids(self) -> frozenset[int]:
        ids: set[int] = set()
        for tid in (self._eos_id, self._eot_id):
            if tid >= 0:
                ids.add(tid)
        # Scan low control-token range (fast) and explicit Gemma / ChatML stop tokens
        for tid in range(min(1024, self._vocab_size)):
            if bool(self._lib.lvm_llama_is_eog(self._handle, tid)):
                ids.add(tid)
        for special_str in ("<turn|>", "<end_of_turn>", "<eos>", "<|im_end|>", "<|eot_id|>"):
            toks = self.encode(special_str, add_special=False, parse_special=True)
            if len(toks) == 1 and bool(self._lib.lvm_llama_is_eog(self._handle, toks[0])):
                ids.add(toks[0])
        return frozenset(ids)

    @property
    def vocab_size(self) -> int:
        return self._vocab_size

    @property
    def bos_token(self) -> str:
        return self._bos_token

    @property
    def bos_token_id(self) -> int:
        return self._bos_id

    @property
    def eos_token_ids(self) -> frozenset[int]:
        return self._eos_ids

    @property
    def chat_template(self) -> str:
        return self._chat_template

    def encode(
        self,
        text: str,
        *,
        add_special: bool = False,
        parse_special: bool = False,
    ) -> list[int]:
        if not text:
            return []
        data = text.encode("utf-8")
        cap = max(32, len(data) + 16)
        buf = (ctypes.c_int32 * cap)()
        n = int(
            self._lib.lvm_llama_tokenize(
                self._handle, data, len(data), buf, cap, add_special, parse_special
            )
        )
        if n < 0:
            needed = -n
            buf = (ctypes.c_int32 * needed)()
            n = int(
                self._lib.lvm_llama_tokenize(
                    self._handle, data, len(data), buf, needed, add_special, parse_special
                )
            )
        if n < 0:
            raise RuntimeError(f"llama_tokenize failed with code {n} on text of len {len(data)}")
        return [int(buf[i]) for i in range(n)]

    def _token_to_piece(self, token_id: int, *, special: bool = True) -> str:
        cap = 128
        buf = ctypes.create_string_buffer(cap)
        n = int(self._lib.lvm_llama_token_to_piece(self._handle, int(token_id), buf, cap, special))
        if n < 0:
            cap = -n + 16
            buf = ctypes.create_string_buffer(cap)
            n = int(
                self._lib.lvm_llama_token_to_piece(self._handle, int(token_id), buf, cap, special)
            )
        if n <= 0:
            return ""
        return buf.raw[:n].decode("utf-8", errors="replace")

    def decode(self, token_ids: Sequence[int], *, skip_special_tokens: bool = False) -> str:
        if not token_ids:
            return ""
        if len(token_ids) == 1:
            tid = int(token_ids[0])
            if skip_special_tokens and bool(self._lib.lvm_llama_is_control(self._handle, tid)):
                return ""
            return self._token_to_piece(tid, special=not skip_special_tokens)

        arr = (ctypes.c_int32 * len(token_ids))(*[int(t) for t in token_ids])
        cap = max(128, len(token_ids) * 16)
        buf = ctypes.create_string_buffer(cap)
        n = int(
            self._lib.lvm_llama_detokenize(
                self._handle,
                arr,
                len(token_ids),
                buf,
                cap,
                skip_special_tokens,
                not skip_special_tokens,
            )
        )
        if n < 0:
            cap = -n + 16
            buf = ctypes.create_string_buffer(cap)
            n = int(
                self._lib.lvm_llama_detokenize(
                    self._handle,
                    arr,
                    len(token_ids),
                    buf,
                    cap,
                    skip_special_tokens,
                    not skip_special_tokens,
                )
            )
        if n <= 0:
            return ""
        return buf.raw[:n].decode("utf-8", errors="replace")

    def format_chat_prompt(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        enable_thinking: bool = False,
        add_generation_prompt: bool = True,
    ) -> str:
        """Apply exact Gemma 4 (or GGUF Jinja) chat template cleanly."""
        if "<|turn>" in self._chat_template:
            parts: list[str] = [self._bos_token or "<bos>"]
            msgs = list(messages)
            if enable_thinking:
                if msgs and msgs[0].get("role") == "system":
                    sys_content = f"<|think|>\n{msgs[0].get('content', '')}"
                    parts.append(f"<|turn>system\n{sys_content}<turn|>\n")
                    msgs = msgs[1:]
                else:
                    parts.append("<|turn>system\n<|think|>\n<turn|>\n")
            for m in msgs:
                role = str(m.get("role", "user"))
                if role == "assistant":
                    role = "model"
                content = str(m.get("content", ""))
                parts.append(f"<|turn>{role}\n{content}<turn|>\n")
            if add_generation_prompt:
                parts.append("<|turn>model\n")
                if not enable_thinking and "<|channel>thought" in self._chat_template:
                    parts.append("<|channel>thought\n<channel|>")
            return "".join(parts)

        if self._chat_template:
            with contextlib.suppress(Exception):
                from jinja2 import BaseLoader, Environment

                env = Environment(loader=BaseLoader())
                tmpl = env.from_string(self._chat_template)
                return str(
                    tmpl.render(
                        messages=list(messages),
                        add_generation_prompt=add_generation_prompt,
                        enable_thinking=enable_thinking,
                        bos_token=self._bos_token,
                        eos_token=self._token_to_piece(self._eos_id, special=True)
                        if self._eos_id >= 0
                        else "",
                    )
                )

        return "\n".join(f"{m['role']}: {m['content']}" for m in messages) + "\nassistant: "


class LlamaCppLVMRunner:
    """GGUF / Metal GPU runner integrating KV-cached `libllama` decoding with LogitVM episodes.

    Drop-in compatible with `HFLVMRunner` for all LVM v3 experiments (Suites G, G8, G9, H, M, S2).
    """

    def __init__(
        self,
        model_path: str | Path,
        *,
        n_ctx: int = 4096,
        n_batch: int = 1024,
        n_gpu_layers: int = -1,
        n_threads: int = 0,
        n_seq_max: int = 2,
        quiet: bool = True,
    ) -> None:
        self.model_path = Path(model_path).expanduser().resolve()
        if not self.model_path.exists():
            raise FileNotFoundError(f"GGUF model file not found: {self.model_path}")

        self._lib = _get_bridge()
        self._lib.lvm_llama_set_quiet(bool(quiet))
        handle = self._lib.lvm_llama_open(
            str(self.model_path).encode("utf-8"),
            int(n_ctx),
            int(n_batch),
            int(n_gpu_layers),
            int(n_threads),
            int(n_seq_max),
        )
        if not handle:
            raise RuntimeError(f"Failed to load GGUF model via libllama: {self.model_path}")
        self._handle: int | None = int(handle)
        self._n_vocab = int(self._lib.lvm_llama_n_vocab(self._handle))
        self._n_embd = int(self._lib.lvm_llama_n_embd(self._handle))
        self._n_layer = int(self._lib.lvm_llama_n_layer(self._handle))
        self._n_ctx = int(self._lib.lvm_llama_n_ctx(self._handle))
        self._n_batch = int(self._lib.lvm_llama_n_batch(self._handle))

        desc_buf = ctypes.create_string_buffer(256)
        self._lib.lvm_llama_model_desc(self._handle, desc_buf, 256)
        self.model_desc: str = desc_buf.value.decode("utf-8", errors="replace")

        self.tokenizer_adapter = LlamaCppTokenizerAdapter(self._lib, self._handle)
        self.eos_ids = self.tokenizer_adapter.eos_token_ids

    @classmethod
    def from_gguf(
        cls,
        model_path: str | Path | None = None,
        *,
        n_ctx: int = 4096,
        n_batch: int = 1024,
        n_gpu_layers: int = -1,
        n_threads: int = 0,
        n_seq_max: int = 2,
        quiet: bool = True,
    ) -> LlamaCppLVMRunner:
        """Load a local GGUF checkpoint from `model_path` or `LVM_GGUF_PATH`."""
        resolved = model_path if model_path is not None else os.environ.get("LVM_GGUF_PATH")
        if not resolved:
            raise ValueError(
                "No GGUF model path provided; pass `model_path` or set the `LVM_GGUF_PATH` "
                "environment variable."
            )
        return cls(
            resolved,
            n_ctx=n_ctx,
            n_batch=n_batch,
            n_gpu_layers=n_gpu_layers,
            n_threads=n_threads,
            n_seq_max=n_seq_max,
            quiet=quiet,
        )

    def close(self) -> None:
        if self._handle is not None:
            self._lib.lvm_llama_close(self._handle)
            self._handle = None

    def __enter__(self) -> LlamaCppLVMRunner:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def __del__(self) -> None:
        with contextlib.suppress(Exception):
            self.close()

    def _require_handle(self) -> int:
        if self._handle is None:
            raise RuntimeError("LlamaCppLVMRunner has been closed.")
        return self._handle

    @property
    def device(self) -> torch.device:
        return torch.device("cpu")

    @property
    def hidden_size(self) -> int:
        return self._n_embd

    @property
    def num_layers(self) -> int:
        return self._n_layer

    @property
    def vocab_size(self) -> int:
        return self._n_vocab

    def default_tap_layers(
        self, fractions: Sequence[float] = (0.34, 0.57, 0.74, 0.91)
    ) -> tuple[int, ...]:
        """Return depth-proportional `hidden_states` indices in `[1, num_layers]`."""
        return depth_tap_layers(self._n_layer, fractions=fractions)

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

    def _tokenize_prompt(self, prompt_text: str) -> list[int]:
        bos = self.tokenizer_adapter.bos_token
        has_bos = bool(bos) and prompt_text.startswith(bos)
        return self.tokenizer_adapter.encode(
            prompt_text,
            add_special=not has_bos,
            parse_special=True,
        )

    def _tokenize_suffix_for_kv_register(self, prompt_text: str) -> list[int]:
        bos = self.tokenizer_adapter.bos_token
        suffix = prompt_text[len(bos) :] if (bos and prompt_text.startswith(bos)) else prompt_text
        return self.tokenizer_adapter.encode(suffix, add_special=False, parse_special=True)

    def _slice_content_span(
        self,
        ids: Sequence[int],
        prompt_or_messages: str | Sequence[Mapping[str, Any]],
        strip_template: bool,
    ) -> tuple[int, int]:
        seq_len = len(ids)
        if not strip_template or isinstance(prompt_or_messages, str) or not prompt_or_messages:
            return 0, seq_len
        user_text = " ".join(
            str(m.get("content", "")) for m in prompt_or_messages if m.get("role") == "user"
        ).strip()
        content_ids = self.tokenizer_adapter.encode(user_text, add_special=False, parse_special=False)
        if content_ids and len(content_ids) < seq_len:
            clen = len(content_ids)
            id_list = list(ids)
            for start in range(seq_len - clen + 1):
                if id_list[start : start + clen] == content_ids:
                    return start, start + clen
        if seq_len > 6:
            return 2, seq_len - 3
        return 0, seq_len

    def _extract_layers_raw(
        self,
        token_ids: Sequence[int],
        layer_indices: Sequence[int],
        *,
        want_logits: bool = True,
    ) -> tuple[Tensor, Tensor | None]:
        h = self._require_handle()
        n_tok = len(token_ids)
        if n_tok == 0:
            raise ValueError("Cannot extract hidden states from empty token sequence.")
        if n_tok > self._n_batch:
            raise ValueError(f"Prompt length {n_tok} exceeds n_batch={self._n_batch}.")

        n_req = len(layer_indices)
        tok_arr = (ctypes.c_int32 * n_tok)(*[int(t) for t in token_ids])
        lid_arr = (ctypes.c_int32 * n_req)(*[int(ly) for ly in layer_indices])

        out_hidden_np = np.empty((n_req, n_tok, self._n_embd), dtype=np.float32)
        out_logits_np = np.empty((self._n_vocab,), dtype=np.float32) if want_logits else None

        rc = int(
            self._lib.lvm_llama_extract_layers(
                h,
                tok_arr,
                n_tok,
                lid_arr,
                n_req,
                out_hidden_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                out_logits_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
                if out_logits_np is not None
                else None,
            )
        )
        if rc != 0:
            raise RuntimeError(
                f"lvm_llama_extract_layers failed with code {rc} for layers={list(layer_indices)}"
            )
        hidden_t = torch.from_numpy(out_hidden_np)
        logits_t = torch.from_numpy(out_logits_np) if out_logits_np is not None else None
        return hidden_t, logits_t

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
        ids = self._tokenize_prompt(prompt_text)
        layers, last_logits = self._extract_layers_raw(ids, [layer_index], want_logits=True)
        assert last_logits is not None
        return torch.tensor(ids, dtype=torch.long), layers[0], last_logits

    @torch.no_grad()
    def extract_prompt_token_states(
        self,
        prompt_or_messages: str | Sequence[Mapping[str, Any]],
        *,
        layer_index: int = -1,
        strip_template: bool = True,
        enable_thinking: bool = False,
    ) -> Tensor:
        """Return token-level hidden states `[L_content, H]` at `layer_index`."""
        prompt_text = self._prepare_prompt_text(
            prompt_or_messages, enable_thinking=enable_thinking
        )
        ids = self._tokenize_prompt(prompt_text)
        layers, _ = self._extract_layers_raw(ids, [layer_index], want_logits=False)
        st_i, en_i = self._slice_content_span(ids, prompt_or_messages, strip_template)
        return layers[0, st_i:en_i].clone()

    @torch.no_grad()
    def extract_multilayer_prompt_token_states(
        self,
        prompt_or_messages: str | Sequence[Mapping[str, Any]],
        *,
        layer_indices: Sequence[int] | None = None,
        strip_template: bool = True,
        enable_thinking: bool = False,
    ) -> Tensor:
        """Extract multi-layer token hidden states `[K_layers, L_content, H]` in a single forward pass."""
        chosen_layers = (
            tuple(layer_indices) if layer_indices is not None else self.default_tap_layers()
        )
        prompt_text = self._prepare_prompt_text(
            prompt_or_messages, enable_thinking=enable_thinking
        )
        ids = self._tokenize_prompt(prompt_text)
        layers, _ = self._extract_layers_raw(ids, chosen_layers, want_logits=False)
        st_i, en_i = self._slice_content_span(ids, prompt_or_messages, strip_template)
        return layers[:, st_i:en_i, :].clone()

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
        raise ValueError(
            f"Unknown pooling mode {pooling!r}; expected 'content_mean', 'mean', or 'last'"
        )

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
        """Encode typed DB records into an epoch-versioned serialized `libllama` KV state (§16.3)."""
        if cache is not None:
            cached = cache.get(key, current_epoch=epoch)
            if cached is not None:
                return cached

        h = self._require_handle()
        has_gemma4_turn = "<|turn>" in self.tokenizer_adapter.chat_template
        reg_text = format_kv_register_block(
            records,
            epoch=epoch,
            relation_name=relation_name,
            bos_token=self.tokenizer_adapter.bos_token,
            use_gemma4_chat_turn=has_gemma4_turn,
        )
        reg_ids = self._tokenize_prompt(reg_text)
        t0 = time.perf_counter()
        self._lib.lvm_llama_memory_clear(h)
        arr = (ctypes.c_int32 * len(reg_ids))(*reg_ids)
        rc = int(self._lib.lvm_llama_decode_tokens(h, arr, len(reg_ids), 0, 0, False, False))
        if rc != 0:
            raise RuntimeError(f"compile_kv_register decode failed with code {rc}")
        state_size = int(self._lib.lvm_llama_state_seq_get_size(h, 0))
        state_buf = (ctypes.c_uint8 * state_size)()
        written = int(self._lib.lvm_llama_state_seq_get_data(h, state_buf, state_size, 0))
        encode_ms = (time.perf_counter() - t0) * 1000.0
        reg = TypedKVRegister(
            key=key,
            epoch=epoch,
            register_text=reg_text,
            num_tokens=len(reg_ids),
            kv_cache=bytes(state_buf[:written]),
            encode_ms=encode_ms,
        )
        if cache is not None:
            cache.put(reg)
        return reg

    def _read_logits_tensor(self, idx: int = -1) -> Tensor:
        h = self._require_handle()
        ptr = self._lib.lvm_llama_get_logits_ith(h, int(idx))
        if not ptr:
            raise RuntimeError(f"llama_get_logits_ith({idx}) returned NULL")
        arr = np.ctypeslib.as_array(ptr, shape=(self._n_vocab,))
        return torch.from_numpy(arr.copy())

    def _read_embedding_tensor(self, idx: int = -1) -> Tensor:
        h = self._require_handle()
        ptr = self._lib.lvm_llama_get_embeddings_ith(h, int(idx))
        if not ptr:
            raise RuntimeError(f"llama_get_embeddings_ith({idx}) returned NULL")
        arr = np.ctypeslib.as_array(ptr, shape=(self._n_embd,))
        return torch.from_numpy(arr.copy())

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
        """Deterministic KV-cached greedy decoding with optional LVM KV-Register + PrefixTrieACCUM fusion."""
        h = self._require_handle()
        prompt_text = self._prepare_prompt_text(
            prompt_or_messages, enable_thinking=enable_thinking
        )
        kv_clone_ms = 0.0
        kv_reg_tokens = 0
        self._lib.lvm_llama_memory_clear(h)

        if kv_register is not None:
            t_c0 = time.perf_counter()
            raw_state = kv_register.kv_cache
            if not isinstance(raw_state, bytes | bytearray):
                raise TypeError("kv_register.kv_cache must be serialized bytes for LlamaCppLVMRunner")
            buf = (ctypes.c_uint8 * len(raw_state)).from_buffer_copy(raw_state)
            restored = int(self._lib.lvm_llama_state_seq_set_data(h, buf, len(raw_state), 0))
            if restored == 0:
                raise RuntimeError("llama_state_seq_set_data failed to restore KV register state")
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
                prompt_length=len(input_ids) + kv_reg_tokens,
                tokenizer_adapter=self.tokenizer_adapter,
                enforce_whitespace_boundary=True,
            )

        need_hidden = return_hidden_states or (
            processor is not None and effective_trigger_fn is not None
        )
        generated_ids: list[int] = []
        steps: list[StepRecord] = []
        cur_tokens: list[int] = list(input_ids)
        cur_pos = kv_reg_tokens

        for step_idx in range(max_new_tokens):
            arr = (ctypes.c_int32 * len(cur_tokens))(*cur_tokens)
            rc = int(
                self._lib.lvm_llama_decode_tokens(
                    h, arr, len(cur_tokens), cur_pos, 0, False, need_hidden
                )
            )
            if rc != 0:
                raise RuntimeError(f"llama_decode_tokens failed at step {step_idx} with code {rc}")
            cur_pos += len(cur_tokens)

            base_logits = self._read_logits_tensor(-1)
            h_t: Tensor | None = None
            if need_hidden:
                if step_idx == 0 and slot_trigger is not None and len(cur_tokens) >= 2:
                    prev_h_box[0] = self._read_embedding_tensor(-2)
                h_t = self._read_embedding_tensor(-1)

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
            if stop_strings and (processor is None or phase_after is not EpisodePhase.ACTIVE):
                decoded_so_far = self.tokenizer_adapter.decode(
                    generated_ids, skip_special_tokens=True
                )
                if any(s in tok_text for s in stop_strings) or (
                    processor is None and any(s in decoded_so_far for s in stop_strings)
                ):
                    break

            cur_tokens = [chosen_id]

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
        """Convenience wrapper for dual-channel Hybrid LVM execution (KV Register + ACCUM_TRIE, §16.3)."""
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
