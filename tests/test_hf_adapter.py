#
# Logit Virtual Machine
#
# Copyright (c) 2023-2026 Cognica, Inc.
#

"""Tests for HuggingFace / Gemma 4 adapter, sparse PrefixTrieLogitsProcessor, and hidden-state probes."""

from __future__ import annotations

from collections.abc import Sequence
from types import SimpleNamespace
from typing import Any

import pytest
import torch
import torch.nn as nn

from logit_vm import (
    AStarCompiler,
    DiagBundle,
    EpisodePhase,
    FiniteStateGrammar,
    LogitRelation,
    PrefixTrieACCUM,
    SimpleTokenizer,
    Transition,
)
from logit_vm.hf import (
    AttentionFactoredHiddenStateCompiler,
    CountPriorHead,
    HFLVMRunner,
    HFTokenizerAdapter,
    HiddenStateProgramCompiler,
    HiddenStateSlotTrigger,
    KVRegisterCache,
    MeanPoolSequenceHead,
    MultiStepAttentionCompiler,
    PrefixTrieLogitsProcessor,
    WitnessVerifier,
    default_surface_forms,
    format_kv_register_block,
    pack_hidden_sequences,
    pack_multilayer_sequences,
    train_hidden_state_trigger,
    train_signed_counterfactual_verifier,
)


class _MockHFTokenizer:
    """Minimal HF PreTrainedTokenizerBase duck-type backed by SimpleTokenizer."""

    def __init__(self, vocab: Sequence[str]) -> None:
        self._tok = SimpleTokenizer(vocab)
        self.vocab_size = self._tok.vocab_size
        self.eos_token_id = self._tok.token_to_id("<EOS>")
        self.unk_token_id = None

    def __len__(self) -> int:
        return self._tok.vocab_size

    def convert_tokens_to_ids(self, token: str) -> int:
        try:
            return self._tok.token_to_id(token)
        except KeyError:
            return -1

    def encode(self, text: str, *, add_special_tokens: bool = True) -> list[int]:
        ids = self._tok.encode(text)
        if add_special_tokens:
            return [self._tok.token_to_id("<BOS>"), *ids]
        return ids

    def decode(self, token_ids: Sequence[int], *, skip_special_tokens: bool = False) -> str:
        ids = [i for i in token_ids if not (skip_special_tokens and i in (0, 1))]
        return self._tok.decode(ids)

    def __call__(
        self,
        text: str,
        *,
        return_tensors: str = "pt",
        add_special_tokens: bool = True,
    ) -> dict[str, torch.Tensor]:
        assert return_tensors == "pt"
        return {
            "input_ids": torch.tensor(
                [self.encode(text, add_special_tokens=add_special_tokens)], dtype=torch.long
            )
        }


class _MockCausalLM(nn.Module):
    """Deterministic tiny CausalLM duck-type producing scripted base logits & hidden states."""

    def __init__(self, tok: _MockHFTokenizer, hidden_size: int = 16) -> None:
        super().__init__()
        self.tok = tok
        self.config = SimpleNamespace(hidden_size=hidden_size)
        self.lm_head = nn.Linear(hidden_size, tok.vocab_size, bias=False)
        self._seq_plan = ["The", " founder", " is", " Kevin", " Sy", "strom", ".", "<EOS>"]
        self._gen_count = 0

    def get_output_embeddings(self) -> nn.Module:
        return self.lm_head

    def forward(
        self,
        input_ids: torch.Tensor,
        past_key_values: Any = None,
        use_cache: bool = True,
        output_hidden_states: bool = False,
        return_dict: bool = True,
    ) -> Any:
        step = 0 if past_key_values is None else int(past_key_values)
        bsz, seq_len = input_ids.shape
        v_size = self.tok.vocab_size
        logits = torch.full((bsz, seq_len, v_size), -3.0)

        target_tok = self._seq_plan[min(step, len(self._seq_plan) - 1)]
        # Once " Mark" or " Cog" has been emitted, let "." follow after entity completes
        last_emitted = self.tok.decode([int(input_ids[0, -1].item())])
        if last_emitted in ("berg", " Labs"):
            logits[0, -1, self.tok.convert_tokens_to_ids(".")] = 7.0
        elif last_emitted == ".":
            logits[0, -1, self.tok.convert_tokens_to_ids("<EOS>")] = 9.0
        elif last_emitted == " Mark":
            logits[0, -1, self.tok.convert_tokens_to_ids(" Cub")] = 4.0
        elif last_emitted in (" Zuck", "er", " Cog", "nica"):
            logits[0, -1, self.tok.convert_tokens_to_ids(".")] = 2.0
        else:
            logits[0, -1, self.tok.convert_tokens_to_ids(target_tok)] = 7.0

        hidden = torch.zeros((bsz, seq_len, self.config.hidden_size))
        # Distinct hidden signature at the entity slot (step == 3 -> predicting after "The founder is")
        if step == 3:
            hidden[0, -1, 0] = 5.0
        else:
            hidden[0, -1, 1] = 5.0

        return SimpleNamespace(
            logits=logits,
            past_key_values=step + 1,
            hidden_states=(hidden,) if output_hidden_states else None,
        )


def _mock_vocab() -> list[str]:
    return [
        "<BOS>", "<EOS>", ".", "Q", ":",
        "The", " founder", " is",
        " Mark", " Zuck", "er", "berg",
        " Cub", "an",
        " Kevin", " Sy", "strom",
        " Cog", "nica", " Labs",
        "Mark", "Cognica",
    ]


def test_default_surface_forms_variants() -> None:
    assert default_surface_forms("Mark Zuckerberg") == ("Mark Zuckerberg", " Mark Zuckerberg")
    assert default_surface_forms(" Mark Zuckerberg") == ("Mark Zuckerberg", " Mark Zuckerberg")
    assert default_surface_forms("Mark Zuckerberg", include_leading_space=False) == ("Mark Zuckerberg",)


def test_hf_tokenizer_adapter_and_sparse_logits_processor() -> None:
    mock_tok = _MockHFTokenizer(_mock_vocab())
    adapter = HFTokenizerAdapter(mock_tok)
    assert adapter.vocab_size == len(_mock_vocab())
    # encode must strip special tokens (<BOS>)
    assert adapter.encode(" Mark Zuckerberg") == [
        mock_tok.convert_tokens_to_ids(t) for t in (" Mark", " Zuck", "er", "berg")
    ]

    rel = LogitRelation.from_evidence({"Mark Zuckerberg": 12.0, "Mark Cuban": 5.0}, e_null=-2.0)
    trie = PrefixTrieACCUM.from_relation(
        rel, adapter, surface_forms=default_surface_forms, max_boost=15.0
    )

    # Test direct HF __call__(input_ids, scores) interface
    proc = PrefixTrieLogitsProcessor(trie, evidence_scale=1.0, correlation=0.0)
    prompt_ids = torch.tensor([[0, 3, 4]])  # <BOS> Q :
    raw_scores = torch.full((1, adapter.vocab_size), -2.0)
    raw_scores[0, mock_tok.convert_tokens_to_ids(" Kevin")] = 6.0

    fused = proc(prompt_ids, raw_scores)
    chosen0 = int(torch.argmax(fused[0]).item())
    assert adapter.decode([chosen0]) in ("Mark", " Mark")


def test_hf_lvm_runner_with_hidden_state_trigger_and_zero_loops() -> None:
    torch.manual_seed(42)
    mock_tok = _MockHFTokenizer(_mock_vocab())
    model = _MockCausalLM(mock_tok, hidden_size=16)
    runner = HFLVMRunner(model, mock_tok)

    # Train HiddenStateSlotTrigger on real (mock) hidden states (dim 0 = slot, dim 1 = non-slot)
    h_pos = torch.zeros((20, 16))
    h_pos[:, 0] = 5.0
    h_neg = torch.zeros((40, 16))
    h_neg[:, 1] = 5.0
    trig = HiddenStateSlotTrigger(hidden_dim=16, bottleneck_dim=16)
    train_hidden_state_trigger(
        trig,
        torch.cat([h_pos, h_neg], dim=0),
        torch.cat([torch.ones(20), torch.zeros(40)], dim=0),
        steps=150,
    )

    # Baseline generates wrong entity "Kevin Systrom"
    base_trace = runner.generate_with_episode("Q:", episode=None, max_new_tokens=12)
    assert base_trace.generated_text == "The founder is Kevin Systrom."

    # LVM PrefixTrieACCUM + HiddenStateSlotTrigger overrides at exact slot (step 3) with 0 loops!
    rel = LogitRelation.from_evidence({"Mark Zuckerberg": 12.0, "Mark Cuban": 5.0}, e_null=-2.0)
    trie = PrefixTrieACCUM.from_relation(
        rel,
        runner.tokenizer_adapter,
        surface_forms=default_surface_forms,
        max_boost=15.0,
    )

    def trig_fn(_step: int, _ids: Sequence[int], _logits: torch.Tensor, h_t: torch.Tensor | None) -> bool:
        assert h_t is not None
        return trig.predict(h_t)

    lvm_trace = runner.generate_with_episode(
        "Q:",
        episode=trie,
        trigger_fn=trig_fn,
        evidence_scale=1.0,
        max_new_tokens=15,
    )
    assert lvm_trace.generated_text == "The founder is Mark Zuckerberg."
    assert lvm_trace.trigger_steps == [3]
    assert lvm_trace.num_overrides >= 2  # overrode both " Kevin" -> " Mark" AND " Cub" -> " Zuck"
    assert trie.phase is EpisodePhase.CONSUMED


def test_hidden_state_program_compiler_normalized_log_softmax() -> None:
    comp = HiddenStateProgramCompiler(hidden_dim=16, num_programs=10)
    out = comp(torch.randn(4, 16))
    assert out.shape == (4, 10)
    assert bool((out <= 0.0).all())
    assert torch.allclose(out.exp().sum(dim=-1), torch.ones(4), atol=1e-5)


def test_real_gemma4_262k_tokenizer_multilingual_prefix_trie() -> None:
    """Runs against the real 262,144-token Gemma 4 tokenizer whenever cached locally."""
    import pytest
    from transformers import AutoTokenizer

    try:
        raw_tok = AutoTokenizer.from_pretrained("google/gemma-4-E2B-it", local_files_only=True)
    except Exception:
        pytest.skip("google/gemma-4-E2B-it tokenizer not cached locally")

    adapter = HFTokenizerAdapter(raw_tok)
    assert adapter.vocab_size == 262_144
    assert 1 in adapter.eos_token_ids  # <eos>

    # Shared-prefix English + multi-subword Korean entities
    rel = LogitRelation.from_evidence(
        {
            "Mark Zuckerberg": 10.0,
            "Mark Cuban": 4.0,
            "코그니카 연구소": 12.0,
        },
        e_null=-2.0,
    )
    trie = PrefixTrieACCUM.from_relation(
        rel, adapter, surface_forms=default_surface_forms, max_boost=20.0
    )
    assert trie.max_depth >= 6  # "코그니카 연구소" spans 6 real SentencePiece subwords

    # Sparse 262K processor updates only O(|out(u)|) root tokens
    proc = PrefixTrieLogitsProcessor(
        trie,
        evidence_scale=1.0,
        tokenizer_adapter=adapter,
        enforce_whitespace_boundary=True,
    )
    base_logits = torch.zeros(adapter.vocab_size)
    # After trailing newline/space -> selects bare token (no leading space)
    fused_bare, triggered, applied_bare = proc.apply_step(
        base_logits, generated_ids=[], prev_text="<|turn>model\n"
    )
    assert triggered
    assert 1 <= len(applied_bare) <= 3
    for tid in applied_bare:
        assert not adapter.decode([tid]).startswith(" ")
    assert int(torch.argmax(fused_bare).item()) == adapter.encode("코그니카 연구소")[0]

    # After non-whitespace word ("is") -> selects leading-space token only!
    trie.reset()
    proc.reset()
    fused_sp, _, applied_sp = proc.apply_step(
        base_logits, generated_ids=[], prev_text="The founder is"
    )
    for tid in applied_sp:
        assert adapter.decode([tid]).startswith(" ")
    assert int(torch.argmax(fused_sp).item()) == adapter.encode(" 코그니카 연구소")[0]


def test_delta_hidden_trigger_and_active_stop_string_safety() -> None:
    torch.manual_seed(7)
    vocab = [*_mock_vocab(), "Dr", " Dr", " Min", "jun"]
    mock_tok = _MockHFTokenizer(vocab)
    model = _MockCausalLM(mock_tok, hidden_size=16)
    runner = HFLVMRunner(model, mock_tok)

    # Train delta-hidden trigger [h_t, h_t - h_{t-1}]
    h_pos = torch.zeros((16, 16))
    h_pos[:, 0] = 5.0
    prev_pos = torch.zeros((16, 16))
    prev_pos[:, 1] = 5.0

    h_neg = torch.zeros((32, 16))
    h_neg[:, 1] = 5.0
    prev_neg = torch.zeros((32, 16))
    prev_neg[:, 1] = 5.0

    trig = HiddenStateSlotTrigger(hidden_dim=16, bottleneck_dim=16, use_delta=True)
    train_hidden_state_trigger(
        trig,
        torch.cat([h_pos, h_neg], dim=0),
        torch.cat([torch.ones(16), torch.zeros(32)], dim=0),
        prev_hidden_states=torch.cat([prev_pos, prev_neg], dim=0),
        steps=180,
    )

    # Entity contains a period ("Dr. Minjun") while stop_strings=(".",) is enabled:
    # must NOT prematurely terminate after "Dr." while trie is ACTIVE!
    rel = LogitRelation.from_evidence({"Dr. Minjun": 14.0}, e_null=-2.0)
    trie = PrefixTrieACCUM.from_relation(
        rel, runner.tokenizer_adapter, surface_forms=default_surface_forms, max_boost=20.0
    )
    tr = runner.generate_with_episode(
        "Q:",
        episode=trie,
        slot_trigger=trig,
        llm_temperature=4.0,
        ood_floor_eps=0.01,
        evidence_scale=1.0,
        max_new_tokens=16,
        stop_strings=(".",),
    )
    assert "Dr. Minjun" in tr.generated_text
    assert tr.trigger_steps == [3]
    assert trie.phase is EpisodePhase.CONSUMED


def test_attention_factored_compiler_astar_exact_equivalence() -> None:
    torch.manual_seed(11)
    seqs = [torch.randn(5, 16), torch.randn(8, 16), torch.randn(3, 16)]
    packed = pack_hidden_sequences(seqs)
    assert packed.shape == (3, 8, 17)

    comp = AttentionFactoredHiddenStateCompiler(hidden_dim=16, num_step0=2, num_step1=4)
    base = MeanPoolSequenceHead(hidden_dim=16, num_classes=6)
    out = comp(packed)
    assert out.shape == (3, 9)
    assert bool((out <= 0.0).all())
    assert torch.allclose(out.exp().sum(dim=-1), torch.ones(3), atol=1e-5)
    assert base(packed).shape == (3, 6)

    grammar = FiniteStateGrammar(
        initial_state="START",
        accepting_states=("DONE",),
        transitions={
            "START": (
                Transition("NOOP", "DONE"),
                Transition("F0", "S0"),
                Transition("F1", "S1"),
            ),
            "S0": tuple(Transition(f"P{j}", "DONE") for j in range(4)),
            "S1": tuple(Transition(f"P{j}", "DONE") for j in range(4)),
        },
    )
    with torch.no_grad():
        for i in range(3):
            row = packed[i : i + 1]
            lp0 = comp.step0_log_probs(row)[0]
            lp1 = comp.step1_log_probs(row, 0)[0]
            m0 = {"NOOP": float(lp0[0]), "F0": float(lp0[1]), "F1": float(lp0[2])}
            m1 = {f"P{j}": float(lp1[j]) for j in range(4)}
            top1, _ = AStarCompiler(grammar).compile_top_k(
                lambda st, _t, _h, _v, s0=m0, s1=m1: s0 if st == "START" else s1, k=1
            )
            seq_ids = top1[0].fragment_ids
            astar_pid = 0 if seq_ids == ("NOOP",) else (1 + (0 if seq_ids[0] == "F0" else 4) + int(seq_ids[1][1:]))
            assert astar_pid == int(comp(row).argmax(-1).item())


def test_kv_register_cache_epoch_invalidation_and_hybrid_generation() -> None:
    block = format_kv_register_block(
        [{"project": "Alpha", "budget_M": 420}],
        epoch=0,
        relation_name="initiatives",
        bos_token="<bos>",
        use_gemma4_chat_turn=True,
    )
    assert "[LVM_KV_REGISTER name=initiatives epoch=0]" in block
    assert "budget_M=420" in block

    reg_text_sample = format_kv_register_block(
        [{"id": 1}], epoch=0, relation_name="t", bos_token="", use_gemma4_chat_turn=False
    )
    mock_tok = _MockHFTokenizer([*_mock_vocab(), reg_text_sample])
    model = _MockCausalLM(mock_tok, hidden_size=16)
    runner = HFLVMRunner(model, mock_tok)
    cache = KVRegisterCache()

    # Compile epoch-0 register -> cache miss -> cache hit -> invalidated on COMMIT (epoch=1)
    reg0 = runner.compile_kv_register(
        [{"id": 1}], key="r1", epoch=0, relation_name="t", cache=cache
    )
    assert cache.misses == 1 and cache.hits == 0
    reg0_hit = runner.compile_kv_register(
        [{"id": 1}], key="r1", epoch=0, relation_name="t", cache=cache
    )
    assert reg0_hit is reg0 and cache.hits == 1
    assert cache.get("r1", current_epoch=1) is None
    assert cache.invalidate_below(1) == 1

    # Hybrid generation clones KV register and fuses output-space PrefixTrieACCUM
    rel = LogitRelation.from_evidence({"Mark Zuckerberg": 14.0}, e_null=-2.0)
    trie = PrefixTrieACCUM.from_relation(
        rel, runner.tokenizer_adapter, surface_forms=default_surface_forms, max_boost=20.0
    )
    tr = runner.generate_hybrid("Q:", kv_register=reg0, episode=trie, max_new_tokens=10)
    assert tr.kv_register_tokens == reg0.num_tokens
    assert tr.kv_clone_ms >= 0.0
    assert "Mark Zuckerberg" in tr.generated_text
    assert trie.phase is EpisodePhase.CONSUMED


def test_multistep_layer_routed_attention_compiler_and_astar() -> None:
    torch.manual_seed(19)
    # 4-step grammar: (4, 2, 2, 8) -> 1 + 128 = 129 well-typed programs, 4 tapped layers!
    seqs = [torch.randn(4, 6, 16), torch.randn(4, 9, 16), torch.randn(4, 5, 16)]
    packed = pack_multilayer_sequences(seqs)
    assert packed.shape == (3, 9, 4 * 16 + 1)

    comp = MultiStepAttentionCompiler(
        hidden_dim=16, branch_sizes=(4, 2, 2, 8), num_layers=4, layer_temp=0.25, dropout=0.0
    )
    comp.eval()
    base = MeanPoolSequenceHead(hidden_dim=16, num_classes=12, num_layers=4)
    assert comp.num_programs == 129
    assert base(packed).shape == (3, 12)

    # Check layer routing weights sum to 1 per depth & encode/decode round-trip
    lw = comp.layer_routing_weights()
    assert lw.shape == (4, 4)
    assert torch.allclose(lw.sum(dim=-1), torch.ones(4), atol=1e-5)
    assert comp.decode_program_index(0) is None
    for pid in (1, 42, 128):
        coords = comp.decode_program_index(pid)
        assert coords is not None
        assert comp.encode_program_index(coords) == pid

    out = comp(packed)
    assert out.shape == (3, 129)
    assert bool((out <= 0.0).all())
    assert torch.allclose(out.exp().sum(dim=-1), torch.ones(3), atol=1e-5)

    # Verify exact AStarCompiler Top-1 & Top-4 equivalence over all 129 programs!
    transitions: dict[str, list[Transition]] = {
        "S0": [Transition("NOOP", "DONE"), *(Transition(f"O{o}", f"S1_O{o}") for o in range(4))]
    }
    for o in range(4):
        transitions[f"S1_O{o}"] = [Transition(f"T{s}", f"S2_O{o}_T{s}") for s in range(2)]
        for s in range(2):
            transitions[f"S2_O{o}_T{s}"] = [Transition(f"F{f}", f"S3_O{o}_T{s}_F{f}") for f in range(2)]
            for f in range(2):
                transitions[f"S3_O{o}_T{s}_F{f}"] = [Transition(f"E{e}", "DONE") for e in range(8)]
    grammar = FiniteStateGrammar(initial_state="S0", accepting_states=("DONE",), transitions=transitions)
    astar = AStarCompiler(grammar)

    with torch.no_grad():
        for i in range(3):
            row = packed[i : i + 1]
            lp0 = comp.step_log_probs(row, 0)[0]
            lp1 = comp.step_log_probs(row, 1)[0]
            lp2 = comp.step_log_probs(row, 2)[0]
            lp3 = comp.step_log_probs(row, 3)[0]
            true_top4 = torch.topk(comp(row)[0], 4).indices.tolist()

            m0 = {"NOOP": float(lp0[0]), **{f"O{o}": float(lp0[1 + o]) for o in range(4)}}
            m1 = {f"T{s}": float(lp1[s]) for s in range(2)}
            m2 = {f"F{f}": float(lp2[f]) for f in range(2)}
            m3 = {f"E{e}": float(lp3[e]) for e in range(8)}

            def _sc(
                st: str,
                _t: Sequence[Transition],
                _h: tuple[str, ...],
                _v: Any,
                d0: dict[str, float] = m0,
                d1: dict[str, float] = m1,
                d2: dict[str, float] = m2,
                d3: dict[str, float] = m3,
            ) -> dict[str, float]:
                if st == "S0":
                    return d0
                if st.startswith("S1"):
                    return d1
                if st.startswith("S2"):
                    return d2
                return d3

            c4, stats4 = astar.compile_top_k(_sc, k=4)
            got_top4 = [
                0
                if c.fragment_ids == ("NOOP",)
                else comp.encode_program_index(
                    (
                        int(c.fragment_ids[0][1:]),
                        int(c.fragment_ids[1][1:]),
                        int(c.fragment_ids[2][1:]),
                        int(c.fragment_ids[3][1:]),
                    )
                )
                for c in c4
            ]
            assert got_top4 == true_top4
            assert stats4.nodes_scored < 158


def test_count_prior_head_witness_verifier_and_coupled_processor() -> None:
    torch.manual_seed(19)
    # 1. CountPriorHead: schema-pinned 1:1 overrides neural head; 1:N uses bucket expectation
    cp_head = CountPriorHead(hidden_dim=16, buckets=(1.0, 3.0, 8.0), bottleneck_dim=16)
    h_dummy = torch.randn(1, 16)
    cp_pin = cp_head.predict_count_prior(h_dummy, schema_max_count=1.0)
    assert cp_pin.schema_pinned and cp_pin.r_q_plus == 1.0
    cp_dyn = cp_head.predict_count_prior(h_dummy, schema_max_count=10.0)
    assert not cp_dyn.schema_pinned and 1.0 <= cp_dyn.r_q_plus <= 8.0

    # 2. WitnessVerifier trained via Signed Counterfactual Snapshots D_cf^{+-} (no DB gradients!)
    n_pos, n_neg = 24, 24
    base_vec = torch.randn(n_pos, 16)
    hq_pos = base_vec
    uw_pos = base_vec + 0.05 * torch.randn(n_pos, 16)
    diag_pos = DiagBundle(
        idf_cov=1.0, vec_abs_z=4.0, tail_ratio=3.0, xmodal_agree=1.0, margin_12=2.5, max_p_cond=0.99
    )
    diag_neg = DiagBundle(
        idf_cov=0.45, vec_abs_z=0.5, tail_ratio=0.4, xmodal_agree=0.5, margin_12=1.8, max_p_cond=0.99
    )
    df_pos = torch.tensor([diag_pos.to_feature_vector()] * n_pos)

    hq_neg = torch.randn(n_neg, 16)
    uw_neg = -hq_neg + 0.1 * torch.randn(n_neg, 16)
    df_neg = torch.tensor([diag_neg.to_feature_vector()] * n_neg)

    hq = torch.cat([hq_pos, hq_neg], dim=0)
    uw = torch.cat([uw_pos, uw_neg], dim=0)
    df = torch.cat([df_pos, df_neg], dim=0)
    y = torch.cat([torch.ones(n_pos), torch.zeros(n_neg)], dim=0)
    bm = torch.full((n_pos + n_neg,), 10.0)
    db = torch.full((n_pos + n_neg,), 12.0)

    ver = WitnessVerifier(query_dim=16, witness_dim=16, proj_dim=16, num_heads=4, hidden_dim=16)
    losses = train_signed_counterfactual_verifier(
        ver, hq, uw, df, y, base_margins=bm, db_boosts=db, steps=220, lr=5e-3
    )
    assert losses[-1] < losses[0]
    t_ver = ver.calibrate(hq, uw, df, y, omega_col=0.95)
    assert 0.25 <= t_ver <= 4.0

    v_pos = ver.verify(
        hq_pos[0],
        uw_pos[0],
        DiagBundle(
            idf_cov=1.0, vec_abs_z=4.0, tail_ratio=3.0, xmodal_agree=1.0, margin_12=2.5, max_p_cond=0.99
        ),
    )
    v_neg = ver.verify(
        hq_neg[0],
        uw_neg[0],
        DiagBundle(
            idf_cov=0.45, vec_abs_z=0.5, tail_ratio=0.4, xmodal_agree=0.5, margin_12=1.8, max_p_cond=0.99
        ),
    )
    assert v_pos.pi_ans > 0.85
    assert v_neg.pi_ans < 0.15
    assert v_pos.omega_col == pytest.approx(0.95)

    # 3. PrefixTrieLogitsProcessor coupled Theorem 7.5.3 decoding blocks 1-doc hijack at pi_ans=0.05!
    mock_tok = _MockHFTokenizer(_mock_vocab())
    adapter = HFTokenizerAdapter(mock_tok)
    rel = LogitRelation.from_evidence({"Mark Zuckerberg": 14.0}, e_null=-2.0, reliability=0.99)
    base_logits = torch.full((adapter.vocab_size,), -10.0)
    kevin_id = mock_tok.convert_tokens_to_ids(" Kevin")
    mark_id = mock_tok.convert_tokens_to_ids(" Mark")
    base_logits[kevin_id] = 10.0
    base_logits[mark_id] = 0.0  # margin = 10.0

    # At pi_ans = 1.0 (LVM v2), fixed tau_llm=4.0 crushes margin 10 -> 2.5 < 14 -> overrides to Mark!
    trie_v2 = PrefixTrieACCUM.from_relation(
        rel, adapter, surface_forms=default_surface_forms, max_boost=14.0, pi_ans=1.0
    )
    proc_v2 = PrefixTrieLogitsProcessor(
        trie_v2, llm_temperature=4.0, ood_floor_eps=0.01, use_reliability_gating=True
    )
    fused_v2, _, _ = proc_v2.apply_step(base_logits, generated_ids=[])
    assert int(torch.argmax(fused_v2).item()) == mark_id

    # At pi_ans = 0.05 (LVM v3 1-doc rejection), tau_eff=1.15 & rho_v3=0.05 -> preserves base Kevin!
    trie_v3 = PrefixTrieACCUM.from_relation(
        rel, adapter, surface_forms=default_surface_forms, max_boost=14.0, pi_ans=0.05
    )
    proc_v3 = PrefixTrieLogitsProcessor(
        trie_v3, llm_temperature=4.0, ood_floor_eps=0.01, use_reliability_gating=True
    )
    fused_v3, _, _ = proc_v3.apply_step(base_logits, generated_ids=[])
    assert int(torch.argmax(fused_v3).item()) == kevin_id

    # 4. Deadzone ramp in PrefixTrieLogitsProcessor blocks pi_ans <= deadzone_eta even with tiny base margin!
    weak_logits = torch.full((adapter.vocab_size,), -10.0)
    weak_logits[kevin_id] = 0.2
    weak_logits[mark_id] = 0.0
    trie_dz = PrefixTrieACCUM.from_relation(
        rel, adapter, surface_forms=default_surface_forms, max_boost=14.0, pi_ans=0.55, deadzone_eta=0.60
    )
    proc_dz = PrefixTrieLogitsProcessor(
        trie_dz, llm_temperature=4.0, ood_floor_eps=0.01, use_reliability_gating=True
    )
    fused_dz, _, _ = proc_dz.apply_step(weak_logits, generated_ids=[])
    assert int(torch.argmax(fused_dz).item()) == kevin_id

    # 5. Revised Theorem 6.2.3 (eq. 6.3) in PrefixTrieLogitsProcessor:
    #    - Continuous gamma(u) = 1 / (1 + u * r) as u -> 0+ with correlation r = 0.5
    #    - All-zero sparse delta bypasses temperature/floor/gamma completely
    base_probs = torch.softmax(base_logits.float(), dim=-1)
    trie_tiny = PrefixTrieACCUM.from_relation(
        rel, adapter, surface_forms=default_surface_forms, max_boost=14.0, pi_ans=1e-6
    )
    proc_tiny = PrefixTrieLogitsProcessor(
        trie_tiny, llm_temperature=4.0, ood_floor_eps=0.01, correlation=0.5, use_reliability_gating=True
    )
    fused_tiny, _, _ = proc_tiny.apply_step(base_logits, generated_ids=[])
    torch.testing.assert_close(torch.softmax(fused_tiny.float(), dim=-1), base_probs, atol=1e-4, rtol=1e-4)

    rel_zero = LogitRelation.from_evidence({"Mark Zuckerberg": 0.0}, e_null=0.0, reliability=1.0)
    trie_zero = PrefixTrieACCUM.from_relation(
        rel_zero, adapter, surface_forms=default_surface_forms, max_boost=14.0, pi_ans=1.0
    )
    proc_zero = PrefixTrieLogitsProcessor(
        trie_zero, llm_temperature=4.0, ood_floor_eps=0.01, correlation=0.5, use_reliability_gating=True
    )
    fused_zero, _, applied_zero = proc_zero.apply_step(base_logits, generated_ids=[])
    assert applied_zero == {}
    torch.testing.assert_close(fused_zero, base_logits, atol=0.0, rtol=0.0)


