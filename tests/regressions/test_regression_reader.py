#
# Logit Virtual Machine
#
# Copyright (c) 2023-2026 Cognica, Inc.
#

"""Offline regressions for the HF processor, witness verifier and both decoder loops."""

from types import SimpleNamespace

import pytest
import torch

from logit_vm import DiagBundle, LogitRelation, PrefixTrieACCUM, SimpleTokenizer
from logit_vm.hf import HFLVMRunner, PrefixTrieLogitsProcessor, WitnessVerifier
from logit_vm.llama_cpp import LlamaCppLVMRunner


def test_hf_logits_processor_preserves_excluded_tokens():
    """A constrained generator can pre-mask an invalid choice before trie fusion."""
    tok = SimpleTokenizer(["A", "B", "C"])
    trie = PrefixTrieACCUM.from_relation(LogitRelation.from_evidence({"B": 15.0}), tok)
    processor = PrefixTrieLogitsProcessor(trie, ood_floor_eps=0.01)
    scores = torch.tensor([[1.0, -torch.inf, 0.0]])
    result = processor(torch.tensor([[0]]), scores)
    assert torch.isneginf(result[0, 1]), result.tolist()


def test_witness_verifier_reload_invalidates_fast_path():
    """The numpy fast path and forward() should use the same loaded checkpoint."""
    verifier = WitnessVerifier(2, 2).eval()
    state = {name: torch.zeros_like(param) for name, param in verifier.state_dict().items()}
    state["clf.4.bias"].fill_(-5)
    verifier.load_state_dict(state)
    q = torch.ones(2)
    diag = DiagBundle()
    assert verifier.verify(q, q, diag).raw_logit == pytest.approx(-5)
    state["clf.4.bias"].fill_(5)
    verifier.load_state_dict(state)
    expected = verifier.verify(q, q, torch.tensor(diag.to_feature_vector())).raw_logit
    assert expected == pytest.approx(5)
    assert verifier.verify(q, q, diag).raw_logit == pytest.approx(expected)


def test_verifier_abstains_when_graph_evidence_has_no_single_witness():
    verifier = WitnessVerifier(2, 2).eval()
    q = torch.ones(2)
    verdict = verifier.verify(q, q, DiagBundle(boundary_status="missing_witness"))
    assert verdict.witness_id is None and verdict.pi_ans == 0.0


class _ScriptedTokenizer(SimpleTokenizer):
    bos_token = ""

    def encode(self, text, **kwargs):
        return super().encode(text)

    def decode(self, ids, **kwargs):
        return super().decode(ids)

    def __call__(self, text, **kwargs):
        return {"input_ids": torch.tensor([self.encode(text)])}


def test_hf_processor_boundary_matches_direct_step():
    tok = _ScriptedTokenizer(["word", "Name", " Name"])
    relation = LogitRelation.from_evidence({"Name": 8.0, " Name": 8.0})
    trie = PrefixTrieACCUM.from_relation(relation, tok)
    processor = PrefixTrieLogitsProcessor(
        trie, tokenizer_adapter=tok, enforce_whitespace_boundary=True
    )
    scores = torch.tensor([1.0, 0.5, 0.0])
    expected, _, _ = processor.apply_step(scores, generated_ids=[], prev_text="word")
    assert expected.argmax().item() == 2
    processor.reset()
    actual = processor(torch.tensor([[0]]), scores.unsqueeze(0))[0]
    assert actual.argmax().item() == expected.argmax().item(), actual.tolist()


class _ScriptedModel(torch.nn.Module):
    def __init__(self, logits):
        super().__init__()
        self.logits = torch.nn.Parameter(logits, requires_grad=False)

    def get_output_embeddings(self):
        return None

    def forward(self, input_ids, past_key_values=None, **kwargs):
        idx = past_key_values or 0
        return SimpleNamespace(logits=self.logits[idx][None, None, :], past_key_values=idx + 1)


@pytest.mark.parametrize("backend", ["hf", "llama_cpp"])
def test_stop_string_spanning_tokens_after_entity(backend):
    """Once the entity is done, stop strings must work across token boundaries."""
    tok = _ScriptedTokenizer(["question", "answer", "\n", "more"])
    logits = torch.eye(4)[[1, 2, 2, 3]] * 5
    if backend == "hf":
        runner = HFLVMRunner(_ScriptedModel(logits), tok)
    else:
        runner = LlamaCppLVMRunner.__new__(LlamaCppLVMRunner)
        runner.tokenizer_adapter = tok
        runner.eos_ids = set()
        runner._handle = 1
        runner._lib = SimpleNamespace(
            lvm_llama_memory_clear=lambda *_: None,
            lvm_llama_decode_tokens=lambda *_: 0,
            lvm_llama_close=lambda *_: None,
        )
        steps = iter(logits)
        runner._read_logits_tensor = lambda _: next(steps)
    trie = PrefixTrieACCUM.from_relation(LogitRelation.from_evidence({"answer": 8.0}), tok)
    result = runner.generate_with_episode(
        "question", episode=trie, max_new_tokens=4, stop_strings=("\n\n",)
    )
    assert result.generated_text == "answer\n\n"


@pytest.mark.parametrize("backend", ["hf", "llama_cpp"])
def test_strip_template_does_not_select_same_text_from_system_turn(backend):
    """Track positions so identically spelled tokens in distinct roles are distinguishable."""
    tok = _ScriptedTokenizer(["<bos>", "system", "Paris", ".", "user", "assistant"])
    messages = [
        {"role": "system", "content": "Paris."},
        {"role": "user", "content": "Paris"},
    ]
    ids = [0, 1, 2, 3, 4, 2, 5]
    states = torch.arange(len(ids)).reshape(-1, 1)
    if backend == "hf":
        runner = HFLVMRunner(_ScriptedModel(torch.eye(6)), tok)
        runner.extract_hidden_states = lambda *a, **k: (torch.tensor(ids), states, None)
    else:
        runner = LlamaCppLVMRunner.__new__(LlamaCppLVMRunner)
        runner._handle = None
        runner.tokenizer_adapter = tok
        runner._prepare_prompt_text = lambda *a, **k: tok.decode(ids)
        runner._tokenize_prompt = lambda *a, **k: ids
        runner._extract_layers_raw = lambda *a, **k: (states.unsqueeze(0), None)
    actual = runner.extract_prompt_token_states(messages, strip_template=True)
    assert actual.tolist() == [[5]]
