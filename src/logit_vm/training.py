#
# Logit Virtual Machine
#
# Copyright (c) 2023-2026 Cognica, Inc.
#

"""PyTorch counterfactual residual training, normalized compilers, and slot triggers (§10)."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from logit_vm.calibration import solve_count_constrained_newton


class FlatLogSoftmaxCompiler(nn.Module):
    """Single-head normalized log_softmax compiler over a bounded program space (§5.1, §10.1)."""

    def __init__(self, input_dim: int, num_programs: int, hidden_dim: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_programs),
        )

    def forward(self, x: Tensor) -> Tensor:
        """Return normalized program log-probabilities <= 0 of shape (batch, num_programs)."""
        return F.log_softmax(self.net(x), dim=-1)


class FactoredLogSoftmaxCompiler(nn.Module):
    """Two-step hierarchical normalized log_softmax compiler (NOOP | entity -> relation) (§5.1, §10.1).

    Index 0 corresponds to NOOP HALT; index `1 + entity * num_relations + rel` corresponds
    to the typed lookup `(entity, rel)`. Every step score is normalized via log_softmax <= 0.
    """

    def __init__(
        self,
        input_dim: int,
        num_entities: int,
        num_relations: int,
        hidden_dim: int = 64,
    ) -> None:
        super().__init__()
        self.num_entities = num_entities
        self.num_relations = num_relations
        self.enc = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.ReLU())
        self.step0 = nn.Linear(hidden_dim, 1 + num_entities)
        self.step1 = nn.Linear(hidden_dim + num_entities, num_relations)

    def forward(self, x: Tensor) -> Tensor:
        """Return exact log-probability distribution <= 0 over all (1 + E * R) typed programs."""
        h = self.enc(x)
        lp0 = F.log_softmax(self.step0(h), dim=-1)
        parts: list[Tensor] = [lp0[:, 0:1]]
        eye_ent = torch.eye(self.num_entities, device=x.device, dtype=x.dtype)
        for ent in range(self.num_entities):
            e_vec = eye_ent[ent].unsqueeze(0).expand(x.size(0), -1)
            lp1 = F.log_softmax(self.step1(torch.cat([h, e_vec], dim=-1)), dim=-1)
            parts.append(lp0[:, 1 + ent : 2 + ent] + lp1)
        return torch.cat(parts, dim=-1)


class StateConditionedSlotTrigger(nn.Module):
    """Differentiable state-conditioned slot trigger Trigger_theta(x_{<=t}, s_t) (§6.1, §10).

    Conditioning on both emitted prefix tokens `x_{<=t}` AND the base LM's current logit/prob
    state `s_t` resolves structural discourse ambiguity where prefix-only triggers fail (Appendix A, Suite D).
    """

    def __init__(
        self,
        vocab_size: int,
        *,
        embed_dim: int = 32,
        use_state: bool = True,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.use_state = use_state
        self.emb = nn.Embedding(vocab_size, embed_dim)
        self.gru = nn.GRU(embed_dim, embed_dim, batch_first=True)
        self.state_proj = nn.Linear(vocab_size, embed_dim) if use_state else None
        head_in = 2 * embed_dim if use_state else embed_dim
        self.head = nn.Linear(head_in, 1)

    def forward(self, token_ids: Tensor, lm_state: Tensor | None = None) -> Tensor:
        """Return raw trigger logits of shape (batch, seq_len)."""
        h, _ = self.gru(self.emb(token_ids))
        if self.use_state:
            if lm_state is None or self.state_proj is None:
                raise ValueError("lm_state tensor is required when use_state=True")
            s = F.relu(self.state_proj(lm_state))
            out: Tensor = self.head(torch.cat([h, s], dim=-1)).squeeze(-1)
            return out
        out_no_state: Tensor = self.head(h).squeeze(-1)
        return out_no_state

    @torch.no_grad()
    def predict(
        self,
        token_ids: Tensor,
        lm_state: Tensor | None = None,
        *,
        threshold: float = 0.5,
    ) -> bool:
        """Deterministic inference-time binary trigger decision chi_t in {0, 1}."""
        logits = self.forward(token_ids, lm_state)
        prob = float(torch.sigmoid(logits[0, -1]).item())
        return prob >= threshold


def train_slot_trigger(
    model: StateConditionedSlotTrigger,
    token_ids: Tensor,
    slot_labels: Tensor,
    mask: Tensor,
    *,
    lm_states: Tensor | None = None,
    steps: int = 300,
    lr: float = 0.02,
    false_trigger_cost: float = 0.02,
) -> list[float]:
    """Train StateConditionedSlotTrigger via soft BCE + false-trigger cost penalty (§6.1, §10)."""
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    losses: list[float] = []
    model.train()
    for _ in range(steps):
        opt.zero_grad()
        logits = model(token_ids, lm_states)
        probs = torch.sigmoid(logits)
        bce = F.binary_cross_entropy_with_logits(logits, slot_labels, reduction="none")
        cost_pen = false_trigger_cost * probs * (1.0 - slot_labels)
        loss = ((bce + cost_pen) * mask).sum() / mask.sum().clamp_min(1.0)
        loss.backward()  # type: ignore[no-untyped-call]
        opt.step()
        losses.append(float(loss.item()))
    model.eval()
    return losses


# ---------------------------------------------------------------------------
# Counterfactual Residual Trainer (§10.1)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ResidualTrainingConfig:
    """Hyperparameters for CounterfactualResidualTrainer."""

    steps: int = 500
    lr_base: float = 0.015
    lr_compiler: float = 0.015
    tau_start: float = 1.0
    tau_end: float = 0.25
    lam_base_mutable: float = 0.5
    lam_base_immutable: float = 1.0
    lam_cost: float = 0.25
    gamma_eff: float = 1.0
    stop_grad_base: bool = True
    bootstrap_steps: int = 0
    pretrain_immutable_steps: int = 100
    cf_samples_per_step: int = 4
    anneal_schedule: str = "cosine"
    entropy_reg_start: float = 0.05
    weight_decay: float = 1e-2
    grad_clip_norm: float | None = 1.0


@dataclass(frozen=True)
class ResidualTrainingReport:
    """Metrics produced by CounterfactualResidualTrainer."""

    final_exec_loss: float
    final_cost_loss: float
    final_tau: float
    steps_completed: int


class CounterfactualResidualTrainer:
    """Residual stop_gradient + Counterfactual DB Randomization trainer (§10.1).

    Simultaneously prevents:
    1. Base-logit memorization override after transactional COMMIT (via stop_gradient + CF DB)
    2. NOOP HALT collapse on mutable queries (via CF DB anti-memorization)
    3. Spurious program aliasing (Theorem 10.1.1: identifiability under D_cf)
    while preserving 100% NOOP routing and base accuracy on immutable linguistic queries.
    """

    def __init__(
        self,
        base_model: nn.Module,
        compiler: nn.Module,
        program_costs: Tensor,
        *,
        config: ResidualTrainingConfig | None = None,
    ) -> None:
        self.base_model = base_model
        self.compiler = compiler
        self.program_costs = program_costs
        self.config = config or ResidualTrainingConfig()

    def fit(
        self,
        x_mutable: Tensor,
        sample_counterfactual: Callable[[int], tuple[Tensor, Tensor]],
        *,
        x_immutable: Tensor | None = None,
        y_immutable: Tensor | None = None,
        gold_mutable_programs: Tensor | None = None,
    ) -> ResidualTrainingReport:
        """Run optional immutable pretraining, optional trace bootstrap, and annealed CF residual training.

        Args:
            x_mutable: (N_m, D) tensor of mutable DB-backed queries.
            sample_counterfactual: step -> (omega_table [P, V], y_mutable [N_m]) from randomized DB M_tilde.
            x_immutable: Optional (N_i, D) tensor of immutable linguistic queries (NOOP optimal).
            y_immutable: Optional (N_i,) target labels for x_immutable.
            gold_mutable_programs: Optional (N_m,) gold traces used only if `config.bootstrap_steps > 0`.
        """
        cfg = self.config
        opt_base = torch.optim.AdamW(
            self.base_model.parameters(), lr=cfg.lr_base, weight_decay=cfg.weight_decay
        )
        opt_comp = torch.optim.AdamW(
            self.compiler.parameters(), lr=cfg.lr_compiler, weight_decay=cfg.weight_decay
        )

        has_imm = x_immutable is not None and y_immutable is not None

        # Phase 0: Pretrain base model on immutable linguistic task
        if has_imm and cfg.pretrain_immutable_steps > 0:
            assert x_immutable is not None and y_immutable is not None
            self.base_model.train()
            for _ in range(cfg.pretrain_immutable_steps):
                opt_base.zero_grad()
                F.cross_entropy(self.base_model(x_immutable), y_immutable).backward()  # type: ignore[no-untyped-call]
                opt_base.step()

        # Phase 1: Optional trace bootstrap warm-start (§10.1)
        if cfg.bootstrap_steps > 0 and gold_mutable_programs is not None:
            self.compiler.train()
            for _ in range(cfg.bootstrap_steps):
                opt_comp.zero_grad()
                loss_tr = F.nll_loss(self.compiler(x_mutable), gold_mutable_programs)
                if has_imm:
                    assert x_immutable is not None
                    noop_targets = torch.zeros(
                        x_immutable.size(0), dtype=torch.long, device=x_immutable.device
                    )
                    loss_tr = loss_tr + F.nll_loss(self.compiler(x_immutable), noop_targets)
                loss_tr.backward()  # type: ignore[no-untyped-call]
                opt_comp.step()

        # Phase 2: Annealed residual latent execution over counterfactual DB snapshots
        n_mut = x_mutable.size(0)
        n_progs = int(self.program_costs.size(0))
        final_exec = 0.0
        final_cost = 0.0
        tau = cfg.tau_start

        self.base_model.train()
        self.compiler.train()
        k_cf = max(1, int(cfg.cf_samples_per_step))
        for step in range(cfg.steps):
            frac = step / max(1, cfg.steps)
            if cfg.anneal_schedule == "cosine":
                tau = cfg.tau_end + 0.5 * (cfg.tau_start - cfg.tau_end) * (
                    1.0 + math.cos(math.pi * frac)
                )
            else:
                tau = max(cfg.tau_end, cfg.tau_start - (cfg.tau_start - cfg.tau_end) * frac)
            ent_weight = cfg.entropy_reg_start * max(0.0, 1.0 - 1.5 * frac)

            opt_base.zero_grad()
            opt_comp.zero_grad()

            if has_imm:
                assert x_immutable is not None and y_immutable is not None
                x_all = torch.cat([x_mutable, x_immutable], dim=0)
            else:
                x_all = x_mutable

            n_all = x_all.size(0)
            b_all: Tensor = self.base_model(x_all)
            b_exec = b_all.detach() if cfg.stop_grad_base else b_all

            prog_log_scores: Tensor = self.compiler(x_all) / tau
            prog_probs = F.softmax(prog_log_scores, dim=-1)
            log_p_prog = F.log_softmax(prog_log_scores, dim=-1)

            row_idx = torch.arange(n_all, device=x_all.device)[:, None]
            prog_idx = torch.arange(n_progs, device=x_all.device)[None, :]

            # Multi-snapshot counterfactual expectation (Thm 10.1.1) reduces gradient variance Kx
            exec_losses: list[Tensor] = []
            base_mut_losses: list[Tensor] = []
            for s_idx in range(k_cf):
                omega_cur, y_mut_cur = sample_counterfactual(step * k_cf + s_idx)
                if has_imm:
                    assert y_immutable is not None
                    y_all = torch.cat([y_mut_cur, y_immutable], dim=0)
                else:
                    y_all = y_mut_cur

                fused = b_exec[:, None, :] + cfg.gamma_eff * omega_cur[None, :, :]
                log_p_y = F.log_softmax(fused, dim=-1)
                log_p_y_true = log_p_y[row_idx, prog_idx, y_all[:, None]]
                exec_losses.append(-torch.logsumexp(log_p_prog + log_p_y_true, dim=-1).mean())
                if cfg.lam_base_mutable > 0.0:
                    base_mut_losses.append(F.cross_entropy(b_all[:n_mut], y_mut_cur))

            loss_exec = torch.stack(exec_losses).mean()
            loss_base_mut = (
                torch.stack(base_mut_losses).mean()
                if base_mut_losses
                else torch.tensor(0.0, device=x_all.device)
            )

            # Balanced cost penalty across mutable and immutable slices
            cost_mut = (prog_probs[:n_mut] * self.program_costs[None, :]).sum(dim=-1).mean()
            if has_imm:
                cost_imm = (prog_probs[n_mut:] * self.program_costs[None, :]).sum(dim=-1).mean()
                loss_cost = 0.5 * cost_mut + 0.5 * cost_imm
            else:
                loss_cost = cost_mut

            loss_base_imm = (
                F.cross_entropy(b_all[n_mut:], y_immutable)
                if (has_imm and y_immutable is not None and cfg.lam_base_immutable > 0.0)
                else torch.tensor(0.0, device=x_all.device)
            )
            entropy = -(prog_probs * log_p_prog).sum(dim=-1).mean()

            total = (
                loss_exec
                + cfg.lam_base_mutable * loss_base_mut
                + cfg.lam_base_immutable * loss_base_imm
                + cfg.lam_cost * loss_cost
                - ent_weight * entropy
            )
            total.backward()  # type: ignore[no-untyped-call]
            if cfg.grad_clip_norm is not None:
                nn.utils.clip_grad_norm_(self.compiler.parameters(), cfg.grad_clip_norm)
                nn.utils.clip_grad_norm_(self.base_model.parameters(), cfg.grad_clip_norm)
            opt_comp.step()
            opt_base.step()

            final_exec = float(loss_exec.item())
            final_cost = float(loss_cost.item())

        self.base_model.eval()
        self.compiler.eval()
        return ResidualTrainingReport(
            final_exec_loss=final_exec,
            final_cost_loss=final_cost,
            final_tau=tau,
            steps_completed=cfg.steps,
        )


# ---------------------------------------------------------------------------
# Exact Implicit-Function-Theorem Count Calibration Autograd Primitive (§10.2, Thm 10.2.2)
# ---------------------------------------------------------------------------


class ImplicitCountCalibrationFn(torch.autograd.Function):
    """Differentiable wrapper over Safeguarded Newton count solver (§4.2, §10.2; Jeong, 2026, §2.3).

    Forward runs strictly outside autograd (NumPy / UQA C++ / Rust) and solves:
        sum_{d in matched} sigmoid(alpha_q * s_d - c_q) + n_unmatched * sigmoid(-c_q) = R_q / omega
    returning `c_q` alongside the solver's exact final negative Newton derivative
    `V_q = -f'(c_q) = sum_j q_j(1 - q_j) + n_unmatched * q_0(1 - q_0)`.

    Backward applies the Implicit Function Theorem:
        dL / dR_q = -(1 / (omega * V_eff)) * (dL / dc_q),
    where `V_eff = max(V_q, v_floor_eps * (R_q / omega))` clamps Fermi-Dirac band-gap spikes
    (Jeong, 2026, Rem. 2.6) while preserving exact dilute-limit O(1) cancellation `R_q / (omega * V_q) -> 1`
    when paired with log-multiplier parameterization `R_q = R_base * exp(eta)`.
    """

    @staticmethod
    def forward(
        ctx: Any,
        r_q: Tensor,
        scores: Tensor,
        alpha_q: float,
        n_unmatched: int,
        omega_col: float = 1.0,
        v_floor_eps: float = 0.05,
    ) -> Tensor:
        if r_q.numel() != 1:
            raise ValueError("r_q must contain a single count")
        ctx.r_shape = r_q.shape
        r_val = float(r_q.detach().item())
        s_np = scores.detach().cpu().numpy().astype(np.float64)
        n_unm = max(0, int(n_unmatched))
        n_total = int(s_np.size) + n_unm
        om = float(omega_col)
        if not math.isfinite(om) or not (0.0 < om <= 1.0):
            raise ValueError(f"omega_col must lie in (0, 1], got {omega_col!r}")

        # §4.2 / Theorem 10.2.2 boundary contract: empty scopes and infeasible counts
        # (R_q <= 0 or R_q >= omega_col * N) carry no interior-root derivative.
        infeasible = (
            n_total <= 0
            or not math.isfinite(r_val)
            or r_val <= 0.0
            or r_val >= om * float(n_total)
        )
        ctx.infeasible = infeasible
        ctx.r_val = r_val
        ctx.omega_col = om
        ctx.v_floor_eps = float(v_floor_eps)
        if infeasible:
            ctx.v_q = 0.0
            c_sentinel = 50.0 if (n_total <= 0 or not math.isfinite(r_val) or r_val <= 0.0) else -50.0
            return torch.tensor(c_sentinel, dtype=r_q.dtype, device=r_q.device)

        c_q, v_q, _ = solve_count_constrained_newton(
            s_np,
            alpha_q=float(alpha_q),
            n_unmatched=n_unm,
            expected_relevant=r_val,
            omega_col=om,
        )
        ctx.v_q = float(v_q)
        return torch.tensor(c_q, dtype=r_q.dtype, device=r_q.device)

    @staticmethod
    def backward(
        ctx: Any, *grad_outputs: Any
    ) -> tuple[Tensor, None, None, None, None, None]:
        # The solver returns a scalar even for a batch-of-one count head.
        grad_c_q: Tensor = grad_outputs[0].reshape(ctx.r_shape)
        if ctx.infeasible:
            return torch.zeros_like(grad_c_q), None, None, None, None, None
        v_floor = ctx.v_floor_eps * (ctx.r_val / max(ctx.omega_col, 1e-9))
        v_eff = max(ctx.v_q, v_floor, 1e-9)
        grad_r_q = -grad_c_q / (ctx.omega_col * v_eff)
        return grad_r_q, None, None, None, None, None


def solve_count_calibration_implicit(
    r_q: Tensor,
    scores: Tensor,
    *,
    alpha_q: float,
    n_unmatched: int,
    omega_col: float = 1.0,
    v_floor_eps: float = 0.05,
) -> Tensor:
    """Typed wrapper around `ImplicitCountCalibrationFn.apply` returning differentiable `c_q`."""
    apply: Callable[[Tensor, Tensor, float, int, float, float], Tensor] = ImplicitCountCalibrationFn.apply
    return apply(r_q, scores, float(alpha_q), int(n_unmatched), float(omega_col), float(v_floor_eps))


def implicit_count_posteriors(
    r_q: Tensor,
    scores: Tensor,
    *,
    alpha_q: float,
    n_unmatched: int,
    omega_col: float = 1.0,
    v_floor_eps: float = 0.05,
) -> tuple[Tensor, Tensor]:
    """Return `(P_pool = omega_col * sigmoid(alpha_q * scores - c_q), c_q)` differentiable wrt `r_q`.

    Enables zero-DB-autodiff training against any downstream loss on `P_pool` or `c_q`:
    pool-level BCE (§10.2), ceiling-capped BCE (Jeong, 2026, Cor. 2.12), or soft `TypedKVRegister`
    admission supervision.
    """
    c_q = solve_count_calibration_implicit(
        r_q,
        scores,
        alpha_q=alpha_q,
        n_unmatched=n_unmatched,
        omega_col=omega_col,
        v_floor_eps=v_floor_eps,
    )
    # Finite sentinel intercepts have zero derivative but can be overwhelmed
    # by extreme scores. Apply the exact limiting probabilities at each bound.
    count = r_q.detach().reshape(())
    capacity = float(omega_col) * (scores.numel() + max(0, int(n_unmatched)))
    probs = float(omega_col) * torch.sigmoid(float(alpha_q) * scores.to(dtype=c_q.dtype) - c_q)
    probs = torch.where(count >= capacity, float(omega_col), probs)
    probs = torch.where(torch.isfinite(count) & (count > 0), probs, 0.0)
    return probs, c_q
