"""Critic-ensemble deployment gates for residual actions.

The score is based on the *effect* of a residual candidate rather than the
absolute value uncertainty of the state:

    delta_i = Q_i(s, residual) - Q_i(s, zero residual)

This cancels state-value offsets (including PBRS offsets) and leaves the
ensemble's estimate of the intervention itself.  These gates are simulator
diagnostics because the critic input contains privileged state.
"""

import copy

import numpy as np
import torch


MODES = ("value", "uncertainty_high", "lcb")


def add_rejected_coverage(confident_on, uniforms, floor):
    """Add a Bernoulli training floor only where the confident gate rejects."""
    confident_on = np.asarray(confident_on)
    uniforms = np.asarray(uniforms)
    if confident_on.dtype != np.bool_ or confident_on.shape != uniforms.shape:
        raise ValueError("expected matching bool decisions and uniform samples")
    if not 0.0 <= floor < 1.0:
        raise ValueError(f"coverage floor must be in [0, 1), got {floor}")
    coverage = (~confident_on) & (uniforms < floor)
    return confident_on | coverage, coverage


def frozen_copy(module: torch.nn.Module, state_dict) -> torch.nn.Module:
    """Clone ``module`` with pinned weights, outside every learning optimizer."""
    scorer = copy.deepcopy(module)
    scorer.load_state_dict(state_dict, strict=True)
    scorer.requires_grad_(False)
    scorer.eval()
    if any(p.requires_grad for p in scorer.parameters()):
        raise RuntimeError("frozen scorer still has trainable parameters")
    if not all(torch.isfinite(p).all() for p in scorer.parameters()):
        raise ValueError("frozen scorer contains non-finite parameters")
    return scorer


def score(q_residual: torch.Tensor, q_zero: torch.Tensor):
    """Return per-sample mean and population std of ensemble delta-Q.

    Inputs have shape ``[n_critics, batch]``.
    """
    if q_residual.shape != q_zero.shape or q_residual.ndim != 2:
        raise ValueError(f"expected matching [E, B] critics, got {q_residual.shape} and {q_zero.shape}")
    delta = q_residual - q_zero
    return delta.mean(0), delta.std(0, unbiased=False)


def decide(q_residual: torch.Tensor, q_zero: torch.Tensor, mode: str, threshold: float,
           uncertainty_beta: float = 0.0):
    """Return hard gate plus both diagnostic scores for each sample."""
    if mode not in MODES:
        raise ValueError(f"unknown critic gate mode: {mode!r}")
    if uncertainty_beta < 0:
        raise ValueError(f"uncertainty beta must be non-negative, got {uncertainty_beta}")
    mean, std = score(q_residual, q_zero)
    gate_score = mean if mode == "value" else std if mode == "uncertainty_high" else mean - uncertainty_beta * std
    return gate_score > threshold, mean, std
