"""Critic-ensemble deployment gates for residual actions.

The score is based on the *effect* of a residual candidate rather than the
absolute value uncertainty of the state:

    delta_i = Q_i(s, residual) - Q_i(s, zero residual)

This cancels state-value offsets (including PBRS offsets) and leaves the
ensemble's estimate of the intervention itself.  These gates are simulator
diagnostics because the critic input contains privileged state.
"""

import torch


MODES = ("value", "uncertainty_high")


def score(q_residual: torch.Tensor, q_zero: torch.Tensor):
    """Return per-sample mean and population std of ensemble delta-Q.

    Inputs have shape ``[n_critics, batch]``.
    """
    if q_residual.shape != q_zero.shape or q_residual.ndim != 2:
        raise ValueError(f"expected matching [E, B] critics, got {q_residual.shape} and {q_zero.shape}")
    delta = q_residual - q_zero
    return delta.mean(0), delta.std(0, unbiased=False)


def decide(q_residual: torch.Tensor, q_zero: torch.Tensor, mode: str, threshold: float):
    """Return hard gate plus both diagnostic scores for each sample."""
    if mode not in MODES:
        raise ValueError(f"unknown critic gate mode: {mode!r}")
    mean, std = score(q_residual, q_zero)
    gate_score = mean if mode == "value" else std
    return gate_score > threshold, mean, std
