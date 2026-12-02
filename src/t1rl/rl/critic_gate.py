"""Pure critic-ensemble gate scores shared by residual timing tests."""

import torch


MODES = ("value", "uncertainty_high")


def score(q_residual: torch.Tensor, q_zero: torch.Tensor):
    if q_residual.shape != q_zero.shape or q_residual.ndim != 2:
        raise ValueError(f"expected matching [E, B] critics, got {q_residual.shape} and {q_zero.shape}")
    delta = q_residual - q_zero
    return delta.mean(0), delta.std(0, unbiased=False)


def decide(q_residual: torch.Tensor, q_zero: torch.Tensor, mode: str, threshold: float):
    if mode not in MODES:
        raise ValueError(f"unknown critic gate mode: {mode!r}")
    mean, std = score(q_residual, q_zero)
    gate_score = mean if mode == "value" else std
    return gate_score > threshold, mean, std
