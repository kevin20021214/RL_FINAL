import numpy as np
import pytest
import torch

from t1rl.rl.critic_gate import add_rejected_coverage, decide, frozen_copy, score


def test_score_is_delta_mean_and_population_std():
    q0 = torch.tensor([[1.0, 3.0], [1.0, 3.0]])
    qr = torch.tensor([[2.0, 2.0], [4.0, 4.0]])
    mean, std = score(qr, q0)
    assert torch.allclose(mean, torch.tensor([2.0, 0.0]))
    assert torch.allclose(std, torch.tensor([1.0, 1.0]))


def test_value_gate_uses_mean_delta_q():
    q0 = torch.zeros(3, 2)
    qr = torch.tensor([[1.0, -1.0], [2.0, -2.0], [3.0, 0.0]])
    on, mean, std = decide(qr, q0, "value", 0.25)
    assert on.tolist() == [True, False]
    assert mean.tolist() == pytest.approx([2.0, -1.0])
    assert std.shape == (2,)


def test_uncertainty_high_gate_uses_delta_disagreement():
    q0 = torch.tensor([[10.0, 10.0], [20.0, 20.0]])
    qr = q0 + torch.tensor([[0.0, 1.0], [0.2, -1.0]])
    on, _, std = decide(qr, q0, "uncertainty_high", 0.5)
    assert std.tolist() == pytest.approx([0.1, 1.0], abs=1e-6)
    assert on.tolist() == [False, True]


def test_lcb_gate_subtracts_beta_times_uncertainty():
    q0 = torch.zeros(2, 3)
    qr = torch.tensor([[1.0, 0.6, 0.1], [1.0, -0.4, -0.1]])
    on, mean, std = decide(qr, q0, "lcb", 0.0, uncertainty_beta=0.5)
    assert mean.tolist() == pytest.approx([1.0, 0.1, 0.0], abs=1e-6)
    assert std.tolist() == pytest.approx([0.0, 0.5, 0.1], abs=1e-6)
    assert on.tolist() == [True, False, False]
    with pytest.raises(ValueError, match="non-negative"):
        decide(qr, q0, "lcb", 0.0, uncertainty_beta=-0.1)


def test_lcb_beta_one_is_more_conservative_than_beta_half():
    q0 = torch.zeros(2, 2)
    qr = torch.tensor([[0.8, 0.5], [0.2, -0.1]])
    half, mean, std = decide(qr, q0, "lcb", 0.0, uncertainty_beta=0.5)
    one, _, _ = decide(qr, q0, "lcb", 0.0, uncertainty_beta=1.0)
    assert mean.tolist() == pytest.approx([0.5, 0.2])
    assert std.tolist() == pytest.approx([0.3, 0.3])
    assert half.tolist() == [True, True]
    assert one.tolist() == [True, False]
    assert torch.all((mean - std) <= (mean - 0.5 * std))


def test_invalid_shapes_and_mode_fail_closed():
    with pytest.raises(ValueError):
        score(torch.zeros(2, 3), torch.zeros(3, 2))
    with pytest.raises(ValueError):
        decide(torch.zeros(2, 3), torch.zeros(2, 3), "unknown", 0.0)


def test_frozen_copy_is_independent_finite_and_has_no_gradients():
    source = torch.nn.Linear(3, 2)
    state = {key: value.detach().clone() for key, value in source.state_dict().items()}
    scorer = frozen_copy(source, state)
    assert scorer is not source
    assert not scorer.training
    assert all(not parameter.requires_grad for parameter in scorer.parameters())
    with torch.no_grad():
        source.weight.add_(1)
    assert torch.equal(scorer.weight, state["weight"])
    assert not torch.equal(scorer.weight, source.weight)


def test_frozen_copy_rejects_nonfinite_source():
    source = torch.nn.Linear(2, 1)
    state = source.state_dict()
    state["weight"][0, 0] = float("nan")
    with pytest.raises(ValueError, match="non-finite"):
        frozen_copy(source, state)


def test_coverage_floor_only_samples_rejected_proposals():
    confident = np.array([True, False, False, True, False])
    uniforms = np.array([0.0, 0.19, 0.20, 0.99, 0.01])
    on, sampled = add_rejected_coverage(confident, uniforms, 0.20)
    assert sampled.tolist() == [False, True, False, False, True]
    assert on.tolist() == [True, True, False, True, True]
    with pytest.raises(ValueError):
        add_rejected_coverage(confident.astype(np.int64), uniforms, 0.20)
    with pytest.raises(ValueError):
        add_rejected_coverage(confident, uniforms[:-1], 0.20)
