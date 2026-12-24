import math

import torch

from t1rl.analysis.p0 import build_report, cup_support, distance_bin
from t1rl.loop.p0 import CartesianOffsetCorrector


def test_cartesian_corrector_matches_study3_target_space_shift():
    chunk = torch.zeros(2, 50, 6)
    chunk[:, :, 5] = 0.7
    corrector = CartesianOffsetCorrector()
    corrected, diagnostics = corrector.apply_chunk(
        chunk, 0.01, torch.tensor([1.0, 0.0, 0.0]), torch.tensor([True, False])
    )
    assert torch.equal(corrected[1], chunk[1])
    assert torch.equal(corrected[:, 16:], chunk[:, 16:])
    assert torch.equal(corrected[:, :16, 5], chunk[:, :16, 5])
    assert torch.allclose(diagnostics["achieved_offset_m"][0], torch.full((16,), 0.01), atol=1e-5)
    assert not diagnostics["solve_failed"].any()


def test_cartesian_corrector_falls_back_per_target_when_ik_cannot_reach():
    chunk = torch.zeros(1, 50, 6)
    chunk[:, :, 5] = 0.7
    corrected, diagnostics = CartesianOffsetCorrector().apply_chunk(
        chunk, 1.0, torch.tensor([1.0, 0.0, 0.0]), torch.tensor([True])
    )
    assert torch.equal(corrected, chunk)
    assert diagnostics["solve_failed"].all()
    assert torch.count_nonzero(diagnostics["achieved_offset_m"]) == 0


def test_cup_support():
    assert cup_support(0.87) == (0.0, "id")
    distance, side = cup_support(0.83)
    assert math.isclose(distance, 0.02) and side == "low"
    assert distance_bin(0.0) == "0"
    assert distance_bin(0.02) == "(1,2]"


def _row(condition_id, magnitude, outcome, side="high"):
    return {
        "checkpoint": "study2",
        "repeat": 0,
        "signed_magnitude_cm": magnitude,
        "condition_id": condition_id,
        "outcome": outcome,
        "length": 10,
        "first_entry_steps": [0, -1, -1, -1, -1],
        "cup_side": side,
        "cup_distance_bin_cm": "(0,1]",
        "correction": {
            "joint_dim": 5,
            "applied_steps": 0,
            "achieved_offset_cm_sum": 0.0,
            "delta_q_norm_rad_sum": 0.0,
            "clipped_joint_values": 0,
            "solve_failures": 0,
        },
    }


def test_report_pairs_each_arm_against_same_repeat_zero_cm():
    rows = [
        _row(0, 0.0, "fall"),
        _row(1, 0.0, "strict"),
        _row(0, 4.0, "strict"),
        _row(1, 4.0, "fall"),
    ]
    report = build_report(rows)
    pair = report["paired_vs_zero_cm"][0]
    assert pair["n_pairs"] == 2
    assert pair["gains"] == pair["losses"] == 1
    assert pair["paired_success_difference"] == 0.0
