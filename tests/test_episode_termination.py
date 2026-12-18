import importlib.util
from pathlib import Path

import torch


_SPEC = importlib.util.spec_from_file_location(
    "residual_t1rl_stages", Path(__file__).parents[1] / "residual/src/t1rl/envs/stages.py"
)
_STAGES = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_STAGES)
step_outcome = _STAGES.step_outcome


def test_step_outcome_uses_current_step_flags_not_stale_term_history():
    # A stale timeout from a previous episode must not terminate this step.
    success = torch.tensor([False, False, True, False])
    fall = torch.tensor([False, True, False, False])
    terminated = torch.tensor([False, True, True, False])
    truncated = torch.tensor([False, False, True, True])

    assert step_outcome(success, fall, terminated, truncated).tolist() == [0, 2, 1, 3]


def test_step_outcome_gates_saved_predicates_with_terminated():
    # last_success/last_fall intentionally survive auto-reset, so the current
    # Gymnasium flags decide whether those saved values belong to a terminal step.
    saved = torch.tensor([True, True])
    running = torch.tensor([False, False])

    assert step_outcome(saved, saved, running, running).tolist() == [0, 0]
