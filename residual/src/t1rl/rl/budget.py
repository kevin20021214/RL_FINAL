"""PI-approved run budget stop, polled by the owned external guard every 60s.

No signals or learning-based decisions: runners observe an owned stop request at
chunk boundaries and save a paired generation. A persistent request also blocks
supervisor retries if saving fails or the process exits unexpectedly.
"""
import json
import math
import os
from pathlib import Path
import time
import uuid

from t1rl.rl.recovery import archive_resume, atomic_json

EXIT_BUDGET = 75
REQUEST_ENV = "T1RL_BUDGET_REQUEST"
OWNER_ENV = "T1RL_BUDGET_OWNER"
HEALTH_ENV = "T1RL_BUDGET_HEALTH"


class BudgetStopRequested(Exception):
    def __init__(self, request):
        super().__init__(request.get("reason", "gpu_budget"))
        self.request = request


def require_control():
    if not all(os.environ.get(key) for key in (REQUEST_ENV, OWNER_ENV, HEALTH_ENV)):
        raise ValueError("formal run requires the committed guarded launcher with active 60s GPU budget control")


def boundary(run_dir):
    filename = os.environ.get(REQUEST_ENV)
    if not filename:
        return
    if not Path(filename).exists():
        try:
            health = json.loads(Path(os.environ[HEALTH_ENV]).read_text())
            if health['owner'] != os.environ.get(OWNER_ENV) or Path(health['run']).resolve() != Path(run_dir).resolve():
                raise ValueError('budget health ownership/run mismatch')
            age, upper = time.time() - health['as_of_epoch'], health['occupied_h_upper']
            if not math.isfinite(age) or not -5 <= age <= 120 or not math.isfinite(upper):
                raise ValueError('budget accounting health stale or invalid')
            if upper < 150:
                return
            request = {'reason': 'gpu_budget', 'occupied_h_upper': upper}
        except (ValueError, KeyError, TypeError, OSError) as exc:
            request = {'reason': 'budget_accounting_error', 'error': str(exc)}
        request.update(owner=os.environ.get(OWNER_ENV), run=str(run_dir), time=time.time())
        atomic_json(filename, request)  # Persistent before save; retries remain prohibited.
    try:
        request = json.loads(Path(filename).read_text())
        if request["owner"] != os.environ.get(OWNER_ENV) or Path(request["run"]).resolve() != Path(run_dir).resolve():
            raise ValueError("budget request ownership/run mismatch")
        if request["reason"] == "gpu_budget":
            value = request["occupied_h_upper"]
            if not isinstance(value, (int, float)) or not math.isfinite(value) or value < 150.0:
                raise ValueError("invalid occupied-hour threshold")
        elif request["reason"] != "budget_accounting_error":
            raise ValueError("unknown budget stop reason")
    except (ValueError, KeyError, TypeError, OSError) as exc:
        request = {"reason": "budget_control_error", "error": str(exc), "run": str(run_dir)}
    raise BudgetStopRequested(request)


def finish_stop(runner, request):
    """Discard an interrupted evaluation only after archiving its full evidence.

    Restoring pre-evaluation log cutoffs/counters leaves next_eval pending, so a
    future explicitly authorized resume can reproduce the whole evaluation.
    """
    snapshot = getattr(runner, "_budget_eval_state", None)
    if snapshot is not None:
        archive_resume(runner.run_dir, snapshot["log_lines"], "budget-" + uuid.uuid4().hex,
                       {"event": "interrupted_evaluation", "request": request})
        runner.c = dict(snapshot["counters"])
    for i, episode in enumerate(runner.ep):
        if episode["t"] > 0:
            runner._end_episode(i, 0)
    manifest = runner.save()  # Must succeed before any "saved" stop receipt.
    receipt = {"event": "budget_stop", "request": request, "env_steps": runner.c["env_steps"],
               "attempt_id": getattr(runner, "attempt_id", None), "saved": True,
               "checkpoint_generation": manifest["generation"], "checkpoint_env_steps": manifest["env_steps"]}
    destination = Path(runner.run_dir) / "attempts" / runner.attempt_id / "budget_stop.json"
    atomic_json(destination, receipt)
    runner.budget_stop = receipt
    runner.on_budget_stop(receipt)
    return runner.c
