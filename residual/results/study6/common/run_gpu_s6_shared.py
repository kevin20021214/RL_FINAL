"""Study 6 GPU launcher, shared-GPU variant (results/study6/common/GPU_SHARING_20261211.md: the user, 2026-12-11,
「只要不影響就先共用」). = run_gpu_s6.py with ONE change: other compute processes on the GPU do not refuse the launch.
The shared gpu.lock still refuses (exit 75); ledger (results/study6/gpu_ledger_s6.jsonl), deadline and kill guard are the
frozen run_gpu.py's, unchanged. When other compute processes are present at launch, one extra ledger line (same name,
seconds 0) records them. The driver, not this launcher, waits until enough GPU memory is free.

Usage (repo root):
  <lerobot_so101 python> results/study6/common/run_gpu_s6_shared.py <name> -- <cmd ...>
  <lerobot_so101 python> results/study6/common/run_gpu_s6_shared.py --selftest
"""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "results/study3/m6"))
import run_gpu_rd as RD  # noqa: E402

RG = RD.RG
RG.LEDGER = ROOT / "results/study6/gpu_ledger_s6.jsonl"
LOCKED = "gpu.lock held"  # the frozen gpu_busy's lock message


def lock_only(busy: str) -> str:
    """the frozen gpu_busy() text 'apps; gpu.lock held' -> only the lock part ('' when the lock is free)."""
    return LOCKED if LOCKED in busy.split("; ") else ""


def main(name, cmd):
    frozen_busy = RG.gpu_busy
    apps = [x.strip() for x in subprocess.run(RD.QUERY, capture_output=True, text=True).stdout.splitlines() if x.strip()]
    if apps:
        RG.LEDGER.open("a").write(json.dumps({"name": name, "seconds": 0, "gpu_shared": "other compute processes present "
                                              "at launch (the user, 2026-12-11: 「只要不影響就先共用」)", "processes": apps}) + "\n")
    RG.gpu_busy = lambda: lock_only(frozen_busy())
    return RG.main(name, cmd)


if __name__ == "__main__":
    if sys.argv[1:] == ["--selftest"]:
        assert lock_only("1, python\n2, /usr/share/rustdesk/rustdesk") == "" and lock_only("") == ""
        assert lock_only("1, python; gpu.lock held") == LOCKED and lock_only("gpu.lock held") == LOCKED
        assert LOCKED in Path(RG.__file__).read_text() and RG.LEDGER == ROOT / "results/study6/gpu_ledger_s6.jsonl"
        print("run_gpu_s6_shared selftest ok")
        sys.exit(0)
    i = sys.argv.index("--")
    sys.exit(main(sys.argv[1], sys.argv[i + 1:]))
