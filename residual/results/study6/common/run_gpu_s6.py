"""Study 6 GPU launcher: imports frozen results/study3/m6/run_gpu_rd.py unchanged (ONLY /usr/share/rustdesk/rustdesk is
exempt; any other compute process or gpu.lock refuses with exit 75) and redirects its ledger to
results/study6/gpu_ledger_s6.jsonl so nothing under results/study3..5/ is modified.

Usage (repo root):
  <lerobot_so101 python> results/study6/common/run_gpu_s6.py <name> -- <cmd ...>
  <lerobot_so101 python> results/study6/common/run_gpu_s6.py --selftest
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "results/study3/m6"))
import run_gpu_rd as RD  # noqa: E402

RD.RG.LEDGER = ROOT / "results/study6/gpu_ledger_s6.jsonl"
EXEMPT_RE = ", /usr/share/rustdesk/rustdesk$"

if __name__ == "__main__":
    if sys.argv[1:] == ["--selftest"]:
        t = (
            "1, /usr/share/rustdesk/rustdesk, 555 MiB\n"
            "2, /opt/conda/envs/other_a/bin/python, 6000 MiB\n"
            "3, python, 8800 MiB\n"
            "4, /opt/conda/envs/other_b/bin/python, 13860 MiB\n"
            "5, /opt/rustdesk/rustdesk, 5 MiB\n"
        )
        ex, other = RD.split(t)
        assert [x.split(",")[0] for x in ex] == ["1"], ex
        assert [x.split(",")[0] for x in other] == ["2", "3", "4", "5"], other
        assert RD.RG.LEDGER == ROOT / "results/study6/gpu_ledger_s6.jsonl"
        assert "study3" not in str(RD.RG.LEDGER) and "study5" not in str(RD.RG.LEDGER)
        lines = t.splitlines()
        non_ex = [x.split(",")[0] for x in lines if not re.search(EXEMPT_RE, ", ".join(x.split(", ")[:2]))]
        assert non_ex == ["2", "3", "4", "5"], non_ex
        print("run_gpu_s6 selftest ok")
        sys.exit(0)
    i = sys.argv.index("--")
    sys.exit(RD.main(sys.argv[1], sys.argv[i + 1:]))
