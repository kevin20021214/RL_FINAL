"""Study 5 GPU launcher: results/study3/m6/run_gpu_rd.py, imported unchanged (RustDesk /usr/share/rustdesk/rustdesk is the
only exempt process; any other compute process, leisaac python and .exe included, and the shared gpu.lock refuse the launch
with exit 75), with its ledger moved to results/study5/gpu_ledger_s5.jsonl so nothing under results/study3/ changes.
The user, 2026-12-05 transcript line 22103 (reviews/S5_request_20261205.md): 「研究五所有訓練、探針與評估一律嚴格獨佔 GPU，
不允許與 soft_diag 或任何其他 leisaac 腳本共用 GPU（僅沿用原本 RustDesk 例外；不放行 leisaac 直譯器 ...）」.
No date cutoff (same message, item 1). Waiting for a free GPU is the driver's job (exempt_re() below is its filter).
usage: <lerobot_so101 python> results/study5/common/run_gpu_s5.py <name> -- <cmd ...>      (--selftest: the filter's test)
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "results/study3/m6"))
import run_gpu_rd as RD  # noqa: E402

RD.RG.LEDGER = ROOT / "results/study5/gpu_ledger_s5.jsonl"  # run_gpu.main and run_gpu_rd.main look it up at call time
EXEMPT_RE = ", /usr/share/rustdesk/rustdesk$"  # for a bash driver's `grep -v -E` wait loop over pid,process_name lines

if __name__ == "__main__":
    if sys.argv[1:] == ["--selftest"]:
        t = ("1, /usr/share/rustdesk/rustdesk, 555 MiB\n2, /opt/conda/envs/other_a/bin/python, 6000 MiB\n"
             "3, python, 8800 MiB\n4, S:\\x\\GTA5_Enhanced.exe, 2891 MiB\n5, /opt/rustdesk/rustdesk, 5 MiB\n")
        ex, other = RD.split(t)
        assert [x.split(",")[0] for x in ex] == ["1"], ex
        assert [x.split(",")[0] for x in other] == ["2", "3", "4", "5"], other
        assert RD.RG.LEDGER == ROOT / "results/study5/gpu_ledger_s5.jsonl" and "study3" not in str(RD.RG.LEDGER)
        import re
        lines = [x for x in t.splitlines()]
        assert [x.split(",")[0] for x in lines if not re.search(EXEMPT_RE, ", ".join(x.split(", ")[:2]))] == ["2", "3", "4", "5"]
        print("run_gpu_s5 selftest ok")
        sys.exit(0)
    i = sys.argv.index("--")
    sys.exit(RD.main(sys.argv[1], sys.argv[i + 1:]))
