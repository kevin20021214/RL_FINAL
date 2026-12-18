"""Study 3 M6 / screen 4: results/study3/m1_screen/run_gpu.py with ONE exception to its "no compute process on the GPU"
rule: the remote-desktop process /usr/share/rustdesk/rustdesk is ignored (the user, 2026-11-23: 「RustDesk 當例外」; the
reviewer's rule is an empty GPU, so every job launched this way is a disclosed departure). Any other compute process and
the shared GPU lock still refuse the launch (exit 75). Ledger, deadline and kill guard are run_gpu.py's, unchanged; when
a RustDesk process is present at launch, one extra ledger line (same name, seconds 0) records it.
usage: <lerobot_so101 python> results/study3/m6/run_gpu_rd.py <name> -- <cmd ...>      (--selftest: the filter's test)
"""
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "m1_screen"))
import run_gpu as RG  # noqa: E402

EXEMPT = "/usr/share/rustdesk/rustdesk"
QUERY = ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"]


def split(text):
    """nvidia-smi lines 'pid, name, memory' -> (exempt lines, other lines); only the exact process name is exempt."""
    lines = [x.strip() for x in text.splitlines() if x.strip()]
    ex = [x for x in lines if [f.strip() for f in x.split(",")][1:2] == [EXEMPT]]
    return ex, [x for x in lines if x not in ex]


def main(name, cmd):
    frozen_busy = RG.gpu_busy

    def busy():  # the frozen check with the exempt lines taken out of its compute-app part
        ex, _ = split(subprocess.run(QUERY, capture_output=True, text=True).stdout)
        pids = {x.split(",")[0].strip() for x in ex}
        return "; ".join(p for p in ("\n".join(x for x in part.splitlines() if x.split(",")[0].strip() not in pids)
                                     for part in frozen_busy().split("; ")) if p)

    ex, other = split(subprocess.run(QUERY, capture_output=True, text=True).stdout)
    if ex and not other:
        RG.LEDGER.open("a").write(json.dumps({"name": name, "seconds": 0, "gpu_exception": "RustDesk ignored at launch "
                                              "(the user, 2026-11-23: 「RustDesk 當例外」)", "processes": ex}) + "\n")
    RG.gpu_busy = busy
    return RG.main(name, cmd)


if __name__ == "__main__":
    if sys.argv[1] == "--selftest":
        t = "307534, /usr/share/rustdesk/rustdesk, 555 MiB\n12, /usr/bin/python3, 8600 MiB\n13, /opt/rustdesk/rustdesk, 5 MiB\n"
        assert split(t) == (["307534, /usr/share/rustdesk/rustdesk, 555 MiB"],
                            ["12, /usr/bin/python3, 8600 MiB", "13, /opt/rustdesk/rustdesk, 5 MiB"])
        assert split("") == ([], []) and split("1, /usr/share/rustdesk/rustdesk-x, 1 MiB\n")[0] == []
        print("run_gpu_rd selftest ok")
        sys.exit(0)
    i = sys.argv.index("--")
    sys.exit(main(sys.argv[1], sys.argv[i + 1:]))
