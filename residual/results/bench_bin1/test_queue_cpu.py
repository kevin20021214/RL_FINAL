"""run_queue.py with shell scripts as jobs: kill -> resume, no checkpoint -> moved aside and started again, errors -> stop, quota -> STOP file; GPU choice."""
import json
import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_queue as Q

tmp = Path(tempfile.mkdtemp(dir=sys.argv[1] if len(sys.argv) > 1 else None))
Q.ROOT, Q.R = tmp, "runs"
Q.time = SimpleNamespace(sleep=lambda s: __import__("time").sleep(0.05), time=__import__("time").time, strftime=__import__("time").strftime)
quota = [80000.0]
Q.quota_left, Q.pick_gpu = (lambda: quota[0]), (lambda g, s, m, **k: 0)
REAL_PICK = Q.__dict__["pick_gpu"]


def job(name, body, kind="train"):
    """The script sees its folder as $D and --resume as $2."""
    d = f"runs/train/{name}"
    sh = tmp / f"{name}.sh"
    sh.write_text(f'D={d}\nst() {{ echo "{{\\"stopped\\": $1}}" > $D/status.json; }}\nmkdir -p $D/ckpt/commits\n' + body)
    return Q.Job(name, d, ["bash", str(sh), d], kind)


def run(j):
    q = Q.Queue(SimpleNamespace(gpus="0", share=""))
    return q.run(j), q


ok, q = run(job("killed", 'if [ "$2" = --resume ]; then st \'"complete"\'; else touch $D/ckpt/commits/a.json; st null; kill -9 $$; fi\n'))
assert ok and q.tries["killed"] == 2
ok, q = run(job("early", f'if [ -e {tmp}/once ]; then [ "$2" = --resume ] && exit 1; st \'"complete"\'; else touch {tmp}/once; st null; kill -9 $$; fi\n'))
assert ok and q.tries["early"] == 2 and len(list((tmp / "runs/train").glob("early_incomplete_*"))) == 1
ok, q = run(job("broken", 'st \'"error"\'; exit 1\n'))
assert not ok and q.tries["broken"] == 2
# GPU filled by somebody else: retried without counting; an old message in a resumed run's log does not hide a real error
n = tmp / "n"
ok, q = run(job("full", f'mkdir -p $D/logs; echo x >> {n}; if [ $(wc -l < {n}) -ge 5 ]; then st \'"complete"\'; else echo torch.OutOfMemoryError >> $D/logs/vla_server.log; '
                        'touch $D/ckpt/commits/a.json; st \'"error"\'; exit 1; fi\n'))
assert ok and q.tries["full"] == 5
m = tmp / "m"
ok, q = run(job("full_then_broken", f'mkdir -p $D/logs; touch $D/ckpt/commits/a.json; echo x >> {m}; [ $(wc -l < {m}) = 1 ] && echo "CUDA out of memory" >> $D/logs/vla_server.log; '
                                    'st \'"error"\'; exit 1\n'))
assert not ok and q.tries["full_then_broken"] == 3
# errors after new checkpoints do not add up
n2 = tmp / "n2"
ok, q = run(job("progress", f'echo x >> {n2}; k=$(wc -l < {n2}); if [ $k -ge 4 ]; then st \'"complete"\'; else touch $D/ckpt/commits/$k.json; st \'"error"\'; exit 1; fi\n'))
assert ok and q.tries["progress"] == 4
body = 'if [ "$2" = --resume ]; then rm -f $D/STOP; st \'"complete"\'; exit 0; fi\ntouch $D/ckpt/commits/a.json; st null\n' \
       'for i in $(seq 200); do [ -e $D/STOP ] && { st \'"paused"\'; exit 0; }; sleep 0.05; done; st \'"error"\'\n'
j, calls = job("quota", body), [0]


def falling():  # enough to start, then nearly nothing, then a new day
    calls[0] += 1
    paused = Q.status(j.out).get("stopped") == "paused"
    return 80000.0 if calls[0] < 5 or paused else 500.0


Q.quota_left = falling
ok, q = run(j)
assert ok and q.tries["quota"] == 2 and "asking it to save" in (tmp / "runs/logs/queue.log").read_text()
Q.quota_left = lambda: 80000.0
ok, _ = run(Q.Job("decide", "", ["bash", "-c", "exit 3"], "cpu", lambda: False))
assert not ok

import importlib  # noqa: E402

P = importlib.reload(Q).pick_gpu
me, G = os.getuid(), lambda *used: [[str(i), f"u{i}", str(u), "32000"] for i, u in enumerate(used)]
who = lambda p: me if p == "1" else -1  # noqa: E731
assert P([0, 1], [], 14000, G(30000, 10), [["u0", "9"]], who) == 1                    # an empty GPU
assert P([0], [], 14000, G(10000, 10), [["u0", "9"]], who) is None                    # somebody's GPU, not shared
assert P([0], [0], 14000, G(10000, 10), [["u0", "9"]], who) == 0                      # shared with consent
assert P([0], [0], 14000, G(10000, 30000), [["u0", "9"]], who) == 0                   # 8 GB still free after the start
assert P([0], [0], 14000, G(14000, 30000), [["u0", "9"]], who) is None                # no GPU would keep 6 GiB free
assert P([0, 1], [0], 14000, G(10, 10), [["u0", "1"]], who) == 1                      # never next to our own job
assert P([1], [], Q.SIM_MIB, G(10, 10), [], who) is not None and P([0], [], 17000, [['0', 'u0', '7', '24564']], [], who) == 0
assert P([1], [], 14000, G(10, 20000), [], who) is None                               # memory in use without a visible process
print("queue ok")
