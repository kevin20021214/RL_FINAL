"""lerobot-train for the BC SmolVLA (T1 recipe, launched by train_bc.sh). The only change: one AV1 decoder thread per video. PyAV's default opens
one per CPU core in every worker (48 here), which is slower and eats this account's 2048-task limit."""
import av

_open = av.open


def _one_thread(*a, **k):
    c = _open(*a, **k)
    if k.get("mode", a[1] if len(a) > 1 else "r") == "r":
        for s in c.streams.video:
            s.thread_count = 1
    return c


av.open = _one_thread
from lerobot.scripts.lerobot_train import main  # noqa: E402

if __name__ == "__main__":
    main()
