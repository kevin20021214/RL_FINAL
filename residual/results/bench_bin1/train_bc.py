"""Train SmolVLA with one decoder thread per video to bound worker CPU usage."""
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
