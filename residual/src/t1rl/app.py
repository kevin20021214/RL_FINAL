"""所有 sim 程式都從這裡啟動 Isaac Sim。

- --portable-root：kit 的 log、快取、設定寫到主工作樹的 cache/kit，不寫進 env_isaaclab。
- GPU 獨占：launch() 先取得跨 worktree 共用的 GPU 鎖（t1rl.frozen.gpu_lock），拿不到就不啟動。
- PID 記錄：每個 sim process 在 ROOT/run_state/pids/<pid>.json 記 cmdline、開始時間、最後進度時間。
- 啟動前檢查清單內的舊 PID：已死就刪紀錄；仍存活且超過 2 倍預期間隔沒有進度就結束它。
  不在清單裡的 process 一律不碰，只印出來給便條用。
- watchdog：本 process 超過 2 倍預期間隔沒有呼叫 heartbeat() 就記錄並結束。
- hard_exit：os._exit 前在 ROOT/run_state/exits/<pid>.json 留紀錄。Isaac Sim 有時 os._exit 結束不了（M5 實測），
  scripts/supervise_run.py 看到紀錄 60 秒後 PID 還在就 kill -9（PI 2026-11-05）。
"""
import json
import os
import signal
import subprocess
import sys
import threading
import time
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from t1rl import frozen  # noqa: E402

KIT_ROOT = os.path.join(frozen.MAIN, "cache", "kit")  # worktree 共用主工作樹的快取
PID_DIR = os.path.join(ROOT, "run_state", "pids")
LOG = os.path.join(ROOT, "run_state", "watchdog.log")
EXIT_DIR = os.path.join(ROOT, "run_state", "exits")

_state = {"file": None, "info": None, "last_write": 0.0}


def _log(msg):
    line = f"{time.strftime('%F %T')} pid={os.getpid()} {msg}"
    print(f"[t1rl.app] {line}", flush=True)
    with open(LOG, "a") as f:
        f.write(line + "\n")


def _cmdline(pid):
    try:
        with open(f"/proc/{pid}/cmdline", "rb") as f:
            return f.read().replace(b"\0", b" ").decode().strip()
    except OSError:
        return None


def check_stale():
    """處理清單內的舊 PID；回傳清單外、正在用 GPU 的 process（只報告）。"""
    os.makedirs(PID_DIR, exist_ok=True)
    known = set()
    for name in os.listdir(PID_DIR):
        path = os.path.join(PID_DIR, name)
        try:  # 平行啟動時，別的 process 可能剛刪掉這筆紀錄
            with open(path) as f:
                info = json.load(f)
        except (FileNotFoundError, json.JSONDecodeError):
            continue
        pid = info["pid"]
        known.add(pid)
        cmd = _cmdline(pid)
        if cmd is None or cmd != info["cmdline"]:  # 已結束，或 PID 已被別的程式重用
            if os.path.exists(path):
                try:
                    os.remove(path)
                except FileNotFoundError:
                    pass
            continue
        idle = time.time() - info["last_progress"]
        if idle > 2 * info["expected_gap_s"]:
            if info.get("start_ticks") != _process_identity(pid)["start_ticks"] or info.get("pgid") != os.getpgid(pid):
                _log(f"stale pid={pid} has no matching process identity; not touched")
                continue
            _log(f"kill stale pid={pid} idle={idle:.0f}s expected_gap={info['expected_gap_s']}s cmd={cmd}")
            os.kill(pid, signal.SIGKILL)
            os.remove(path)
    try:
        out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory",
                              "--format=csv,noheader"], capture_output=True, text=True, timeout=30).stdout
    except (OSError, subprocess.TimeoutExpired):
        out = ""
    others = [ln for ln in out.splitlines() if ln and int(ln.split(",")[0]) not in known | {os.getpid()}]
    for ln in others:
        _log(f"GPU process not in pid list (not touched): {ln}")
    return others


def heartbeat(note=""):
    """報告進度。寫檔最多每 5 秒一次。"""
    now = time.time()
    _state["info"]["last_progress"] = now
    _state["info"]["note"] = note
    if now - _state["last_write"] > 5:
        tmp = _state["file"] + ".tmp"
        with open(tmp, "w") as f:
            json.dump(_state["info"], f)
        os.replace(tmp, _state["file"])
        _state["last_write"] = now


def _watchdog():
    while True:
        time.sleep(10)
        info = _state["info"]
        idle = time.time() - info["last_progress"]
        if idle > 2 * info["expected_gap_s"]:
            _log(f"watchdog: no progress for {idle:.0f}s (expected gap {info['expected_gap_s']}s, "
                 f"last note {info.get('note')!r}); exiting")
            release()
            hard_exit(3, "heartbeat watchdog")


def _process_identity(pid):
    with open(f"/proc/{pid}/stat") as f:
        tail = f.read().rsplit(")", 1)[1].split()
    return {"pgid": os.getpgid(pid), "start_ticks": int(tail[19])}


def _write_exit_record(code, reason):
    """Commit one complete JSON record before exposing its final filename."""
    os.makedirs(EXIT_DIR, exist_ok=True)
    pid = os.getpid()
    record = {"pid": pid, "cmdline": _cmdline(pid), "time": time.time(),
              "code": code, "reason": reason, **_process_identity(pid),
              "supervisor_token": os.environ.get("T1RL_SUPERVISOR_TOKEN")}
    fd, tmp = tempfile.mkstemp(prefix=f".{pid}.", suffix=".tmp", dir=EXIT_DIR)
    with os.fdopen(fd, "w") as f:
        json.dump(record, f, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, os.path.join(EXIT_DIR, f"{pid}.json"))
    directory = os.open(EXIT_DIR, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)
    return record


def hard_exit(code, reason):
    """Leave an atomic owned-process record before the emergency exit."""
    _write_exit_record(code, reason)
    os._exit(code)


def release():
    if _state["file"] and os.path.exists(_state["file"]):
        os.remove(_state["file"])


def register(expected_gap_s: float = 600.0, check: bool = True):
    """寫 PID 紀錄並啟動 watchdog。不跑 Isaac Sim 的 GPU process（例如 VLA server）也用這個。"""
    if check:
        others = check_stale()
        if others:
            print(f"[t1rl.app] WARNING: {len(others)} GPU process(es) not started by t1rl are running", flush=True)
    os.makedirs(PID_DIR, exist_ok=True)
    _state["file"] = os.path.join(PID_DIR, f"{os.getpid()}.json")
    _state["info"] = {"pid": os.getpid(), "cmdline": _cmdline(os.getpid()), "start": time.time(),
                      "last_progress": time.time(), "expected_gap_s": expected_gap_s, "note": "launch",
                      **_process_identity(os.getpid())}
    heartbeat("launch")
    threading.Thread(target=_watchdog, daemon=True).start()


def launch(headless: bool = True, expected_gap_s: float = 600.0, **kwargs):
    """expected_gap_s：兩次 heartbeat() 之間預期的最長間隔（啟動也算在內）。"""
    frozen.gpu_lock(" ".join(sys.argv))
    register(expected_gap_s)

    from isaaclab.app import AppLauncher

    # Isaac Lab 2.2 selects the renderer with /renderer/activeGpu, whose
    # graphics-device index is not remapped by CUDA_VISIBLE_DEVICES.  Newer
    # Isaac Lab selects by CUDA index instead.  Backport that behavior only
    # when explicitly requested by a single-GPU launcher; physics already uses
    # the masked CUDA index supplied through ``device``.
    renderer_cuda_index = os.environ.get("T1RL_RENDERER_CUDA_INDEX")
    if renderer_cuda_index is not None:
        if not renderer_cuda_index.isdigit():
            raise ValueError(f"T1RL_RENDERER_CUDA_INDEX must be a non-negative integer, got {renderer_cuda_index!r}")
        original_resolve = AppLauncher._resolve_device_settings

        def resolve_device_by_cuda_index(launcher, launcher_args):
            original_resolve(launcher, launcher_args)
            launcher_args["active_gpu"] = None

        AppLauncher._resolve_device_settings = resolve_device_by_cuda_index
        cuda_selector = f"--/renderer/multiGpu/activeCudaGpus={renderer_cuda_index},"
        kwargs["kit_args"] = f"{kwargs.get('kit_args', '')} {cuda_selector}".strip()

    kit_args = f"--portable-root {KIT_ROOT} " + kwargs.pop("kit_args", "")
    app = AppLauncher(headless=headless, kit_args=kit_args.strip(), **kwargs).app
    heartbeat("app ready")
    return app


def close(app, env=None):
    """先關 env 再關 app（沒關 env 時 app.close() 會卡住）。關閉期間 PID 紀錄保留，
    watchdog 改成 60 s 間隔：卡在關閉超過 2 分鐘就記錄並結束。app.close() 可能直接
    結束 process，留下的紀錄由下一次 check_stale() 清掉。"""
    if env is not None:
        env.close()
    _state["info"]["expected_gap_s"] = 60
    heartbeat("closing")
    sys.stdout.flush()
    app.close()
    release()
