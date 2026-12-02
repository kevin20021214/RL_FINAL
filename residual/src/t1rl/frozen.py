"""凍結檔案的 sha256 清單（PI 2026-11-05 M06 決定 6）：phi/、eval_conditions/、checkpoints/sft_locked/ 設成唯讀，
每個 run 啟動時核對 configs/frozen_sha256.json。新增凍結檔（例如新版 Φ 表）後重寫清單：
scripts/env_sim.sh python -m t1rl.frozen --write

git worktree（PI 2026-11-05 M7 簽核，M8 開發用）：worktree 只能在 MAIN/worktrees/ 底下；凍結檔一律從主工作樹（MAIN）唯讀引用
並核對清單；GPU 鎖 MAIN/run_state/gpu.lock 跨 worktree 共用（t1rl.app.launch 取得）。
程式凍結：docs/code_freeze.json 記 DSRL 與 residual 各自的固定 commit；run 啟動與每次 resume 都核對 CODE_PATHS 相同。
"""
import hashlib
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MAIN = os.path.dirname(subprocess.run(["git", "-C", ROOT, "rev-parse", "--path-format=absolute", "--git-common-dir"],
                                      capture_output=True, text=True, check=True).stdout.strip())
# The published Study-3 snapshot is vendored as MAIN/residual in RL_FINAL.
# Keep the historical root/worktree layouts valid while allowing that explicit
# standalone subproject location; arbitrary nested copies remain rejected.
assert (ROOT == MAIN or ROOT == os.path.join(MAIN, "residual")
        or ROOT.startswith(os.path.join(MAIN, "worktrees") + os.sep)), \
    f"repo 必須是 {MAIN}、{MAIN}/residual 或 {MAIN}/worktrees/*：{ROOT}"
DIRS = ("phi", "eval_conditions", "checkpoints/sft_locked")
MANIFEST = os.path.join(ROOT, "configs", "frozen_sha256.json")
GPU_LOCK = os.path.join(MAIN, "run_state", "gpu.lock")
CODE_PATHS = ("src", "scripts", "configs")
CODE_FREEZE = os.path.join(ROOT, "docs", "code_freeze.json")
_held = []


def scan():
    out = {}
    for d in DIRS:
        for base, _, files in os.walk(os.path.join(MAIN, d)):
            for f in sorted(files):
                p = os.path.join(base, f)
                h = hashlib.sha256()
                with open(p, "rb") as fh:
                    for blk in iter(lambda: fh.read(1 << 22), b""):
                        h.update(blk)
                out[os.path.relpath(p, MAIN)] = h.hexdigest()
    return out


def require_clean(what="this script", paths=("src", "scripts")):
    """paths 有未 commit 的修改或新檔就結束（PI 2026-11-05 M06 決定 6、M7 決定 4）。回傳已 commit 的 HEAD。"""
    git = lambda *a: subprocess.run(["git", "-C", ROOT, *a], capture_output=True, text=True).stdout  # noqa: E731
    dirty = git("status", "--porcelain", "--", *paths)
    if dirty:
        sys.exit(f"{'/、'.join(paths)}/ 有未 commit 的修改，拒絕執行 {what}：\n{dirty}")
    return git("rev-parse", "HEAD").strip()


def same_code(commit, paths=CODE_PATHS):
    """HEAD 與 commit 在 paths 下的內容完全相同（未 commit 的修改由 require_clean 另外擋）。"""
    return subprocess.run(["git", "-C", ROOT, "diff", "--quiet", commit, "HEAD", "--", *paths]).returncode == 0


def require_code(kind, start=None, what="this run"):
    """程式凍結（PI 2026-11-05 M7 簽核第 4 條）：工作樹乾淨、與 docs/code_freeze.json[kind] 相同；resume 時另與 run 開始的 commit 相同。"""
    head = require_clean(what, CODE_PATHS)
    freeze = json.load(open(CODE_FREEZE)).get(kind)
    if not freeze or not same_code(freeze):
        sys.exit(f"{'/、'.join(CODE_PATHS)}/ 與 {kind} 的凍結 commit {freeze} 不同，拒絕執行 {what}")
    if start and not same_code(start):
        sys.exit(f"{'/、'.join(CODE_PATHS)}/ 與 run 開始時的 commit {start} 不同，拒絕 resume {what}")
    return head


def gpu_lock(what="this process"):
    """GPU 獨占：非阻塞取得跨 worktree 共用的鎖，拿不到就結束。鎖隨 process 結束（含 kill -9）釋放。"""
    import fcntl

    os.makedirs(os.path.dirname(GPU_LOCK), exist_ok=True)
    fd = os.open(GPU_LOCK, os.O_RDWR | os.O_CREAT, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        sys.exit(f"GPU 鎖 {GPU_LOCK} 被佔用（{open(GPU_LOCK).read().strip()}），拒絕執行 {what}")
    os.ftruncate(fd, 0)
    os.write(fd, f"pid {os.getpid()} root {ROOT} cmd {' '.join(sys.argv)}\n".encode())
    _held.append(fd)


def check():
    """回傳不一致的清單（缺檔、多檔、hash 不同）；空清單表示通過。"""
    want, have = json.load(open(MANIFEST)), scan()
    return sorted({k for k in want.keys() | have.keys() if want.get(k) != have.get(k)})


if __name__ == "__main__":
    if "--write" in sys.argv:
        json.dump(scan(), open(MANIFEST, "w"), indent=1, sort_keys=True)
        print("wrote", MANIFEST)
    else:
        bad = check()
        print("ok" if not bad else bad)
        sys.exit(1 if bad else 0)
