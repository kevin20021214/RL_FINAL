"""Sim-side VLA client: creates the shared memory and starts the SmolVLA server in the LeRobot env.

Copied from the study code. Protocol (t1rl.vla.shm): PREFIX sends images + joint state and returns
SmolVLA features [N, 960]; DENOISE sends noise [N, 50, 32] and returns joint-target chunks [N, 50, 6].
"""
import os
import subprocess
import time

from t1rl.app import ROOT
from t1rl.vla import shm as S


class VLAClient:
    def __init__(self, ckpt, log_path, task=None, start_timeout=900):
        """ckpt: a SmolVLA checkpoint directory (large_files/checkpoints/...), frozen."""
        self.ch = S.Channel(create=True)
        cmd = [os.path.join(ROOT, "scripts", "env_vla.sh"), "python", "-u", "-m", "t1rl.vla.server",
               "--shm", self.ch.name, "--ckpt", str(ckpt), "--client_pid", str(os.getpid())]
        if task:
            cmd += ["--task", task]
        self.log = open(log_path, "a")
        self.proc = subprocess.Popen(cmd, stdout=self.log, stderr=subprocess.STDOUT, cwd=ROOT)
        t0 = time.time()
        while self.ch.hdr[S.STATUS] != S.READY:
            if self.proc.poll() is not None:
                raise RuntimeError(f"VLA server exited with {self.proc.returncode}; see {log_path}")
            if time.time() - t0 > start_timeout:
                self.close()
                raise TimeoutError("VLA server did not become ready")
            time.sleep(1)

    def act(self, images, state, noise=None, want_features=False):
        """images uint8 [n,2,480,640,3]、state rad [n,6]、noise [n,50,32] 或 None
        → (actions rad [n,50,6], 延遲 ms, 特徵 [n, FEAT_DIM] 或 None)。特徵配置見 t1rl.vla.prefix。"""
        if self.proc.poll() is not None:
            raise RuntimeError(f"VLA server died with {self.proc.returncode}")
        return self.ch.request(images, state, noise, want_features=want_features)

    def send(self, images, state, noise=None, want_features=False, phase=S.FULL, n=None):
        """非阻塞版：send 之後 wait() 拿 (actions, 延遲 ms, 特徵)。phase 見 t1rl.vla.shm（PREFIX 一定回傳特徵）。"""
        if self.proc.poll() is not None:
            raise RuntimeError(f"VLA server died with {self.proc.returncode}")
        self.ch.send(images, state, noise, want_features or phase == S.PREFIX, phase, n)

    def wait(self):
        return self.ch.wait()

    def close(self):
        if getattr(self, "proc", None) is not None and self.proc.poll() is None:
            self.ch.hdr[S.STATUS] = S.STOP
            try:
                self.proc.wait(30)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
        self.ch.close()
        self.log.close()
