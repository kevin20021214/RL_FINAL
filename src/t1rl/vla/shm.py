"""sim process 與 VLA process 之間的 CPU shared memory 通道（§3.10）。只依賴 numpy，兩個環境共用。

協定：client 寫完請求陣列後才把 req_seq 加一；server 只接受 req_seq == 上一次 + 1，處理完把 resp_seq 設成同值；
client 只接受 resp_seq == 自己送出的序號。任何不符都報錯停止。不用 CUDA IPC（兩邊 torch 版本不同）。
"""
import time
from multiprocessing import resource_tracker, shared_memory

import numpy as np

NMAX, H, W, CHUNK, ADIM, NOISE_DIM, FMAX = 16, 480, 640, 50, 6, 32, 32768
MAGIC = 0x7431726C  # "t1rl"
# header 欄位
MAGIC_I, REQ, RESP, N, HAS_NOISE, STATUS, LAT_US, SERVER_PID, FEAT_DIM, ERR, WANT_FEAT, PHASE = range(12)
INIT, READY, STOP, ERROR = 0, 1, 2, 3
# PHASE：FULL = 一次算完；PREFIX = 只算 prefix（KV cache 留在 server）並回傳特徵；DENOISE = 用上一次 PREFIX 的 cache 與這次的雜訊去噪
FULL, PREFIX, DENOISE = 0, 1, 2
_LAYOUT = [("hdr", np.int64, (16,)), ("img", np.uint8, (NMAX, 2, H, W, 3)), ("state", np.float32, (NMAX, ADIM)),
           ("noise", np.float32, (NMAX, CHUNK, NOISE_DIM)), ("act", np.float32, (NMAX, CHUNK, ADIM)),
           ("feat", np.float32, (NMAX, FMAX))]


class SeqError(RuntimeError):
    pass


class Channel:
    def __init__(self, name=None, create=False):
        size = sum(np.dtype(dt).itemsize * int(np.prod(sh)) for _, dt, sh in _LAYOUT)
        self.shm = shared_memory.SharedMemory(name=name, create=create, size=size if create else 0)
        if not create:  # attach 端不能讓 resource_tracker 在結束時把共享記憶體刪掉
            resource_tracker.unregister(self.shm._name, "shared_memory")
        off = 0
        for key, dt, sh in _LAYOUT:
            setattr(self, key, np.ndarray(sh, dtype=dt, buffer=self.shm.buf, offset=off))
            off += np.dtype(dt).itemsize * int(np.prod(sh))
        if create:
            self.hdr[:] = 0
            self.hdr[MAGIC_I] = MAGIC
        elif self.hdr[MAGIC_I] != MAGIC:
            raise RuntimeError("shared memory magic mismatch")
        self.name, self.created = self.shm.name, create

    # ---- client ----
    def request(self, images, state, noise=None, timeout=120.0, want_features=False, phase=FULL, n=None):
        self.send(images, state, noise, want_features, phase, n)
        return self.wait(timeout)

    def send(self, images, state, noise=None, want_features=False, phase=FULL, n=None):
        """送出請求不等回應（等待期間 client 可以做別的事，例如 SAC 更新）。DENOISE 不需要影像與狀態，給 n。"""
        n = len(state) if n is None else n
        if n > NMAX:
            raise ValueError(f"n_env {n} > NMAX {NMAX}")
        if phase != DENOISE:
            self.img[:n] = images
            self.state[:n] = state
        if noise is not None:
            self.noise[:n] = noise
        self.hdr[N], self.hdr[HAS_NOISE], self.hdr[WANT_FEAT] = n, int(noise is not None), int(want_features)
        self.hdr[PHASE] = phase
        seq = int(self.hdr[REQ]) + 1
        self.hdr[REQ] = seq  # 最後寫：server 看到新序號時請求已完整
        self._pending = (seq, n, want_features)

    def wait(self, timeout=120.0):
        seq, n, want_features = self._pending
        t0 = time.time()
        while int(self.hdr[RESP]) != seq:
            if self.hdr[STATUS] == ERROR:
                raise SeqError(f"server error code {int(self.hdr[ERR])}")
            if int(self.hdr[RESP]) > seq:
                raise SeqError(f"resp_seq {int(self.hdr[RESP])} ahead of req_seq {seq}")
            if time.time() - t0 > timeout:
                raise TimeoutError(f"no response for seq {seq} in {timeout}s")
            time.sleep(0.0002)
        feats = self.feat[:n, : int(self.hdr[FEAT_DIM])].copy() if want_features else None
        return self.act[:n].copy(), int(self.hdr[LAT_US]) / 1000.0, feats

    def close(self, unlink=None):
        self.shm.close()
        if unlink if unlink is not None else self.created:
            self.shm.unlink()
