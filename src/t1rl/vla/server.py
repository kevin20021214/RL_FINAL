"""VLA server（lerobot_so101）：載入 SFT checkpoint，經 shared memory 回應 sim process 的請求。

請求：影像 uint8 [n, 2(wrist, table), 480, 640, 3]、關節狀態 rad [n, 6]、雜訊 [n, 50, 32] 或無。
回應：50 步絕對 joint target，已換回 sim 單位 rad [n, 50, 6]。資料集單位只存在這一側（t1rl.vla.units）。
由 t1rl.rl.vla_client.VLAClient 啟動；client 結束或送 STOP 時退出。

兩段式（M5，DSRL 用）：PREFIX 只算 VLM prefix（影像、語言、狀態）並把 KV cache 留在 server，回傳特徵；actor 看特徵決定 w 後，
DENOISE 用那份 cache 與 w 跑 10 步去噪。兩段合起來和 FULL 是同一串運算（lerobot SmolVLA sample_actions 拆成兩半），
scripts/m05_integration.py 比對兩者的動作與特徵。
"""
import argparse
import os
import time
from pathlib import Path

import numpy as np
import torch

from t1rl.app import heartbeat, register
from t1rl.vla import shm as S
from t1rl.vla.prefix import FEAT_DIM, install_capture, pool_features
from t1rl.vla.units import lerobot_to_sim, sim_to_lerobot


def _resolve_local_model_path(model_name, repo_root=None):
    """Resolve a checkpoint's portable ``./`` or ``../`` VLM reference.

    Some shipped checkpoints were saved from ``src/`` and therefore contain a
    path such as ``../large_files/...``.  Do not make server startup depend on
    the caller's working directory; fall back to the same path inside this
    repository when it exists.  Hub model IDs are returned unchanged.
    """
    raw = str(model_name)
    ref = Path(raw).expanduser()
    if ref.is_absolute() or not raw.startswith(("./", "../")):
        return raw

    root = Path(repo_root) if repo_root is not None else Path(__file__).resolve().parents[3]
    candidates = [Path.cwd() / ref, root / ref]
    parts = list(ref.parts)
    while parts and parts[0] in (".", ".."):
        parts.pop(0)
    candidates.append(root.joinpath(*parts))
    for candidate in candidates:
        if candidate.exists():
            return str(candidate.resolve())
    return raw


def load(ckpt, device):
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

    config = PreTrainedConfig.from_pretrained(ckpt)
    config.vlm_model_name = _resolve_local_model_path(config.vlm_model_name)
    policy = SmolVLAPolicy.from_pretrained(ckpt, config=config).to(device).eval()
    pre, post = make_pre_post_processors(policy.config, ckpt)
    policy.t1rl_capture = install_capture(policy)
    assert not policy.config.adapt_to_pi_aloha and not policy.model._rtc_enabled()  # denoise() 沒有這兩條分支
    return policy, pre, post


def prefix_only(policy, batch, cache):
    """走 lerobot 自己的前處理（predict_action_chunk → _get_action_chunk），但 sample_actions 換成只算 prefix 的版本
    （照抄 SmolVLA sample_actions 的前半），KV cache 存進 cache。回傳值不用。"""
    from lerobot.policies.smolvla.modeling_smolvla import make_att_2d_masks

    m = policy.model

    def stub(images, img_masks, lang_tokens, lang_masks, state, noise=None, **kw):
        embs, pad, att = m.embed_prefix(images, img_masks, lang_tokens, lang_masks, state=state)
        _, kv = m.vlm_with_expert.forward(attention_mask=make_att_2d_masks(pad, att), position_ids=torch.cumsum(pad, dim=1) - 1,
                                          past_key_values=None, inputs_embeds=[embs, None], use_cache=m.config.use_cache,
                                          fill_kv_cache=True)
        cache.update(pad=pad, kv=kv)
        return torch.zeros(state.shape[0], m.config.chunk_size, m.config.max_action_dim, device=state.device)

    m.sample_actions = stub  # instance 屬性蓋過 method，finally 裡刪掉就恢復
    try:
        policy.predict_action_chunk(batch)
    finally:
        del m.sample_actions


def denoise(policy, cache, noise):
    """SmolVLA sample_actions 的後半（去噪迴圈），再照 _get_action_chunk 去掉補齊的動作維度。"""
    m = policy.model
    bsize, dt = noise.shape[0], -1.0 / m.config.num_steps
    x_t = noise
    for step in range(m.config.num_steps):
        t = torch.tensor(1.0 + step * dt, dtype=torch.float32, device=noise.device).expand(bsize)
        x_t = x_t + dt * m.denoise_step(x_t=x_t, prefix_pad_masks=cache["pad"], past_key_values=cache["kv"], timestep=t)
    return x_t[:, :, : policy.config.action_feature.shape[0]]


@torch.no_grad()
def infer(policy, pre, post, ch, n, task, device, cache):
    phase = int(ch.hdr[S.PHASE])
    if phase == S.DENOISE:
        assert cache.get("n") == n, "DENOISE 要接在同樣 n 的 PREFIX 後面"
        return lerobot_to_sim(post(denoise(policy, cache, torch.from_numpy(ch.noise[:n]).to(device))).float().cpu().numpy())
    img = torch.from_numpy(ch.img[:n]).permute(0, 1, 4, 2, 3).float().div_(255.0)  # [n, 2, 3, H, W]
    batch = {
        "observation.images.wrist": img[:, 0],
        "observation.images.table": img[:, 1],
        "observation.state": torch.from_numpy(sim_to_lerobot(ch.state[:n])),
        "task": [task] * n,
    }
    batch = pre(batch)
    if phase == S.PREFIX:
        prefix_only(policy, batch, cache)
        cache["n"] = n
        a = None
    else:
        noise = torch.from_numpy(ch.noise[:n]).to(device) if ch.hdr[S.HAS_NOISE] else None
        a = post(policy.predict_action_chunk(batch, noise=noise))
    if ch.hdr[S.WANT_FEAT] or phase == S.PREFIX:
        cap = policy.t1rl_capture
        ch.feat[:n, :FEAT_DIM] = pool_features(cap["prefix_out"], cap["pad_mask"]).cpu().numpy()
        ch.hdr[S.FEAT_DIM] = FEAT_DIM
    return np.zeros((n, S.CHUNK, S.ADIM), np.float32) if a is None else lerobot_to_sim(a.float().cpu().numpy())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--shm", required=True)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--task", default="Move the cup over the wall and place it in the tray")
    p.add_argument("--client_pid", type=int, required=True)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    register(expected_gap_s=600, check=False)
    ch = S.Channel(args.shm)
    policy, pre, post = load(args.ckpt, args.device)
    torch.backends.cudnn.benchmark = False
    ch.hdr[S.SERVER_PID] = os.getpid()
    ch.hdr[S.STATUS] = S.READY
    heartbeat("ready")
    last, t_check, cache = int(ch.hdr[S.REQ]), time.time(), {}
    try:
        while ch.hdr[S.STATUS] != S.STOP:
            seq = int(ch.hdr[S.REQ])
            if seq == last:
                if time.time() - t_check > 5:
                    os.kill(args.client_pid, 0)  # client 已死就丟 ProcessLookupError 結束
                    heartbeat("idle")
                    t_check = time.time()
                time.sleep(0.0002)
                continue
            if seq != last + 1:
                ch.hdr[S.ERR] = 1
                ch.hdr[S.STATUS] = S.ERROR
                raise S.SeqError(f"req_seq jumped from {last} to {seq}")
            t0 = time.time()
            n = int(ch.hdr[S.N])
            ch.act[:n] = infer(policy, pre, post, ch, n, args.task, args.device, cache)
            ch.hdr[S.LAT_US] = int((time.time() - t0) * 1e6)
            ch.hdr[S.RESP] = seq
            last = seq
            heartbeat(f"seq {seq}")
    finally:
        ch.close()


if __name__ == "__main__":
    main()
