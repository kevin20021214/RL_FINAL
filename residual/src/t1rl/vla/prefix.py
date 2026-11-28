"""SmolVLA prefix 特徵（M3）：不改 lerobot，包住 vlm_with_expert.forward 與 embed_prefix，取出 fill_kv_cache 那一次
VLM 前向的 prefix 隱藏狀態。

鎖定 checkpoint 的 prefix 排列（M3 實測）：camera1=wrist 64 個影像 token、camera2=table 64 個、語言 48 個（補齊）、
state 1 個，共 177 個，每個 960 維。每台相機的 64 個 token 視為 8×8 空間網格（SmolVLM pixel shuffle 的列優先順序）。

回傳的特徵（float32，一列 FEAT_DIM = 960 + 32 × 960）：
  [0:960]          全部有效 token 的平均（mean-pool）
  [960:]           2 台相機 × 4×4 網格（8×8 以 2×2 平均池化）= 32 個 token × 960，順序 (camera, row, col)
第四種特徵（VLA 預測的 action chunk）走既有的動作欄位。attention-pool 由 M4 在這 32 個網格 token 上訓練。
"""
import torch

D, N_IMG, N_CAM, GRID = 960, 64, 2, 4
FEAT_DIM = D + N_CAM * GRID * GRID * D


def pool_features(prefix_out: torch.Tensor, pad_mask: torch.Tensor) -> torch.Tensor:
    """prefix_out [n, L, D]、pad_mask [n, L]（True = 有效）→ [n, FEAT_DIM] float32。"""
    x = prefix_out.float()
    m = pad_mask.float()[..., None]
    mean = (x * m).sum(1) / m.sum(1).clamp(min=1)
    img = x[:, : N_CAM * N_IMG].reshape(len(x), N_CAM, 8, 8, D)
    grid = img.reshape(len(x), N_CAM, GRID, 2, GRID, 2, D).mean((3, 5))  # [n, cam, 4, 4, D]
    return torch.cat([mean, grid.reshape(len(x), -1)], dim=1)


def install_capture(policy) -> dict:
    """包住 policy.model 的兩個方法，之後每次 predict_action_chunk 會把 prefix 輸出與 pad mask 放進回傳的 dict。"""
    m, cap = policy.model, {}
    orig_fwd, orig_emb = m.vlm_with_expert.forward, m.embed_prefix

    def fwd(*a, **k):
        out = orig_fwd(*a, **k)
        if k.get("fill_kv_cache"):
            cap["prefix_out"] = out[0][0]
        return out

    def emb(*a, **k):
        out = orig_emb(*a, **k)
        cap["pad_mask"] = out[1]
        return out

    m.vlm_with_expert.forward, m.embed_prefix = fwd, emb
    return cap
