"""階段機與 strict success（§3.2、§3.3）。純 torch，不依賴 Isaac Sim，CPU 可測。

輸入只有 critic_priv（[N, 38]，欄位見 PRIV）。階段只看當下物理狀態；杯子掉了條件自然消失，階段自動退回。
- 注意：M1 示範測試把「接觸造成的退回」一律算判定閃爍（scripts/m01_gate.py），那只適用於示範測試。
  RL 與評估裡接觸消失代表真實掉杯或放手，階段照常退回，不套用那個分類。
- 夾住（M1 審查決定）：雙指接觸連續 debounce_steps 步才進入；雙指接觸連續消失 grasp_exit_lost_steps 步，
  或兩指都沒有接觸連續 grasp_exit_none_steps（5）步，任一成立就退出。「接觸」= 該指對杯子的力 > f_grasp_n。
- 其他條件：連續 debounce_steps 步維持新值才翻轉。
- 階段 4（M1 審查決定，對 spec 的細化）：杯底中心在托盤內緣 xy 範圍內，且杯底 z 不高於
  托盤底面（托盤 base 的頂面）+ tray_in_z_margin_m；拿在托盤上方算階段 3。
strict success 的五個條件（不 debounce）連續 hold_steps 步成立才算成功。
"""
from dataclasses import dataclass

import torch

# critic_priv 欄位配置（env-local 位置、world 速度、接觸力為對杯子的 filtered force）
_FIELDS = [
    ("cup_pos", 3), ("cup_quat", 4), ("cup_lin_vel", 3), ("cup_ang_vel", 3),
    ("wall_pos", 3), ("tray_pos", 3), ("ee_pos", 3), ("jaw_pos", 3), ("cup_minus_ee", 3),
    ("force_gripper", 3), ("force_jaw", 3), ("force_norms", 2), ("gripper_joint", 1), ("cup_up_cos", 1),
]
PRIV = {}
_i = 0
for _name, _n in _FIELDS:
    PRIV[_name] = slice(_i, _i + _n)
    _i += _n
PRIV_DIM = _i
assert PRIV_DIM == 38


@dataclass
class StageCfg:
    f_grasp_n: float
    f_release_n: float
    gripper_open_min: float
    # 牆 cuboid 半尺寸，牆的 z 是中心。沒有預設值：牆 mesh 高度在 M2 由 0.10 改為 0.20，
    # 舊 fixture（0.10 版）與新 env（0.20 版）離線重算時都必須明確給，否則牆頂會算錯
    wall_half_size: tuple
    table_z: float = 0.74
    tray_half_height: float = 0.003
    tray_inner_half_xy: tuple = (0.102, 0.062)  # 托盤內緣（扣掉 0.008 的邊條）
    debounce_steps: int = 3
    grasp_exit_lost_steps: int = 15
    grasp_exit_none_steps: int = 5
    tray_in_z_margin_m: float = 0.03  # max(托盤內緣高度 0.012, 0.03)
    lift_margin_m: float = 0.02
    hold_steps: int = 30
    upright_max_deg: float = 15.0
    lin_vel_max: float = 0.02
    ang_vel_max: float = 0.3
    fall_below_table_m: float = 0.05


def stage_cfg_from_yaml(y: dict, table_z: float, wall_half_size: tuple, tray_half_height: float) -> StageCfg:
    """configs/env.yaml -> StageCfg。幾何常數由呼叫端（env cfg）提供。env 與離線分析共用。"""
    s, st = y["stages"], y["strict_success"]
    return StageCfg(
        f_grasp_n=s["f_grasp_n"], f_release_n=st["f_release_n"], gripper_open_min=st["gripper_open_min"],
        table_z=table_z, wall_half_size=tuple(wall_half_size), tray_half_height=tray_half_height,
        tray_inner_half_xy=tuple(s["tray_inner_half_xy"]), debounce_steps=s["debounce_steps"],
        grasp_exit_lost_steps=s["grasp_exit_lost_steps"], grasp_exit_none_steps=s["grasp_exit_none_steps"],
        tray_in_z_margin_m=s["tray_in_z_margin_m"], lift_margin_m=s["lift_margin_m"], hold_steps=st["hold_steps"],
        upright_max_deg=st["upright_max_deg"], lin_vel_max=st["lin_vel_max"], ang_vel_max=st["ang_vel_max"],
        fall_below_table_m=y["fall_terminal_below_table_m"],
    )


def raw_conditions(priv: torch.Tensor, cfg: StageCfg) -> dict:
    """當下的原始布林條件，全部 [N]。cup_pos 的 z 是杯底（杯子 root 在杯底）。"""
    cup = priv[:, PRIV["cup_pos"]]
    wall = priv[:, PRIV["wall_pos"]]
    tray = priv[:, PRIV["tray_pos"]]
    f = priv[:, PRIV["force_norms"]]
    wall_top = wall[:, 2] + cfg.wall_half_size[2]
    tray_top = tray[:, 2] + cfg.tray_half_height
    in_tray_xy = ((cup[:, 0] - tray[:, 0]).abs() <= cfg.tray_inner_half_xy[0]) & (
        (cup[:, 1] - tray[:, 1]).abs() <= cfg.tray_inner_half_xy[1])
    upright = priv[:, PRIV["cup_up_cos"]].squeeze(1) >= torch.cos(torch.deg2rad(torch.tensor(cfg.upright_max_deg)))
    still = (priv[:, PRIV["cup_lin_vel"]].norm(dim=1) < cfg.lin_vel_max) & (
        priv[:, PRIV["cup_ang_vel"]].norm(dim=1) < cfg.ang_vel_max)
    touch = f > cfg.f_grasp_n
    return {
        "grasp": touch.all(dim=1),
        "touch_none": ~touch.any(dim=1),
        "lift": cup[:, 2] > wall_top + cfg.lift_margin_m,
        # 牆靠托盤那一側是 env-local -Y
        "over_wall": (cup[:, 1] < wall[:, 1] - cfg.wall_half_size[1]) & (cup[:, 2] > tray_top),
        "in_tray": in_tray_xy & (cup[:, 2] <= tray_top + cfg.tray_in_z_margin_m),
        "strict_in_tray": in_tray_xy,
        "strict_upright": upright,
        "strict_open": priv[:, PRIV["gripper_joint"]].squeeze(1) > cfg.gripper_open_min,
        "strict_released": (f < cfg.f_release_n).all(dim=1),
        "strict_still": still,
        "fall": cup[:, 2] < cfg.table_z - cfg.fall_below_table_m,
    }


OUTCOMES = ("running", "strict", "fall", "timeout")


def outcome(success: torch.Tensor, fall: torch.Tensor, timeout: torch.Tensor) -> torch.Tensor:
    """終止原因的索引（OUTCOMES）。同一步多個成立時 strict > fall > timeout。
    訓練 env 的內建終止（StrictSuccessTerm、cup_fell 都讀同一台 StageMachine）與評估迴圈都用這個函數。"""
    o = torch.where(timeout, 3, 0)
    o = torch.where(fall, 2, o)
    return torch.where(success, 1, o)


def step_outcome(success: torch.Tensor, fall: torch.Tensor, terminated: torch.Tensor,
                 truncated: torch.Tensor) -> torch.Tensor:
    """Build the current step's reason without consulting Isaac Lab's cached term history.

    Isaac Lab 2.2 keeps the last non-zero value returned by ``get_term()`` across
    resets.  The values saved by ``StrictSuccessTerm`` are from the current
    pre-reset step, while Gymnasium's terminated/truncated outputs say whether
    that step actually ended the episode.
    """
    return outcome(success & terminated, fall & terminated, truncated)


DEBOUNCED = ("lift", "over_wall", "in_tray")
STRICT = ("strict_in_tray", "strict_upright", "strict_open", "strict_released", "strict_still")


class StageMachine:
    """批次階段機。step() 每個控制步呼叫一次；reset(ids) 在 episode 開始時呼叫。"""

    def __init__(self, num_envs: int, cfg: StageCfg, device="cpu"):
        self.cfg = cfg
        z = lambda dt=torch.bool: torch.zeros(num_envs, dtype=dt, device=device)  # noqa: E731
        self.state = {k: z() for k in (*DEBOUNCED, "grasp")}
        self.count = {k: z(torch.long) for k in (*DEBOUNCED, "grasp_on", "grasp_lost", "grasp_none")}
        self.hold = z(torch.long)
        self.t = z(torch.long)
        self.stage = z(torch.long)
        self.first_entry = torch.full((num_envs, 5), -1, dtype=torch.long, device=device)
        self.success = z()
        self.fall = z()
        self.reset()

    def reset(self, ids=None):
        ids = slice(None) if ids is None else ids
        for k in self.state:
            self.state[k][ids] = False
        for k in self.count:
            self.count[k][ids] = 0
        self.hold[ids] = 0
        self.t[ids] = 0
        self.stage[ids] = 0
        self.first_entry[ids] = -1
        self.first_entry[ids, 0] = 0
        self.success[ids] = False
        self.fall[ids] = False

    def step(self, priv: torch.Tensor):
        raw = raw_conditions(priv, self.cfg)
        for k in DEBOUNCED:
            differ = raw[k] != self.state[k]
            self.count[k] = torch.where(differ, self.count[k] + 1, torch.zeros_like(self.count[k]))
            flip = self.count[k] >= self.cfg.debounce_steps
            self.state[k] = torch.where(flip, raw[k], self.state[k])
            self.count[k] = torch.where(flip, torch.zeros_like(self.count[k]), self.count[k])
        self._step_grasp(raw)
        s = self.state
        stage = torch.zeros_like(self.stage)
        stage = torch.where(s["grasp"], torch.ones_like(stage), stage)
        stage = torch.where(s["grasp"] & s["lift"], torch.full_like(stage, 2), stage)
        stage = torch.where(s["over_wall"], torch.full_like(stage, 3), stage)
        stage = torch.where(s["in_tray"], torch.full_like(stage, 4), stage)
        self.stage = stage
        self.t += 1
        new = (self.first_entry.gather(1, stage[:, None]).squeeze(1) < 0)
        rows = torch.nonzero(new).squeeze(1)
        self.first_entry[rows, stage[rows]] = self.t[rows]
        ok = torch.stack([raw[k] for k in STRICT]).all(dim=0)
        self.hold = torch.where(ok, self.hold + 1, torch.zeros_like(self.hold))
        self.success = self.hold >= self.cfg.hold_steps
        self.fall = raw["fall"]
        return raw

    def _step_grasp(self, raw):
        c, g, cfg = self.count, self.state["grasp"], self.cfg
        inc = lambda cnt, cond: torch.where(cond, cnt + 1, torch.zeros_like(cnt))  # noqa: E731
        c["grasp_on"] = inc(c["grasp_on"], ~g & raw["grasp"])
        c["grasp_lost"] = inc(c["grasp_lost"], g & ~raw["grasp"])
        c["grasp_none"] = inc(c["grasp_none"], g & raw["touch_none"])
        enter = c["grasp_on"] >= cfg.debounce_steps
        leave = (c["grasp_lost"] >= cfg.grasp_exit_lost_steps) | (c["grasp_none"] >= cfg.grasp_exit_none_steps)
        self.state["grasp"] = (g | enter) & ~leave
        for k in ("grasp_on", "grasp_lost", "grasp_none"):
            c[k] = torch.where(enter | leave, torch.zeros_like(c[k]), c[k])
