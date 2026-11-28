"""joint-position 動作的 substep 插值模式（M1 審查決定的實驗，configs/env.yaml 的 action_mode）。

hold（Isaac Lab 預設）：decimation 個 substep 都用新 target。
interp：第 i 個 substep（i = 1..decimation）用 prev + (new − prev)·i/decimation；decimation 2 時第一個
substep 用前一個 target 與新 target 的中點。episode reset 後的第一步沒有可靠的前一個 target，用當下關節位置。
"""
from __future__ import annotations

import torch
from isaaclab.envs.mdp.actions import JointPositionAction, JointPositionActionCfg
from isaaclab.utils import configclass


class InterpJointPositionAction(JointPositionAction):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self._prev = self._asset.data.joint_pos[:, self._joint_ids].clone()
        self._last = self._prev.clone()  # 上一步最後送出的 target
        self._fresh = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
        self._sub = 0

    def reset(self, env_ids=None):
        super().reset(env_ids)
        self._fresh[slice(None) if env_ids is None else env_ids] = True

    def set_prev(self, env_ids, prev: torch.Tensor):
        """狀態錨定重播用：指定前一個 target（示範記錄的 jpt[t-1]）。"""
        self._last[env_ids] = prev
        self._fresh[env_ids] = False

    def process_actions(self, actions: torch.Tensor):
        super().process_actions(actions)
        now = self._asset.data.joint_pos[:, self._joint_ids]
        self._prev = torch.where(self._fresh[:, None], now, self._last)
        self._last = self.processed_actions.clone()
        self._fresh[:] = False
        self._sub = 0

    def apply_actions(self):
        self._sub += 1
        a = min(self._sub / self._env.cfg.decimation, 1.0)
        self._asset.set_joint_position_target(self._prev + a * (self.processed_actions - self._prev),
                                              joint_ids=self._joint_ids)


@configclass
class InterpJointPositionActionCfg(JointPositionActionCfg):
    class_type: type = InterpJointPositionAction
