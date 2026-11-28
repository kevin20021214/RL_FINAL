"""T1 環境（複製自 so101_isaaclab，改名避免和 env_isaaclab 裡的 editable 安裝互相覆蓋）。"""
import gymnasium as gym

gym.register(
    id="T1-SO101-RL-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={"env_cfg_entry_point": f"{__name__}.t1_env_cfg:T1EnvCfg"},
)
