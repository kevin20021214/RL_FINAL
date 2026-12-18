"""Study 4 gate 1 stage 1B: the C3 FAR training reset (reports/S4_gate1b_design_20261203.md section 1; the user's
authorisation reviews/S4_gate1b_request_20261203.md section 一). Nothing under src/ or configs/ changes.

C3FAR (below) is the single source of the ranges for every gate-1B file: wall_y, wall_height, cup_clearance uniform as
the 1A candidate C3; cup_x 50 % inner [0.79, 0.89] + 50 % outer [0.95, 1.05] (0.89-0.95 never drawn); joint offset the
env's own reset_robot_joints (+-0.1 rad x 6, untouched); tray fixed (untouched).

make_env_c3far(n_env, seed) = the steps of t1rl.rl.dsrl.make_env (src/t1rl/rl/dsrl.py:52, copied: that function builds
its cfg inside) on a fresh envcfg.T1EnvCfg(); then on THIS cfg instance only, events.reset_divided_workspace is replaced
by a shallow copy of the term with func = reset_c3far and new params (the original term object is not mutated, so a second
T1EnvCfg, or the class default, keeps the frozen func and ranges; configclass also deep-copies defaults per instance).

reset_c3far: per reset call, one zone draw per env id, outer = rand < 0.5, from its OWN torch.Generator on the env's
device (created on the first call, seeded with zone_seed = the env seed; the reviewer's reply 20261203_072800: an explicit,
independent stream), so the global torch RNG sees only the frozen sampler's draws. Then the FROZEN
t1rl.envs.mdp.events.reset_divided_workspace (imported, unchanged) once for the inner ids with cup_x_range = inner and once
for the outer ids with outer (an empty group is skipped). The generator is kept on the env as env.c3far_zone_gen.
Explicit parameters, no **params: Isaac Lab's manager compares the function's parameter names with the term's params
(ManagerBase._resolve_common_term_cfg) and a **kwargs signature fails that check.
Isaac is imported only inside the functions (run_s4b.py --config_only and the CPU tests import this module without it).
usage: from c3far_env import C3FAR, make_env_c3far   (after the Isaac app is up for make_env_c3far)
"""
import copy

C3FAR = {"wall_y": (-0.21, -0.17), "wall_height": (0.05, 0.13), "cup_clearance": (0.05, 0.17),
         "cup_x_inner": (0.79, 0.89), "cup_x_outer": (0.95, 1.05), "outer_share": 0.5,
         "joint_offset": "env reset_robot_joints +-0.1 rad x 6 (unchanged)", "tray": "fixed TRAY_POS (unchanged)"}


def reset_c3far(env, env_ids, cup_x_inner, cup_x_outer, zone_seed, wall_y_range, wall_height_range,
                cup_wall_clearance_range, table_height, wall_size_z, wall_cfg, cup_cfg):
    import torch
    from t1rl.envs.mdp.events import reset_divided_workspace

    g = getattr(env, "c3far_zone_gen", None)
    if g is None:
        g = env.c3far_zone_gen = torch.Generator(device=env.device)
        g.manual_seed(int(zone_seed))
    outer = torch.rand(len(env_ids), device=env.device, generator=g) < C3FAR["outer_share"]
    for ids, rng in ((env_ids[~outer], cup_x_inner), (env_ids[outer], cup_x_outer)):
        if len(ids):
            reset_divided_workspace(env, ids, wall_y_range=wall_y_range, wall_height_range=wall_height_range,
                                    cup_x_range=rng, cup_wall_clearance_range=cup_wall_clearance_range,
                                    table_height=table_height, wall_size_z=wall_size_z, wall_cfg=wall_cfg, cup_cfg=cup_cfg)


def make_env_c3far(n_env, seed):
    import gymnasium as gym
    import t1rl.envs.t1_env_cfg as envcfg

    cfg = envcfg.T1EnvCfg()
    cfg.scene.num_envs, cfg.seed = n_env, seed
    cfg.observations.rgb_camera = None  # 相機直接讀，只在 chunk 邊界渲染（M3）
    cfg.sim.render_interval = 10 ** 6
    cfg.num_rerenders_on_reset = 0  # 改成在下一個邊界補渲染，見 DSRL._observe
    old = cfg.events.reset_divided_workspace
    term = copy.copy(old)
    p = {k: v for k, v in old.params.items() if k != "cup_x_range"}
    p.update(cup_x_inner=C3FAR["cup_x_inner"], cup_x_outer=C3FAR["cup_x_outer"], zone_seed=seed,
             wall_y_range=C3FAR["wall_y"], wall_height_range=C3FAR["wall_height"],
             cup_wall_clearance_range=C3FAR["cup_clearance"])
    term.func, term.params = reset_c3far, p
    cfg.events.reset_divided_workspace = term
    return gym.make("T1-SO101-RL-v0", cfg=cfg).unwrapped
