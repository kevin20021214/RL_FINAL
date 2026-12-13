"""Study 4 training reset with the wider cup range (F5B). Nothing under src/ or configs/ changes.

F5B (below) holds the training ranges: wall_y, wall_height, cup_clearance and cup_x, each uniform (cup_x continuous
[0.83, 1.05], no gap). The joint offset is the env's own reset_robot_joints (+-0.1 rad x 6) and the tray is fixed.

make_env_f5b(n_env, seed) = the steps of t1rl.rl.dsrl.make_env on a fresh envcfg.T1EnvCfg(); then on THIS cfg instance only,
events.reset_divided_workspace is replaced by a shallow copy of the term whose func stays the frozen
t1rl.envs.mdp.events.reset_divided_workspace and whose params get the four F5B ranges (a new dict; the original term object
is not mutated). One call per reset, no extra RNG stream.
ks(x, lo, hi): Kolmogorov-Smirnov distance of a sample to U[lo, hi]; zones(x): counts inner (<= 0.89), bridge (0.89-0.91),
outer (>= 0.91). CELLS: the 10 distance cells of the evaluation set (results/study4/conds/f5b_dev_n120.json), each
(lo, hi, right_closed, zone), [lo, hi) or [lo, hi] when right_closed; cell_of(x): the index of the cell holding x, None in
the bridge or outside [0.83, 1.05].
Isaac is imported only inside make_env_f5b (the other functions are pure python).
usage: from f5b_env import F5B, CELLS, cell_of, make_env_f5b, ks, zones   (after the Isaac app is up for make_env_f5b)
"""
import copy

F5B = {"wall_y": (-0.215, -0.165), "wall_height": (0.04, 0.14), "cup_clearance": (0.05, 0.14), "cup_x": (0.83, 1.05),
       "joint_offset": "env reset_robot_joints +-0.1 rad x 6 (unchanged)", "tray": "fixed TRAY_POS (unchanged)"}
PARAM = {"wall_y_range": "wall_y", "wall_height_range": "wall_height", "cup_x_range": "cup_x",
         "cup_wall_clearance_range": "cup_clearance"}  # term param -> F5B key
KS_C = 1.63  # alpha 0.01: pass iff ks < KS_C / sqrt(n)
INNER_MAX, OUTER_MIN = 0.89, 0.91
CELLS = ((0.83, 0.85, False, "inner"), (0.85, 0.87, False, "inner"), (0.87, 0.89, True, "inner"),
         (0.91, 0.93, False, "outer"), (0.93, 0.95, False, "outer"), (0.95, 0.97, False, "outer"),
         (0.97, 0.99, False, "outer"), (0.99, 1.01, False, "outer"), (1.01, 1.03, False, "outer"),
         (1.03, 1.05, True, "outer"))


def ks(x, lo, hi):
    """sup |F_n - F| of the sample x against U[lo, hi]."""
    s, n = sorted(x), len(x)
    f = [min(max((v - lo) / (hi - lo), 0.0), 1.0) for v in s]
    return max(max((i + 1) / n - fi, fi - i / n) for i, fi in enumerate(f))


def zones(x):
    inner = sum(v <= INNER_MAX for v in x)
    outer = sum(v >= OUTER_MIN for v in x)
    return {"inner": inner, "bridge": len(x) - inner - outer, "outer": outer}


def cell_of(x):
    """index of the CELLS entry holding x ([lo, hi), or [lo, hi] when right_closed); None if no cell holds it."""
    return next((i for i, (lo, hi, rc, _) in enumerate(CELLS) if lo <= x < hi or (rc and x == hi)), None)


def make_env_f5b(n_env, seed):
    import gymnasium as gym
    import t1rl.envs.t1_env_cfg as envcfg

    cfg = envcfg.T1EnvCfg()
    cfg.scene.num_envs, cfg.seed = n_env, seed
    cfg.observations.rgb_camera = None  # 相機直接讀，只在 chunk 邊界渲染（M3）
    cfg.sim.render_interval = 10 ** 6
    cfg.num_rerenders_on_reset = 0  # 改成在下一個邊界補渲染，見 DSRL._observe
    old = cfg.events.reset_divided_workspace
    term = copy.copy(old)
    term.params = {**old.params, **{k: F5B[v] for k, v in PARAM.items()}}
    cfg.events.reset_divided_workspace = term
    return gym.make("T1-SO101-RL-v0", cfg=cfg).unwrapped
