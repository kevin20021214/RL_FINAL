"""Shared by probe_bound.py (SO-101 bin1) and probe_bound_t1.py (T1): the random residual added to the frozen base's chunk.

A probe configuration is (bound b rad, stage mask, mode, repeat k):
  mask  all        every decision gets a residual
        pre_grasp  only decisions whose current stage is 0 (approach, nothing held)
        post_grasp only decisions whose current stage is >= 1 (grasped / lifted / ...)
  mode  random     a new r ~ Uniform(-1, 1)^5 at every 16-step chunk (the probe of 2026-12-18)
        const      one r ~ Uniform(-1, 1)^5 per episode, held for the whole episode (a fixed, state-independent offset)
        vec        one given offset (cur["vec"], rad) for every episode; b is its largest |component|
The residual goes through dsrl_x.apply_res, the function and place the trainer uses (joints 0-4 of the executed
targets, gripper untouched); rows that are off stay bit-identical to the base chunk.
"""
import numpy as np
import torch

MASKS = ("all", "pre_grasp", "post_grasp")
MODES = ("random", "const", "vec")


def run_name(b, mask, mode, k):
    """The default configuration keeps the 2026-12-18 directory name, so finished bounds are reused."""
    return f"b{b:.3f}" if (mask, mode, k) == ("all", "random", 0) else f"b{b:.3f}_{mask}_{mode}_r{k}"


def rng_for(seed, i, mask, mode, k):
    return np.random.default_rng([seed, i] if (mask, mode, k) == ("all", "random", 0) else [seed, i, MASKS.index(mask), MODES.index(mode), k])


def wrap_act(r, cur, apply_res, ch):
    """r: a DSRLRonly runner with an untrained (zero) actor. cur: dict with b, mask, mode, rng, dev (list), on ([on, all] counts), held."""
    act = r._act

    def noisy(img, q, low, deterministic, during=None):
        feat, a_, ex = act(img, q, low, deterministic, during)
        if cur["b"] <= 0:
            return feat, a_, ex
        raw = ex.cpu().numpy()
        n = len(raw)
        if cur["mode"] == "const":
            new = (r.env.episode_length_buf == 0).cpu().numpy()  # first decision of an episode: draw its offset
            if cur["held"] is None:
                cur["held"] = np.zeros((n, 5))
                new[:] = True
            cur["held"][new] = cur["rng"].uniform(-1.0, 1.0, (int(new.sum()), 5))
            rr = cur["held"].copy()
        elif cur["mode"] == "vec":
            rr = np.tile(np.asarray(cur["vec"], float) / cur["b"], (n, 1))
            assert np.abs(rr).max() <= 1 + 1e-9
        else:
            rr = cur["rng"].uniform(-1.0, 1.0, (n, 5))
        stage = r.term.machine.stage.cpu().numpy()
        on = {"all": np.ones(n, bool), "pre_grasp": stage < 1, "post_grasp": stage >= 1}[cur["mask"]]
        ex2 = apply_res(raw, rr, cur["b"], on, ch)
        assert (ex2[~on] == raw[~on]).all(), "a masked row was changed"
        if "added" in cur:  # what was really added to the first target of the chunk, per env
            cur["added"].append((ex2[:, 0, :5] - raw[:, 0, :5]).astype(np.float32))
        cur["on"][0] += int(on.sum())
        cur["on"][1] += n
        if on.any():
            cur["dev"].append(float(np.abs(ex2[on, :ch, :5] - raw[on, :ch, :5]).max()))
        return feat, a_, torch.from_numpy(ex2).to(ex.device)

    r._act = noisy
