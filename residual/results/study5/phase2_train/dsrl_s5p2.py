"""Study 5 Phase 2A runners (no edits to src/, configs/, study 3, study 4, or study 5 Phase 1):
  Stage2FilterLCB05  subclasses dsrl_g2.Stage2Filter (Option B exploratory arm Dlcb05: did not pass Phase 1 verdict_2c,
                     excluded from Phase 2B 6-contrast Holm family). Identical to Stage2Filter except training gate
                     adv = (A_mean - 0.5 * A_std) > 0 (ddof=1, matching cp_core.passes(A.T, "lcb_0.5") bitwise),
                     with P_FORCE = 0.10, filter_rng = default_rng([seed, 90]), and shadow_pass matching the LCB05 rule
                     (plus a_std, lcb05, shadow_pass_mean, shadow_pass_lcb05 logged in filter_dec.jsonl).
  DSRLRonlyEnt185    subclasses dsrl_ronly.DSRLRonly (Module 3b dev-exploratory only, excluded from blind evaluation):
                     identical to E (w = 0, 5-dim residual) except target_entropy = -18.5 (from A's 37-dim -0.5/dim budget;
                     note target_entropy != realized entropy).
"""
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "../../study4/gate2"))
import dsrl_g2 as G2  # noqa: E402  (frozen Study 4 gate-2 runners, unchanged)

D, RO, X = G2.D, G2.RO, G2.X
LCB_K = 0.5
ENT185 = -18.5
V_ENT185 = {**RO.V, "target_entropy": ENT185}
OVERRIDES_ENT185 = {**RO.OVERRIDES, "target_entropy": ENT185}


class Stage2FilterLCB05(G2.Stage2Filter):
    """Option B exploratory LCB-0.5 training filter: forced (p=0.10) or (A_mean - 0.5 * A_std > 0, ddof=1)."""

    def log_strict(self, name, rec):
        if name in ("filter", "filter_dec"):
            rec = {**rec, "gate_rule": "lcb_0.5"}
        super().log_strict(name, rec)

    def _train_gate(self, a_r, r, feat, low):
        N = len(a_r)
        stage = self.term.machine.stage.to(self.dev).long()
        f = feat.to(torch.bfloat16).float()
        low_c = torch.cat([low, self.priv, F.one_hot(stage, D.N_STAGES).float()], 1)
        with torch.no_grad():
            acts = torch.cat([a_r, torch.zeros_like(a_r), G2.det_mean(self.sac.actor, feat, low)])
            q, q0, qm = self.sac.critic(f.repeat(3, 1), low_c.repeat(3, 1), acts).split(N, 1)  # each [10, N]
            A = q - q0
            assert A.shape[0] >= 2, f"LCB05 requires >=2 critics for ddof=1, got {A.shape[0]}"
            am = A.mean(0)
            a_std = A.std(0, unbiased=True)
            lcb05 = am - LCB_K * a_std
            assert torch.isfinite(lcb05).all(), "non-finite lcb05 in Stage2FilterLCB05._train_gate"
            ad = qm - q0
            ad_mean = ad.mean(0)
            ad_lcb05 = ad_mean - LCB_K * ad.std(0, unbiased=True)
            assert torch.isfinite(ad_lcb05).all(), "non-finite shadow ad_lcb05 in Stage2FilterLCB05._train_gate"
            cols = torch.stack([am, a_std, lcb05, am.abs() / a_std, am.abs() / q.std(0),
                                ad_mean, ad_lcb05, a_r.abs().amax(1)]).cpu().numpy()
            n_pos = (A > 0).sum(0).tolist()
        forced = self.filter_rng.random(N) < G2.P_FORCE
        adv = cols[2] > 0
        on = forced | adv
        num = lambda v: [float(x) if np.isfinite(x) else None for x in v]  # noqa: E731
        sp_mean = (cols[5] > 0).tolist()
        sp_lcb05 = (cols[6] > 0).tolist()
        rec = {"env_steps": self.c["env_steps"], "zone": [G2.zone_of(e["cup_x"]) for e in self.ep],
               "phase": [G2.PHASES[int(x >= 2)] for x in stage.tolist()], "on": on.tolist(), "forced": forced.tolist(),
               "pass_by_adv": adv.tolist(), "a_mean": num(cols[0]), "a_std": num(cols[1]), "lcb05": num(cols[2]),
               "snr_paired": num(cols[3]), "snr_unpaired": num(cols[4]), "n_pos": n_pos,
               "n_same_sign_max": [max(x, len(q) - x) for x in n_pos],
               "shadow_pass": sp_lcb05, "shadow_pass_mean": sp_mean, "shadow_pass_lcb05": sp_lcb05,
               "a_r_abs_max": num(cols[7])}
        self.log_strict("filter_dec", rec)
        self._fl.append(rec)
        for k, m in (("seen", np.ones(N, bool)), ("passed", adv & ~forced), ("rejected", ~on), ("forced", forced)):
            self._filter_decisions[k] += int(m.sum())
        if len(self._fl) == X.LOG_EVERY:
            self._flush_filter()
        return on, {"eps": 1.0, "forced": float(forced.mean())}


class DSRLRonlyEnt185(RO.DSRLRonly):
    """Module 3b dev-exploratory arm: identical to DSRLRonly (w = 0, 5-dim residual) except target_entropy = -18.5."""

    def __init__(self, env, client, arm_name, seed, run_dir, device="cuda:0", variant=RO.VARIANT):
        assert variant == RO.VARIANT, variant
        D.DSRL.__init__(self, env, RO.ZeroNoise(client), arm_name, seed, run_dir, device=device,
                        dsrl_overrides=OVERRIDES_ENT185)
        cap = self.buf.cap
        self.buf = D.DSRLBuffer(cap, self.N, D.FEAT_DIM, D.LOW_DIM, w_dim=RO.R_DIM, device=device)
        self.setup_variant(RO.VARIANT, seed)
        self.v = V_ENT185
