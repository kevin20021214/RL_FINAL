"""Study 6 joint model with the teammate's three training gates (DESIGN_joint_whengate_20261215.md section 2).
A<X>1000h_s<k> (X = Q, U, L, F, M; k 1-5, smoke 0) = A1000h_s<k> (results/study6/highwall_train/run_s6h_train.py, i.e. the frozen
run_s6a_train with walls 0.04-0.20 m and 1,000,000 steps) with ONE change, the residual on / off rule of TRAINING decisions,
ported from the teammate's DSRLCriticGate._act (When-gate branch, residual/results/study3/ronly/dsrl_critic_gate.py):
  delta_i = Q_i(s, [w, a_r]) - Q_i(s, [w, 0]) for the action the actor just sampled, i = 1..10 critics of the scorer;
  mu = mean_i, sigma = std_i with ddof 0 (critic_gate.score, unbiased=False).
  Q (critic-value):            scorer online critic; bootstrap while n_critic == 0; then on = mu > 0.
  U (critic-uncertainty-high): scorer online critic; bootstrap while n_critic == 0; then on = sigma > 0.025.
  L (critic-lcb-target-floor): scorer SAC target critic; bootstrap while env_steps < 100,000 (smoke 5,120); then
                               confident = mu - 0.5 sigma > 0, coverage = not confident and u < 0.20, on = confident | coverage.
  F (critic-value-target-floor, Amendment 1): as L with confident = mu > 0 (L with beta 0).
  M (critic-lcb100-target-floor, Amendment 2): as L with confident = mu - 1.0 sigma > 0 (L with beta 1.0).
  Bootstrap = the frozen DSRLX rule: on = gate_rng.random(16) < min(1, env_steps / 100,000), gate_rng = default_rng([seed, 5]).
  gate_rng is drawn in the bootstrap branch (all arms) and for u (L / F / M after the hand-over, 16 draws per decision); it is not
  drawn in the Q / U gate branch. No other generator is drawn by the gate.
  n_critic is the frozen DSRL counter (dsrl.py _update), read after during() = after this chunk's updates, as the teammate's
  critic_trained = n_critic > 0. The first update happens at the decision with env_steps 32,000 (warm-up 2,000 rows = 125
  chunks of 16 rows; smoke warm-up 64 -> 1,024).
  Critic input as TrainGateM6 / eval_s6j.critic_q / DSRL._batch: feat through bfloat16, low_c = [low, priv, one_hot(stage, 5)].
  Off rows: executed chunk = the VLA chunk (X.apply_res on=False), buffer row a_r = 0 (as the frozen eps phase).
  Evaluation (deterministic, the training's own dev evaluations): the frozen DSRLX._act, residual always on, no critic call
  (online and target critic forwards counted; asserted 0 per evaluate).
Every training decision is logged: logs/train_gate.jsonl, one row per training chunk, lists over the 16 envs: env_steps,
phase ("bootstrap" | "gate"), n_critic, stage, on, confident, coverage, a_mean, a_std (ddof 0); non-finite -> null.
How: run_s6h_train.patch_a1000() and then, in memory only: names A<X>1000h_s<k>, RUN_ROOT runs/study6/joint_whengate/
train[_smoke], CODE += this file + the design, config key when_gate, and run_s6a_train's V1 -> a proxy whose
guarded(DSRLM6, ...) returns run_s4b.guarded(WhenGateM6, ...). Same CLI as the frozen runner (incl. --config_only).
usage (repo root, via the driver): <lerobot_so101 python> results/study6/common/run_gpu_s6_shared.py s6wg_<NAME> -- \
    scripts/env_sim.sh python results/study6/joint_whengate/run_s6wg_train.py --name <NAME> \
    --run_dir runs/study6/joint_whengate/train/<NAME> --kit cache/kit_s6wg_<NAME> [--smoke --total 10240]
"""
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "results/study6/common"))
import s6_guard  # noqa: E402

s6_guard.install()

import numpy as np  # noqa: E402

sys.path.insert(0, str(ROOT / "results/study6/highwall_train"))
import run_s6h_train as H  # noqa: E402

D_REL = "results/study6/joint_whengate"
DESIGN = f"{D_REL}/DESIGN_joint_whengate_20261215.md"
RUN_ROOT = {False: "runs/study6/joint_whengate/train", True: "runs/study6/joint_whengate/train_smoke"}
CODE = [f"{D_REL}/run_s6wg_train.py", DESIGN]
NAME_RE = r"A([QULFM])1000h_s(\d)"
EPS_STEPS, W_DIM, N_STAGES, N_ENV, CHUNK_STEPS = 100000, 32, 5, 16, 256
U_THRESHOLD, L_BETA, L_FLOOR = 0.025, 0.5, 0.20
HANDOFF = {False: 100000, True: 5120}  # arms L, F and M only
FLOOR_ARMS = ("L", "F", "M")  # target critic, hand-over at HANDOFF, then coverage
ARMS = {
    "Q": {"teammate_arm": "critic-value", "rule": "mu > 0", "scorer": "online", "threshold": 0.0, "beta": None,
          "coverage_floor": 0.0, "bootstrap": "until the first critic update (n_critic > 0)"},
    "U": {"teammate_arm": "critic-uncertainty-high", "rule": "sigma > 0.025", "scorer": "online", "threshold": U_THRESHOLD,
          "beta": None, "coverage_floor": 0.0, "bootstrap": "until the first critic update (n_critic > 0)"},
    "L": {"teammate_arm": "critic-lcb-target-floor", "rule": "mu - 0.5 sigma > 0, or coverage (u < 0.20) where rejected",
          "scorer": "target", "threshold": 0.0, "beta": L_BETA, "coverage_floor": L_FLOOR,
          "bootstrap": "env_steps < handoff_step"},
    "F": {"teammate_arm": "critic-value-target-floor", "rule": "mu > 0, or coverage (u < 0.20) where rejected",
          "scorer": "target", "threshold": 0.0, "beta": None, "coverage_floor": L_FLOOR,
          "bootstrap": "env_steps < handoff_step"},
    "M": {"teammate_arm": "critic-lcb100-target-floor", "rule": "mu - 1.0 sigma > 0, or coverage (u < 0.20) where rejected",
          "scorer": "target", "threshold": 0.0, "beta": 1.0, "coverage_floor": L_FLOOR,
          "bootstrap": "env_steps < handoff_step"},
}
_state = {}


def arm_of(name: str) -> str:
    m = re.fullmatch(NAME_RE, name)
    if not m:
        raise ValueError(f"not a when-gate run name: {name!r}")
    return m[1]


def confident(arm, a_mean, a_std):
    """The arm's critic rule, [N] bool. NaN gives False."""
    m, s = np.asarray(a_mean, np.float64), np.asarray(a_std, np.float64)
    return m > 0 if arm in ("Q", "F") else s > U_THRESHOLD if arm == "U" else m - ARMS[arm]["beta"] * s > 0


def decide(arm, env_steps, n_critic, handoff, gate_rng, a_mean, a_std):
    """-> (phase, on, confident, coverage), each [N] bool but phase. Draws gate_rng in the bootstrap branch and, arms L / F after
    the hand-over, once per env for u; never in the Q / U gate branch (DSRLCriticGate._act)."""
    conf = confident(arm, a_mean, a_std)
    n = len(conf)
    cov = np.zeros(n, bool)
    if (env_steps < handoff) if arm in FLOOR_ARMS else n_critic == 0:
        return "bootstrap", gate_rng.random(n) < min(1.0, env_steps / EPS_STEPS), conf, cov
    if arm in FLOOR_ARMS:
        cov = ~conf & (gate_rng.random(n) < L_FLOOR)
        return "gate", conf | cov, conf, cov
    return "gate", conf.copy(), conf, cov


def when_gate(arm, smoke, warmup):
    """config.yaml key when_gate."""
    return {"arm": arm, **ARMS[arm], "ddof": 0, "handoff_step": HANDOFF[smoke] if arm in FLOOR_ARMS else None,
            "first_update_env_steps": -(-warmup // N_ENV) * CHUNK_STEPS, "gate_rng": "default_rng([seed, 5])",
            "smoke_override": "handoff_step 5,120 (formal 100,000)" if smoke and arm in FLOOR_ARMS else None}


def gate_cls(base, arm, handoff):
    """base (dsrl_m6.DSRLM6, imported after the Isaac launch) with the arm's training gate."""
    import json

    import torch
    import torch.nn.functional as F

    X = sys.modules[base.__module__].X
    D = X.D
    assert X.EPS_STEPS == EPS_STEPS and X.W_DIM == W_DIM and D.N_STAGES == N_STAGES

    class WhenGateM6(base):
        def __init__(self, env, client, arm_name, seed, run_dir, device="cuda:0", variant="WIDE"):
            super().__init__(env, client, arm_name, seed, run_dir, device=device, variant=variant)
            assert self.variant == "RES_a020", self.variant
            self.wg_arm, self.wg_handoff = arm, handoff
            self.critic_calls, self.s4g2_rec = 0, []
            self.sac.critic.register_forward_pre_hook(self._count_critic)
            self.sac.target.register_forward_pre_hook(self._count_critic)  # also counts the updates' target calls

        def _count_critic(self, *_):
            self.critic_calls += 1

        def advantages(self, feat, low, a):
            """A [N, 10] float64 = Q(s, a) - Q(s, a with a_r = 0) of the arm's scorer (online critic, or target for L / F / M)."""
            n = len(a)
            a0 = a.clone()
            a0[:, W_DIM:] = 0.0
            low_c = torch.cat([low, self.priv, F.one_hot(self.term.machine.stage.to(self.dev).long(), N_STAGES).float()], 1)
            scorer = self.sac.target if ARMS[self.wg_arm]["scorer"] == "target" else self.sac.critic
            with torch.no_grad():
                q, q0 = scorer(feat.to(torch.bfloat16).float().repeat(2, 1), low_c.repeat(2, 1), torch.cat([a, a0])).split(n, 1)
            return (q - q0).T.double().cpu().numpy()

        def _act(self, img, q, low, deterministic, during=None):
            if deterministic:
                return super()._act(img, q, low, deterministic, during)
            # the RES branch of DSRLX._act (dsrl_x.py lines 87-123) with the arm's gate in place of the eps draw
            S, v, scale = D.S, self.v, self.sac.actor.scale
            self.client.send(img, q, phase=S.PREFIX)
            if during is not None:
                during()
            _, lat1, feats = self.client.wait()
            feat = torch.from_numpy(D.features_v1(feats)).to(self.dev)
            with torch.no_grad():
                a, _ = self.sac.actor(feat, low, generator=self.sac.gen, deterministic=False)
            w = a[:, :W_DIM]
            self.client.send(None, None, w[:, None, :].expand(-1, D.CHUNK, -1).cpu().numpy(), phase=S.DENOISE, n=len(w))
            raw, lat2, _ = self.client.wait()
            self._sys["vla_ms"] += lat1 + lat2
            self._sys["vla_n"] += 1
            an = a.cpu().numpy()
            stat = {"w_abs": float(np.abs(an[:, :W_DIM]).mean()), "w_gt15": float((np.abs(an[:, :W_DIM]) > 1.5).sum(1).mean())}
            r = an[:, W_DIM:].astype(np.float64) / scale
            A = self.advantages(feat, low, a)
            am, sd = A.mean(1), A.std(1)  # ddof 0
            es, nc = self.c["env_steps"], self.c["n_critic"]
            phase, on, conf, cov = decide(self.wg_arm, es, nc, self.wg_handoff, self.gate_rng, am, sd)
            ex = X.apply_res(raw, r, v["alpha"], on, D.CH)
            if not on.all():  # the buffer stores the executed action: no residual on these rows
                a = a.clone()
                a[torch.from_numpy(~on).to(a.device), W_DIM:] = 0.0
            num = lambda x: [float(y) if np.isfinite(y) else None for y in x]  # noqa: E731
            rec = {"env_steps": es, "phase": phase, "n_critic": nc, "stage": self.term.machine.stage.tolist(),
                   "on": on.tolist(), "confident": conf.tolist(), "coverage": cov.tolist(), "a_mean": num(am), "a_std": num(sd)}
            json.dumps(rec, allow_nan=False)
            self.log("train_gate", rec)
            stat.update(eps=min(1.0, es / EPS_STEPS), res_on=float(on.mean()),
                        res_rad=float(np.linalg.norm(v["alpha"] * r[on], axis=1).mean()) if on.any() else 0.0)
            self._train_log(stat)
            return feat, a, torch.from_numpy(ex).to(self.dev)

        def evaluate(self, conds, tag):
            calls, steps = self.critic_calls, self.c["env_steps"]
            summ = super().evaluate(conds, tag)
            n = self.critic_calls - calls
            self.s4g2_rec.append({"tag": tag, "env_steps": steps, "eval_critic_calls": n})
            assert n == 0, f"{n} critic forward calls during evaluation"
            return summ

    return WhenGateM6


class V1Proxy:
    """run_s6a_train's V1 (= run_s4b): guarded(DSRLM6, G, rec) -> run_s4b.guarded(WhenGateM6, G, rec); all else delegated."""

    def __init__(self, v1):
        self.v1 = v1

    def guarded(self, base, G, rec):
        assert base.__name__ == "DSRLM6", base
        return self.v1.guarded(gate_cls(base, _state["arm"], HANDOFF[_state["smoke"]]), G, rec)

    def __getattr__(self, k):
        return getattr(self.v1, k)


def patch(smoke, arm):
    assert arm in ARMS, arm
    S = H.patch_a1000()
    S.RUN_ROOT = RUN_ROOT
    S.parse = H._parser(S, NAME_RE, "A900")
    _state.update(smoke=smoke, arm=arm)
    if CODE[0] not in S.CODE:
        S.CODE = S.CODE + CODE
        S.V1 = V1Proxy(S.V1)
        cfg = S.config

        def config(args, run_id, arm_, seed, *a, **k):
            assert args.smoke == _state["smoke"], "patch(smoke) and --smoke disagree"
            assert arm_of(args.name) == _state["arm"], "patch(arm) and --name disagree"
            c = cfg(args, run_id, arm_, seed, *a, **k)
            return {**c, "when_gate": when_gate(_state["arm"], _state["smoke"], c["dsrl"]["warmup_decisions"])}

        S.config = config
    return S


if __name__ == "__main__":
    argv = sys.argv[1:]
    patch("--smoke" in argv, arm_of(argv[argv.index("--name") + 1])).main(argv)
