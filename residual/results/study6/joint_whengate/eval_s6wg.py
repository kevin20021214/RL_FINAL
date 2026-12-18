"""Study 6 joint model with the teammate's three training gates, GPU evaluation entry point (one Isaac process = one shard;
run only via run_s6wg_eval_shared.sh). DESIGN_joint_whengate_20261215.md section 3.
= eval_s6j.run (deterministic actor, env seed det r1 = k, r2 = 100 + k) on A<X>1000h_s<k> @ p1000k (the pin of
CKPT_PINS_s6wg_<X>.json, put into eval_s6j's checkpoint table entry ("A900", k) in memory and re-hashed by eval_s6j.run before
loading actor and critic), with two in-memory changes:
  - eval_s6j.MODES -> ("always_on", "lcb05", "native"); always_on and lcb05 are the frozen JointGateM6 paths, unchanged;
  - eval_s6j.run's per-mode assert "on_k == dec_n unless lcb05" lets native close the residual too (sj_run; one line);
  - eval_s6j.gate_cls -> a subclass of the frozen JointGateM6 with mode "native" = the arm's own training rule without
    coverage: Q mu > 0 on the online critic; U sigma > 0.025 on the online critic; L mu - 0.5 sigma > 0, F mu > 0 and
    M mu - sigma > 0 on the SAC
    target critic; mu, sigma over the 10 critics, ddof 0, of A_i = Q_i(s, [w, a_r]) - Q_i(s, [w, 0]) (eval_s6j.critic_q input).
    eval_s6j.run loads only the online critic. For L / F / M the subclass loads the checkpoint's "target" state dict into
    runner.sac.target at the first native decision, after re-hashing the checkpoint bytes against the pin. Off rows: the VLA
    chunk (apply_res on=False), w unchanged. dec_log native rows: mode, scorer, stage, on, a_mean, a_std (ddof 0).
Conditions: the 18 cm fixed-wall test file (eval_s6j.load_conds, sha256 pinned), or with --smoke the first 16 items of
calib_dev_h160.json. Output runs/study6/joint_whengate/eval/A<X>1000h_s<k>_r<r>/ (smoke: .../eval_smoke/A<X>1000h_s1_r1/).
eval_s6j writes status "model": "A900_s<k>"; status "checkpoint" names the A<X>1000h file.

Usage (repo root; GPU only through the driver):
  <lerobot_so101 python> results/study6/common/run_gpu_s6_shared.py <name> -- scripts/env_sim.sh python \
      results/study6/joint_whengate/eval_s6wg.py --arm Q --seed 1 --rep 1 --kit cache/kit_s6wg_eval_Q_s1_r1
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "results/study6/common"))
import s6_guard  # noqa: E402

s6_guard.install()

import argparse  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, str(ROOT / "results/study6/joint_gate"))
sys.path.insert(0, str(HERE))
import eval_s6j as SJ  # noqa: E402  (imports eval_s6f as SJ.EF and eval_s6t as SJ.T)
import run_s6wg_train as W  # noqa: E402

EF, T = SJ.EF, SJ.T
D_REL = "results/study6/joint_whengate"
OUT_REL = {False: "runs/study6/joint_whengate/eval", True: "runs/study6/joint_whengate/eval_smoke"}
SEEDS = (1, 2, 3, 4, 5)
REPS = (1, 2)
MODES = ("always_on", "lcb05", "native")
CK_KEYS = ("tag", "nominal_step", "env_steps", "ckpt_rel", "ckpt_sha256")
FROZEN_GATE_CLS = SJ.gate_cls


def pins_rel(arm: str) -> str:
    assert arm in W.ARMS, arm
    return f"{D_REL}/CKPT_PINS_s6wg_{arm}.json"


def own_code(arm: str) -> tuple:
    return (f"{D_REL}/DESIGN_joint_whengate_20261215.md", f"{D_REL}/eval_s6wg.py", f"{D_REL}/run_s6wg_train.py",
            pins_rel(arm), "results/study6/joint_gate/eval_s6j.py")


def name(arm: str, k: int) -> str:
    return f"A{arm}1000h_s{k}"


def load_pins(arm: str, path: Path | None = None) -> dict:
    """CKPT_PINS_s6wg_<X>.json "ckpts", shape-checked: one p1000k pin per A<X>1000h_s1..5."""
    ck = json.loads(Path(path or ROOT / pins_rel(arm)).read_text())["ckpts"]
    assert set(ck) == {name(arm, k) for k in SEEDS}, sorted(ck)
    for k in SEEDS:
        (c,) = ck[name(arm, k)]
        assert set(c) == set(CK_KEYS) and c["tag"] == "p1000k" and len(c["ckpt_sha256"]) == 64, f"{name(arm, k)} pin"
        assert c["ckpt_rel"].startswith(f"runs/study6/joint_whengate/train/{name(arm, k)}/ckpt/"), c["ckpt_rel"]
    return ck


def redirect(arm: str, k: int, pins: dict) -> dict:
    """In memory: eval_s6j's checkpoint table entry ("A900", k) -> the A<X>1000h_s<k> p1000k pin."""
    (c,) = pins[name(arm, k)]
    EF.CKPT[("A900", k)] = tuple(c[x] for x in CK_KEYS)
    assert SJ.ckpt(k) == {x: c[x] for x in CK_KEYS}
    return c


def load_target(target, ck: dict, dev) -> None:
    """Load the checkpoint's SAC target critic into `target` (bytes re-hashed against the pin first)."""
    import torch

    raw = (ROOT / ck["ckpt_rel"]).read_bytes()
    assert T.sha256_bytes(raw) == ck["ckpt_sha256"], f"{ck['ckpt_rel']}: sha256 != pin"
    st = torch.load(io.BytesIO(raw), map_location=dev, weights_only=False)
    assert int(st["counters"]["env_steps"]) == ck["env_steps"]
    target.load_state_dict(st["target"], strict=True)
    target.eval().requires_grad_(False)
    assert all(torch.equal(p, st["target"][n]) for n, p in target.state_dict().items())


def gate_cls_for(arm: str):
    def gate_cls(M6, C):
        """The frozen JointGateM6 plus mode "native" (module docstring)."""
        import torch

        base = FROZEN_GATE_CLS(M6, C)
        X = M6.X
        D = X.D
        scorer_kind = W.ARMS[arm]["scorer"]

        class NativeM6(base):
            def _scorer(self):
                if scorer_kind == "online":
                    return self.sac.critic
                if getattr(self, "target_loaded", None) is None:
                    load_target(self.sac.target, SJ.ckpt(self.k_seed), self.dev)
                    self.target_loaded = SJ.ckpt(self.k_seed)
                return self.sac.target

            def _act(self, img, q, low, deterministic, during=None):
                if self.mode != "native":
                    return super()._act(img, q, low, deterministic, during)
                # the det path of the frozen JointGateM6._act with the arm's rule in place of lcb05
                assert deterministic and during is None and self.variant == "RES_a020" and self.block == "det"
                S, v, scale = D.S, self.v, self.sac.actor.scale
                self.client.send(img, q, phase=S.PREFIX)
                _, lat1, feats = self.client.wait()
                feat = torch.from_numpy(D.features_v1(feats)).to(self.dev)
                with torch.no_grad():
                    a, _ = self.sac.actor(feat, low, generator=self.sac.gen, deterministic=True)
                w = a[:, :SJ.W_DIM]
                self.client.send(None, None, w[:, None, :].expand(-1, D.CHUNK, -1).cpu().numpy(), phase=S.DENOISE, n=len(w))
                raw, lat2, _ = self.client.wait()
                self._sys["vla_ms"] += lat1 + lat2
                self._sys["vla_n"] += 1
                an = a.cpu().numpy()
                r = an[:, SJ.W_DIM:].astype(np.float64) / scale
                stage = self.term.machine.stage.clone()
                b = len(self.cur_conds[T.N_ENV * self.batch: T.N_ENV * self.batch + self.N])
                qa, q0 = SJ.critic_q(self._scorer(), feat, low, self.priv, stage.to(self.dev), a)
                A = (qa - q0).T.cpu().numpy().astype(np.float64)
                m_, s_ = A.mean(1), A.std(1)  # ddof 0
                on = W.confident(arm, m_, s_)
                ex = X.apply_res(raw, r, v["alpha"], on, D.CH)
                self.dec_log.append({"batch": self.batch, "m": self.m, "mode": "native", "scorer": scorer_kind,
                                     "stage": stage[:b].tolist(), "logp": None, "a_mean": m_[:b].tolist(),
                                     "a_std": s_[:b].tolist(), "on": on[:b].tolist()})
                self.m += 1
                if self._ev is not None:  # frozen DSRLX.evaluate saves these as actions_*.npz
                    self._ev.append({"t": int(self.env.episode_length_buf[0]), "a": an.astype(np.float32),
                                     "raw": np.array(raw[:, :D.CH], np.float32, copy=True),
                                     "exec": np.array(ex[:, :D.CH], np.float32, copy=True)})
                return feat, a, torch.from_numpy(ex).to(self.dev)

        return NativeM6

    return gate_cls


FROZEN_ASSERT = 'assert mode == "lcb05" or on_k == dec_n'
NEW_ASSERT = 'assert mode in ("lcb05", "native") or on_k == dec_n'


def sj_run():
    """eval_s6j.run with one line changed: its per-mode check "only lcb05 may close the residual" also lets native close it.
    Compiled from the frozen source in eval_s6j's namespace (same globals, so the patched MODES / gate_cls / CKPT apply)."""
    import inspect

    src = inspect.getsource(SJ.run)
    assert src.count(FROZEN_ASSERT) == 1, "eval_s6j.run changed"
    ns = {}
    exec(compile(src.replace(FROZEN_ASSERT, NEW_ASSERT), SJ.__file__, "exec"), SJ.__dict__, ns)  # noqa: S102
    return ns["run"]


def out_dir(arm: str, k: int, rep: int, smoke: bool) -> Path:
    return ROOT / OUT_REL[smoke] / f"{name(arm, k)}_r{rep}"


def run(arm: str, k: int, rep: int, smoke: bool, kit: str, pins: dict | None = None):
    assert not smoke or (k, rep) == (1, 1), "smoke: seed 1, repeat 1"
    pins = pins or load_pins(arm)
    conds, cpath, csha = SJ.load_conds(smoke)
    out = out_dir(arm, k, rep, smoke)
    SJ.MODES, SJ.gate_cls = MODES, gate_cls_for(arm)
    code = own_code(arm)
    if code[0] not in T.CODE_TO_HASH:  # eval_s6j hashes T.CODE_TO_HASH + its OWN_CODE
        T.CODE_TO_HASH = T.CODE_TO_HASH + code
    c = redirect(arm, k, pins)
    print(f"[eval_s6wg] {name(arm, k)} p1000k {c['ckpt_rel']} sha256={c['ckpt_sha256']} rep={rep} "
          f"env_seed={SJ.env_seed('det', k, rep)} modes={','.join(MODES)} native={W.ARMS[arm]['rule']} "
          f"({W.ARMS[arm]['scorer']} critic, no coverage) conds={cpath} sha256={csha} n={len(conds)} out={out}", flush=True)
    return sj_run()(k, "det", rep, conds, cpath, csha, out, kit, smoke)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Study 6 when-gate joint models: one evaluation shard.")
    ap.add_argument("--arm", choices=tuple(W.ARMS), required=True)
    ap.add_argument("--seed", type=int, choices=SEEDS, required=True)
    ap.add_argument("--rep", type=int, choices=REPS, required=True)
    ap.add_argument("--smoke", action="store_true", help="first 16 items of calib_dev_h160.json (never the test file)")
    ap.add_argument("--kit", required=True, help="fresh Kit copy relative to repo root")
    a = ap.parse_args(argv)
    if a.smoke and (a.seed, a.rep) != (1, 1):
        ap.error("--smoke: seed 1, repeat 1 only")
    run(a.arm, a.seed, a.rep, a.smoke, a.kit)


if __name__ == "__main__":
    main()
