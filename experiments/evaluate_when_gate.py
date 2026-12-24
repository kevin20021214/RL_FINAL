"""Plan or run one native/cross-gate evaluation for a trained policy."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from experiments._runtime import ROOT, run_commands, runtime_environment


def parser() -> argparse.ArgumentParser:
    value = argparse.ArgumentParser(description=__doc__)
    value.add_argument("--run-dir", required=True, help="source run relative to residual/")
    value.add_argument("--out", required=True, help="evaluation output relative to residual/")
    value.add_argument("--kit", required=True, help="fresh Kit cache relative to residual/")
    value.add_argument("--policy-name", required=True)
    value.add_argument("--seed", required=True, type=int)
    value.add_argument("--gpu", type=int, default=0)
    value.add_argument("--gate-set", choices=("standard", "frozen_ablation", "primary_1m",
                                               "lcb_beta_ablation_1m", "native_1m", "base_only"),
                       default="native_1m")
    value.add_argument("--conditions")
    value.add_argument("--step", type=int, default=1000000)
    value.add_argument("--hf-home", type=Path, default=ROOT / "large_files/hf_cache")
    value.add_argument("--external-warp", type=Path)
    value.add_argument("--legacy-isaac-workarounds", action="store_true")
    value.add_argument("--resume", action="store_true")
    value.add_argument("--execute", action="store_true", help="launch evaluation; default is a dry-run plan")
    return value


def main() -> int:
    args = parser().parse_args()
    if args.seed not in range(1, 6) or args.gpu < 0 or args.step <= 0:
        raise ValueError("seed must be 1..5, gpu non-negative, and step positive")
    command = [
        sys.executable,
        "-u",
        "results/study3/ronly/eval_cross_gate.py",
        "--run_dir",
        args.run_dir,
        "--out",
        args.out,
        "--kit",
        args.kit,
        "--policy_name",
        args.policy_name,
        "--seed",
        str(args.seed),
        "--gate-set",
        args.gate_set,
        "--step",
        str(args.step),
        "--init-portable-kit",
        "--dump-stack-after",
        "600",
    ]
    if args.conditions:
        command.extend(("--conditions", args.conditions))
    if args.resume:
        command.append("--resume")
    env = runtime_environment(args.gpu, args.hf_home.resolve(), legacy_isaac=args.legacy_isaac_workarounds,
                              external_warp=args.external_warp.resolve() if args.external_warp else None)
    print("EXECUTE" if args.execute else "DRY RUN")
    run_commands([command], env, execute=args.execute)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
