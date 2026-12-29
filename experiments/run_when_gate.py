"""Plan or run the canonical When-to-Add Residual RL training comparison.

The command intentionally launches one GPU job at a time.  A 1M run preserves
the original protocol: train to 600k, then resume the verified run to 1M.
Nothing is launched unless ``--execute`` is supplied.
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

from experiments._runtime import ROOT, RESIDUAL_ROOT, run_commands, runtime_environment


GATES = {
    "progressive": ("progressive", "RONLY-R0"),
    "mean_no_floor": ("critic-value", "RONLY-QADV-R0"),
    "mean_pretrained": ("critic-value-pretrained", "RONLY-QADV-PTC1M-R0"),
    "mean_frozen_score": ("critic-value-frozen-score", "RONLY-QADV-FSC1M-R0"),
    "mean": ("critic-value-target-floor", "RONLY-QADV-FLOOR020-R0"),
    "lcb": ("critic-lcb-target-floor", "RONLY-DCP-LCB050-FLOOR020-R0"),
    "lcb_b100": ("critic-lcb100-target-floor", "RONLY-DCP-LCB100-FLOOR020-R0"),
    "unc_high": ("critic-uncertainty-high", "RONLY-UNC050-R0"),
}


LEGACY_GATES = {
    "qadv": "mean_no_floor",
    "qadv_floor": "mean",
    "qadv_pretrained": "mean_pretrained",
    "qadv_frozen_score": "mean_frozen_score",
    "dcp_lcb": "lcb",
    "dcp-lcb": "lcb",
    "dcp_lcb_b100": "lcb_b100",
}


def canonical_gate(name: str) -> str:
    return LEGACY_GATES.get(name, name)


def parser() -> argparse.ArgumentParser:
    value = argparse.ArgumentParser(description=__doc__)
    value.add_argument("--gate", type=canonical_gate, choices=GATES, required=True)
    value.add_argument("--training-distribution", choices=("original", "hard-f5b-union"), default="original")
    value.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    value.add_argument("--gpu", type=int, default=0, help="physical GPU index")
    value.add_argument("--target", type=int, choices=(600000, 1000000), default=1000000)
    value.add_argument("--smoke-steps", type=int, help="run a <=5,000-step smoke instead of formal training")
    value.add_argument("--run-root", help="output directory relative to residual/ (default: runs/reproduction/...)")
    value.add_argument("--checkpoint", type=Path, default=ROOT / "large_files/checkpoints/smolvla_weak_n10_study2")
    value.add_argument("--hf-home", type=Path, default=ROOT / "large_files/hf_cache")
    value.add_argument("--external-warp", type=Path, help="use this Warp extension bundle; default uses bundled Warp")
    value.add_argument("--legacy-isaac-workarounds", action="store_true")
    value.add_argument("--gate-threshold", type=float)
    value.add_argument("--gate-handoff-steps", type=int)
    value.add_argument("--gate-coverage-floor", type=float)
    value.add_argument("--gate-beta", type=float)
    value.add_argument("--critic-init-model", type=Path)
    value.add_argument("--critic-init-sha256")
    value.add_argument("--execute", action="store_true", help="launch jobs; default is a dry-run plan")
    return value


def validate(args: argparse.Namespace) -> None:
    if any(seed not in range(1, 6) for seed in args.seeds) or len(set(args.seeds)) != len(args.seeds):
        raise ValueError("--seeds must be unique values from 1 through 5")
    if args.gpu < 0:
        raise ValueError("--gpu must be non-negative")
    if args.smoke_steps is not None and not 1 <= args.smoke_steps <= 5000:
        raise ValueError("--smoke-steps must be between 1 and 5,000")
    needs_critic = args.gate in {"mean_pretrained", "mean_frozen_score"}
    has_critic_args = bool(args.critic_init_model or args.critic_init_sha256)
    has_both_critic_args = bool(args.critic_init_model and args.critic_init_sha256)
    if (needs_critic and not has_both_critic_args) or (not needs_critic and has_critic_args):
        raise ValueError("pretrained/frozen-score gates require both critic-init arguments; other gates accept neither")
    if args.execute and not (args.checkpoint / "model.safetensors").is_file():
        raise FileNotFoundError(args.checkpoint / "model.safetensors")


def common_command(args: argparse.Namespace, name: str, run_dir: str, kit: str) -> list[str]:
    cli_gate, _ = GATES[args.gate]
    command = [
        sys.executable,
        "-u",
        "results/study3/ronly/run_ronly.py",
        "--name",
        name,
        "--run_dir",
        run_dir,
        "--kit",
        kit,
        "--checkpoint",
        str(args.checkpoint.resolve()),
        "--gate",
        cli_gate,
        "--training-distribution",
        args.training_distribution,
    ]
    overrides = (
        ("--gate-threshold", args.gate_threshold),
        ("--gate-handoff-steps", args.gate_handoff_steps),
        ("--gate-coverage-floor", args.gate_coverage_floor),
        ("--gate-beta", args.gate_beta),
    )
    for flag, value in overrides:
        if value is not None:
            command.extend((flag, str(value)))
    if args.critic_init_model:
        command.extend(("--critic-init-model", str(args.critic_init_model.resolve()),
                        "--critic-init-expected-sha256", args.critic_init_sha256))
    return command


def plan(args: argparse.Namespace, stamp: str) -> list[list[str]]:
    _, prefix = GATES[args.gate]
    if args.training_distribution == "hard-f5b-union":
        prefix = prefix.removesuffix("-R0") + "-HARD-F5B-R0"
    root = args.run_root or f"runs/reproduction/{args.training_distribution}/{args.gate}"
    commands: list[list[str]] = []
    for seed in args.seeds:
        name = f"{prefix}_s{seed}"
        run_dir = f"{root}/{name}_{stamp}"
        base_kit = f"cache/reproduction/{args.gate}_{name}_{stamp}"
        first = common_command(args, name, run_dir, base_kit + "_600k")
        first.append("--init-portable-kit")
        if args.smoke_steps is not None:
            first.extend(("--smoke", "--total", str(args.smoke_steps)))
            commands.append(first)
            continue
        commands.append(first)
        if args.target == 1000000:
            resume = common_command(args, name, run_dir, base_kit + "_1m")
            resume.extend(("--resume", "--init-portable-kit", "--extend-total", "1000000"))
            commands.append(resume)
    return commands


def main() -> int:
    args = parser().parse_args()
    validate(args)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    commands = plan(args, stamp)
    env = runtime_environment(args.gpu, args.hf_home.resolve(), legacy_isaac=args.legacy_isaac_workarounds,
                              external_warp=args.external_warp.resolve() if args.external_warp else None)
    mode = "EXECUTE" if args.execute else "DRY RUN"
    print(f"{mode}: {len(args.seeds)} seed(s), {len(commands)} stage(s), cwd={RESIDUAL_ROOT}")
    run_commands(commands, env, execute=args.execute)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
