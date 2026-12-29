import json
import argparse
import runpy
import shlex
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CHECKER = ROOT / "scripts/check_reproducibility.py"
MANIFEST = ROOT / "reproducibility/manifest.json"


def test_reproducibility_manifest_source_contract():
    completed = subprocess.run(
        [sys.executable, str(CHECKER), "--root", str(ROOT), "--skip-assets", "--json"],
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr or completed.stdout
    report = json.loads(completed.stdout)
    assert report["counts"]["FAIL"] == 0
    assert report["status"] in {"PASS", "WARN"}


def test_manifest_workflow_ids_are_unique_and_frozen_inputs_are_pinned():
    manifest = json.loads(MANIFEST.read_text())
    workflow_ids = [item["id"] for item in manifest["workflows"]]
    assert len(workflow_ids) == len(set(workflow_ids))
    assert len(manifest["frozen_inputs"]) >= 4
    for item in manifest["frozen_inputs"]:
        assert len(item["sha256"]) == 64


def test_public_entrypoints_are_python_only():
    manifest = json.loads(MANIFEST.read_text())
    assert manifest["entrypoints"]
    assert all(Path(value).suffix == ".py" for value in manifest["entrypoints"])


def test_study6_external_manifest_is_scoped_to_the_locked_checkpoint():
    manifest = json.loads(MANIFEST.read_text())
    asset = next(item for item in manifest["external_assets"] if item["id"] == "study6-sft-checkpoint")
    assert asset["include_prefixes"] == ["checkpoints/sft_locked/"]


def test_published_smolvla_checkpoints_are_external_and_hash_pinned():
    manifest = json.loads(MANIFEST.read_text())
    assets = {item["id"]: item for item in manifest["external_assets"]}
    assert assets["main-smolvla-checkpoint"]["kind"] == "artifact_files"
    assert assets["main-smolvla-checkpoint"]["distribution"] == "external"
    assert assets["study6-sft-checkpoint"]["distribution"] == "external"
    allowed = assets["main-smolvla-checkpoint"]["allowed_hashes"]
    assert set(allowed) == {"config.json", "train_config.json"}
    assert all(len(values) == 3 for values in allowed.values())


def test_when_gate_dry_run_plans_600k_then_1m_without_launching():
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "experiments.run_when_gate",
            "--gate",
            "mean",
            "--seeds",
            "1",
            "--gpu",
            "0",
            "--target",
            "1000000",
        ],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr
    assert "DRY RUN: 1 seed(s), 2 stage(s)" in completed.stdout
    assert "--extend-total 1000000" in completed.stdout
    assert "--execute" not in completed.stdout


def test_launch_plans_match_runner_parsers(monkeypatch):
    """Exercise actual CLI parsing and stop before Isaac or any output writes."""
    import pytest

    class Parsed(Exception):
        pass

    parse_args = argparse.ArgumentParser.parse_args

    def capture(parser, *args, **kwargs):
        raise Parsed(parse_args(parser, *args, **kwargs))

    monkeypatch.setattr(argparse.ArgumentParser, "parse_args", capture)
    monkeypatch.chdir(ROOT / "residual")
    monkeypatch.syspath_prepend(str(ROOT / "residual/src"))
    for workflow in json.loads(MANIFEST.read_text())["workflows"]:
        argv = shlex.split(workflow["command"])
        if argv[:2] != ["python", "-m"] or not argv[2].startswith("experiments."):
            continue
        argv.remove("--execute")
        plan = subprocess.check_output([sys.executable, *argv[1:]], cwd=ROOT, text=True)
        commands = plan.splitlines()[1:]
        assert commands
        for line in commands:
            runner = shlex.split(line)[3:]
            monkeypatch.setattr(sys, "argv", runner)
            with pytest.raises(Parsed) as result:
                runpy.run_path(runner[0], run_name="__main__")
            args = result.value.args[0]
            if hasattr(args, "step"):
                assert args.step == 1_000_192
            else:
                assert not args.skip_artifact_validation


def test_gate_names_preserve_training_recipes():
    from experiments.run_when_gate import GATES, parser

    for name, legacy, recipe in (
        ("mean", "qadv_floor", "critic-value-target-floor"),
        ("mean_no_floor", "qadv", "critic-value"),
        ("lcb", "dcp_lcb", "critic-lcb-target-floor"),
        ("lcb_b100", "dcp_lcb_b100", "critic-lcb100-target-floor"),
    ):
        assert parser().parse_args(["--gate", legacy]).gate == name
        assert GATES[name][0] == recipe
