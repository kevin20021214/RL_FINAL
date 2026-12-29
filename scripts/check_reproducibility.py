#!/usr/bin/env python3
"""Validate canonical experiment entry points, frozen inputs, and local assets."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = ROOT / "reproducibility/manifest.json"
VALID_STATUS = {"PASS", "WARN", "FAIL"}


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def repo_path(root: Path, relative: str) -> Path:
    value = Path(relative)
    if value.is_absolute() or ".." in value.parts:
        raise ValueError(f"manifest path must be repo-relative: {relative!r}")
    return root / value


def finding(checks: list[dict[str, Any]], status: str, code: str, path: str, message: str) -> None:
    if status not in VALID_STATUS:
        raise ValueError(f"invalid check status: {status}")
    checks.append({"status": status, "code": code, "path": path, "message": message})


def validate_workflows(root: Path, manifest: dict[str, Any], checks: list[dict[str, Any]]) -> set[str]:
    workflows = manifest.get("workflows")
    if not isinstance(workflows, list) or not workflows:
        finding(checks, "FAIL", "workflows", "reproducibility/manifest.json", "workflows must be a non-empty list")
        return set()
    ids = [item.get("id") for item in workflows if isinstance(item, dict)]
    if len(ids) != len(workflows) or any(not isinstance(value, str) or not value for value in ids):
        finding(checks, "FAIL", "workflow-id", "reproducibility/manifest.json", "every workflow needs a non-empty id")
        return set()
    if len(set(ids)) != len(ids):
        finding(checks, "FAIL", "workflow-id", "reproducibility/manifest.json", "workflow ids must be unique")
    else:
        finding(checks, "PASS", "workflow-id", "reproducibility/manifest.json", f"{len(ids)} unique workflow ids")
    for item in workflows:
        workdir = item.get("working_directory")
        command = item.get("command")
        required = item.get("required_paths")
        if not isinstance(workdir, str) or not repo_path(root, workdir).is_dir():
            finding(checks, "FAIL", "workflow-workdir", str(workdir), f"invalid workdir for {item.get('id')}")
        if not isinstance(command, str) or not command.strip():
            finding(checks, "FAIL", "workflow-command", str(item.get("id")), "command is empty")
        if not isinstance(required, list) or not required:
            finding(checks, "FAIL", "workflow-paths", str(item.get("id")), "required_paths must be non-empty")
            continue
        for relative in required:
            path = repo_path(root, relative)
            status = "PASS" if path.exists() else "FAIL"
            finding(checks, status, "workflow-path", relative, f"required by {item.get('id')}")
    return set(ids)


def validate_entrypoints(root: Path, manifest: dict[str, Any], checks: list[dict[str, Any]]) -> None:
    entrypoints = manifest.get("entrypoints", [])
    if not isinstance(entrypoints, list) or not entrypoints:
        finding(checks, "FAIL", "entrypoints", "reproducibility/manifest.json",
                "entrypoints must be a non-empty list")
        return
    for relative in entrypoints:
        path = repo_path(root, relative)
        ok = path.is_file() and path.suffix == ".py"
        finding(checks, "PASS" if ok else "FAIL", "entrypoint", relative,
                "Python entry point is present" if ok else "entry point is missing or is not Python")


def validate_frozen_inputs(root: Path, manifest: dict[str, Any], checks: list[dict[str, Any]]) -> None:
    for item in manifest.get("frozen_inputs", []):
        relative, expected = item.get("path"), item.get("sha256")
        if not isinstance(relative, str) or not isinstance(expected, str) or len(expected) != 64:
            finding(checks, "FAIL", "frozen-schema", str(relative), "invalid path or SHA256")
            continue
        path = repo_path(root, relative)
        if not path.is_file():
            finding(checks, "FAIL", "frozen-input", relative, "frozen input is missing")
            continue
        actual = digest(path)
        finding(checks, "PASS" if actual == expected else "FAIL", "frozen-input", relative,
                "SHA256 matches" if actual == expected else f"SHA256 mismatch: {actual} != {expected}")


def external_status(required: bool) -> str:
    return "FAIL" if required else "WARN"


def validate_external_assets(root: Path, manifest: dict[str, Any], checks: list[dict[str, Any]], required: bool) -> None:
    for item in manifest.get("external_assets", []):
        asset_id, kind, relative = item.get("id"), item.get("kind"), item.get("path")
        if not all(isinstance(value, str) and value for value in (asset_id, kind, relative)):
            finding(checks, "FAIL", "asset-schema", str(asset_id), "external asset entry is malformed")
            continue
        path = repo_path(root, relative)
        override = os.environ.get(item.get("environment_variable", ""))
        if override:
            path = Path(override).expanduser()
            relative = str(path)
        if kind == "directory":
            finding(checks, "PASS" if path.is_dir() else external_status(required), "external-directory", relative,
                    "directory is present" if path.is_dir() else f"missing external asset: {asset_id}")
        elif kind == "file":
            if not path.is_file():
                finding(checks, external_status(required), "external-file", relative, f"missing external asset: {asset_id}")
                continue
            actual, expected = digest(path), item.get("sha256")
            finding(checks, "PASS" if actual == expected else "FAIL", "external-file", relative,
                    "SHA256 matches" if actual == expected else f"SHA256 mismatch: {actual} != {expected}")
        elif kind == "sha256_manifest":
            validate_sha_manifest(root, item, checks, required)
        elif kind == "artifact_files":
            validate_artifact_files(root, item, checks, required)
        else:
            finding(checks, "FAIL", "asset-kind", relative, f"unsupported external asset kind: {kind}")


def validate_sha_manifest(root: Path, item: dict[str, Any], checks: list[dict[str, Any]], required: bool) -> None:
    manifest_path = repo_path(root, item["path"])
    base = repo_path(root, item.get("base", "."))
    if not manifest_path.is_file():
        finding(checks, "FAIL", "asset-manifest", item["path"], "SHA256 manifest is missing")
        return
    entries = json.loads(manifest_path.read_text())
    if not isinstance(entries, dict) or not entries:
        finding(checks, "FAIL", "asset-manifest", item["path"], "SHA256 manifest must be a non-empty object")
        return
    prefixes = item.get("include_prefixes")
    if prefixes is not None:
        if not isinstance(prefixes, list) or not prefixes or not all(isinstance(value, str) for value in prefixes):
            finding(checks, "FAIL", "asset-manifest", item["path"], "include_prefixes must be non-empty strings")
            return
        entries = {relative: expected for relative, expected in entries.items()
                   if any(relative.startswith(prefix) for prefix in prefixes)}
        if not entries:
            finding(checks, "FAIL", "asset-manifest", item["path"], "no manifest entries matched include_prefixes")
            return
    for relative, expected in entries.items():
        path = repo_path(base, relative)
        display = str(Path(item.get("base", ".")) / relative)
        if not path.is_file():
            finding(checks, external_status(required), "asset-manifest-file", display, "external file is missing")
            continue
        actual = digest(path)
        finding(checks, "PASS" if actual == expected else "FAIL", "asset-manifest-file", display,
                "SHA256 matches" if actual == expected else f"SHA256 mismatch: {actual} != {expected}")


def validate_artifact_files(root: Path, item: dict[str, Any], checks: list[dict[str, Any]], required: bool) -> None:
    artifact_path = repo_path(root, item["path"])
    base = repo_path(root, item.get("base", "."))
    if not artifact_path.is_file():
        finding(checks, "FAIL", "asset-artifact", item["path"], "artifact manifest is missing")
        return
    payload = json.loads(artifact_path.read_text())
    files_field = item.get("files_field", "files")
    entries = payload.get(files_field) if isinstance(payload, dict) else None
    if not isinstance(entries, dict) or not entries:
        finding(checks, "FAIL", "asset-artifact", item["path"], f"missing non-empty {files_field!r} mapping")
        return
    allowed_hashes = item.get("allowed_hashes", {})
    if not isinstance(allowed_hashes, dict):
        finding(checks, "FAIL", "asset-artifact", item["path"], "allowed_hashes must be an object")
        return
    for relative, expected in entries.items():
        path = repo_path(base, relative)
        display = str(Path(item.get("base", ".")) / relative)
        if not path.is_file():
            finding(checks, external_status(required), "asset-artifact-file", display, "external file is missing")
            continue
        accepted = allowed_hashes.get(relative, [expected])
        if not isinstance(accepted, list) or expected not in accepted or not all(
            isinstance(value, str) and len(value) == 64 for value in accepted
        ):
            finding(checks, "FAIL", "asset-artifact", display, "invalid allowed_hashes entry")
            continue
        actual = digest(path)
        finding(checks, "PASS" if actual in accepted else "FAIL", "asset-artifact-file", display,
                "SHA256 matches an accepted variant" if actual in accepted
                else f"SHA256 mismatch: {actual} not in {accepted}")


def validate_discouraged(root: Path, manifest: dict[str, Any], checks: list[dict[str, Any]]) -> None:
    for item in manifest.get("discouraged_paths", []):
        relative = item.get("path")
        if isinstance(relative, str) and repo_path(root, relative).exists():
            finding(checks, "WARN", "discouraged-path", relative,
                    f"{item.get('reason')} Canonical: {item.get('canonical_path')}")


def run(root: Path, manifest_path: Path, require_assets: bool, skip_assets: bool, workflow=None) -> dict[str, Any]:
    manifest = json.loads(manifest_path.read_text())
    checks: list[dict[str, Any]] = []
    if manifest.get("schema_version") != 1:
        finding(checks, "FAIL", "schema-version", str(manifest_path), "expected schema_version 1")
    ids = validate_workflows(root, manifest, checks)
    if workflow is not None:
        assets = [a for a in manifest["external_assets"] if workflow in a["required_for"]]
        if workflow not in ids or not assets:
            finding(checks, "FAIL", "workflow", workflow, "unknown workflow or missing asset list")
        manifest["external_assets"] = assets
    validate_entrypoints(root, manifest, checks)
    validate_frozen_inputs(root, manifest, checks)
    if skip_assets:
        finding(checks, "WARN", "external-assets", str(manifest_path), "external asset verification was skipped")
    else:
        validate_external_assets(root, manifest, checks, require_assets)
    validate_discouraged(root, manifest, checks)
    counts = {status: sum(item["status"] == status for item in checks) for status in ("PASS", "WARN", "FAIL")}
    status = "FAIL" if counts["FAIL"] else "WARN" if counts["WARN"] else "PASS"
    return {"schema_version": 1, "status": status, "root": str(root), "manifest": str(manifest_path),
            "counts": counts, "checks": checks}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--require-assets", action="store_true")
    parser.add_argument("--workflow", help="Limit external checks to a workflow ID in the manifest")
    parser.add_argument("--skip-assets", action="store_true")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    if args.require_assets and args.skip_assets:
        parser.error("--require-assets and --skip-assets are mutually exclusive")
    root = args.root.resolve()
    manifest = (args.manifest or root / "reproducibility/manifest.json").resolve()
    report = run(root, manifest, args.require_assets, args.skip_assets, args.workflow)
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(f"{report['status']}: {report['counts']}")
        for item in report["checks"]:
            if item["status"] != "PASS":
                print(f"{item['status']} {item['code']} {item['path']}: {item['message']}")
    return 1 if report["status"] == "FAIL" else 0


if __name__ == "__main__":
    raise SystemExit(main())
