"""Crash-safe paired checkpoints and immutable resume evidence (CPU only).

Only a published commits/*.json makes a generation resumable. All model files
remain available; the newest two verified committed replay files are retained.
Uncommitted, corrupt and legacy files are never removed by retention.
"""
import hashlib
import json
import os
from pathlib import Path
import shutil
import time
import uuid

import torch


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fsync_dir(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def atomic_json(path, value):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp-" + uuid.uuid4().hex)
    with tmp.open("x") as f:
        json.dump(value, f, sort_keys=True, allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    fsync_dir(path.parent)


def _load(path, map_location="cpu"):
    # mmap validates serialization while avoiding a second resident replay copy.
    return torch.load(path, map_location=map_location, mmap=True, weights_only=False)


def _pair(model, buffer):
    step = model["counters"]["env_steps"]
    if not isinstance(step, int) or step < 0 or buffer["env_steps"] != step:
        raise ValueError("checkpoint and replay env_steps differ")
    if not isinstance(model.get("log_lines"), dict):
        raise ValueError("checkpoint has no log cutoff map")
    return step


def _entry_path(ck, entry):
    path = (ck / entry["path"]).resolve()
    if not path.is_relative_to(ck.resolve()):
        raise ValueError("checkpoint manifest path escapes ckpt directory")
    if sha256(path) != entry["sha256"]:
        raise ValueError(f"checkpoint sha256 mismatch: {path}")
    return path


def read_checkpoint_pair(ckpt, map_location="cpu", allow_legacy=False):
    """Return (model, replay, model_path, manifest), newest verified commit first.

    Legacy is accepted only when the latest step and buffer already agree. A
    mismatched legacy directory requires the explicit forensic inspection tool.
    """
    ck = Path(ckpt)
    manifests, errors = [], []
    for path in (ck / "commits").glob("*.json"):
        try:
            m = json.loads(path.read_text())
            if m["schema_version"] != 1:
                raise ValueError("unknown checkpoint manifest schema")
            manifests.append((m["env_steps"], m["created_at"], path, m))
        except Exception as e:
            errors.append(f"{path.name}: {e}")
    for _, _, path, m in sorted(manifests, reverse=True):
        try:
            mp, bp = _entry_path(ck, m["model"]), _entry_path(ck, m["buffer"])
            model, buffer = _load(mp, map_location), _load(bp, map_location)
            if _pair(model, buffer) != m["env_steps"]:
                raise ValueError("manifest env_steps mismatch")
            return model, buffer, str(mp), {**m, "recovery_rejected": errors}
        except Exception as e:
            errors.append(f"{path.name}: {e}")
    if manifests or errors:
        raise RuntimeError("no usable committed checkpoint pair: " + "; ".join(errors))
    if allow_legacy:
        models = sorted(ck.glob("step_*.pt"))
        if models:
            model, buffer = _load(models[-1], map_location), _load(ck / "buffer.pt", map_location)
            step = _pair(model, buffer)
            return model, buffer, str(models[-1]), {"schema_version": 0, "env_steps": step,
                                                  "format": "legacy_matched_pair"}
    raise RuntimeError("no committed checkpoint pair; inspect legacy evidence before recovery")


def save_checkpoint_pair(ckpt, model, buffer, attempt_id=None, fault=None, retain_replays=2):
    """Write+verify both files, then atomically publish their immutable manifest.

    fault(stage, path) is used only by CPU interruption tests. A compatibility
    step_*.pt hardlink is published after commit; readers must use the manifest.
    """
    if retain_replays < 2:
        raise ValueError("at least two replay generations must be retained")
    step, ck = _pair(model, buffer), Path(ckpt)
    gid = f"{step:012d}-{uuid.uuid4().hex}"
    gen, commits = ck / "generations" / gid, ck / "commits"
    gen.mkdir(parents=True, exist_ok=False)
    commits.mkdir(exist_ok=True)
    fsync_dir(gen.parent)
    fsync_dir(ck)
    hook = fault or (lambda stage, path: None)
    entries = {}
    for kind, state in (("model", model), ("buffer", buffer)):
        tmp, final = gen / f"{kind}.tmp", gen / f"{kind}.pt"
        with tmp.open("xb") as f:
            hook(kind + "_writing", tmp)
            torch.save(state, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, final)
        fsync_dir(gen)
        hook(kind + "_written", final)
        entries[kind] = {"path": str(final.relative_to(ck)), "sha256": sha256(final)}
    _pair(_load(gen / "model.pt"), _load(gen / "buffer.pt"))
    manifest = {"schema_version": 1, "generation": gid, "env_steps": step,
                "attempt_id": attempt_id, "created_at": time.time(), **entries}
    hook("before_manifest", commits / f"{gid}.json")
    atomic_json(commits / f"{gid}.json", manifest)
    hook("after_manifest", commits / f"{gid}.json")
    # Never overwrite an older model at a repeated training step. The generation
    # manifest identifies the authoritative new version; old aliases are evidence.
    alias = ck / f"step_{step:08d}.pt"
    if not alias.exists():
        os.link(gen / "model.pt", alias)
        fsync_dir(ck)
    _retain_replays(ck, retain_replays)
    return manifest


def _retain_replays(ck, keep):
    good = []
    for path in (ck / "commits").glob("*.json"):
        try:
            m = json.loads(path.read_text())
            bp = _entry_path(ck, m["buffer"])
            _entry_path(ck, m["model"])
            good.append((m["env_steps"], m["created_at"], bp, m))
        except (OSError, ValueError, KeyError):
            continue  # Fault evidence is never retention garbage.
    for _, _, bp, m in sorted(good, reverse=True)[keep:]:
        with (ck / "replay_retention.jsonl").open("a") as f:
            f.write(json.dumps({"event": "retire_committed_replay", "time": time.time(),
                                "generation": m["generation"], "buffer": m["buffer"]}) + "\n")
            f.flush()
            os.fsync(f.fileno())
        bp.unlink()
        fsync_dir(bp.parent)


def new_attempt(run_dir, actual_config, resume=False):
    """Register startup independently of rollback-able training counters."""
    import yaml

    root = Path(run_dir)
    prior = []
    for filename in ("attempts.jsonl", "segments.jsonl"):
        path = root / filename
        if path.exists():
            for line in path.read_text().splitlines():
                try:
                    prior.append(json.loads(line)["segment"])
                except (ValueError, KeyError):
                    continue
    ident = uuid.uuid4().hex
    dest = root / "attempts" / ident
    dest.mkdir(parents=True, exist_ok=False)
    with (dest / "actual_config.yaml").open("x") as f:
        effective = dict(actual_config)
        args = actual_config.get("args", {})
        effective["effective_runtime"] = {"n_env": args.get("n_env"),
                                          "N_total": actual_config.get("N_total"),
                                          "eval_every": args.get("eval_every"),
                                          "ckpt_every": args.get("ckpt_every")}
        yaml.safe_dump(effective, f, sort_keys=False, allow_unicode=True)
        f.flush()
        os.fsync(f.fileno())
    rec = {"attempt_id": ident, "segment": max(prior, default=-1) + 1, "event": "start",
           "time": time.time(), "pid": os.getpid(), "resume": resume,
           "actual_config": str((dest / "actual_config.yaml").relative_to(root)),
           "actual_config_sha256": sha256(dest / "actual_config.yaml")}
    with (root / "attempts.jsonl").open("a") as f:
        f.write(json.dumps(rec) + "\n")
        f.flush()
        os.fsync(f.fileno())
    fsync_dir(root)
    return rec


def archive_resume(run_dir, log_lines, attempt_id, checkpoint):
    """Publish a complete immutable evidence snapshot before changing canonical logs."""
    root = Path(run_dir)
    dest = root / "logs" / f"resume_tail_{attempt_id}"
    dest.mkdir(exist_ok=False)
    cuts, data = {}, {}
    for name, keep in log_lines.items():
        if not isinstance(keep, int) or keep < 0:
            raise ValueError(f"invalid log cutoff: {name}={keep}")
        path = root / "logs" / f"{name}.jsonl"
        lines = path.read_bytes().splitlines(keepends=True) if path.exists() else []
        if len(lines) < keep:
            raise ValueError(f"{name} has fewer rows than checkpoint requires")
        for line in lines[:keep]:
            json.loads(line)
        data[name] = b"".join(lines[:keep])
        cuts[name] = {"keep": keep, "original_lines": len(lines)}
    hashes = {}
    sources = list((root / "logs").glob("*.jsonl")) + list((root / "eval").glob("*.json"))
    sources += [p for p in root.iterdir() if p.is_file() and (p.name in
                ("segments.jsonl", "attempts.jsonl", "config.yaml", "git_hash.txt") or p.name.startswith("git_"))]
    for source in sources:
        relative = source.relative_to(root)
        target = dest / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        with source.open("rb") as src, target.open("xb") as dst:
            shutil.copyfileobj(src, dst)
            dst.flush()
            os.fsync(dst.fileno())
        hashes[str(relative)] = sha256(target)
        if hashes[str(relative)] != sha256(source):
            raise ValueError(f"source changed during archive: {source}")
    for directory in sorted((p for p in dest.rglob('*') if p.is_dir()), key=lambda p: len(p.parts), reverse=True):
        fsync_dir(directory)
    atomic_json(dest / "archive.json", {"attempt_id": attempt_id, "checkpoint": checkpoint,
                                       "time": time.time(), "cutoffs": cuts, "files": hashes})
    # Crash during canonical truncation is safe: the full archive is already durable.
    for name, content in data.items():
        path = root / "logs" / f"{name}.jsonl"
        tmp = path.with_name(path.name + ".truncate-" + attempt_id)
        with tmp.open("xb") as f:
            f.write(content)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    fsync_dir(root / "logs")
    kept_evals = {f"eval_{json.loads(line)['env_steps']:08d}.json"
                  for line in data.get("eval", b"").splitlines()}
    for path in (root / "eval").glob("eval_*.json"):
        if path.name not in kept_evals:
            path.unlink()  # Verified snapshot above retains every original byte.
    return str(dest)


def inspect_legacy_pair(ckpt):
    """Read-only forensic inventory. Never silently pick an older legacy model."""
    ck = Path(ckpt)
    buffer = _load(ck / "buffer.pt")
    out = {"buffer": {"path": str(ck / "buffer.pt"), "sha256": sha256(ck / "buffer.pt"),
                       "env_steps": buffer["env_steps"]}, "models": []}
    for path in sorted(ck.glob("step_*.pt")):
        row = {"path": str(path), "sha256": sha256(path)}
        try:
            model = _load(path)
            row.update(env_steps=model["counters"]["env_steps"], compatible=_pair(model, buffer) == buffer["env_steps"])
        except Exception as e:
            row.update(compatible=False, error=str(e))
        out["models"].append(row)
    return out
