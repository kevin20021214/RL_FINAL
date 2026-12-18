"""Study 6 verified SO-101 URDF resolver (zero modification to frozen results/study3/m1_screen/ik3.py).

Supports both the original data path and the relocated hdd1 path, hard-asserting exact sha256 match against
SOURCES_MANIFEST.json before returning or binding into ik3.URDF.
"""
import hashlib
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
URDF_CANDIDATES = (
    *([os.environ["SO101_URDF"]] if os.environ.get("SO101_URDF") else []),  # RL_FINAL copy: SO-101 URDF path from $SO101_URDF
)
URDF_SHA_PINNED = "3a65d2d35e68a8d2f0c2cc176d19b884506543c93ba72980145b80abe276022c"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def resolve_verified_urdf(candidates=URDF_CANDIDATES, expected_sha: str = URDF_SHA_PINNED) -> tuple[str, str]:
    """Locate SO-101 URDF and hard-assert exact SOURCES_MANIFEST sha256."""
    for cand in candidates:
        p = Path(cand)
        if p.is_file():
            got = sha256_file(p)
            assert got == expected_sha, f"URDF sha256 mismatch at {p}: {got} != {expected_sha}"
            return str(p), got
    raise FileNotFoundError(f"Verified SO-101 URDF not found in candidates: {candidates}")


def bind_verified_urdf(status: dict | None = None) -> tuple[str, str]:
    """Bind verified SO-101 URDF path into frozen ik3 module without modifying ik3.py on disk."""
    sys.path.insert(0, str(ROOT / "results/study3/m1_screen"))
    import ik3

    urdf_path, urdf_sha = resolve_verified_urdf()
    ik3.URDF = urdf_path
    if status is not None:
        status["urdf_resolved_path"] = urdf_path
        status["urdf_sha256"] = urdf_sha
    return urdf_path, urdf_sha
