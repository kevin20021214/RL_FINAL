"""Study 6 fixed-wall add-on, calibration sets (CPU; spec to_review/review_20261210_S6_fixed_wall_spec.md section 4.2).

What: one conditions file per wall height H = the 120 dev conditions of results/study4/conds/f5b_dev_n120.json (sha256
pinned) with every field unchanged except wall_height = H. Top level: name, set and ranges.wall_height change, keys
derived_from + wall_height_m are added, everything else (cells, seed, counts, sources ...) is copied as is.
Why: the same 120 items at every H, so heights are paired and differ only in the wall height (used to pick H*).
Output: results/study6/fixed_wall/conds/calib_dev_h{mm:03d}.json (0o444) + calib_sha256.json (index, merged).
Deterministic: same H -> same bytes; an existing file with different bytes is refused. H must be a whole mm, 0 < H <= 0.20
(the wall model is 0.20 m tall and sinks into the table to set its height, src/t1rl/data/conditions.py state_arrays).

Usage (repo root):
  CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 $PY \
      results/study6/fixed_wall/make_calib_s6f.py 0.14 0.16 0.18 0.20
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "results/study6/common"))
import s6_guard  # noqa: E402

s6_guard.install()

import copy  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402

DEV_REL = "results/study4/conds/f5b_dev_n120.json"
DEV_SHA = "23fcb2fc5eed35cb322680836818042ffd5052bcc4f5a95a2bd59fb7872a9718"
OUT_DIR = HERE / "conds"
INDEX = "calib_sha256.json"
WALL_MAX_M = 0.20


def height_mm(h) -> int:
    """Metres -> whole mm; refuses H <= 0, H > 0.20 and anything finer than 1 mm."""
    h = float(h)
    assert 0.0 < h <= WALL_MAX_M, f"wall height {h} m outside (0, {WALL_MAX_M}] (wall would leave the table)"
    mm = round(h * 1000)
    assert abs(mm / 1000 - h) < 1e-9, f"wall height {h} m is not a whole mm"
    return mm


def calib_name(mm: int) -> str:
    return f"calib_dev_h{mm:03d}.json"


def load_dev(root: Path = ROOT) -> tuple[dict, bytes]:
    raw = (root / DEV_REL).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == DEV_SHA, f"{DEV_REL}: sha256 mismatch"
    return json.loads(raw), raw


def build(dev: dict, mm: int) -> bytes:
    """Pure: the calibration file bytes for wall height mm/1000 m."""
    h = mm / 1000
    doc = copy.deepcopy(dev)
    for c in doc["conditions"]:
        c["wall_height"] = h
    doc["name"] = f"S6 fixed-wall calibration: f5b_dev_n120 with wall_height = {h:.3f} m"
    doc["set"] = f"calib_dev_h{mm:03d}"
    doc["ranges"]["wall_height"] = [h, h]
    doc["wall_height_m"] = h
    doc["derived_from"] = {"path": DEV_REL, "sha256": DEV_SHA, "changed": "conditions[*].wall_height only"}
    return (json.dumps(doc, indent=1) + "\n").encode()


def write(mm: int, dev: dict, out_dir: Path = OUT_DIR) -> str:
    out_dir.mkdir(parents=True, exist_ok=True)
    body, p = build(dev, mm), out_dir / calib_name(mm)
    if p.exists():
        assert p.read_bytes() == body, f"{p} exists with different bytes; refusing"
    else:
        with open(p, "xb") as f:
            f.write(body)
        os.chmod(p, 0o444)
    sha = hashlib.sha256(body).hexdigest()
    ip = out_dir / INDEX
    idx = json.loads(ip.read_text()) if ip.exists() else {}
    assert idx.get(p.name, sha) == sha, f"{INDEX} has a different sha for {p.name}"
    idx[p.name] = sha
    ip.write_text(json.dumps(dict(sorted(idx.items())), indent=1) + "\n")
    return sha


def main(argv):
    assert argv, "usage: make_calib_s6f.py H [H ...]   (metres, e.g. 0.14 0.16 0.18 0.20)"
    mms = [height_mm(a) for a in argv]
    dev, _ = load_dev()
    for mm in mms:
        print(f"{calib_name(mm)} sha256={write(mm, dev)}")


if __name__ == "__main__":
    main(sys.argv[1:])
