"""Study 6 data guard: once install() runs, opening any forbidden file from this Python process raises PermissionError
via sys.addaudithook("open") (which cannot be removed and intercepts builtins.open, io.open, os.open, pathlib, json,
numpy, yaml, and torch.load).

Authorisation: reviews/S6_request_20261208.md (Option B, 2026-12-08):
  - Study 4 f5b_test_n240.json and Study 5 f5b_test2_n240.json are NEVER used for any Study 6 training or evaluation.
  - Study 6 f5b_test3_n240.json stays unopened (0o444) until blind_test/ and DESIGN_s6.md are locked and approved.
  - Standing rules: never read holdout, T_wide, E_wide, s4test, final1129.

Usage:
  import s6_guard; s6_guard.install()   # first thing in every Study 6 entry point before any other open()
"""
import os
import re
import sys

FORBIDDEN = re.compile(r"(f5b_test|test2|test3|s4test|holdout|T_wide|E_wide|final1129)")
SYSTEM = (sys.base_prefix + "/", sys.prefix + "/", "/usr/",  # RL_FINAL copy: python install, not a fixed path
          "/proc/", "/sys/", "/dev/")
_allowed = set()
_installed = [False]


def _real(path):
    return os.path.realpath(os.fsdecode(path))


def check(path):
    """Raise PermissionError if resolved path matches FORBIDDEN and is not explicitly allowed."""
    if isinstance(path, int):
        return
    p = _real(path)
    if not p.startswith(SYSTEM) and FORBIDDEN.search(p) and p not in _allowed:
        raise PermissionError(f"study 6 guard: {p} is forbidden (s6_guard.FORBIDDEN)")


def _hook(event, args):
    if event == "open" and args and args[0] is not None:
        check(args[0])


def install(allow=()):
    """Install the audit hook once per process; allow = exact paths this script may open despite FORBIDDEN."""
    _allowed.update(_real(a) for a in allow)
    if not _installed[0]:
        sys.addaudithook(_hook)
        _installed[0] = True
