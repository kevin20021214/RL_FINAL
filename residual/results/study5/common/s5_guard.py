"""Study 5 data guard: once install() ran, opening a forbidden file from this Python process raises PermissionError
(sys.addaudithook on the "open" event, which builtins.open, io.open, os.open, pathlib, json, numpy and torch.load all go
through; a hook cannot be removed). The user, 2026-12-05 transcript line 22103: study 4's f5b_test_n240.json is never used
for study 5 and f5b_test2_n240.json stays unopened until the phase-2 checkpoints and analysis scripts are locked in a commit;
standing rules: never read holdout, T_wide, final, E_wide, m2_holdout.
FORBIDDEN matches the resolved path (any mode, read or write). A script that must touch one (only the condition pipeline:
make / reach / settle / freeze of test2, and the zero-overlap check against study 4's test file) names each path in allow=,
and test_common_s5.py asserts which scripts do.
usage: import s5_guard; s5_guard.install()            (first thing in every study 5 entry point, before any other open)
"""
import os
import re
import sys

FORBIDDEN = re.compile(r"(f5b_test|test2|s4test|holdout|T_wide|E_wide|final1129)")
SYSTEM = (sys.base_prefix + "/", sys.prefix + "/", "/usr/",  # RL_FINAL copy: python install, not a fixed path
          "/proc/", "/sys/", "/dev/")  # libraries and the OS: never data files
_allowed = set()
_installed = [False]


def _real(path):
    return os.path.realpath(os.fsdecode(path))


def check(path):
    """Raise PermissionError if path is forbidden and not allowed. Ints (file descriptors) pass."""
    if isinstance(path, int):
        return
    p = _real(path)
    if not p.startswith(SYSTEM) and FORBIDDEN.search(p) and p not in _allowed:
        raise PermissionError(f"study 5 guard: {p} is forbidden (s5_guard.FORBIDDEN)")


def _hook(event, args):
    if event == "open" and args and args[0] is not None:
        check(args[0])


def install(allow=()):
    """Install the hook once per process; allow = exact paths this script may open despite FORBIDDEN."""
    _allowed.update(_real(a) for a in allow)
    if not _installed[0]:
        sys.addaudithook(_hook)
        _installed[0] = True
