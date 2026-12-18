"""Guards for NEW Study 3 runner subclasses (existing runs and files stay as they are).

Two known issues in the frozen base (src/t1rl/rl/sac.py, src/t1rl/rl/dsrl.py):
  (a) sac.Actor.forward draws eps from the generator even when deterministic=True, so every evaluation consumes
      self.sac.gen and shifts the later training stream (reports/integrity_audit_20261128.json "eval_rng").
      EvalRngGuard saves self.sac.gen's state on entering evaluate() and restores it on exit (also on exception).
      get_state() returns a CPU ByteTensor for both CPU and CUDA generators, and set_state() takes it back, so the
      guard works on either device (the CUDA path is not exercised by the CPU test).
  (b) dsrl.LOGS lists only the six base logs; _line_counts() (stored as "log_lines" in checkpoints) misses logs a
      subclass writes (m5_train, rw_dec, ...). ExtraLogs adds the names in EXTRA_LOGS. recovery.archive_resume
      iterates over whatever names the dict holds (cutoff + truncation per name), so extra names need nothing more.

Usage (guards first in the bases, so their methods sit in front of the runner's in the MRO):

    from s3_guards import EvalRngGuard, ExtraLogs

    class MyRunner(EvalRngGuard, ExtraLogs, Base):
        EXTRA_LOGS = ("m5_train",)

If a guard comes after Base, Base.evaluate / Base._line_counts win and the guard does nothing; call assert_guarded(MyRunner)
once (e.g. at module import) to check the order. This module imports nothing from t1rl.rl.dsrl (that needs the Isaac app).
"""


class EvalRngGuard:
    def evaluate(self, conds, tag):
        state = self.sac.gen.get_state()
        try:
            return super().evaluate(conds, tag)
        finally:
            self.sac.gen.set_state(state)


class ExtraLogs:
    EXTRA_LOGS = ()

    def _line_counts(self):
        counts = super()._line_counts()
        for name in self.EXTRA_LOGS:
            assert name not in counts, f"{name} is already a base log"
            path = self._path(name)
            try:
                with open(path, "rb") as f:
                    counts[name] = sum(1 for _ in f)
            except FileNotFoundError:
                counts[name] = 0
        return counts


def assert_guarded(cls):
    """Both guards must resolve evaluate / _line_counts before any runner class in cls's MRO."""
    mro = cls.__mro__
    for guard, meth in ((EvalRngGuard, "evaluate"), (ExtraLogs, "_line_counts")):
        owner = next(c for c in mro if meth in c.__dict__)
        assert owner is guard, \
            f"{cls.__name__}.{meth} resolves to {owner.__name__}, not {guard.__name__}: put the guard first"
    return cls
