"""EvalRngGuard, first in the bases of a runner class: an evaluation must not shift the training random numbers.

sac.Actor.forward draws eps from the generator even when deterministic=True, so every evaluation consumes self.sac.gen and shifts
the later training stream. EvalRngGuard saves the state of self.sac.gen on entering evaluate() and restores it on exit (also on
exception). get_state() returns a CPU ByteTensor for both CPU and CUDA generators, and set_state() takes it back.
"""


class EvalRngGuard:
    def evaluate(self, conds, tag):
        state = self.sac.gen.get_state()
        try:
            return super().evaluate(conds, tag)
        finally:
            self.sac.gen.set_state(state)
