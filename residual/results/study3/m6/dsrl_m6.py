"""Study 3 M6 (reviews/S3_M6_rules_20261123.md section 1): dsrl_x.DSRLX with one change, made in this new file because
dsrl_x.py is frozen (request section 1): WIDE2's initial log-std = -1 + ln(1.5 / 3.5) on every actor output dimension,
-1 being configs/sac.yaml's log_std_init. The variant "WIDE" is used in M6 by WIDE2 only, so the change keys on it;
OURS and RES_a020 are DSRLX untouched (same constructor, same parameters, same RNG draws).

Setting the bias after construction equals building the SAC with that log_std_init: Actor.__init__ writes
head.bias[act_dim:] with nn.init.constant_ (no random draw, so every other parameter and RNG state is the same), no
SAC step has run yet (Adam's state is empty, created lazily at the first step), and the bias is changed in place, so
the optimiser keeps holding the same tensor. The constructor asserts the first two.
"""
import math
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "m5"))
import dsrl_x as X  # noqa: E402

LOG_STD_SHIFT = math.log(1.5 / 3.5)


class DSRLM6(X.DSRLX):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.variant == "WIDE":
            init = X.D.load_cfgs("R0")[0]["dsrl"]["log_std_init"]
            head, n = self.sac.actor.head, self.buf.w.shape[1]
            assert not head.weight.any() and (head.bias[n:] == init).all() and not self.sac.oa.state \
                and self.c["env_steps"] == self.c["n_actor"] == 0
            with torch.no_grad():
                head.bias[n:] = init + LOG_STD_SHIFT
