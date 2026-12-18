"""VLA server for M1 item 10 (denoising step count): t1rl.vla.server unchanged except SmolVLA's num_steps.

The frozen server's denoise() loops over policy.model.config.num_steps (10 in every checkpoint used here); this wrapper
sets that one attribute right after the server's own load() and then runs the server's own main().
usage (started by screen_m1.VLAClientSteps): scripts/env_vla.sh python -u results/study3/m1_screen/vla_server_steps.py \
    --num_steps N <t1rl.vla.server arguments>
"""
import sys

from t1rl.vla import server

i = sys.argv.index("--num_steps")
NUM_STEPS = int(sys.argv[i + 1])
del sys.argv[i:i + 2]
_load = server.load


def load(ckpt, device):
    policy, pre, post = _load(ckpt, device)
    assert policy.model.config is policy.config  # lerobot SmolVLAPolicy and VLAFlowMatching share one config object
    print(f"[vla_server_steps] num_steps {policy.config.num_steps} -> {NUM_STEPS}", flush=True)
    policy.config.num_steps = NUM_STEPS
    return policy, pre, post


server.load = load  # server.main() looks load up as a module global at call time

if __name__ == "__main__":
    server.main()
