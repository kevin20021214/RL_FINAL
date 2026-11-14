# Interface between sim, SmolVLA and the RL agent

## Processes

| process | conda env | code | owns |
|---|---|---|---|
| sim | `env_isaaclab` | `loop/train.py`, `loop/chunk_env.py`, `rl/` | Isaac Lab env, the agent, its networks and buffer |
| VLA server | `lerobot_so101` | `vla/server.py` (started by `vla/client.py`) | frozen SmolVLA |

They share one CPU shared-memory block (`vla/shm.py`, numpy only, no CUDA IPC because the two envs use
different torch versions). The client writes a request and bumps a sequence number; the server answers with
the same number. Any mismatch stops both.

## One decision (every 16 sim steps, all 16 envs together)

1. `ChunkEnv.observe()` renders the wrist and table cameras and returns images uint8 `[N, 2, 480, 640, 3]`,
   joint positions rad `[N, 6]`, and the agent inputs `low [N, 19]`, `priv [N, 38]`, `stage [N]`, `remaining [N]`.
2. **PREFIX**: images + joints → SmolVLA prefix pass → features `[N, 960]` (`vla/prefix.py`, `vla/features.py`).
   The KV cache stays in the server. `agent.update()` runs meanwhile.
3. `agent.act(DecisionObs, deterministic)` → noise `w [N, 32]` (repeated over the 50 positions) or `[N, 50, 32]`.
4. **DENOISE**: noise → SmolVLA flow matching from that noise → joint targets `[N, 50, 6]` rad.
5. `ChunkEnv.step_chunk(chunk)` executes the first 16 targets and returns `ChunkOutcome`.
6. `agent.observe(obs, w, outcome)`.

## `DecisionObs` (agent input)

| field | shape | meaning |
|---|---|---|
| `features` | [N, 960] | frozen SmolVLA features of the current images, joints and task text |
| `low` | [N, 19] | joint pos (6), joint vel (6), seconds left (1), last joint target (6) |
| `priv` | [N, 38] | privileged sim state (`envs/stages.py:PRIV`): cup pose and velocity, wall and tray positions, end-effector and jaw positions, contact forces, gripper joint; critic only — the actor must not use it if you want a deployable policy |
| `stage` | [N] | task stage: 0 not grasped, 1 grasped, 2 grasped and lifted, 3 over the wall, 4 in the tray |
| `remaining` | [N] | seconds left of the 592-step episode |

## `ChunkOutcome` (what happened in the chunk)

| field | shape | meaning |
|---|---|---|
| `r` | [N, 16] | raw reward per executed step: 1 on the strict-success step |
| `k` | [N] | executed steps (< 16 if the episode ended) |
| `first_entry` | [N, 16, 5] | first entry into each stage at each step (for milestone rewards such as R3) |
| `success`, `fall`, `timeout` | [N] | how the episode ended inside the chunk; `done = success | fall | timeout` |

When `done[i]`, Isaac Lab has already reset env i; it holds still for the rest of the chunk and the next
`DecisionObs` of env i is the first decision of a new episode — do not bootstrap across it.

## Rewards in the study

- **R0**: sparse strict success.
- **R2**: potential-based shaping with a frozen per-stage Φ table (`phi/*.json`), critic-offset form (`rl/reward.py`).
- **R3**: milestones: 1/5 for the first entry into stages 1–4 and success, plus the success reward.

## Evaluation

`loop/train.py:evaluate` resets envs to the fixed conditions of `eval_conditions/E_wide.json`, 16 at a time,
uses `act(..., deterministic=True)`, and counts strict successes. `T_wide.json` is the held-out set.
