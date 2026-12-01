# Left/right mirror symmetry for the PM1 fall AMP finetune

## Motivation
ros2 acceptance tests of ft12pads3 / pads3c: walk push `forward_left` falls forward onto the
knees (knee contact 94 %, ~0 failures) while `forward_right` turns and falls backward onto the
hips (hip contact 94 %); nearly all remaining walk-push failures are `forward_right`. A
mirror-symmetric policy should handle `forward_right` like `forward_left`.

## Mirror (src/mjlab/rl/symmetry.py)
Reflection about the sagittal (x-z) plane, `M = diag(1, -1, 1)`; every mirror is a signed
permutation built from the observation-manager layout (term name, dim, history length).

| quantity | rule |
|---|---|
| joints `J00..J23` | L<->R swap (`J00..J05 <-> J06..J11`, `J13..J17 <-> J18..J22`); pitch keep sign; roll, yaw flip; `J12_WAIST_YAW`, `J23_HEAD_YAW` flip |
| `base_ang_vel` (gyro, body frame, axial) | `(-x, y, -z)` |
| `projected_gravity` (polar) | `(x, -y, z)` |
| `joint_pos`, `joint_vel`, `actions` (last action) | joint rule |
| critic `base_pos` (world, rel. env origin), `base_lin_vel` (IMU framelinvel, world) | `(x, -y, z)` |
| actions | joint rule (default pose and action scale are mirror-consistent; checked at build) |

Policy obs = 5 terms x history 5 = 390; critic = policy + base_pos + base_lin_vel = 420 (all
history 5, flattened `(H, D)`, each D block mirrored in place). A world-frame mirror about the
env origin's x-z plane is the same symmetry as the body sagittal mirror, so the privileged
critic terms are mirrored exactly (they are only used by the optional data augmentation; the
symmetry loss uses the policy group only). The per-env gravity tilt (randomize_gravity, roll
range symmetric) is part of the projected gravity and mirrors with it.

Verification (`scripts_eval/sym_fk_check.py`): 200 random states (random root orientation,
joint angles, velocities) and their mirrors. Body positions/orientations/linear and angular
velocities of every body equal the mirrored partner body to 1e-5 except the elbow links (0.8 mm,
7 mrad, 0.03 rad/s: the CAD elbow-pitch axes have a 0.0027 x-component that is not mirrored).
gyro / framelinvel / projected gravity: exact. Env level: writing a state and its mirror into
two envs gives observation terms equal to the mirrored terms (error <= 1e-7).

## Loss (src/mjlab/rl/mj_amp_ppo.py, MjlabAmpPPO)
`L_sym = mean_(batch, action dims) (mu(mirror_obs(o)) - mirror_act(mu(o)).detach())^2`
(rsl_rl mirror-loss convention), added as `symmetry_coef * L_sym` to the PPO loss (not while
the actor is frozen). Logged as `Loss/symmetry`, and the first-minibatch actor-MLP gradient
norms of surrogate / symmetry as `Debug/actor_grad_norm_surrogate|symmetry`.
`symmetry_data_augmentation` (rsl_rl-style doubled minibatch, reusing old log-probs) also
exists but is off: from an asymmetric policy the mirrored samples have ratios far from 1
(surrogate 0.17 instead of ~0.005 in a smoke test).
Both default to off (`RslRlAmpAlgorithmCfg.symmetry_coef = 0.0`); the runner builds the
mirror only when one of them is on.

## Task
`Mjlab-Falling-Flat-PM1-AMP-Contact-Peak-Finetune-Scenario-8-Pads3-Sym`: same env and runner
as `...-Pads3` (frozen discriminator, lr 2e-5, actor frozen for the first 300 iterations after
a resume) with `symmetry_coef = 1.0` (CLI: `--agent.algorithm.symmetry-coef X`).

Coefficient: ft12pads3 has `L_sym = 1.17` (RMS 1.08 action units per joint, ~9x the action
noise std 0.115; `mu^2` mean 8.3; an unrelated pair gives 3.8), while `|surrogate|` is ~0.002-0.01.
With coef 1 the unweighted symmetry gradient on the actor MLP is ~3.5 vs ~50 for the surrogate
(7 %), so PPO still dominates each step, but the symmetry gradient is coherent and L_sym fell
1.52 -> 0.67 in 20 iterations (256 envs). At the target (asymmetry below the noise,
`L_sym ~ sigma^2 = 0.015`) the term is ~0.015, comparable to the surrogate, so it does not
dominate once the policy is symmetric.

## AMP reference set
The 8 Pads3 clips are mirror-closed: mirror(Left_1) = Right_1 and mirror(LeftFront_1) =
RightFront_1 exactly; Back_3 and Front_1 are roughly self-symmetric (mirror NN distance 3.5 and
6.9 vs 2.5 within-clip). Note `LeftBack_3` duplicates `RightFront_1` and `RightBack_3`
duplicates `LeftFront_1` (same final pose and displacement, 71 vs 117 frames), so the set has
no distinct back-diagonal clip. Discriminator unchanged.

## Scripts
`scripts_eval/sym_fk_check.py` (mapping + FK/env checks), `scripts_eval/sym_baseline.py <ckpt>`
(on-policy L_sym, per-joint asymmetry, AMP-set symmetry), `scripts_eval/sym_introspect.py`
(obs/action layout).
