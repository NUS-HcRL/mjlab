# PM1 fall: ros2 acceptance-sim physics in mjlab (`ros2_physics`)

Task: `Mjlab-Falling-Flat-PM1-AMP-Contact-Peak-Finetune-Scenario-8-Pads3-Ros2Phys`
(= the ft12pads3 task `...-Scenario-8-Pads3` + `ros2_physics=True`). Opt-in only: every
other task config is unchanged (`scripts_eval/dump_task_cfgs.py`, repr diff of all 48 tasks
against HEAD before the change: identical).

## 1. ros2 acceptance-sim physics (what was read where)

Sources (engineai_ros2_workspace, branch test/mjlab-amp-50hz): `src/simulation/<sim>/assets/
config/pm_v2.yaml` (collision_model_type `mesh`, `solref_6mm: [0.0005, 1.0]`, protection
disabled), `assets/resource/pm_v2_mesh.xml` -> `robot/pm_v2/xml/serial_pm_v2_mesh.xml`
(+ `serial_links_mesh.xml`, `serial_actuators.xml`, `assets.xml`) and `environment/ground.xml`;
`src/sim_manager.cc` / `config_loader.cc` / `apply_solref_6mm.cc` (runtime edits);
controller `src/interface_example/src/rl_basic_example_AMP.cc` + `config/pm01/rl_basic/basic/
rl_basic_param_AMP.yaml`. MuJoCo library: `/opt/engineai_robotics_third_party/lib/
libmujoco.so.3.2.3` (CPU, float64).

Runtime edits by the sim: only `ApplySolref6mmMeshCollisionPreset` (writes solref
(0.0005, 1) on the collision geoms of elbow pitch, knee pitch, hip yaw, shoulder yaw: the
value they already have from the XML default). Nothing else touches `opt` (timestep,
integrator, cone, solver, noslip, impratio, margins) except visualization flags; with
`protection.enabled: false` the sim steps with plain `mj_step1`/`mj_step2` (= `mj_step`).

| option | ros2 sim | mjlab Pads3 (training) | mjlab Ros2Phys |
|---|---|---|---|
| engine | MuJoCo C 3.2.3, CPU, float64 | mujoco_warp (GPU, float32), model compiled by mujoco 3.3.7 | same as Pads3 |
| timestep | 0.002 (XML) | 0.005 | 0.002 |
| physics steps per policy step | 10 (policy 50 Hz: control_dt 0.01 x amp_policy_decimation 2) | 4 | 10 |
| integrator | Euler (default) | implicitfast | Euler |
| solver / iterations / ls_iterations | Newton 100 / 50 (defaults) | Newton 6 / 12 | Newton 100 / 50 |
| tolerance / ls_tolerance | 1e-10 (XML) / 0.01 | 1e-8 / 0.01 | 1e-10 / 0.01 |
| cone / impratio / noslip | pyramidal / 1 / 0 | pyramidal / 1 / 0 | pyramidal / 1 / 0 |
| ccd_iterations | default (50 in 3.2.3, libccd for mesh-mesh) | 200 | 35 (3.3.x default) |
| refsafe (timeconst >= 2 dt) | on | on (warp: same clamp) | on |

### Collision geometry (pm_v2_mesh.xml) and contact parameters

All robot collision geoms: condim 6, friction (1, 0.005, 0.0001), solimp (0.9, 0.95, 0.001),
solref (0.0005, 1), margin 0, priority 0, solmix 1 - except the feet. Floor: plane, condim 3,
friction (1, 0.005, 0.0001), solref (0.02, 1), solimp (0.9, 0.95, 0.001), contype 1,
conaffinity 15. The S4 trip step (pm_v2_mesh_trip_*.xml) is a default box (contype /
conaffinity 1).

| link | ros2 geom | contype/conaffinity | mjlab Pads3 geom |
|---|---|---|---|
| BASE | mesh LINK_BASE | 4/4 (floor only) | sphere |
| HIP_PITCH L/R | mesh | 8/8 (floor + other hip) | cylinder |
| HIP_ROLL, HIP_YAW L/R | mesh | 1/1 | cylinders (hip_yaw split into pad part) |
| KNEE_PITCH L/R | mesh, ros2's own lower-res STL (differs from mjlab's file) | 1/1 | cylinder + box (box split into pad part) |
| ANKLE_PITCH / ANKLE_ROLL | contype 0 / none | - | none |
| FOOT L/R | box 0.1023x0.0536x0.01 + toe box (same as mjlab), solref (0.001, 1), solimp (0.93, 0.97, 0.001), margin 0.0015 | 1/1 | same boxes, friction 0.6 (DR 0.3-1.2), priority 1, solref (0.0005, 1), solimp (0.9, 0.95, 0.023), condim 3 |
| TORSO_YAW, HEAD_YAW | mesh | 1/1 | same meshes |
| SHOULDER_PITCH L/R | mesh | 1/1 | none |
| SHOULDER_ROLL, SHOULDER_YAW L/R | mesh | 1/1 | 2 cylinders / thin cylinder |
| ELBOW_PITCH L/R | mesh | 1/1 | cylinder + sphere |
| ELBOW_YAW L/R | mesh, ros2's own STL | 1/1 | cylinder |
| ELBOW_END L/R (hand) | sphere r 0.045 at (0.03, -/+0.02, -0.14) | 1/1 | same sphere |

Meshes collide as convex hulls in both engines. Self-collision: every group-1 geom pair that is
not parent/child (no excludes in either model).

**Effective robot-floor contact** (MuJoCo mixes geom parameters per contact: solref/solimp
weighted by solmix -> mean, friction and condim -> max, margin -> max, priority wins):

| contact | ros2 | mjlab Pads3 |
|---|---|---|
| body - floor | solref (0.01025, 1), solimp (0.9, 0.95, 0.001), condim 6, mu 1 | solref (0.0125, 1), solimp (0.9, 0.95, 0.001), condim 3, mu 1 |
| foot - floor | solref (0.0105, 1), solimp (0.915, 0.96, 0.001), condim 6, mu 1, margin 1.5 mm | foot wins (priority 1): solref 0.0005 -> clamped to 0.01, solimp (0.9, 0.95, 0.023), condim 3, mu 0.6 (DR) |
| robot - robot | solref 0.0005 -> clamped to 0.004 (2 dt) | 0.005 -> clamped to 0.01 |

So the ros2 "0.0005" is not the floor stiffness: averaged with the floor's default 0.02 it
becomes 0.01025, which is above the 2-dt clamp at both 0.002 and 0.005. Copying the ros2
solref into the dt-0.005 env changes body-floor contacts very little (0.0125 -> 0.01025); it
only matters for self-collisions (clamped to 0.01 at dt 0.005) and feet.

### Actuation

| | ros2 | mjlab Pads3 | mjlab Ros2Phys |
|---|---|---|---|
| joint armature Q90 / Q25 | 0.045325 / 0.039175 | 0.0453 / 0.0067 | ros2 |
| joint damping / frictionloss | 0.6 / 0.8 | 0.6 / 0 | ros2 |
| PD gains kp / kd | 178.8 / 11.4 (Q90), 26.5 / 1.7, ankles 26.5 / 0.5 | 178.84 / 11.39, 26.45 / 1.68, ankles 0.5 | ros2 |
| PD evaluation | sim callback every 2 ms (explicit, Euler) | position actuator, kv implicit (implicitfast) | position actuator, Euler (explicit kv) = ros2 |
| torque limit | motor ctrlrange 164 / 61 every step; controller clips q_des at its 100 Hz tick so that the PD torque at that instant is <= 131.2 / 36.4 (ApplyTorqueLimits) | forcerange 131.2 / 36.4 (Q25 curriculum 0.7 x 52) every substep | forcerange 164 / 61 + `Ros2TorqueClipJointPositionAction` (clip every 5 substeps) |
| action scale | 0.1832 / 0.3437 (yaml) | 0.25 x effort / kp = 0.1834 / 0.344 | same as Pads3 |

## 2. What `ros2_physics=True` changes

- `fall/config/pm1/env_cfgs.py`: `_apply_ros2_physics_sim` (dt 0.002, decimation 10,
  Euler, Newton 100/50, tol 1e-10, ccd 35, nconmax 40, njmax 500), applied before the sensors
  are built so `peak_force_substeps` = 10; robot `PM_ROS2_PHYS_ROBOT_CFG`; action term
  `Ros2TorqueClipJointPositionActionCfg`; `q25_effort_limit` curriculum with `ros2_clip=True`
  (the stage effort sets the clip torque, the actuator force range stays 61 N m, the action
  scale sync is unchanged); scene `spec_fn` += `ros2_floor_spec_fn` (floor conaffinity 15 so
  the base/hip groups touch it, ros2 floor params).
- `asset_zoo/robots/engineai_pm01/pm01_8.py`: `get_spec_ros2_phys` removes every mjlab
  collision geom and adds exactly the ros2 ones (`xmls/pm01_ros2phys.xml` declares the four
  ros2 STLs that differ from mjlab's, copied to `xmls/assets/` and `xmls/assets/robot/`);
  `PM_ROS2_ARTICULATION` (ros2 kp/kd, 164/61 N m, armature, frictionloss 0.8). Check:
  `scripts_eval/ros2phys_compare_models.py --cfg PM_ROS2_PHYS_ROBOT_CFG`: 27/27 collision
  geoms identical to the ros2 model after compilation (type, size, pos, quat, rbound, aabb,
  hull vertices, contype/conaffinity, condim, friction, solref, solimp, margin, gap, solmix,
  priority); bodies, inertias, joint ranges/armature/damping/frictionloss identical.
- Pads: a convex hull cannot be split like the Pads3 primitives, so the pad geoms are the
  whole ros2 protector links (pm_v2.yaml `protected_links`): leg pads = hip pitch / roll / yaw
  + knee meshes, arm pads = shoulder yaw + elbow pitch meshes (`PM_ROS2_LEG_PAD_GEOMS`,
  `PM_ROS2_ARM_PAD_GEOMS`); the `pad_contact_force` sensor and the lower-then-upper /
  early-upper-contact rewards use them.
- Time-based quantities: rewards use `step_dt` (0.02, unchanged), push pulses and cooldowns are
  in env steps, walk-push residual pushes convert seconds with `step_dt`, contact air time uses
  `data.time`; the only substep-count dependency (`peak_force_substeps`) follows
  `cfg.decimation`. Nothing else assumes 4 substeps or dt 0.005.
- Not modelled: ros2 topic latency between the joint-state message and the command; MuJoCo
  3.2.3 vs 3.3.7 differences (libccd vs native CCD for mesh-mesh self-collisions; plane-mesh
  is unaffected); IMU/joint noise. Foot-friction DR (abs 0.3-1.2 on the feet) is kept, but with
  ros2 contact mixing (max) it only acts above the floor's 1.0.

## 3. Validation against the ros2 physics

`scripts_eval/ros2phys_validate.py` (driver `scripts_eval/ros2phys/validate.sh`), 256 runs of
2 s, ft12pads3 (`model_93000.pt`):

1. **record**: ft12pads3 closed loop in Ros2Phys from the training reset distribution (50 %
   ros2 takeover rows: slip / trip / walk-push / policy-switch states, 50 % stable states +
   push pulses), no DR, no obs noise, no terminations. Saved: initial qpos/qvel, policy obs at
   t=0, raw actions, external wrenches per step.
2. **(b) CPU ros2**: CPU MuJoCo (python 3.3.7) on the ros2 XML (+ solref_6mm) with the ros2
   options; ros2 controller emulated exactly (PD every 2 ms clamped to 164/61, q_des clip to
   131.2/36.4 at 100 Hz, velocity target 0). Same initial state and wrenches; **open loop** (the
   recorded actions) and **closed loop** (ft12pads3 on CPU; obs history from the recorded t=0
   obs, gyro / gravity taken from the state before the last substep, as MuJoCo sensors and the
   ros2 IMU message both are).
3. **(a) Ros2Phys** and **(c) Pads3** (current training env) on GPU: state overwritten with the
   recorded one, then open loop or closed loop (same obs construction).

Metrics per run (max over the run and over every physics substep), per link group:
*net* = |sum of the body's floor-contact forces|; *maxc* = largest single contact |f| (the
training sensor `reduce="maxforce"`); *ros2* = largest single-contact normal force on CPU
(analyze_vulnerable.py). Agreement = Pearson r over runs where either side > 50 N and median
ratio X/ref over runs where both are > 50 N. Noise floor: CPU open vs CPU closed loop.

**Trajectories** (vs CPU open loop; vs CPU closed loop in brackets):

| | base z RMSE | base z at 2 s | base xy at 2 s (median) | joints RMSE | joints RMSE first 0.4 s |
|---|---|---|---|---|---|
| (a) Ros2Phys open | 2.5 cm (1.9) | 1.1 cm (0.6) | 2.5 cm | 0.044 rad (0.065) | 0.011 (0.010) |
| (a) Ros2Phys closed | 2.5 cm (1.9) | 1.2 cm (0.6) | 2.5 cm | 0.044 (0.065) | 0.011 (0.010) |
| (c) Pads3 open | 4.2 cm (3.9) | 1.9 cm (1.4) | 7.5 cm | 0.086 (0.099) | 0.039 (0.038) |
| (c) Pads3 closed | 4.4 cm (4.2) | 1.9 cm (1.6) | 6.5 cm | 0.134 (0.142) | 0.048 (0.047) |
| noise floor: CPU closed vs open | 2.1 cm | 0.8 cm | 1.8 cm | 0.071 | 0.011 |

Ros2Phys follows the ros2 fall trajectories to within the reference's own open/closed-loop
spread; Pads3 deviates 2-4x more (0.4 s joint error 4x).

**Peak contact forces, closed loop vs CPU open loop** (r / median ratio):

| link group | (a) net vs CPU net | (a) maxc vs ros2 metric | (c) net vs CPU net | (c) maxc (training metric) vs ros2 metric |
|---|---|---|---|---|
| head (n=3) | 1.00 / 0.99 | 0.98 / 0.53 | 1.00 / 0.92 | 1.00 / 0.40 |
| torso (n=11) | 0.42 / 1.15 | 0.22 / 0.57 | 0.41 / 1.34 | 0.22 / 0.75 |
| hand (n=10) | 0.99 / 1.16 | 0.99 / 1.19 | 0.97 / 0.75 | 0.98 / 0.86 |
| shoulder yaw (upper-arm pad) | 0.84 / 0.95 | 0.48 / 0.49 | 0.88 / 0.71 | 0.79 / 0.75 |
| hip pitch | 0.73 / 1.05 | 0.50 / 0.60 | 0.84 / 0.80 | 0.83 / 0.91 |
| knee | 0.81 / 1.70 | 0.73 / 1.23 | 0.75 / 1.35 | 0.73 / 1.50 |
| elbow pitch | 0.53 / 2.37 | 0.35 / 1.83 | 0.36 / 1.08 | 0.35 / 1.28 |
| noise floor (CPU closed vs open) | head 1.00/0.97, hand 0.99/1.03, shoulder 0.95/0.99, hip 0.88/1.00, knee 0.96/1.01, elbow 0.76/1.00 | | | |

Open-loop numbers are the same within +-0.1 (json: `report_vs_b_cpu_open.json`,
`report_vs_b_cpu_closed.json`). Runs >= 400 N in 256 runs (head / torso / hand), closed loop:
CPU ros2 2 / 2 / 5, Ros2Phys 2 / 2 / 3, Pads3 2 / 2 / 2; open loop (same actions): CPU 3 / 11 /
8, Ros2Phys 2 / 2 / 4, Pads3 7 / 36 / 14. ft12pads3 rarely hits the acceptance links from these
states, so these counts are small; the per-link force agreement above is the informative part.

Findings:

- **Plane-mesh contact count.** mujoco_warp generates up to 4 contacts per plane-mesh pair
  (all hull vertices within 1 mm of the deepest one, `collision_primitive.plane_convex`); CPU
  MuJoCo generates ~1 (`scripts_eval/ros2phys_mesh_plane_check.py`: 1.0-1.3 vs 3.4-4.0 per
  mesh, identical deepest distance). In an isolated 3 m/s drop of each ros2 mesh
  (`ros2phys_drop_test.py`) the **net** peak force agrees (warp/CPU 1.01-1.03 for head, torso,
  shoulder yaw, elbow, knee, hip, base) while the **largest single contact** is 0.52-0.75 of
  CPU. ros2 measures the largest single contact on CPU, which there is the net force. Hence the
  Ros2Phys contact sensors (`body_contact_force`, `pad_contact_force`) use
  `reduce="netforce"`: the training force metric then matches the ros2 metric on the
  acceptance links (head 0.99, hand 1.16, shoulder 0.95, hip 1.05 vs CPU net; vs the ros2
  normal-only metric add ~1.2x for the friction part). The current Pads3 env has the same
  issue on its mesh links (head 0.40 of ros2).
- **Elbow-pitch pad** is the exception: from identical states (`ros2phys_engine_diff.py`, 15
  impacts) warp's elbow net force is 1.44x CPU (knee 1.01, shoulder yaw 1.01 from identical
  states), and 2.4x over whole runs. The forearm lands along its length, where 4 warp contacts
  vs 1 CPU contact on the hull changes the dynamics (not only the metric). Over whole runs the
  knee also reads 1.6x (trajectory-level). Both are pad links, not acceptance links.
- Trajectory agreement and the hand (sphere) forces show the rest of the model (actuation,
  clip, joint friction/armature, dt, solver) is reproduced; the remaining force differences
  are engine-level (contact generation, float32).

## 4. Stability (`scripts_eval/ros2phys_stability.py`, driver `ros2phys/stability.sh`)

256 envs, full Ros2Phys task (DR, pushes, data resets, terminations on):

| run | steps | episodes | NaN | invalid_physics | forbidden | max |f| | contacts / world (avg at peak) | max nefc / world |
|---|---|---|---|---|---|---|---|---|
| Ros2Phys, ft12pads3 | 2500 | 2592 | 0 | 17 (0.7 %) | 142 | 19.0 kN | 7.6 | 264 |
| Ros2Phys, zero actions | 2500 | 14423 | 0 | 47 (0.3 %) | 14387 | 19.2 kN | 2.3 | 244 |
| Ros2Phys, random actions (N(0,1)) | 2500 | 16639 | 0 | 1367 (8 %) | 16326 | 19.8 kN | 1.9 | 224 |
| Pads3 (current), ft12pads3 | 2500 | 2758 | 0 | 236 (8.6 %) | 160 | 19.8 kN | 5.7 | 52 |
| ros2 contact model at dt 0.005, Euler, Newton 100 | 1500 | 1588 | 0 | 93 (5.9 %) | 93 | 19.3 kN | 7.7 | 254 |
| ros2 contact model at dt 0.005, implicitfast, Newton 6/12 (mjlab solver) | 1500 | 1762 | 0 | 341 (19 %) | 114 | 19.5 kN | 7.8 | 226 |
| same, random actions | 1500 | 9062 | 0 | 1450 (16 %) | 8406 | 20.0 kN | 1.7 | 214 |

(The first three rows ran with the per-contact sensor, the last ones with the net-force sensor;
invalid_physics = body speed > 20 m/s, joint speed > 100 rad/s or sensor force > 20 kN.)
No NaN anywhere. With the ft12pads3 policy, Ros2Phys has 12x fewer invalid-physics
terminations than the current Pads3 env. The "crash" seen when the ros2 contact model was
put into the dt 0.005 env is not NaN but these exploding contacts (19 % invalid_physics with
the training solver budget of 6 Newton iterations, 6 % even with 100 iterations): stiff mesh
self-contacts (solref 0.0005 clamped to 2 dt = 0.01) and condim-6 multi-contact meshes need
the smaller step. mujoco_warp clamps solref exactly like MuJoCo (`timeconst >= 2 dt` unless
refsafe is disabled, constraint.py), so the clamp itself does not differ between engines.
Buffers: these runs used nconmax 80 / njmax 1200; <= 8 contacts and <= 276 constraint rows per
world were observed, so the task now uses nconmax 40 / njmax 500 (35 % less GPU memory).

With the final settings (net-force sensors, nconmax 40 / njmax 500, invalid-physics force
guard raised to 50 kN because net impacts of the pads legitimately exceed 20 kN, max seen 27.7
kN): ft12pads3, 256 envs, 1000 steps: 1027 episodes, 0 NaN, 0 invalid_physics, 49 forbidden,
978 time-outs. (With the 20 kN guard and the net sensor, 7 % of episodes ended invalid.)

## 5. Speed (`ros2phys/speed.sh`; RTX 5090 shared with two trainings at 95-100 % util, so
absolute numbers are pessimistic and noisy)

| env | envs | env steps/s | vec steps/s | process GPU memory |
|---|---|---|---|---|
| Pads3 | 256 | 4.5 k | 17.7 | 1.5 GB |
| Ros2Phys (njmax 1200) | 256 | 2.8 k | 11.0 | 1.4 GB |
| Pads3 | 1024 | 11.0 k | 10.7 | 3.9 GB |
| Ros2Phys (njmax 1200) | 1024 | 7.9 k | 7.7 | 3.4 GB |
| Ros2Phys (final, njmax 500) | 1024 | 8.3 k | 8.1 | 2.2 GB |
| Ros2Phys (final) | 2048 | 12.1 k | 5.9 | 3.8 GB |
| Ros2Phys, Newton 20/20 instead of 100/50 | 1024 | 7.2 k | 7.1 | 2.2 GB |

- At equal env count Ros2Phys runs at 0.6-0.75x of Pads3 here (2.5x the substeps, mesh
  contacts and 100 Newton iterations; the iteration count barely matters because the solver
  exits early once converged, so there is nothing to gain from fewer iterations).
- Memory: ~1.5 GB per 1024 envs above a ~0.7 GB base -> **3072 envs ~5.3 GB, 4096 envs
  ~6.8 GB** (Pads3 at 4096 is ~13 GB because of its njmax 1600).
- PPO iteration (AMP runner, 30 env steps per iteration; learning ~0.07 s): the ft12pads3
  training (Pads3, 4096 envs) logged 1.43 s collection per iteration = 86 k steps/s. Scaling by
  the measured Ros2Phys/Pads3 throughput ratio at saturation (0.6-0.75, and lower once the GPU is
  compute bound, ~0.4-0.5 expected from the 2.5x substeps): **4096 envs ~3-4 s / iteration,
  3072 envs ~2.5-3 s / iteration** on an unshared GPU, i.e. 2-3x the Pads3 training time per
  iteration. On the currently shared GPU the 2048-env rate (12 k steps/s) gives ~10 s /
  iteration at 4096 envs.
- A 1024-env collection (evaluation) runs at ~8 k env steps/s = ~160 s for 1024 x 5 s
  episodes on the shared GPU (Pads3: ~11 k, ~115 s).

## 6. Open issues

- Plane-mesh contact generation differs between engines (warp up to 4 contacts within 1 mm,
  CPU ~1). Net forces agree, per-contact forces and the elbow-pad (and, over whole runs, knee)
  dynamics do not: elbow net force 1.4x from identical states, 2.4x per run. Only fixable in
  mujoco_warp (e.g. a 1-contact plane-convex mode) or by giving the elbow a primitive.
- ros2 runs MuJoCo 3.2.3 (libccd for mesh-mesh self-collisions); the CPU reference here is
  3.3.7 (native CCD); plane-mesh/plane-primitive contacts do not use CCD.
- Not modelled: ros2 topic latency between joint state and command, IMU noise; the foot
  friction DR stays (it only acts above the floor's friction 1 because frictions mix by max).
- ft12pads3 hits head / torso / hands in only 2-5 of 256 runs from these states, so the
  acceptance-link agreement rests on few impacts (head/hand r ~0.99, torso r 0.42 on 11 runs).
- Training from Ros2Phys was not run (only stability / short rollouts, as instructed).

