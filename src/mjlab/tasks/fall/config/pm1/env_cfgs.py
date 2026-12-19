"""PM1 flat fall environment configurations."""

from pathlib import Path

from mjlab.asset_zoo.robots import (
  PM_ACTION_SCALE,
  PM_PROTECTIVE_FINETUNE_ROBOT_CFG,
  PM_ROBOT_CFG,
)
from mjlab.asset_zoo.robots.engineai_pm01.pm01_8 import (
  EFFORT_LIMIT_Q25,
  PM_PROTECTIVE_BODY_NAMES,
  PM_Q25_ACTUATOR_INDICES,
  PM_ROS2_GEOM_ROBOT_CFG,
  PM_PAD_ROBOT_CFG,
  PM_PAD_ARM_ROBOT_CFG,
  PM_LEG_PAD_GEOMS,
  PM_ARM_PAD_GEOMS,
  PM_ROS2_ARM_PAD_GEOMS,
  PM_ROS2_LEG_PAD_GEOMS,
  PM_ROS2_PHYS_ROBOT_CFG,
  ROS2_CLIP_TORQUE_Q90,
  ROS2_KD_ANKLE,
  ROS2_KD_Q25,
  ROS2_KD_Q90,
  ROS2_KP_Q25,
  ROS2_KP_Q90,
  ros2_floor_spec_fn,
)
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers.manager_term_config import (
  CurriculumTermCfg,
  EventTermCfg,
  RewardTermCfg,
)
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.tasks.fall import mdp
from mjlab.tasks.fall.fall_env_cfg import make_fall_env_cfg


def _last_stage_at_start(stage: dict) -> dict:
  """Return a shallow copy of a curriculum stage active from step 0."""
  return {**stage, "step": 0}


def freeze_curriculum_to_final_stage(cfg: ManagerBasedRlEnvCfg) -> None:
  """Keep each enabled curriculum term at its final base-training stage.

  Useful when resuming late-stage training: ``common_step_counter`` resets to 0
  in a new process, which would otherwise rewind staged curricula.
  """
  if cfg.curriculum is None:
    return

  stage_param_names = {
    "task_reward_weight": "stages",
    "reset_force_pulse": "pulse_stages",
    "q25_effort_limit": "effort_stages",
  }
  for term_name, param_name in stage_param_names.items():
    term = cfg.curriculum.get(term_name)
    if term is None:
      continue
    stages = term.params.get(param_name)
    if not stages:
      continue
    term.params[param_name] = [_last_stage_at_start(stages[-1])]


def _pm1_fall_reset_motion_csv_paths(
  use_data_reset_obs_history: bool,
) -> tuple[str, ...]:
  """Paths to reset CSV files, selecting all data or obs-history-only data.

  Rows from all files are concatenated into one reset pool (see fall ``mdp.events``).
  """
  # env_cfgs.py -> pm1 -> config -> fall -> tasks -> mjlab -> src -> repo root
  repo_root = Path(__file__).resolve().parents[6]
  data_dir_names = (
    ("fall_with_obs_history",)
    if use_data_reset_obs_history
    else ("fall_with_obs_history", "fall_without_obs_history")
  )
  paths: list[str] = []
  for data_dir_name in data_dir_names:
    data_dir = repo_root / "data" / data_dir_name
    if not data_dir.is_dir():
      continue
    paths.extend(str(p) for p in sorted(data_dir.glob("*.csv")))
  return tuple(paths)


def _pm1_stable_reset_state_paths() -> tuple[str, ...]:
  """Return the verified PM1 complete-state reset recordings."""
  repo_root = Path(__file__).resolve().parents[6]
  data_dir = repo_root / "data" / "robot_state"
  filenames = (
    "back_walk.npy",
    "dance.npy",
    "forward_walk.npy",
    "left_walk.npy",
    "right_walk.npy",
  )
  return tuple(str(data_dir / filename) for filename in filenames)


def pm1_flat_falling_env_cfg(
  has_state_estimation: bool = True,
  play: bool = False,
  use_data_reset: bool = False,
  use_data_reset_obs_history: bool = False,
  protective_finetune: bool = False,
  freeze_curriculum: bool = False,
  contact_peak_finetune: bool = False,
  contact_peak_elbow_end_term_force: float = 500.0,
  scenario_finetune: bool = False,
  scenario_version: int = 1,
  scratch_version: int = 0,
  scratch_final_stage: bool = False,
  constrained_version: int = 0,
  constrained_scenario: int = 0,
  protector_pads: int = 0,
  amp_motion_set: int = 0,
  ros2_physics: bool = False,
  early_upper_no_pads: bool = False,
  drop_body_envelope: bool = False,
  torso_termination_force: float | None = None,
  torso_penalty_force: float | None = None,
  pads_hardware_only: bool = False,
  episode_length_s: float | None = None,
) -> ManagerBasedRlEnvCfg:
  """Create PM1 flat terrain fall (joint-state tracking) configuration.

  has_state_estimation: Kept for API compatibility with tracking; fall policy
    does not use base_lin_vel or motion anchor, so this has no effect.
  freeze_curriculum: If True, keep curriculum terms at their final stages from
    step 0 (no protective-finetune reward / robot changes).
  contact_peak_finetune: Finetune for sim2sim impact robustness:
    - contact force = peak over the physics substeps of each env step (the default
      snapshot at the last substep misses ~half of the >=400N impacts);
    - tighter forbidden-body force thresholds (target: < 400 N);
    - data reset from recorded walking->fall policy-switch states (with obs history),
      matching how the deployed controller hands over to the fall policy;
    - curriculum frozen at its final stage.
  scenario_finetune: On top of contact_peak_finetune, oversample ros2 takeover
    states by scenario (reset CSV file names ``*slip*`` / ``*trip*`` / ``*walkpush*``).
    Slip episodes get low ground/foot friction (ros2: 0.1, no push); trip episodes
    get the ros2 S4 step (0.15 m high) placed where it was in ros2.
  scenario_version: 1 = ft4 (slip lowers ground + foot friction only; slip/trip/walk-push
    shares 0.25/0.25/0.2). 2 = ft5: slip lowers the friction of the ground and of every
    robot geom, as the ros2 slip scenario does (hands/torso slide too), and shares
    0.3/0.3/0.15.
    3 = ft6: v2 + walk-push replay of the rest of the ros2 push (reset CSVs from
    ``data/fall_with_obs_history_v3``: walk-push rows carry ``direction`` and
    ``push_residual_s``; 200 N on LINK_TORSO_YAW for that long, as in ros2 where the
    0.4 s push is usually still acting at the AMP takeover); shares 0.3/0.3/0.25.
  scratch_version: >0 = train from scratch (not a finetune) with everything the
    ft1..ft15 finetunes established, but with the discriminator training throughout:
    substep-peak contact force, ros2 takeover resets by scenario (v4 data, Scenario-11
    mix), slip friction / trip steps, force thresholds tightened by curriculum, and an
    orientation-independent ``limb_spread`` posture guard (no xy envelope box) with
    thresholds just above the AMP reference maxima.
  scratch_final_stage: with scratch_version, pin every curriculum to its last stage
    from step 0 (resuming resets ``common_step_counter``), for continuing a scratch run.
  constrained_scenario: >0 (needs scenario_finetune, scratch_version=0) = constrained AMP
    on the ft12 (Scenario-8) environment with the ros2 mesh collision geometry: the
    hand-tuned forbidden-force / feet_spread / body_envelope penalties are replaced by
    Lagrangian constraints with margins below the 400 N acceptance line.
  constrained_version: >0 (needs scratch_version + scratch_final_stage) = constrained
    AMP: the hand-tuned forbidden-force penalty / termination penalty / limb_spread
    weight are replaced by ``LagrangianConstraintCost`` (per-constraint multipliers
    updated online from episode violation rates); termination thresholds stay at the
    final scratch values (as in ft12).
  ros2_physics: simulate like the engineai ros2 acceptance sim (CPU MuJoCo, pm_v2_mesh.xml):
    timestep 0.002 s x decimation 10 (policy still 50 Hz), Euler, 100 Newton iterations,
    ros2 mesh collision geometry + contact params + floor, ros2 joint armature /
    frictionloss / PD gains / motor limits and the controller's 100 Hz q_des torque clip.
    Pads (``protector_pads``) become the whole ros2 protector links. See
    docs/fall_ros2_physics.md.
  """
  if scratch_version > 0 and (contact_peak_finetune or scenario_finetune or protective_finetune):
    raise ValueError("scratch_version is a standalone config, not a finetune option")
  if scratch_version > 0:
    use_data_reset = True
    use_data_reset_obs_history = True
  if contact_peak_finetune:
    use_data_reset = True
    use_data_reset_obs_history = True
    freeze_curriculum = True
  del (
    has_state_estimation
  )  # Unused for fall; policy has no motion anchor / base_lin_vel
  cfg = make_fall_env_cfg()
  if ros2_physics:
    # Before the sensors below: peak_force_substeps follows cfg.decimation.
    _apply_ros2_physics_sim(cfg)
  leg_pad_geoms = PM_ROS2_LEG_PAD_GEOMS if ros2_physics else PM_LEG_PAD_GEOMS
  arm_pad_geoms = PM_ROS2_ARM_PAD_GEOMS if ros2_physics else PM_ARM_PAD_GEOMS

  cfg.scene.entities = {
    "robot": PM_ROS2_PHYS_ROBOT_CFG if ros2_physics
    else PM_PROTECTIVE_FINETUNE_ROBOT_CFG if protective_finetune
    else PM_PAD_ARM_ROBOT_CFG if protector_pads >= 2
    else PM_PAD_ROBOT_CFG if protector_pads else PM_ROBOT_CFG
  }

  # Self-collision detection for PM1
  self_collision_cfg = ContactSensorCfg(
    name="self_collision",
    primary=ContactMatch(mode="subtree", pattern="LINK_BASE", entity="robot"),
    secondary=ContactMatch(mode="subtree", pattern="LINK_BASE", entity="robot"),
    fields=("found",),
    reduce="none",
    num_slots=1,
  )

  body_contact_force_cfg = ContactSensorCfg(
    name="body_contact_force",
    primary=ContactMatch(
      mode="body",
      pattern=r"^LINK_.*$",
      entity="robot",
      exclude=(
        "LINK_ANKLE_PITCH_L",
        "LINK_ANKLE_PITCH_R",
        "LINK_ANKLE_ROLL_L",
        "LINK_ANKLE_ROLL_R",
      ),
    ),
    secondary=ContactMatch(mode="body", pattern="terrain"),
    fields=("force", "found"),
    # ros2_physics: per-body net force. mujoco_warp makes up to 4 contacts per plane-mesh
    # pair where CPU MuJoCo (the ros2 sim) makes ~1, so the largest single contact reads
    # ~half of the ros2 per-contact force on mesh links; the net force matches it
    # (docs/fall_ros2_physics.md).
    reduce="netforce" if ros2_physics else "maxforce",
    num_slots=1,
    track_air_time=True,
  )

  if contact_peak_finetune or scratch_version > 0:
    body_contact_force_cfg.peak_force_substeps = cfg.decimation

  cfg.scene.sensors = (
    self_collision_cfg,
    body_contact_force_cfg,
  )
  if protector_pads:
    # Geom-level ground contacts so the contact-order reward sees the pads, not whole
    # links (a pad is only part of the hip_yaw / knee1 links).
    pad_contact_cfg = ContactSensorCfg(
      name="pad_contact_force",
      primary=ContactMatch(
        mode="geom", pattern=leg_pad_geoms + arm_pad_geoms, entity="robot"
      ),
      secondary=ContactMatch(mode="body", pattern="terrain"),
      fields=("force", "found"),
      reduce="netforce" if ros2_physics else "maxforce",
      num_slots=1,
      track_air_time=True,
    )
    if contact_peak_finetune or scratch_version > 0:
      pad_contact_cfg.peak_force_substeps = cfg.decimation
    cfg.scene.sensors = cfg.scene.sensors + (pad_contact_cfg,)
  if protector_pads and not pads_hardware_only:
    # (pads_hardware_only, 12-20: keep the stage-1 rewards, pads change only the robot model)
    ltu = cfg.rewards["lower_then_upper_contact"].func
    ltu.sensor_name = "pad_contact_force"
    ltu.lower_body_names = leg_pad_geoms
    ltu.upper_body_names = arm_pad_geoms
    if protector_pads >= 3:
      # Keep the old early-contact penalty for torso / hands / shoulder roll (they were in
      # the upper list before): touching the ground before the leg pads (or < 0.15 s
      # after) is penalized; their later contact is NOT rewarded (user, 2026-11-27).
      cfg.rewards["early_upper_contact"] = RewardTermCfg(
        func=mdp.EarlyUpperContactPenalty(
          pad_sensor_name="pad_contact_force",
          body_sensor_name="body_contact_force",
          lower_pad_names=leg_pad_geoms,
          early_body_names=(
            "LINK_TORSO_YAW", "LINK_ELBOW_END_L", "LINK_ELBOW_END_R",
            "LINK_SHOULDER_ROLL_L", "LINK_SHOULDER_ROLL_R",
          ),
        ),
        weight=0.10,
      )

  if early_upper_no_pads and not protector_pads:
    # Without pads, the 2026-11-27 upper-list change (torso / hands / shoulder roll / elbow
    # yaw dropped from lower_then_upper_contact) also dropped their early-contact penalty,
    # which ft12 trained with. Restore it as penalty only (never rewarded), on the link
    # sensor, same weight / params as the old term and as Pads3 (2026-12-13).
    ltu = cfg.rewards["lower_then_upper_contact"].func
    cfg.rewards["early_upper_contact"] = RewardTermCfg(
      func=mdp.EarlyUpperContactPenalty(
        pad_sensor_name="body_contact_force",
        body_sensor_name="body_contact_force",
        lower_pad_names=tuple(ltu.lower_body_names),
        early_body_names=(
          "LINK_TORSO_YAW", "LINK_ELBOW_END_L", "LINK_ELBOW_END_R",
          "LINK_SHOULDER_ROLL_L", "LINK_SHOULDER_ROLL_R",
          "LINK_ELBOW_YAW_L", "LINK_ELBOW_YAW_R",
        ),
        min_delay_s=ltu.min_delay_s,
        min_lower_contact_force=ltu.min_lower_contact_force,
        early_penalty=ltu.early_upper_penalty,
        early_force_scale=ltu.early_upper_force_scale,
        max_force=ltu.max_upper_force,
      ),
      weight=cfg.rewards["lower_then_upper_contact"].weight,
    )

  if ros2_physics:
    cfg.actions["joint_pos"] = _ros2_joint_pos_action(cfg.actions["joint_pos"])
  joint_pos_action = cfg.actions["joint_pos"]
  assert isinstance(joint_pos_action, JointPositionActionCfg)
  joint_pos_action.scale = PM_ACTION_SCALE

  cfg.events["foot_friction"].params[
    "asset_cfg"
  ].geom_names = r"^collision_(left|right)_foot(_toe)?$"
  cfg.events["base_com"].params["asset_cfg"].body_names = ("LINK_TORSO_YAW",)
  cfg.events["push_force_pulse"].params["asset_cfg"] = SceneEntityCfg(
    "robot",
    body_names=("LINK_TORSO_YAW",),
  )
  forbidden_body_names = (
    "LINK_HEAD_YAW",
    "LINK_TORSO_YAW",
    "LINK_ELBOW_END_L",
    "LINK_ELBOW_END_R",
  )
  forbidden_termination_force_thresholds = {
    "LINK_HEAD_YAW": 600.0,
    "LINK_TORSO_YAW": 800.0,
    "LINK_ELBOW_END_L": 700.0,
    "LINK_ELBOW_END_R": 700.0,
    "LINK_SHOULDER_ROLL_L": 800.0,
    "LINK_SHOULDER_ROLL_R": 800.0,
  }
  forbidden_reward_force_thresholds = {
    "LINK_HEAD_YAW": 200.0,
    "LINK_TORSO_YAW": 500.0,
    "LINK_ELBOW_END_L": 200.0,
    "LINK_ELBOW_END_R": 200.0,
  }
  if contact_peak_finetune:
    forbidden_termination_force_thresholds.update({
      "LINK_HEAD_YAW": 400.0,
      "LINK_TORSO_YAW": 600.0,
      "LINK_ELBOW_END_L": contact_peak_elbow_end_term_force,
      "LINK_ELBOW_END_R": contact_peak_elbow_end_term_force,
    })
    forbidden_reward_force_thresholds["LINK_TORSO_YAW"] = 300.0
  contact_reward_force_scales = {
    **forbidden_reward_force_thresholds,
    "LINK_SHOULDER_ROLL_L": 500.0,
    "LINK_SHOULDER_ROLL_R": 500.0,
  }
  cfg.terminations["forbidden_body_contact_force"].params["body_names"] = (
    forbidden_body_names
  )
  cfg.terminations["forbidden_body_contact_force"].params["body_force_thresholds"] = (
    forbidden_termination_force_thresholds
  )
  forbidden_force_reward = cfg.rewards.get("forbidden_contact_force_penalty")
  if forbidden_force_reward is not None:
    # Penalize excessive force before it reaches the fixed termination threshold.
    forbidden_force_reward.func.body_force_thresholds = (
      forbidden_reward_force_thresholds
    )
  reduce_force_reward = cfg.rewards.get("reduce_contact_force")
  if reduce_force_reward is not None:
    reduce_force_reward.func.body_force_scales = contact_reward_force_scales
  if freeze_curriculum or protective_finetune:
    freeze_curriculum_to_final_stage(cfg)
  if protective_finetune:
    cfg.rewards["protective_contact"] = RewardTermCfg(
      func=mdp.ProtectiveContactReward(
        sensor_name="body_contact_force",
        protected_body_names=PM_PROTECTIVE_BODY_NAMES,
        force_scale=250.0,
        first_contact_bonus=1.0,
        protected_force_bonus=1.0,
        unprotected_force_penalty=0.35,
      ),
      weight=0.15,
    )
    if cfg.curriculum is not None:
      cfg.curriculum["q25_effort_limit"] = CurriculumTermCfg(
        func=mdp.q25_effort_limit_curriculum,
        params={
          "asset_cfg": SceneEntityCfg("robot"),
          "actuator_indices": PM_Q25_ACTUATOR_INDICES,
          "effort_stages": [
            {"step": 0, "effort_limit": float(EFFORT_LIMIT_Q25) * 0.5},
          ],
        },
      )

  # PM1 LINK_BASE 在 MJCF 中 pos="0 0 0.82"，站立时 base 相对地面约 0.82 m
  # if "base_height" in cfg.rewards:
  #   cfg.rewards["base_height"].params["nominal_height"] = 0.82

  cfg.viewer.body_name = "LINK_TORSO_YAW"
  cfg.events["reset_base"].params["stable_state_files"] = (
    _pm1_stable_reset_state_paths()
  )
  cfg.events["reset_base"].params["motion_files"] = (
    _pm1_fall_reset_motion_csv_paths(use_data_reset_obs_history)
    if use_data_reset
    else ()
  )
  cfg.events["reset_base"].params["data_probability"] = (
    (0.3 if contact_peak_finetune else 0.15) if use_data_reset else 0.0
  )
  cfg.events["reset_base"].params["use_data_reset_obs_history"] = (
    use_data_reset_obs_history
  )
  if scenario_finetune:
    if not contact_peak_finetune:
      raise ValueError("scenario_finetune requires contact_peak_finetune=True")
    cfg.events["reset_base"].params["data_probability"] = 0.5
    # Share of data resets drawn from each category; the rest are uniform over
    # the whole pool. All episodes: slip 12.5%, trip 12.5%, walk-push 10%.
    v2 = scenario_version >= 2
    v3 = scenario_version >= 3
    cfg.events["reset_base"].params["data_category_probabilities"] = (
      # v6 (ft10): ft8 failed mostly on backward trips (19/50) and walk-push (11/389),
      # slip was clean (0/315).
      # v9 (ft13): ft11 S2 failures 12/12 are forward_right/forward_left pushes.
      # v10 (ft14): ft12 ros2 trip vx-1 regressed to 10/50 (torso back flops) while
      # mjlab showed 9.5%; more trip takeover states (v4 dir) and trip_back 0.25.
      # v11 (ft15): ft13 (walkpush_fwd 0.2) regressed on standing forward_right pushes
      # (9/~28 ros2 S1 runs >=400N, ft12 had 0); halve it.
      {"slip": 0.15, "trip": 0.15, "trip_back": 0.25, "walkpush": 0.15, "walkpush_fwd": 0.1}
      if scenario_version >= 11
      else {"slip": 0.15, "trip": 0.15, "trip_back": 0.25, "walkpush": 0.1, "walkpush_fwd": 0.2}
      if scenario_version >= 10
      else {"slip": 0.15, "trip": 0.15, "trip_back": 0.15, "walkpush": 0.15, "walkpush_fwd": 0.2}
      if scenario_version >= 9
      else {"slip": 0.15, "trip": 0.15, "trip_back": 0.2, "walkpush": 0.3}
      if scenario_version >= 6
      else {"slip": 0.3, "trip": 0.3, "walkpush": 0.25}
      if v3
      else {"slip": 0.3, "trip": 0.3, "walkpush": 0.15}
      if v2
      else {"slip": 0.25, "trip": 0.25, "walkpush": 0.2}
    )
    if v3:
      # v4 = v3 + trip takeover states from the ft5/ft8/ft11/ft12 ros2 rounds (800 rows).
      v3_dir = Path(__file__).resolve().parents[6] / "data" / (
        "fall_with_obs_history_v4" if scenario_version >= 10 else "fall_with_obs_history_v3"
      )
      cfg.events["reset_base"].params["motion_files"] = tuple(
        str(p) for p in sorted(v3_dir.glob("*.csv"))
      )
      cfg.events["push_force_pulse"].params["data_residual_force_magnitude"] = 200.0
    if scenario_version >= 4:
      # ft7: keep the legs together; earlier policies did near-splits (hip roll
      # ~1.08 rad, feet ~1.5 m apart) while AMP references stay below 0.34 rad.
      cfg.rewards["feet_spread"] = RewardTermCfg(
        func=mdp.feet_spread_penalty,
        # v5 (ft8): weight 0.5 was ~20x below the (balance-scaled) AMP style reward
        # (~0.32/step) and ft7 kept splitting; 10 puts it on the same scale.
        weight=10.0 if scenario_version >= 5 else 0.5,
        params={"max_foot_separation": 0.7 if scenario_version == 6 else 0.6, "max_hip_abduction": 0.4, "hip_weight": 1.0},
      )
    if scenario_version >= 7:
      # ft11: ft8/ft9 dodged feet_spread by raising the legs (ankles ~0.45 m up after
      # landing, vs 0.10 m for the base policy). Penalise the whole-body envelope.
      cfg.rewards["body_envelope"] = RewardTermCfg(
        func=mdp.body_envelope_penalty,
        # v8 (ft12): at 10 the xy envelope plateaued (ft11 lying area 1.17 m^2 vs base
        # 0.81, long side 1.24 m) though legs-up mostly went away.
        weight=30.0 if scenario_version >= 8 else 10.0,
        params={"max_xy_area": 0.9, "max_xy_side": 1.15, "max_foot_height": 0.3},
      )
    cfg.events["slip_friction"] = EventTermCfg(
      func=mdp.randomize_slip_friction,
      mode="reset",
      params={
        "friction_range": (0.05, 0.2),
        "other_probability": 0.05,
        "geom_name_pattern": (
          r"^(?!trip_step).*$"
          if v2
          else r"^(terrain.*|.*collision_(left|right)_foot(_toe)?)$"
        ),
      },
    )
    cfg.events["trip_step"] = EventTermCfg(
      func=mdp.place_trip_step,
      mode="reset",
      domain_randomization=True,
      params={"field": "geom_pos"},
    )
    cfg.scene.spec_fn = mdp.add_trip_steps_to_spec
  if constrained_scenario > 0:
    if not scenario_finetune or scratch_version > 0:
      raise ValueError("constrained_scenario requires scenario_finetune and scratch_version=0")
    _apply_constrained_scenario_cfg(cfg, constrained_scenario)
  if scratch_version > 0:
    _apply_scratch_cfg(cfg, scratch_version, contact_reward_force_scales)
    if scratch_final_stage:
      _pin_curricula_to_last_stage(cfg)
    if constrained_version > 0:
      if not scratch_final_stage:
        raise ValueError("constrained_version requires scratch_final_stage=True")
      _apply_constrained_cfg(cfg, constrained_version)
  # cfg.events["reset_base"].params["motion_files"] = ("data/fall_with_obs_history/policy_switch_walking_combined.csv",)
  cfg.events["reset_base"].params["data_root_body_name"] = "LINK_BASE"
  # AMP: expert ``.npz`` only (do not mix with reset CSV pool above).
  if cfg.amp is not None:
    if amp_motion_set == 0:
      cfg.amp.motion_file = [
        "motion_file/pm_fall4:v0/Back_3_converted.npz",
        "motion_file/pm_fall4:v0/Front_1_converted_50fps.npz",
        "motion_file/pm_fall4:v0/Left_1_converted_50fps.npz",
        "motion_file/pm_fall4:v0/Right_1_converted_50fps.npz",
        "motion_file/pm_fall4:v0/LeftFront_1_converted_50fps.npz",
        "motion_file/pm_fall4:v0/LeftBack_3_converted.npz",
        "motion_file/pm_fall4:v0/RightFront_1_converted_50fps.npz",
        "motion_file/pm_fall4:v0/RightBack_3_converted.npz",
      ]
    elif amp_motion_set == 1:
      # The hand-tuned clip of every direction (highest number; Left/Right only have _1), run
      # through scripts_eval/lift_hands_reference.py: hands >= 3 cm above the floor while the
      # elbow pads land, source frames clipped onto the hard joint limits. Front_3 also ends with
      # the knees bent 83/94 deg (Front_1: 20/26).
      cfg.amp.motion_file = [
        f"motion_file/pm_fall4_handlift:v0/{n}.npz" for n in (
          "Back_3_converted", "Front_3_converted", "Left_1_converted_50fps",
          "Right_1_converted_50fps", "LeftFront_3_converted", "LeftBack_3_converted",
          "RightFront_3_converted", "RightBack_3_converted")
      ]
    elif amp_motion_set == 2:
      # Set 1 + the hand-lifted _1 front clips, so a forward push can be taken either as the
      # kneeling elbow-support fall (Front_3) or as the turning fall of Front_1 (ft12pads3
      # turned forward pushes into back falls and had 0-2 ros2 S2 forward failures; the
      # set-1 policies fall straight forward and fail 10-14 forward_right walk pushes).
      cfg.amp.motion_file = [
        f"motion_file/pm_fall4_handlift:v0/{n}.npz" for n in (
          "Back_3_converted", "Front_3_converted", "Left_1_converted_50fps",
          "Right_1_converted_50fps", "LeftFront_3_converted", "LeftBack_3_converted",
          "RightFront_3_converted", "RightBack_3_converted", "Front_1_converted_50fps",
          "LeftFront_1_converted_50fps", "RightFront_1_converted_50fps")
      ]
    elif amp_motion_set == 3:
      # ft12pads3's original set (set 0) with only the hand lift applied: Front_1 (shoulder yaw
      # 8.6/11.5 deg), Left_1 / Right_1 (2.9 deg). The _3 front clips of sets 1/2 made ros2
      # forward falls worse (forward_right walk push 10-21, forward trip up to 24/50).
      cfg.amp.motion_file = [
        "motion_file/pm_fall4:v0/Back_3_converted.npz",
        "motion_file/pm_fall4_handlift:v0/Front_1_converted_50fps.npz",
        "motion_file/pm_fall4_handlift:v0/Left_1_converted_50fps.npz",
        "motion_file/pm_fall4_handlift:v0/Right_1_converted_50fps.npz",
        "motion_file/pm_fall4:v0/LeftFront_1_converted_50fps.npz",
        "motion_file/pm_fall4:v0/LeftBack_3_converted.npz",
        "motion_file/pm_fall4:v0/RightFront_1_converted_50fps.npz",
        "motion_file/pm_fall4:v0/RightBack_3_converted.npz",
      ]
    elif amp_motion_set == 4:
      # Arm-propped front falls (scripts_eval/prop_arms_reference.py, user-approved 2026-12-10):
      # handlift set with Front_3 / LeftFront_3 / RightFront_3 raised on the elbow pads so the
      # head ends ~14-16 cm and the chest ~11-13 cm above the floor (was 2.8 / 6.8 cm in Front_3).
      cfg.amp.motion_file = [
        f"motion_file/pm_fall4_armprop:v0/{n}.npz" for n in (
          "Back_3_converted", "Front_3_converted", "Left_1_converted_50fps",
          "Right_1_converted_50fps", "LeftFront_3_converted", "LeftBack_3_converted",
          "RightFront_3_converted", "RightBack_3_converted")
      ]
    else:
      raise ValueError(f"unknown amp_motion_set {amp_motion_set}")
  if ros2_physics:
    _apply_ros2_physics_scene(cfg)
  # PM1 IMU 传感器名与 G1 不同：imu_angular_velocity / imu_link_linear_velocity
  for group in ("policy", "critic"):
    if "base_ang_vel" in cfg.observations[group].terms:
      cfg.observations[group].terms["base_ang_vel"].params["sensor_name"] = (
        "robot/imu_angular_velocity"
      )
    if "base_lin_vel" in cfg.observations[group].terms:
      cfg.observations[group].terms["base_lin_vel"].params["sensor_name"] = (
        "robot/imu_link_linear_velocity"
      )

  if play:
    cfg.episode_length_s = int(1e9)
    cfg.observations["policy"].enable_corruption = False
    cfg.events.pop("push_robot", None)
    cfg.events.pop("push_force_pulse", None)
    # Interval events are not evaluated by the initial manual reset, and play
    # episodes are effectively infinite. Use a deterministic one-off velocity
    # push only in play mode so the first episode still enters a fall.
    cfg.events["push_at_reset"] = EventTermCfg(
      func=mdp.push_by_setting_velocity_preserve_data,
      mode="reset",
      params={
        "velocity_range": {
          "x": (1.0, 1.0),
          "y": (0.0, 0.0),
          "z": (0.0, 0.0),
          "roll": (0.0, 0.0),
          "pitch": (0.0, 0.0),
          "yaw": (0.0, 0.0),
        },
        "preserve_data_reset_states": True,
      },
    )
    if cfg.curriculum is not None:
      cfg.curriculum.pop("reset_force_pulse", None)
      if not protective_finetune:
        cfg.curriculum.pop("q25_effort_limit", None)
    cfg.events["reset_base"].params["data_probability"] = 0.0

  if drop_body_envelope:
    # 12-16 ablation: base has no body_envelope; with it the fine-tune curls the legs while
    # lying supine and rocks (post-landing torso slaps in ros2). Drop it, keep feet_spread.
    cfg.rewards.pop("body_envelope", None)
  if torso_termination_force is not None:
    # 12-19: apdiscne rolls from side-lying onto its back post-landing with 550-600 N torso
    # contact, just under the 600 N training termination but over the 400 N acceptance limit.
    cfg.terminations["forbidden_body_contact_force"].params["body_force_thresholds"][
      "LINK_TORSO_YAW"
    ] = torso_termination_force
  if torso_penalty_force is not None:
    # 12-19: apt400 (termination 400 N) keeps slip torso contacts at 400-500 N in ros2
    # (mjlab ~400 N; the ros2 mesh contact reads higher). Penalize torso contact earlier.
    fr = cfg.rewards.get("forbidden_contact_force_penalty")
    if fr is not None:
      fr.func.body_force_thresholds = {
        **fr.func.body_force_thresholds, "LINK_TORSO_YAW": torso_penalty_force}
  if episode_length_s is not None:
    # 12-19: half of those torso hits come after 3 s (ros2 runs 10 s, training 5 s).
    cfg.episode_length_s = episode_length_s
  return cfg


# ros2 acceptance-sim physics (``ros2_physics``); values in docs/fall_ros2_physics.md.
ROS2_TIMESTEP = 0.002
ROS2_DECIMATION = 10  # 0.002 s x 10 = 0.02 s: the 50 Hz policy of the 0.005 x 4 training env
ROS2_CLIP_PERIOD_SUBSTEPS = 5  # ros2 controller tick 0.01 s


def _apply_ros2_physics_sim(cfg: ManagerBasedRlEnvCfg) -> None:
  m = cfg.sim.mujoco
  m.timestep = ROS2_TIMESTEP
  cfg.decimation = ROS2_DECIMATION
  # CPU MuJoCo defaults as used by the ros2 sim (only timestep / tolerance set in the XML).
  m.integrator = "euler"
  m.cone = "pyramidal"
  m.solver = "newton"
  m.impratio = 1.0
  m.iterations = 100
  m.ls_iterations = 50
  m.tolerance = 1e-10
  m.ls_tolerance = 0.01
  m.ccd_iterations = 35
  # Mesh hulls give several contacts per link (condim 6 = 10 pyramid rows each) and every
  # joint has a frictionloss row; sized from the stability runs (<= 8 contacts / world on
  # average, <= 276 constraint rows per world seen; see the doc).
  cfg.sim.nconmax = 40
  cfg.sim.njmax = 500


def _ros2_joint_pos_action(base: JointPositionActionCfg):
  from mjlab.tasks.fall.mdp.ros2_actions import Ros2TorqueClipJointPositionActionCfg

  q90 = r"^J0[0-1]_.*|^J0[3]_.*|^J0[6-7]_.*|^J09_.*"  # hip pitch/roll, knee
  ankle = r"^J(04|05|10|11)_.*"
  q25 = r"^J(02|08|12|1[3-9]|2[0-3])_.*"
  return Ros2TorqueClipJointPositionActionCfg(
    asset_name=base.asset_name,
    actuator_names=base.actuator_names,
    scale=base.scale,
    use_default_offset=base.use_default_offset,
    clip_period_substeps=ROS2_CLIP_PERIOD_SUBSTEPS,
    clip_stiffness={q90: ROS2_KP_Q90, ankle: ROS2_KP_Q25, q25: ROS2_KP_Q25},
    clip_damping={q90: ROS2_KD_Q90, ankle: ROS2_KD_ANKLE, q25: ROS2_KD_Q25},
    # Q25 value follows the q25_effort_limit curriculum (final stage 0.7 * 52 = 36.4).
    clip_torque_limit={q90: ROS2_CLIP_TORQUE_Q90, ankle: float(EFFORT_LIMIT_Q25) * 0.7,
                       q25: float(EFFORT_LIMIT_Q25) * 0.7},
  )


def _apply_ros2_physics_scene(cfg: ManagerBasedRlEnvCfg) -> None:
  # The net-force sensor reads real ros2-like impacts of the pads above 20 kN (CPU ros2:
  # shoulder-yaw median 8 kN); keep the blow-up guard for actual blow-ups only.
  cfg.terminations["invalid_physics_state"].params["max_contact_force"] = 50_000.0
  if cfg.curriculum is not None and "q25_effort_limit" in cfg.curriculum:
    cfg.curriculum["q25_effort_limit"].params["ros2_clip"] = True
  prev = cfg.scene.spec_fn

  def spec_fn(spec):
    if prev is not None:
      prev(spec)
    ros2_floor_spec_fn(spec)

  cfg.scene.spec_fn = spec_fn


# Env steps per PPO iteration of the AMP runner (num_steps_per_env).
_ITER = 30


def _apply_scratch_cfg(
  cfg: ManagerBasedRlEnvCfg,
  scratch_version: int,
  contact_reward_force_scales: dict[str, float],
) -> None:
  """From-scratch AMP training config (see ``pm1_flat_falling_env_cfg``)."""
  del scratch_version
  repo_root = Path(__file__).resolve().parents[6]
  reset = cfg.events["reset_base"].params
  reset["motion_files"] = tuple(
    str(p) for p in sorted((repo_root / "data" / "fall_with_obs_history_v4").glob("*.csv"))
  )
  reset["data_probability"] = 0.5
  reset["data_category_probabilities"] = {
    "slip": 0.15, "trip": 0.15, "trip_back": 0.25, "walkpush": 0.15, "walkpush_fwd": 0.1,
  }
  cfg.events["push_force_pulse"].params["data_residual_force_magnitude"] = 200.0
  cfg.events["slip_friction"] = EventTermCfg(
    func=mdp.randomize_slip_friction,
    mode="reset",
    params={
      "friction_range": (0.05, 0.2),
      "other_probability": 0.05,
      "geom_name_pattern": r"^(?!trip_step).*$",
    },
  )
  cfg.events["trip_step"] = EventTermCfg(
    func=mdp.place_trip_step,
    mode="reset",
    domain_randomization=True,
    params={"field": "geom_pos"},
  )
  cfg.scene.spec_fn = mdp.add_trip_steps_to_spec

  # Posture guard: no splits / legs up / arms out. Thresholds from the AMP references
  # (scripts_eval/reference_limb_stats.py). Weight ramps up so early exploration is
  # not dominated by it; at 10 it is on the scale of the balanced style reward.
  cfg.rewards["limb_spread"] = RewardTermCfg(
    func=mdp.limb_spread_penalty,
    weight=2.0,
    params={
      "max_foot_separation": 0.8,
      "max_hip_abduction": 0.4,
      "max_foot_height": 0.4,
      "max_hand_lateral": 0.5,
    },
  )
  # Dense force shaping uses the final (tight) reference scales from the start.
  reduce_force_reward = cfg.rewards.get("reduce_contact_force")
  if reduce_force_reward is not None:
    reduce_force_reward.func.body_force_scales = {
      **contact_reward_force_scales,
      "LINK_TORSO_YAW": 300.0,
    }
  assert cfg.curriculum is not None
  cfg.curriculum["limb_spread_weight"] = CurriculumTermCfg(
    func=mdp.reward_weight_curriculum,
    params={
      "term_name": "limb_spread",
      "weight_stages": [
        {"step": 0, "scale": 2.0},
        {"step": 5_000 * _ITER, "scale": 5.0},
        {"step": 10_000 * _ITER, "scale": 10.0},
      ],
    },
  )
  # Forbidden-body thresholds: base values first, final ones (ft12 chain: head 400,
  # torso 600, elbow_end 200 N; penalty torso 300 N) from 20k iterations on.
  cfg.curriculum["forbidden_contact_thresholds"] = CurriculumTermCfg(
    func=mdp.forbidden_contact_threshold_curriculum,
    params={
      "stages": [
        {
          "step": 0,
          "termination": {"LINK_HEAD_YAW": 600.0, "LINK_TORSO_YAW": 800.0,
                          "LINK_ELBOW_END_L": 700.0, "LINK_ELBOW_END_R": 700.0},
          "reward": {"LINK_TORSO_YAW": 500.0},
        },
        {
          "step": 10_000 * _ITER,
          "termination": {"LINK_HEAD_YAW": 500.0, "LINK_TORSO_YAW": 700.0,
                          "LINK_ELBOW_END_L": 400.0, "LINK_ELBOW_END_R": 400.0},
          "reward": {"LINK_TORSO_YAW": 400.0},
        },
        {
          "step": 20_000 * _ITER,
          "termination": {"LINK_HEAD_YAW": 400.0, "LINK_TORSO_YAW": 600.0,
                          "LINK_ELBOW_END_L": 200.0, "LINK_ELBOW_END_R": 200.0},
          "reward": {"LINK_TORSO_YAW": 300.0},
        },
      ],
    },
  )


def _pin_curricula_to_last_stage(cfg: ManagerBasedRlEnvCfg) -> None:
  """Every staged curriculum term -> its last stage, active from step 0."""
  if cfg.curriculum is None:
    return
  for term in cfg.curriculum.values():
    for key in ("stages", "pulse_stages", "effort_stages", "weight_stages"):
      stages = term.params.get(key)
      if stages:
        term.params[key] = [_last_stage_at_start(stages[-1])]


def _apply_constrained_scenario_cfg(cfg: ManagerBasedRlEnvCfg, version: int) -> None:
  """Constrained-3: Scenario-8 env + ros2 mesh geometry + Lagrangian constraints."""
  # v2 (con4): con3 lands with feet 0.80 m apart in every ros2 S1 run (sitting on the
  # limb hinge, ft12 median 0.31 / p90 0.58) and ankles ~0.27 m up; tighten both.
  # v3 (con5, user 2026-11-25): feet 0.3-0.5 m apart like ft12 and feet kept down
  # (lifted soles waste energy) -> 0.45 m / 0.18 m (ft12 ankle median 0.13 m).
  foot_sep, foot_h = (0.45, 0.18) if version >= 3 else (0.6, 0.3) if version >= 2 else (0.8, 0.4)
  # ros2 sim collision geometry (limb meshes); more contacts per env than primitives.
  cfg.scene.entities = {"robot": PM_ROS2_GEOM_ROBOT_CFG}
  cfg.sim.nconmax = 100
  cfg.sim.njmax = 2400
  if version == 6:
    # con8: the Scenario-8 env still terminates on elbow_end >= 200 N, which kills every
    # forearm-landing front fall (46% forbidden terminations); let the Lagrangian handle
    # the hands and keep only a catastrophic-impact termination.
    cfg.terminations["forbidden_body_contact_force"].params["body_force_thresholds"].update(
      {"LINK_ELBOW_END_L": 800.0, "LINK_ELBOW_END_R": 800.0}
    )
  for name in ("forbidden_contact_force_penalty", "feet_spread", "body_envelope"):
    cfg.rewards.pop(name, None)
  cfg.rewards["lagrangian"] = RewardTermCfg(
    func=mdp.LagrangianConstraintCost(
      sensor_name="body_contact_force",
      contact_groups={
        "head": ("LINK_HEAD_YAW",),
        "torso": ("LINK_TORSO_YAW",),
        "hand": ("LINK_ELBOW_END_L", "LINK_ELBOW_END_R"),
      },
      # mjlab (dt 0.005, solref clamped to 0.01) under-reads ros2 (stiffer, dt 0.002)
      # contact peaks, so the limits sit well below the 400 N acceptance line.
      # v6 (con8): con7 (no turning + hand 150 N) was infeasible: hand and turn
      # multipliers both hit the cap and forbidden terminations rose to 27%. A front fall
      # lands on the forearms, so give the hands 300 N (still below the 400 N line).
      contact_limits={"head": 200.0, "torso": 200.0, "hand": 300.0 if version == 6 else 150.0},
      budgets={"head": 0.01, "torso": 0.01, "hand": 0.02, "limb": 0.005, "turn": 0.03},
      limb_params={
        "max_foot_separation": foot_sep,
        "max_hip_abduction": 0.4,
        "max_foot_height": foot_h,
        "max_hand_lateral": 0.5,
      },
      start_ratio=0.5,
      init_lambda=1.0,
      lambda_lr=0.5,
      lambda_max=300.0,  # 150-200 N limits need larger multipliers than con2 (hand ~95 at 200 N)
      rate_ema=0.99,
      update_every=30,
      # v4 (con6): con3 failed ros2 walk-push (33/397) and slip (31/322) forward falls
      # while meeting the global budget; give every reset scenario its own multipliers.
      per_category=version >= 4,
      # v5 (con7, user 2026-11-26): forward pushes should fall forward (knees, then bent
      # elbows) instead of turning around into Back_3; with the hand limit kept, the
      # policy has to adapt the front-fall trajectory to spare the hands.
      turn_params={"max_turn": 1.0} if version in (5, 6) else None,
    ),
    weight=1.0,
  )
  if version >= 7:
    # v7 (con9): contact-model randomization. mjlab (mujoco_warp) and the ros2 sim (CPU
    # MuJoCo, stiff mesh contacts) disagree on impact forces and even rank policies in
    # reverse, so the policy must not exploit one contact model: per-env, per-reset
    # robot contact stiffness / impedance / friction / margin.
    def rob():  # fresh cfg per term (resolve() mutates it)
      return SceneEntityCfg("robot", geom_names=(r"^collision_.*$",))
    cfg.events["dr_contact_solref"] = EventTermCfg(
      func=mdp.randomize_field, mode="reset", domain_randomization=True,
      params={"field": "geom_solref", "ranges": (0.004, 0.03), "distribution": "log_uniform", "asset_cfg": rob()},
    )
    cfg.events["dr_contact_solimp"] = EventTermCfg(
      func=mdp.randomize_field, mode="reset", domain_randomization=True,
      params={"field": "geom_solimp", "ranges": {0: (0.85, 0.92), 1: (0.93, 0.99)}, "asset_cfg": rob()},
    )
    cfg.events["dr_contact_friction"] = EventTermCfg(
      func=mdp.randomize_field, mode="reset", domain_randomization=True,
      params={"field": "geom_friction", "ranges": (0.5, 1.5), "asset_cfg": SceneEntityCfg("robot", geom_names=(r"^collision_(?!(left|right)_foot).*$",))},
    )
    cfg.events["dr_contact_margin"] = EventTermCfg(
      func=mdp.randomize_field, mode="reset", domain_randomization=True,
      params={"field": "geom_margin", "ranges": (0.0, 0.004), "asset_cfg": rob()},
    )


def _apply_constrained_cfg(cfg: ManagerBasedRlEnvCfg, constrained_version: int) -> None:
  """Constrained AMP (see ``pm1_flat_falling_env_cfg``)."""
  del constrained_version
  assert cfg.curriculum is not None
  # Final thresholds, set directly (the threshold curriculum edits the penalty term).
  final = cfg.curriculum["forbidden_contact_thresholds"].params["stages"][-1]
  cfg.terminations["forbidden_body_contact_force"].params["body_force_thresholds"].update(
    final["termination"]
  )
  for name in ("forbidden_contact_thresholds", "limb_spread_weight"):
    cfg.curriculum.pop(name, None)
  limb_params = dict(cfg.rewards["limb_spread"].params)
  for name in ("forbidden_contact_force_penalty", "forbidden_contact_termination", "limb_spread"):
    cfg.rewards.pop(name, None)
  cfg.rewards["lagrangian"] = RewardTermCfg(
    func=mdp.LagrangianConstraintCost(
      sensor_name="body_contact_force",
      contact_groups={
        "head": ("LINK_HEAD_YAW",),
        "torso": ("LINK_TORSO_YAW",),
        "hand": ("LINK_ELBOW_END_L", "LINK_ELBOW_END_R"),
      },
      # Margins below the 400 N acceptance line (hands as tight as ft12's 200 N).
      contact_limits={"head": 300.0, "torso": 300.0, "hand": 200.0},
      # Episode violation-rate budgets; limb = mean per-step hinge budget.
      budgets={"head": 0.01, "torso": 0.01, "hand": 0.02, "limb": 0.005},
      limb_params=limb_params,
      start_ratio=0.5,
      init_lambda=1.0,
      lambda_lr=0.5,
      lambda_max=100.0,
      rate_ema=0.99,
      update_every=30,
    ),
    weight=1.0,
  )
