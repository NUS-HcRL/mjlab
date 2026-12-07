"""Full eight-direction first stage, initialized from scratch with AMP gravity."""

import json
from pathlib import Path

from .two_stage import latest_direction_motions, two_stage_env_cfg, two_stage_runner_cfg


def gravity_scratch_env_cfg(reference_dir: Path | None = None, q25_fraction: float = .5):
  if q25_fraction not in (.5, .8):
    raise ValueError('This comparison is limited to Q25 50% and 80%')
  cfg = two_stage_env_cfg(1)
  from mjlab.asset_zoo.robots.engineai_pm01.pm01_8 import EFFORT_LIMIT_Q25
  cfg.curriculum['q25_effort_limit'].params['effort_stages'] = [
    {'step': 0, 'effort_limit': EFFORT_LIMIT_Q25*q25_fraction}]
  if q25_fraction == .8:
    # Isolate the torque ceiling: retain exactly the 50% arm's position-command
    # scales, rather than simultaneously enlarging the policy action range.
    from mjlab.asset_zoo.robots.engineai_pm01.pm01_8 import PM_ACTION_SCALE, PM_ARTICULATION, PM_Q25_ACTUATOR_INDICES
    cfg.actions['joint_pos'].scale = dict(cfg.actions['joint_pos'].scale)
    for group in PM_Q25_ACTUATOR_INDICES:
      for name in PM_ARTICULATION.actuators[group].joint_names_expr:
        cfg.actions['joint_pos'].scale[name] = PM_ACTION_SCALE[name]*.5
    cfg.curriculum['q25_effort_limit'].params['sync_action_scale'] = False
  root = Path(__file__).resolve().parents[6]
  directory = reference_dir or root / 'motion_file/pm_fall4_handlift:v0'
  cfg.amp.motion_file = [str((directory / Path(p).name).resolve()) for p in latest_direction_motions()]
  if not all(Path(p).is_file() for p in cfg.amp.motion_file):
    raise FileNotFoundError('Eight maximum-numbered handlift references are required')
  cfg.amp.include_projected_gravity = True
  cfg.amp.num_disc_obs_steps = 2
  return cfg


def gravity_scratch_runner_cfg(q25_fraction: float = .5):
  cfg = two_stage_runner_cfg(1)
  cfg.experiment_name = 'pm1_falling_amp_two_stage_gravity_scratch'
  if q25_fraction == .8:
    cfg.experiment_name += '_q80'
  cfg.max_iterations = 40000
  cfg.save_interval = 1000
  cfg.resume = False
  cfg.seed = 42
  return cfg
