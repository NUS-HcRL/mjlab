"""Full eight-direction first stage, initialized from scratch with AMP gravity."""

import json
from pathlib import Path

from .two_stage import latest_direction_motions, two_stage_env_cfg, two_stage_runner_cfg


def gravity_scratch_env_cfg(reference_dir: Path | None = None):
  cfg = two_stage_env_cfg(1)
  root = Path(__file__).resolve().parents[6]
  directory = reference_dir or root / 'motion_file/pm_fall4_handlift:v0'
  cfg.amp.motion_file = [str((directory / Path(p).name).resolve()) for p in latest_direction_motions()]
  if not all(Path(p).is_file() for p in cfg.amp.motion_file):
    raise FileNotFoundError('Eight maximum-numbered handlift references are required')
  cfg.amp.include_projected_gravity = True
  cfg.amp.num_disc_obs_steps = 2
  return cfg


def gravity_scratch_runner_cfg():
  cfg = two_stage_runner_cfg(1)
  cfg.experiment_name = 'pm1_falling_amp_two_stage_gravity_scratch'
  cfg.max_iterations = 40000
  cfg.save_interval = 1000
  cfg.resume = False
  cfg.seed = 42
  return cfg
