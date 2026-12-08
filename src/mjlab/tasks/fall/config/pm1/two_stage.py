"""Two-stage PPO/AMP experiment using existing fall rewards only.

Both stages share physics, references, Q25 limits, and scenario distribution.
Stage two changes contact-order sensing from bodies to protector geoms only.
"""

from copy import deepcopy
from pathlib import Path
import re

from mjlab.asset_zoo.robots.engineai_pm01.pm01_8 import EFFORT_LIMIT_Q25
from mjlab.tasks.fall.fall_env_cfg import make_fall_env_cfg

from .env_cfgs import pm1_flat_falling_env_cfg
from .rl_cfg import (
  pm1_falling_amp_runner_cfg,
  pm1_falling_amp_refswap_runner_cfg,
)


def latest_direction_motions() -> list[str]:
  root = Path(__file__).resolve().parents[6]
  directory = root / "motion_file" / "pm_fall4:v0"
  result = []
  for direction in (
    "Back", "Front", "Left", "Right", "LeftFront", "LeftBack", "RightFront", "RightBack"
  ):
    candidates = []
    for path in directory.glob(f"{direction}_*.npz"):
      match = re.fullmatch(rf"{direction}_(\d+)_converted(?:_50fps)?\.npz", path.name)
      if match:
        candidates.append((int(match[1]), path))
    if not candidates:
      raise FileNotFoundError(f"No AMP reference for {direction} in {directory}")
    result.append(str(max(candidates, key=lambda item: item[0])[1]))
  return result


# Original AMP-branch base schedule: full Q25 torque first, then the deployed 70%.
# Steps are env.common_step_counter (30 per iteration): 960000 = iteration 32000.
BASE_Q25_STAGES = [
  {"step": 0, "effort_limit": float(EFFORT_LIMIT_Q25)},
  {"step": 960_000, "effort_limit": float(EFFORT_LIMIT_Q25) * 0.7},
]


def two_stage_env_cfg(stage: int, play: bool = False, q25_schedule: str = "half"):
  if stage not in (1, 2):
    raise ValueError("stage must be 1 or 2")
  cfg = pm1_flat_falling_env_cfg(
    play=play,
    contact_peak_finetune=True,
    contact_peak_elbow_end_term_force=200.0,
    scenario_finetune=True,
    scenario_version=8,
    protector_pads=3,
  )
  # Same pad-capable collision geometry in both stages: no physics change at handoff.
  # Stage one never uses pad identity in its rewards.
  for name in ("feet_spread", "body_envelope", "limb_spread", "protective_contact"):
    cfg.rewards.pop(name, None)
  cfg.amp.motion_file = latest_direction_motions()
  assert cfg.curriculum is not None
  if "q25_effort_limit" not in cfg.curriculum:
    cfg.curriculum["q25_effort_limit"] = deepcopy(
      make_fall_env_cfg().curriculum["q25_effort_limit"]
    )
  if q25_schedule == "half":
    cfg.curriculum["q25_effort_limit"].params["effort_stages"] = [
      {"step": 0, "effort_limit": float(EFFORT_LIMIT_Q25) * 0.5}
    ]
  elif q25_schedule == "base":
    cfg.curriculum["q25_effort_limit"].params["effort_stages"] = deepcopy(BASE_Q25_STAGES)
    cfg.curriculum["q25_effort_limit"].params["sync_action_scale"] = True
  else:
    raise ValueError("q25_schedule must be 'half' or 'base'")
  # Reuse the already implemented from-scratch threshold curriculum. At stage-two
  # handoff the base has reached its final thresholds; do not rewind them.
  scratch = pm1_flat_falling_env_cfg(scratch_version=1)
  threshold = deepcopy(scratch.curriculum["forbidden_contact_thresholds"])
  if stage == 1 and not play:
    cfg.curriculum["reset_force_pulse"] = deepcopy(
      make_fall_env_cfg().curriculum["reset_force_pulse"]
    )
  else:
    threshold.params["stages"] = [{**threshold.params["stages"][-1], "step": 0}]
  cfg.curriculum["forbidden_contact_thresholds"] = threshold

  if stage == 1:
    generic_order = deepcopy(make_fall_env_cfg().rewards["lower_then_upper_contact"])
    cfg.rewards["lower_then_upper_contact"] = generic_order
    early = cfg.rewards["early_upper_contact"].func
    early.pad_sensor_name = "body_contact_force"
    early.lower_pad_names = generic_order.func.lower_body_names
  return cfg


def two_stage_runner_cfg(stage: int):
  if stage == 1:
    cfg = pm1_falling_amp_runner_cfg()
    cfg.max_iterations = 40_000
    cfg.save_interval = 1000
  elif stage == 2:
    cfg = pm1_falling_amp_refswap_runner_cfg()
    cfg.max_iterations = 10_000
    cfg.save_interval = 500
    # Same references and trained discriminator: no adaptation freeze is needed.
    cfg.algorithm.actor_freeze_iterations = 0
  else:
    raise ValueError("stage must be 1 or 2")
  cfg.algorithm.freeze_discriminator = False
  cfg.experiment_name = f"pm1_falling_amp_two_stage_s{stage}"
  return cfg
