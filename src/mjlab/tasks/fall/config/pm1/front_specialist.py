"""Front-only diagnostic: existing first-stage rewards and three front demos."""

from pathlib import Path

from .two_stage import two_stage_env_cfg, two_stage_runner_cfg

FRONT_DIRECTIONS = ("forward", "forward_left", "forward_right")
FRONT_FILES = tuple(f"{name}_3_converted.npz" for name in ("Front", "LeftFront", "RightFront"))


def front_specialist_env_cfg(reset_files: tuple[str, ...]):
  cfg = two_stage_env_cfg(1)
  root = Path(__file__).resolve().parents[6]
  cfg.amp.motion_file = [str(root / "motion_file" / "pm_fall4_handlift:v0" / name)
                         for name in FRONT_FILES]
  reset = cfg.events["reset_base"].params
  reset.update(motion_files=reset_files, data_probability=0.5,
               data_category_probabilities={})
  # Only standing and recorded forward walk-push states in this diagnostic.
  for name in ("slip_friction", "trip_step", "push_robot"):
    cfg.events.pop(name, None)
  cfg.curriculum.pop("reset_force_pulse", None)
  for term in cfg.curriculum.values():
    for key in ("stages", "pulse_stages", "effort_stages", "weight_stages"):
      if term.params.get(key):
        term.params[key] = [{**term.params[key][-1], "step": 0}]
  pulse = cfg.events["push_force_pulse"].params
  pulse.update(force_axis_range={"x": (200.0, 200.0)},
               torque_axis_range={}, duration_steps=20, duration_steps_range=None,
               pulse_probability=1.0, cooldown_steps=0,
               force_direction_choices_xy=((1.0, 0.0), (1.0, 1.0), (1.0, -1.0)))
  return cfg


def front_specialist_runner_cfg():
  cfg = two_stage_runner_cfg(2)
  cfg.experiment_name = "pm1_falling_amp_two_stage_front"
  cfg.max_iterations = 6000
  cfg.save_interval = 500
  return cfg
