"""Keep gravity scratch scoped to the agreed first-stage task."""

from pathlib import Path

from mjlab.tasks.fall.config.pm1.gravity_scratch import gravity_scratch_env_cfg, gravity_scratch_runner_cfg
from mjlab.tasks.fall.config.pm1.two_stage import two_stage_env_cfg


def test_gravity_scratch_preserves_first_stage_curricula_and_physics():
  baseline, cfg = two_stage_env_cfg(1), gravity_scratch_env_cfg()
  assert cfg.scene.entities == baseline.scene.entities
  assert cfg.actions == baseline.actions
  assert cfg.events == baseline.events
  assert cfg.curriculum == baseline.curriculum
  assert cfg.observations == baseline.observations
  assert cfg.rewards.keys() == baseline.rewards.keys()
  for key in cfg.rewards:
    a,b=cfg.rewards[key],baseline.rewards[key]
    assert a.weight==b.weight and a.params==b.params and type(a.func) is type(b.func)
    if hasattr(a.func,'__dict__'): assert vars(a.func)==vars(b.func)
  assert cfg.amp.include_projected_gravity is True
  assert cfg.amp.num_disc_obs_steps==2
  assert len(cfg.amp.motion_file)==8
  assert all(Path(p).is_file() and 'handlift' in p for p in cfg.amp.motion_file)
  assert len(cfg.curriculum['forbidden_contact_thresholds'].params['stages'])>1
  assert len(cfg.curriculum['reset_force_pulse'].params['pulse_stages'])>1
  runner=gravity_scratch_runner_cfg()
  assert runner.resume is False and runner.max_iterations==40000
  assert runner.algorithm.freeze_discriminator is False
