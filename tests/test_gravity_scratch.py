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


def test_q80_keeps_q90_and_position_command_scales_unchanged():
  from mjlab.asset_zoo.robots.engineai_pm01.pm01_8 import PM_ARTICULATION, PM_Q25_ACTUATOR_INDICES
  half,eighty=gravity_scratch_env_cfg(q25_fraction=.5),gravity_scratch_env_cfg(q25_fraction=.8)
  names={n for g in PM_Q25_ACTUATOR_INDICES for n in PM_ARTICULATION.actuators[g].joint_names_expr}
  assert len(names)==18
  assert half.scene.entities==eighty.scene.entities
  assert half.events==eighty.events and half.observations==eighty.observations
  assert half.amp==eighty.amp
  for name,scale in half.actions['joint_pos'].scale.items():
    expected=scale*(.5 if name in names else 1.)
    assert eighty.actions['joint_pos'].scale[name]==expected
  for name in half.rewards:
    assert half.rewards[name].weight==eighty.rewards[name].weight
    assert half.rewards[name].params==eighty.rewards[name].params
    if hasattr(half.rewards[name].func,'__dict__'):
      assert vars(half.rewards[name].func)==vars(eighty.rewards[name].func)
  assert eighty.curriculum['q25_effort_limit'].params['effort_stages']==[{'step':0,'effort_limit':41.6}]
  assert eighty.curriculum['q25_effort_limit'].params['sync_action_scale'] is False
