"""Check that the two-stage experiment isolates pad-reward changes."""

from pathlib import Path

from mjlab.tasks.fall.config.pm1.two_stage import (
  two_stage_env_cfg, two_stage_runner_cfg,
)
from mjlab.asset_zoo.robots.engineai_pm01.pm01_8 import EFFORT_LIMIT_Q25


def test_stage_handoff_preserves_physics_references_and_scenarios():
  base, pads = (two_stage_env_cfg(stage) for stage in (1, 2))
  assert base.scene.entities == pads.scene.entities
  assert base.events == pads.events
  assert base.actions == pads.actions
  assert base.amp.motion_file == pads.amp.motion_file
  assert [Path(p).name.split('_converted')[0] for p in base.amp.motion_file] == [
    'Back_3', 'Front_3', 'Left_1', 'Right_1', 'LeftFront_3', 'LeftBack_3',
    'RightFront_3', 'RightBack_3',
  ]
  assert all(Path(p).is_file() for p in base.amp.motion_file)
  for cfg in (base, pads):
    assert not {'body_envelope', 'feet_spread', 'limb_spread', 'protective_contact'} & cfg.rewards.keys()
    assert cfg.curriculum['q25_effort_limit'].params['effort_stages'] == [
      {'step': 0, 'effort_limit': EFFORT_LIMIT_Q25 * 0.5}
    ]
  assert base.curriculum['forbidden_contact_thresholds'].params['stages'][-1] == {
    **pads.curriculum['forbidden_contact_thresholds'].params['stages'][0],
    'step': 20_000 * 30,
  }


def test_pad_identity_is_only_used_in_second_stage_rewards():
  base, pads = (two_stage_env_cfg(stage) for stage in (1, 2))
  assert base.rewards.keys() == pads.rewards.keys()
  for name in base.rewards:
    if name not in ('lower_then_upper_contact', 'early_upper_contact'):
      # Compare the saved configuration, excluding callable object identity.
      a, b = base.rewards[name], pads.rewards[name]
      assert a.weight == b.weight and a.params == b.params
      assert type(a.func) is type(b.func)
      if hasattr(a.func, '__dict__'):
        assert vars(a.func) == vars(b.func)
  for name in ('lower_then_upper_contact', 'early_upper_contact'):
    func = base.rewards[name].func
    assert 'pad_contact_force' not in vars(func).values()
  assert pads.rewards['lower_then_upper_contact'].func.sensor_name == 'pad_contact_force'
  assert pads.rewards['early_upper_contact'].func.pad_sensor_name == 'pad_contact_force'
  for stage in (1, 2):
    assert two_stage_runner_cfg(stage).algorithm.freeze_discriminator is False
