"""Check actual force directions and safety invariants of the front diagnostic."""

from pathlib import Path
from types import SimpleNamespace

import torch

from mjlab.tasks.fall.config.pm1.front_specialist import front_specialist_env_cfg
from mjlab.tasks.fall.config.pm1.two_stage import two_stage_env_cfg
from mjlab.tasks.fall.mdp.events import apply_external_force_torque_axiswise


def test_forward_pulses_have_exact_directions_and_constant_magnitude():
  captured = {}
  def write(forces, torques, **kwargs):
    captured.update(forces=forces, torques=torques)
  env = SimpleNamespace(device="cpu", scene={"robot": SimpleNamespace(
    num_bodies=1, write_external_wrench_to_sim=write)})
  asset = SimpleNamespace(name="robot", body_ids=[0])
  forces, _ = apply_external_force_torque_axiswise(
    env, torch.arange(1000), {"x": (200., 200.)}, {}, asset,
    force_direction_choices_xy=((1., 0.), (1., 1.), (1., -1.)))
  assert torch.allclose(forces.norm(dim=-1), torch.full((1000,), 200.))
  assert set(torch.round(forces[:, 1] / forces[:, 0]).tolist()) == {-1., 0., 1.}
  assert (forces[:, 0] > 0).all()
  assert (captured["torques"] == 0).all()


def test_specialist_keeps_first_stage_safety_rewards():
  cfg = front_specialist_env_cfg(("front_reset.csv",))
  base = two_stage_env_cfg(1)
  assert cfg.rewards.keys() == base.rewards.keys()
  for name in cfg.rewards:
    assert cfg.rewards[name].weight == base.rewards[name].weight
    assert cfg.rewards[name].params == base.rewards[name].params
    assert type(cfg.rewards[name].func) is type(base.rewards[name].func)
    if hasattr(cfg.rewards[name].func, "__dict__"):
      assert vars(cfg.rewards[name].func) == vars(base.rewards[name].func)
  assert cfg.scene.entities == base.scene.entities
  assert len(cfg.amp.motion_file) == 3
  assert all(Path(p).is_file() and "handlift" in p for p in cfg.amp.motion_file)
  assert cfg.curriculum["q25_effort_limit"].params["effort_stages"][0]["effort_limit"] == 26.
