"""Validate checkpoint isolation and front/back discriminator observability."""

import math
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import torch

from mjlab.envs.amp import AMPHelper, compute_disc_obs
from mjlab.rl.front_observation_runner import FrontObservationRunner, advance_history_age, state_digest


def test_rebuild_discriminator_preserves_actor_and_normalization():
  with TemporaryDirectory() as tmp:
    source = torch.nn.Linear(3, 2)
    source.register_buffer('observation_mean', torch.tensor([3., 4., 5.]))
    target = torch.nn.Linear(3, 2)
    target.register_buffer('observation_mean', torch.zeros(3))
    discriminator = torch.nn.Linear(7, 1)
    before = state_digest(discriminator.state_dict())
    checkpoint = Path(tmp) / 'base.pt'
    torch.save({'model_state_dict': source.state_dict(), 'iter': 39999,
                'discriminator_state_dict': torch.nn.Linear(5, 1).state_dict()}, checkpoint)
    runner = FrontObservationRunner.__new__(FrontObservationRunner)
    runner.device = 'cpu'; runner.log_dir = tmp; runner.history_steps = 2
    runner.alg = SimpleNamespace(actor_critic=target, discriminator=discriminator)
    runner.load(checkpoint, load_optimizer=False)
    assert runner.current_learning_iteration == 40000
    assert state_digest(target.state_dict()) == state_digest(source.state_dict())
    assert state_digest(discriminator.state_dict()) == before


def test_gravity_resolves_same_velocity_opposite_pitch_states():
  q = torch.tensor([[[math.sqrt(.5), 0., math.sqrt(.5), 0.]] * 2,
                    [[math.sqrt(.5), 0., -math.sqrt(.5), 0.]] * 2])
  p = torch.zeros(2, 2, 3); p[:, :, 2] = .35
  args = dict(ref_root_pos=p[:, -1], ref_root_quat=q[:, -1], root_pos=p, root_quat=q,
              root_lin_vel=torch.zeros(2, 2, 3), root_ang_vel=torch.zeros(2, 2, 3),
              joint_pos=torch.zeros(2, 2, 24), joint_vel=torch.zeros(2, 2, 24),
              include_root_xy=False, include_root_rot=False, include_root_vel=True)
  old = compute_disc_obs(**args, include_projected_gravity=False)
  new = compute_disc_obs(**args, include_projected_gravity=True)
  assert torch.equal(old[0], old[1])
  assert float((new[0] - new[1]).abs().max()) > 1.9


def test_no_terminal_or_incomplete_history_pairs():
  for history in (2, 9):
    age = torch.zeros(2, dtype=torch.long)
    for t in range(1, history + 1):
      age, mask = advance_history_age(age, torch.tensor([False, t == history]), history)
      assert bool(mask[0]) == (t >= history)
      assert not bool(mask[1])
    assert int(age[1]) == 0
    for _ in range(history - 1):
      age, mask = advance_history_age(age, torch.tensor([False, False]), history)
      assert not bool(mask[1])
    age, mask = advance_history_age(age, torch.tensor([False, False]), history)
    assert bool(mask[1])


def test_demo_pairs_never_cross_clip_boundaries():
  helper = SimpleNamespace(_demo_data=[torch.arange(3).float()[:, None],
                                      torch.arange(100, 104).float()[:, None]],
                           _compute_demo_disc_sequence=lambda x: x)
  AMPHelper._build_demo_cache(helper)
  assert torch.equal(helper._demo_pair_next_states - helper._demo_pair_states,
                      torch.ones(5, 1))
