"""Controlled AMP input experiments: preserve policy, rebuild discriminator."""

import hashlib
import json
from pathlib import Path

import torch

from mjlab.rl.mj_amp_runner import MjlabAmpOnPolicyRunner


def state_digest(state):
  digest = hashlib.sha256()
  for key, tensor in sorted(state.items()):
    digest.update(key.encode())
    digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
  return digest.hexdigest()


def advance_history_age(age, done, history_steps):
  age = torch.where(done, 0, age + 1)
  return age, ~done & (age >= history_steps)


class FrontObservationRunner(MjlabAmpOnPolicyRunner):
  """Only used by A0/A1/A2; existing tasks retain their own runner."""

  def __init__(self, *args, **kwargs):
    super().__init__(*args, **kwargs)
    unwrapped = getattr(self.env, 'unwrapped', self.env)
    self.history_steps = unwrapped.cfg.amp.num_disc_obs_steps
    self.history_age = torch.zeros(self.env.num_envs, dtype=torch.long, device=self.device)
    self.valid_amp = torch.zeros_like(self.history_age, dtype=torch.bool)
    original_step = self.env.step
    def step(actions):
      output = original_step(actions)
      done = output[2].reshape(-1).bool().to(self.device)
      self.history_age, self.valid_amp = advance_history_age(self.history_age, done, self.history_steps)
      return output
    self.env.step = step
    original_reward = self.alg.predict_style_reward
    def reward(state, following):
      return original_reward(state, following) * self.valid_amp
    self.alg.predict_style_reward = reward
    def process_amp_step(following):
      mask = self.valid_amp
      self.alg.amp_storage.insert(self.alg.amp_transition.observations[mask], following[mask])
      self.alg.amp_transition.clear()
    self.alg.process_amp_step = process_amp_step

  def load(self, path, load_optimizer=False, weights_only=False):
    if load_optimizer:
      raise ValueError('Input ablations require fresh PPO and discriminator optimizers')
    checkpoint = torch.load(path, map_location=self.device, weights_only=weights_only)
    before = state_digest(self.alg.discriminator.state_dict())
    self.alg.actor_critic.load_state_dict(checkpoint['model_state_dict'], strict=True)
    after = state_digest(self.alg.discriminator.state_dict())
    loaded = state_digest(self.alg.actor_critic.state_dict())
    source = state_digest(checkpoint['model_state_dict'])
    if before != after or loaded != source:
      raise RuntimeError('Warm-start invariants failed')
    self.current_learning_iteration = int(checkpoint['iter']) + 1
    receipt = dict(source=str(Path(path).resolve()), next_iteration=self.current_learning_iteration,
                   actor_critic_and_normalizers_exact_match=True,
                   discriminator_unchanged_from_fresh_initialization=True,
                   actor_critic_sha256=source, fresh_discriminator_sha256=after,
                   history_frames_per_observation=self.history_steps,
                   replay_policy='exclude terminal and incomplete-history pairs; style reward masked there too',
                   ppo_optimizer_restored=False, discriminator_optimizer_restored=False)
    Path(self.log_dir).mkdir(parents=True, exist_ok=True)
    (Path(self.log_dir) / 'warm_start.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print('[FRONT WARM START] ' + json.dumps(receipt), flush=True)
    return checkpoint.get('infos')
