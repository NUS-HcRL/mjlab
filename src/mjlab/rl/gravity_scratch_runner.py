"""Fresh actor/critic/discriminator with the tested complete-history AMP guard."""

import json
from pathlib import Path

import torch

from mjlab.rl.front_observation_runner import FrontObservationRunner, state_digest


class GravityScratchRunner(FrontObservationRunner):
  def __init__(self, *args, **kwargs):
    super().__init__(*args, **kwargs)
    folder = Path(self.log_dir)
    folder.mkdir(parents=True, exist_ok=True)
    state = dict(model_state_dict=self.alg.actor_critic.state_dict(),
                 discriminator_state_dict=self.alg.discriminator.state_dict(), iter=-1)
    torch.save(state, folder / 'initial_random_state.pt')
    receipt = dict(initialization='random', source_checkpoint=None,
                   initial_learning_iteration=self.current_learning_iteration,
                   seed=self.cfg.get('seed'),
                   actor_critic_sha256=state_digest(state['model_state_dict']),
                   discriminator_sha256=state_digest(state['discriminator_state_dict']),
                   history_frames_per_observation=self.history_steps,
                   optimizer_restored=False)
    (folder / 'initialization.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print('[SCRATCH INITIALIZATION] ' + json.dumps(receipt), flush=True)

  def load(self, path, load_optimizer=False, weights_only=False):
    raise ValueError('This entrypoint starts from zero; pretrained checkpoint loading is forbidden')
