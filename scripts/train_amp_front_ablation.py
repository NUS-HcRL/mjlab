"""Register one controlled front AMP input ablation and run the real PPO loop."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

from train_front_specialist import prepare_reset_data


def main():
  parser = argparse.ArgumentParser()
  parser.add_argument('--variant', choices=('A0', 'A1', 'A2'), required=True)
  parser.add_argument('--bundle', type=Path, required=True)
  parser.add_argument('--reset-dir', type=Path, required=True)
  args, remaining = parser.parse_known_args()
  bundle = json.loads((args.bundle / 'manifest.json').read_text())
  if bundle['status'] != 'passed': raise ValueError('Expert audit did not pass')
  for path, item in zip(bundle['files'], bundle['audit']):
    if hashlib.sha256(Path(path).read_bytes()).hexdigest() != item['handlift']['sha256']:
      raise ValueError(f'Frozen expert changed: {path}')
  reset = prepare_reset_data(args.reset_dir)
  import mjlab.tasks  # noqa: F401
  from mjlab.tasks.registry import register_mjlab_task
  from mjlab.tasks.fall.config.pm1.front_specialist import front_specialist_env_cfg, front_specialist_runner_cfg
  from mjlab.rl.front_observation_runner import FrontObservationRunner
  from mjlab.scripts.train import main as train_main
  cfg = front_specialist_env_cfg((reset['output'],))
  cfg.amp.motion_file = bundle['files']
  cfg.amp.include_projected_gravity = args.variant != 'A0'
  cfg.amp.num_disc_obs_steps = 9 if args.variant == 'A2' else 2
  runner = front_specialist_runner_cfg()
  runner.experiment_name = f'pm1_falling_amp_two_stage_frontobs_{args.variant}'
  runner.max_iterations = 1000
  runner.seed = 42
  task = f'Mjlab-Falling-Flat-PM1-AMP-Front-Obs-{args.variant}'
  register_mjlab_task(task_id=task, env_cfg=cfg, play_env_cfg=cfg,
                      rl_cfg=runner, runner_cls=FrontObservationRunner)
  sys.argv = [sys.argv[0], task, *remaining]
  train_main()


if __name__ == '__main__':
  main()
