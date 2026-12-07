"""Register the full-scene random-initialization gravity AMP experiment."""

import argparse
import hashlib
import json
from pathlib import Path
import sys


def main():
  parser = argparse.ArgumentParser()
  parser.add_argument('--reference-dir', type=Path, required=True)
  parser.add_argument('--q25-fraction', type=float, choices=(.5,.8), default=.5)
  args, remaining = parser.parse_known_args()
  manifest = json.loads((args.reference_dir / 'manifest.json').read_text())
  for item in manifest['files']:
    path = args.reference_dir / item['name']
    if hashlib.sha256(path.read_bytes()).hexdigest() != item['sha256']:
      raise ValueError(f'Frozen expert changed: {path}')
  import mjlab.tasks  # noqa: F401
  from mjlab.tasks.registry import register_mjlab_task
  from mjlab.tasks.fall.config.pm1.gravity_scratch import gravity_scratch_env_cfg, gravity_scratch_runner_cfg
  from mjlab.rl.gravity_scratch_runner import GravityScratchRunner
  from mjlab.scripts.train import main as train_main
  cfg = gravity_scratch_env_cfg(args.reference_dir, args.q25_fraction)
  task = 'Mjlab-Falling-Flat-PM1-AMP-Gravity-Scratch'
  register_mjlab_task(task_id=task, env_cfg=cfg, play_env_cfg=cfg,
                      rl_cfg=gravity_scratch_runner_cfg(args.q25_fraction), runner_cls=GravityScratchRunner)
  sys.argv = [sys.argv[0], task, *remaining]
  train_main()


if __name__ == '__main__':
  main()
