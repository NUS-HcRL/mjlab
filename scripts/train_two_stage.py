"""Persistent sequential base -> pad PPO training, with an explicit checkpoint handoff.

Launch this script through systemd-run --user; training survives editor closure.
Only existing reward functions are used. Four-risk evaluation is not a new reward.
"""

import argparse
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('--num-envs', type=int, default=6144)
  parser.add_argument('--base-iterations', type=int, default=40_000)
  parser.add_argument('--pad-iterations', type=int, default=40_000)
  parser.add_argument('--logger', choices=('wandb', 'tensorboard'), default='wandb')
  args = parser.parse_args()
  root = Path(__file__).resolve().parents[1]
  os.chdir(root)
  (root / 'logs').mkdir(exist_ok=True)
  lock = (root / 'logs' / 'two_stage.lock').open('w')
  fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
  tag = datetime.now().strftime('%Y%m%d_%H%M%S')
  state_dir = root / 'logs' / 'two_stage' / tag
  state_dir.mkdir(parents=True)
  state = {'tag': tag, 'settings': vars(args), 'status': 'starting',
           'git_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()}
  manifest = state_dir / 'status.json'

  def record(**updates):
    state.update(updates, updated_at=datetime.now().astimezone().isoformat())
    temp = manifest.with_suffix('.tmp')
    temp.write_text(json.dumps(state, indent=2) + '\n')
    temp.replace(manifest)
    print(json.dumps(state), flush=True)

  try:
    record(status='stage1_running')
    for stage, iterations in ((1, args.base_iterations), (2, args.pad_iterations)):
      experiment = root / 'logs' / 'rsl_rl' / f'pm1_falling_amp_two_stage_s{stage}'
      experiment.mkdir(parents=True, exist_ok=True)
      command = [sys.executable, '-m', 'mjlab.scripts.train',
                 f'Mjlab-Falling-Flat-PM1-AMP-TwoStage-{stage}',
                 '--env.scene.num-envs', str(args.num_envs),
                 '--agent.max-iterations', str(iterations),
                 '--agent.logger', args.logger,
                 '--agent.run-name', f'twostage_{tag}_s{stage}']
      if stage == 2:
        source = Path(state['stage1_run'])
        checkpoint = max(source.glob('model_*.pt'), key=lambda p: int(p.stem.split('_')[1]))
        # Refuse partial bases: stage two must only run after a successful full base.
        if int(checkpoint.stem.split('_')[1]) != args.base_iterations - 1:
          raise RuntimeError(f'Unexpected final base checkpoint: {checkpoint}')
        alias = experiment / f'base_{tag}'
        alias.symlink_to(source, target_is_directory=True)
        command += ['--agent.resume', 'True', '--agent.load-run', alias.name,
                    '--agent.load-checkpoint', checkpoint.name]
        record(status='stage2_running', base_checkpoint=str(checkpoint))
      output = state_dir / f'stage{stage}.log'
      record(**{f'stage{stage}_log': str(output), f'stage{stage}_command': command})
      with output.open('w') as log:
        subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
      runs = list(experiment.glob(f'*_twostage_{tag}_s{stage}'))
      if len(runs) != 1:
        raise RuntimeError(f'Expected exactly one stage {stage} run: {runs}')
      record(**{f'stage{stage}_run': str(runs[0])})
    record(status='training_complete')
  except Exception as exc:
    record(status='failed', error=str(exc))
    raise


if __name__ == '__main__':
  main()
