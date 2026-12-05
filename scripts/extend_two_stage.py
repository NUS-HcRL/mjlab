"""Queue extra pad training behind an already running two-stage pipeline.

The running base is not interrupted. The extension restores the last pad policy,
discriminator and PPO optimizer, retaining the same task and environment count.
"""

import argparse
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('--pipeline-status', type=Path, required=True)
  parser.add_argument('--total-pad-iterations', type=int, default=40_000)
  parser.add_argument('--poll-seconds', type=float, default=30)
  parser.add_argument('--plan-only', action='store_true')
  args = parser.parse_args()
  root = Path(__file__).resolve().parents[1]
  os.chdir(root)
  status_path = args.pipeline_status.resolve()
  source = json.loads(status_path.read_text())
  initial = int(source['settings']['pad_iterations'])
  extra = args.total_pad_iterations - initial
  if extra < 0:
    raise ValueError('Target cannot be shorter than the already queued pad stage')
  manifest = status_path.with_name('pad_extension.json')
  lock = manifest.with_suffix('.lock').open('w')
  fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
  if manifest.exists() and json.loads(manifest.read_text()).get('status') == 'complete':
    print('Extension already completed; refusing to train it twice', flush=True)
    return
  state = {'pipeline_status': str(status_path), 'initial_pad_iterations': initial,
           'additional_pad_iterations': extra, 'total_pad_iterations': args.total_pad_iterations}

  def record(**updates):
    state.update(updates, updated_at=datetime.now().astimezone().isoformat())
    temp = manifest.with_suffix('.tmp')
    temp.write_text(json.dumps(state, indent=2) + '\n')
    temp.replace(manifest)
    print(json.dumps(state), flush=True)

  record(status='planned' if args.plan_only else 'waiting_for_initial_pad_stage')
  if args.plan_only:
    return
  try:
    while source['status'] != 'training_complete':
      if source['status'] in ('failed', 'superseded_before_first_iteration'):
        raise RuntimeError(f"Source pipeline stopped: {source['status']}")
      time.sleep(args.poll_seconds)
      source = json.loads(status_path.read_text())
    if extra == 0:
      record(status='complete')
      return
    source_run = Path(source['stage2_run'])
    checkpoint = max(source_run.glob('model_*.pt'), key=lambda p: int(p.stem.split('_')[1]))
    name = f"twostage_{source['tag']}_s2_extend{args.total_pad_iterations}"
    command = [sys.executable, '-m', 'mjlab.scripts.train',
               'Mjlab-Falling-Flat-PM1-AMP-TwoStage-2',
               '--env.scene.num-envs', str(source['settings']['num_envs']),
               '--agent.max-iterations', str(extra),
               '--agent.logger', source['settings'].get('logger', 'wandb'),
               '--agent.run-name', name,
               '--agent.resume', 'True',
               '--agent.load-run', re.escape(source_run.name) + '$',
               '--agent.load-checkpoint', re.escape(checkpoint.name) + '$',
               '--agent.load-optimizer', 'True']
    output = manifest.with_name('stage2_extension.log')
    record(status='running', checkpoint=str(checkpoint), command=command, log=str(output))
    with output.open('w') as log:
      subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
    runs = list(source_run.parent.glob(f'*_{name}'))
    if len(runs) != 1:
      raise RuntimeError(f'Expected one extension run: {runs}')
    record(status='complete', run=str(runs[0]))
  except Exception as exc:
    record(status='failed', error=str(exc))
    raise


if __name__ == '__main__':
  main()
