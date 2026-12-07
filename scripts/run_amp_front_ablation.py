"""Persistent execution manifest for one matched-budget AMP observation trial."""

import argparse
from datetime import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


def main():
  parser = argparse.ArgumentParser()
  parser.add_argument('--variant', choices=('A0', 'A1', 'A2'), required=True)
  parser.add_argument('--root', type=Path, required=True)
  parser.add_argument('--num-envs', type=int, default=768)
  parser.add_argument('--iterations', type=int, default=1000)
  args = parser.parse_args()
  root = Path(__file__).resolve().parents[1]; os.chdir(root)
  parent = args.root.resolve(); out = parent / args.variant; out.mkdir(parents=True, exist_ok=True)
  lock = (out / 'training.lock').open('w'); fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
  status = out / 'status.json'
  if status.exists(): raise RuntimeError('Existing trial manifest; do not overwrite a run')
  source = root / 'logs/rsl_rl/pm1_falling_amp_two_stage_s1/2026-12-05_15-23-27_twostage_20261205_152324_s1/model_39999.pt'
  name = f'frontobs_20261207_{args.variant}_seed42'
  experiment = root / 'logs/rsl_rl' / f'pm1_falling_amp_two_stage_frontobs_{args.variant}'
  experiment.mkdir(exist_ok=True)
  alias = experiment / 'base_39999'
  if not alias.exists(): alias.symlink_to(source.parent, target_is_directory=True)
  state = dict(status='starting', variant=args.variant, run_name=name, experiment=str(experiment),
               source_checkpoint=str(source), checkpoint_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
               start_iteration=40000, final_iteration=40000+args.iterations-1,
               iterations=args.iterations, num_envs=args.num_envs, seed=42,
               additional_environment_steps=args.iterations*args.num_envs*30,
               expert_manifest=str(parent / 'experts/manifest.json'),
               git_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip())
  def record(**updates):
    state.update(updates, updated_at=datetime.now().astimezone().isoformat())
    temp = status.with_suffix('.tmp'); temp.write_text(json.dumps(state, indent=2)+'\n'); temp.replace(status)
    print(json.dumps(state), flush=True)
  command = [sys.executable, str(root / 'scripts/train_amp_front_ablation.py'),
             '--variant', args.variant, '--bundle', str(parent / 'experts'), '--reset-dir', str(out / 'reset_data'),
             '--env.scene.num-envs', str(args.num_envs), '--agent.max-iterations', str(args.iterations),
             '--agent.logger', 'wandb', '--agent.run-name', name, '--agent.resume', 'True',
             '--agent.load-run', 'base_39999', '--agent.load-checkpoint', 'model_39999.pt',
             '--agent.load-optimizer', 'False']
  record(status='running', command=command, log=str(out / 'train.log'))
  try:
    with (out / 'train.log').open('w') as log:
      subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
    runs = list(experiment.glob('*_' + name))
    if len(runs) != 1: raise RuntimeError(f'Expected one run: {runs}')
    final = runs[0] / f'model_{state["final_iteration"]}.pt'
    if not final.is_file(): raise RuntimeError(f'Missing final checkpoint: {final}')
    record(status='complete', run=str(runs[0]), final_checkpoint=str(final))
  except Exception as exc:
    record(status='failed', error=str(exc)); raise


if __name__ == '__main__':
  main()
