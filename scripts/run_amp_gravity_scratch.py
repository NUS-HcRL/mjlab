"""Freeze eight experts and persist a from-zero 40k first-stage PPO/AMP run."""

import argparse
from datetime import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np


def freeze_references(destination):
  from mjlab.tasks.fall.config.pm1.two_stage import latest_direction_motions
  root = Path(__file__).resolve().parents[1]
  destination.mkdir(parents=True, exist_ok=True)
  files = []
  for original in latest_direction_motions():
    source = root / 'motion_file/pm_fall4_handlift:v0' / Path(original).name
    arrays = dict(np.load(source))
    if not all(np.isfinite(v).all() for v in arrays.values()):
      raise ValueError(f'Nonfinite reference: {source}')
    if arrays['joint_pos'].shape[-1] != 24 or float(np.asarray(arrays['fps']).reshape(-1)[0]) <= 0:
      raise ValueError(f'Unexpected reference layout: {source}')
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    target = destination / source.name
    if target.exists() and hashlib.sha256(target.read_bytes()).hexdigest() != digest:
      raise RuntimeError(f'Would overwrite a different frozen reference: {target}')
    if not target.exists(): shutil.copy2(source, target)
    files.append(dict(name=source.name, source=str(source), sha256=digest,
                      frames=len(arrays['joint_pos']), fps=float(np.asarray(arrays['fps']).reshape(-1)[0])))
  (destination / 'manifest.json').write_text(json.dumps(dict(files=files,
    policy='maximum numbered clip per direction; handlift derivatives preserved byte-for-byte'), indent=2)+'\n')
  return files


def main():
  parser = argparse.ArgumentParser()
  parser.add_argument('--output', type=Path, required=True)
  parser.add_argument('--num-envs', type=int, default=6144)
  parser.add_argument('--prepare-only', action='store_true')
  args = parser.parse_args()
  root = Path(__file__).resolve().parents[1]; os.chdir(root)
  out = args.output.resolve(); out.mkdir(parents=True, exist_ok=True)
  lock = (out/'training.lock').open('w'); fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
  files = freeze_references(out/'experts')
  if args.prepare_only:
    print(json.dumps(files)); return
  status = out/'status.json'
  if status.exists(): raise RuntimeError('An existing training manifest must not be overwritten')
  name = 'gravity_scratch_20261207_seed42'
  experiment = root/'logs/rsl_rl/pm1_falling_amp_two_stage_gravity_scratch'
  state = dict(status='starting', tag='gravityscratch_20261207', run_name=name,
               experiment=str(experiment), initialization='random', source_checkpoint=None,
               num_envs=args.num_envs, iterations=40000, start_iteration=0, final_iteration=39999,
               seed=42, reference_manifest=str(out/'experts/manifest.json'),
               settings={'base_iterations': 40000},
               git_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip())
  def record(**updates):
    state.update(updates, updated_at=datetime.now().astimezone().isoformat())
    temp=status.with_suffix('.tmp'); temp.write_text(json.dumps(state,indent=2)+'\n');temp.replace(status)
    print(json.dumps(state),flush=True)
  command=[sys.executable,str(root/'scripts/train_amp_gravity_scratch.py'),
           '--reference-dir',str(out/'experts'),'--env.scene.num-envs',str(args.num_envs),
           '--agent.max-iterations','40000','--agent.logger','wandb',
           '--agent.run-name',name,'--agent.resume','False']
  record(status='running', command=command, log=str(out/'train.log'))
  try:
    with (out/'train.log').open('w') as log:
      subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True)
    runs=list(experiment.glob('*_'+name))
    if len(runs)!=1 or not (runs[0]/'model_39999.pt').exists():
      raise RuntimeError('Final run/checkpoint missing')
    record(status='complete',run=str(runs[0]),stage1_run=str(runs[0]))
  except Exception as exc:
    record(status='failed',error=str(exc));raise


if __name__=='__main__':
  main()
