"""Start the preplanned history contrast only after A0/A1 acceptance completes."""

from datetime import datetime
import fcntl
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
PARENT = ROOT / 'logs/front_observations/20261207'
ENGINE = ROOT.parent / 'engineai_ros2_workspace'


def read(path):
  return json.loads(path.read_text()) if path.exists() else {}


def main():
  lock = (PARENT / 'history_queue.lock').open('w')
  fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
  manifest = PARENT / 'history_queue.json'
  if read(manifest).get('status') == 'launched':
    return
  state = dict(status='waiting_for_A0_A1_acceptance', next_experiment='A2',
               rationale='Preplanned A1 versus A2 contrast; no automatic reward changes or extra iterations')
  def record(**updates):
    state.update(updates, updated_at=datetime.now().astimezone().isoformat())
    temp = manifest.with_suffix('.tmp'); temp.write_text(json.dumps(state, indent=2)+'\n'); temp.replace(manifest)
    print(json.dumps(state), flush=True)
  record()
  try:
    while True:
      training = [read(PARENT / v / 'status.json') for v in ('A0', 'A1')]
      evaluations = [read(PARENT / v / 'evaluation/iter_40999/status.json') for v in ('A0', 'A1')]
      if any(s.get('status') == 'failed' for s in training + evaluations):
        raise RuntimeError('A0/A1 training or acceptance failed; fix it before the next trial')
      if all(s.get('status') == 'complete' for s in training + evaluations):
        break
      time.sleep(20)
    comparison = {}
    for variant in ('A0', 'A1'):
      folder = PARENT / variant / 'evaluation/iter_40999'
      summary = read(folder / 'summary.json')
      orientation = read(folder / 'front_orientation.json')
      validity = summary.get('validity_counts', {})
      if summary.get('formal_trials') != 30 or validity.get('missing_data', 0) or validity.get('invalid_before_push', 0):
        raise RuntimeError(f'Incomplete or invalid acceptance for {variant}: {validity}')
      comparison[variant] = dict(summary=summary, orientation=orientation.get('current'),
                                 checkpoint_sha256=read(folder/'status.json').get('checkpoint_sha256'))
    (PARENT / 'comparison_A0_A1.json').write_text(json.dumps(comparison, indent=2)+'\n')
    if (PARENT / 'A2/status.json').exists():
      raise RuntimeError('A2 already exists; do not duplicate')
    command = ['systemd-run', '--user', '--collect', '--unit=mjlab-frontobs-A2-20261207',
               f'--property=WorkingDirectory={ROOT}', '--setenv=PYTHONUNBUFFERED=1',
               '--setenv=WANDB_ENTITY=1205492990-nus', '--setenv=WANDB_PROJECT=mjlab',
               sys.executable, str(ROOT/'scripts/run_amp_front_ablation.py'), '--variant', 'A2',
               '--root', str(PARENT), '--num-envs', '768', '--iterations', '1000']
    subprocess.run(command, check=True)
    for _ in range(60):
      if (PARENT/'A2/status.json').exists(): break
      time.sleep(1)
    else: raise RuntimeError('A2 training manifest did not appear')
    subprocess.run(['systemd-run', '--user', '--collect', '--unit=mjlab-frontobs-A2-eval-20261207',
                    f'--property=WorkingDirectory={ENGINE}', sys.executable,
                    str(ENGINE/'scripts/mjlab_amp_eval/queue_front_specialist.py'),
                    '--training-status', str(PARENT/'A2/status.json'), '--checkpoints', '40999',
                    '--start-iteration', '40000', '--tag-prefix', 'frontobs_20261207_A2',
                    '--serialize', '--fixed-auto-delay', '4.0'], check=True)
    registry = ROOT / 'logs/fall_monitor/trials.json'
    saved = read(registry)
    saved['trials'] = [t for t in saved.get('trials', []) if t['name'] != 'frontobs_A2']
    saved['trials'].append(dict(name='frontobs_A2', manifest=str(PARENT/'A2/status.json'),
                                log=str(PARENT/'A2/train.log'), unit='mjlab-frontobs-A2-20261207.service'))
    temp = registry.with_suffix('.tmp'); temp.write_text(json.dumps(saved, indent=2)+'\n'); temp.replace(registry)
    record(status='launched', comparison=str(PARENT/'comparison_A0_A1.json'))
  except Exception as exc:
    record(status='failed', error=str(exc)); raise


if __name__ == '__main__':
  main()
