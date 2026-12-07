"""Ten-minute read-only inspection of the two approved fall experiments."""

import csv
from datetime import datetime
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'logs/fall_monitor'


def read(path):
  return json.loads(path.read_text()) if path.is_file() else {}


def inspect(name, manifest, unit, log, run_id, previous):
  state = read(ROOT / manifest)
  result = {'status': state.get('status', 'missing'), 'manifest': str(ROOT / manifest)}
  result['service'] = subprocess.run(['systemctl', '--user', 'is-active', unit],
                                   capture_output=True, text=True).stdout.strip()
  logfile = ROOT / log
  if run_id == 'auto' and not logfile.exists():
    run_id = previous.get('wandb_run_id')
  if logfile.exists():
    with logfile.open('rb') as stream:
      head = stream.read(64000).decode(errors='replace')
      stream.seek(max(0, logfile.stat().st_size - 250_000))
      tail = stream.read().decode(errors='replace')
    if run_id == 'auto':
      ids = re.findall(r'wandb/run-\d+_\d+-([a-z0-9]+)', head)
      run_id = ids[-1] if ids else previous.get('wandb_run_id')
    matches = re.findall(r'Learning iteration\s+(\d+)/(\d+)', tail)
    if matches: result['iteration'], result['iteration_stop'] = map(int, matches[-1])
    eta = re.findall(r'ETA:\s*([^\n]+)', tail)
    if eta: result['eta'] = eta[-1].strip()
    result['log_age_seconds'] = round(time.time() - logfile.stat().st_mtime)
    result['log_error_detected'] = bool(re.search(r'Traceback|OutOfMemoryError|CUDA error', tail))
  if result['status'] == 'running' and result['service'] != 'active':
    result['alert'] = 'manifest says running but service is not active'
  elif result['status'] == 'running' and result.get('log_age_seconds', 0) > 1200:
    result['alert'] = 'training log has not advanced for over 20 minutes'
  elif result['status'] in ('failed', 'complete_with_errors') or result.get('log_error_detected'):
    result['alert'] = 'failure or traceback detected'
  # Refresh active runs; a completed run needs only one successful final refresh.
  result['wandb_run_id'] = run_id
  if not run_id:
    result['wandb_state'] = 'waiting_for_run_metadata'
  elif result['status'] != 'complete' or previous.get('wandb_state') != 'finished':
    command = [sys.executable, str(ROOT / 'scripts/wandb_amp_diagnostics.py'),
               '--run-path', f'1205492990-nus/mjlab/{run_id}', '--tail', '200', '--samples', '5000']
    try:
      with (OUT / f'{name}_wandb.log').open('w') as output:
        subprocess.run(command, cwd=ROOT, stdout=output, stderr=subprocess.STDOUT,
                       timeout=180, check=True)
      run_name = state.get('run_name') or ('front_specialist_20261206' if name == 'front' else 'twostage_20261205_152324_s2_extend10000')
      data = ROOT / 'outputs/wandb_runs/mjlab' / run_name
      result['wandb_state'] = read(data / 'run.json').get('state')
      result['config_sections'] = list(read(data / 'config.json'))
      result['diagnostics_present'] = bool((data / 'diagnostics.md').read_text())
      with (data / 'history.csv').open() as stream:
        rows = list(csv.DictReader(stream))
      result['sampled_history_rows'] = len(rows)
      metrics = ('Loss/accuracy_policy', 'Loss/accuracy_expert', 'Train/style_balance_scale',
                 'Train/mean_task_reward', 'Train/mean_style_reward',
                 'Metrics/lower_then_upper/early_upper_rate',
                 'Metrics/lower_then_upper/timely_upper_rate')
      means = {}
      for key in metrics:
        values = [float(row[key]) for row in rows[-200:] if row.get(key)]
        if values: means[key] = sum(values) / len(values)
      result['tail_200_means'] = means
    except Exception as exc:
      result['wandb_error'] = str(exc)
  else:
    for key in ('wandb_state', 'tail_200_means', 'sampled_history_rows'):
      if key in previous: result[key] = previous[key]
  return result


def main():
  OUT.mkdir(parents=True, exist_ok=True)
  previous = read(OUT / 'latest.json')
  report = {'checked_at': datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
            'interval_minutes': 10, 'experiments': {}, 'evaluations': {}}
  tasks = [
    ('front', 'logs/front_specialist/20261206/status.json', 'mjlab-front-specialist-20261206.service',
     'logs/front_specialist/20261206/train.log', 'ybx83kwu'),
    ('pads', 'logs/two_stage/20261205_152324/pad_extension.json', 'mjlab-two-stage-pad-extend.service',
     'logs/two_stage/20261205_152324/stage2_extension.log', 'sqspsmgz')]
  registered = read(OUT / 'trials.json')
  for trial in registered.get('trials', []):
    tasks.append((trial['name'], trial['manifest'], trial['unit'], trial['log'], 'auto'))
  for name, manifest, unit, log, run_id in tasks:
    report['experiments'][name] = inspect(name, manifest, unit, log, run_id,
                                        previous.get('experiments', {}).get(name, {}))
  evaluations = list((ROOT / 'logs/front_specialist/20261206/evaluation').glob('iter_*/status.json'))
  for trial in registered.get('trials', []):
    evaluations.extend((ROOT / trial['manifest']).parent.glob('evaluation/iter_*/status.json'))
    evaluations.extend((ROOT / trial['manifest']).parent.glob('evaluation/iter_*/eval_stage1_scaled10/status.json'))
  for path in sorted(evaluations):
    state = read(path)
    item = {'status': state.get('status'), 'video_status': state.get('video_status')}
    summary = read(path.with_name('summary.json'))
    if summary:
      item.update(scenario_summary=summary.get('scenario_summary'),
                  vulnerable_ge400N_valid=summary.get('vulnerable_ge400N_valid'))
    if state.get('error'): item['alert'] = state['error']
    key = str(path.relative_to(ROOT / 'logs')).removesuffix('/status.json')
    report['evaluations'][key] = item
  report['free_disk_GiB'] = round(shutil.disk_usage(ROOT).free / 2**30, 1)
  report['alerts'] = [f'{k}: {v["alert"]}' for group in ('experiments', 'evaluations')
                      for k, v in report[group].items() if v.get('alert')]
  if report['free_disk_GiB'] < 50: report['alerts'].append('disk free space below 50 GiB')
  temp = OUT / 'latest.tmp'
  temp.write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n')
  temp.replace(OUT / 'latest.json')
  with (OUT / 'history.jsonl').open('a') as output:
    output.write(json.dumps(report, ensure_ascii=False) + '\n')
  print(json.dumps(report, ensure_ascii=False), flush=True)


if __name__ == '__main__':
  main()
