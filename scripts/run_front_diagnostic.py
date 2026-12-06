"""Persistent front-specialist continuation alongside the unchanged pad pipeline."""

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
  parser.add_argument("--output", type=Path, required=True)
  parser.add_argument("--num-envs", type=int, default=768)
  parser.add_argument("--iterations", type=int, default=6000)
  args = parser.parse_args()
  root = Path(__file__).resolve().parents[1]
  os.chdir(root)
  out = args.output.resolve(); out.mkdir(parents=True, exist_ok=True)
  lock = (out / "train.lock").open("w")
  fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
  status = out / "status.json"
  if status.exists() and json.loads(status.read_text()).get("status") == "complete":
    raise RuntimeError("This diagnostic already completed")
  source = root / "logs/rsl_rl/pm1_falling_amp_two_stage_s1/2026-12-05_15-23-27_twostage_20261205_152324_s1"
  checkpoint = source / "model_39999.pt"
  name = "front_specialist_20261206"
  experiment = root / "logs/rsl_rl/pm1_falling_amp_two_stage_front"
  experiment.mkdir(exist_ok=True)
  alias = experiment / "base_20261206"
  if not alias.exists(): alias.symlink_to(source, target_is_directory=True)
  state = dict(status="starting", run_name=name, source_checkpoint=str(checkpoint),
               checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
               base_iteration=39999, iterations=args.iterations, num_envs=args.num_envs,
               experiment=str(experiment), git_commit=subprocess.check_output(
                 ["git", "rev-parse", "HEAD"], text=True).strip())
  def record(**updates):
    state.update(updates, updated_at=datetime.now().astimezone().isoformat())
    temp = status.with_suffix(".tmp")
    temp.write_text(json.dumps(state, indent=2) + "\n"); temp.replace(status)
    print(json.dumps(state), flush=True)
  command = [sys.executable, str(root / "scripts/train_front_specialist.py"),
             "--reset-dir", str(out / "reset_data"), "--env.scene.num-envs", str(args.num_envs),
             "--agent.max-iterations", str(args.iterations), "--agent.logger", "wandb",
             "--agent.run-name", name, "--agent.resume", "True",
             "--agent.load-run", "base_20261206", "--agent.load-checkpoint", "model_39999.pt",
             "--agent.load-optimizer", "False"]
  record(status="running", command=command, log=str(out / "train.log"))
  try:
    with (out / "train.log").open("w") as log:
      subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
    runs = list(experiment.glob(f"*_{name}"))
    if len(runs) != 1: raise RuntimeError(f"Expected exactly one run: {runs}")
    record(status="complete", run=str(runs[0]))
  except Exception as exc:
    record(status="failed", error=str(exc)); raise


if __name__ == "__main__":
  main()
