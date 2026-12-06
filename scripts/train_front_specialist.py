"""Register and train an isolated front-only first-stage continuation."""

import argparse
import csv
import json
from pathlib import Path
import sys


def prepare_reset_data(destination: Path) -> dict:
  root = Path(__file__).resolve().parents[1]
  destination.mkdir(parents=True, exist_ok=True)
  source = root / "data/fall_with_obs_history_v3/walkpush_ros2_ft3ft4_20261120.csv"
  with source.open() as stream:
    reader = csv.DictReader(stream)
    fields = reader.fieldnames
    rows = [r for r in reader if r["direction"] in ("forward", "forward_left", "forward_right")]
  counts = {direction: sum(r["direction"] == direction for r in rows)
            for direction in ("forward", "forward_left", "forward_right")}
  if not all(counts.values()):
    raise RuntimeError(f"Incomplete front reset data: {counts}")
  output = destination / source.name
  with output.open("w") as stream:
    writer = csv.DictWriter(stream, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)
  manifest = {"source": str(source), "output": str(output.resolve()), "counts": counts,
              "selection": "exact direction match; no filtering by outcome or force"}
  (destination / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
  return manifest


def main():
  parser = argparse.ArgumentParser()
  parser.add_argument("--reset-dir", type=Path, required=True)
  parser.add_argument("--prepare-only", action="store_true")
  args, remaining = parser.parse_known_args()
  manifest = prepare_reset_data(args.reset_dir)
  print(json.dumps(manifest), flush=True)
  if args.prepare_only:
    return
  import mjlab.tasks  # noqa: F401
  from mjlab.tasks.registry import register_mjlab_task
  from mjlab.tasks.fall.config.pm1.front_specialist import front_specialist_env_cfg, front_specialist_runner_cfg
  from mjlab.rl.mj_amp_runner import MjlabAmpOnPolicyRunner
  from mjlab.scripts.train import main as train_main
  cfg = front_specialist_env_cfg((manifest["output"],))
  task = "Mjlab-Falling-Flat-PM1-AMP-Front-Specialist"
  register_mjlab_task(task_id=task, env_cfg=cfg, play_env_cfg=cfg,
                      rl_cfg=front_specialist_runner_cfg(), runner_cls=MjlabAmpOnPolicyRunner)
  sys.argv = [sys.argv[0], task, *remaining]
  train_main()


if __name__ == "__main__":
  main()
