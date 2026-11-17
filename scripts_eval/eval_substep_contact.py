"""Evaluate a fall policy in the mjlab training env, measuring contact force per physics substep.

Compares, per episode, the peak ground-contact force on vulnerable links as seen by
  (a) every physics substep  (what really happens)
  (b) the last substep of each env step (what rewards/terminations currently see)

Usage:
  python scripts_eval/eval_substep_contact.py --ckpt <model_xxx.pt> [--num-envs 1024] [--steps 1500]
"""

import argparse

import numpy as np
import torch

import mjlab.tasks  # noqa: F401  (registers tasks)
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg

VULN = ["LINK_HEAD_YAW", "LINK_TORSO_YAW", "LINK_ELBOW_END_L", "LINK_ELBOW_END_R"]


class Actor(torch.nn.Module):
  def __init__(self, sd):
    super().__init__()
    dims = [sd["actor.0.weight"].shape[1], 512, 256, 128, 24]
    layers = []
    for i in range(4):
      layers.append(torch.nn.Linear(dims[i], dims[i + 1]))
      if i < 3:
        layers.append(torch.nn.ELU())
    self.net = torch.nn.Sequential(*layers)
    self.net.load_state_dict({k[len("actor."):]: v for k, v in sd.items() if k.startswith("actor.")})
    self.register_buffer("mean", sd["actor_obs_normalizer._mean"])
    self.register_buffer("std", sd["actor_obs_normalizer._std"])

  def forward(self, x):
    return self.net((x - self.mean) / (self.std + 1e-2))


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--task", default="Mjlab-Falling-Flat-PM1-AMP")
  ap.add_argument("--ckpt", required=True)
  ap.add_argument("--num-envs", type=int, default=1024)
  ap.add_argument("--steps", type=int, default=1500)
  ap.add_argument("--thr", type=float, nargs="+", default=[400.0])
  ap.add_argument("--device", default="cuda:0")
  args = ap.parse_args()

  cfg = load_env_cfg(args.task)
  cfg.scene.num_envs = args.num_envs
  env = ManagerBasedRlEnv(cfg=cfg, device=args.device)
  # Put every step-based curriculum at its final stage (as at the end of training).
  env.common_step_counter = 10**9

  sd = torch.load(args.ckpt, map_location=args.device, weights_only=False)["model_state_dict"]
  actor = Actor(sd).to(args.device).eval()

  sensor = env.scene.sensors["body_contact_force"]
  names = []
  for s in sensor._slots:
    if s.primary_name not in names:
      names.append(s.primary_name)
  idx = torch.tensor([names.index(n) for n in VULN], device=args.device)

  B = args.num_envs
  sub_max_step = torch.zeros(B, len(VULN), device=args.device)
  last_sub = torch.zeros_like(sub_max_step)
  orig_step = env.sim.step

  def step_and_record(*a, **k):
    out = orig_step(*a, **k)
    f = torch.norm(sensor.data.force[:, idx], dim=-1)
    torch.maximum(sub_max_step, f, out=sub_max_step)
    last_sub.copy_(f)  # value at the final substep == what the reward/termination sees
    return out

  env.sim.step = step_and_record

  obs, _ = env.reset()
  ep_sub = torch.zeros(B, len(VULN), device=args.device)
  ep_snap = torch.zeros_like(ep_sub)
  done_sub, done_snap = [], []
  with torch.no_grad():
    for _ in range(args.steps):
      sub_max_step.zero_()
      act = actor(obs["policy"])
      obs, _, term, trunc, _ = env.step(act)
      ep_sub = torch.maximum(ep_sub, sub_max_step)
      ep_snap = torch.maximum(ep_snap, last_sub)
      d = (term | trunc).nonzero().squeeze(-1)
      if len(d):
        done_sub.append(ep_sub[d].cpu())
        done_snap.append(ep_snap[d].cpu())
        ep_sub[d] = 0
        ep_snap[d] = 0

  S = torch.cat(done_sub).numpy()
  P = torch.cat(done_snap).numpy()
  n = len(S)
  print(f"episodes finished: {n}")
  for thr in args.thr:
    print(f"\n== threshold {thr:.0f} N  (fraction of episodes with peak >= thr)")
    print(f"{'link':18s} {'substep-max':>12s} {'snapshot':>10s}")
    for j, l in enumerate(VULN):
      print(f"{l:18s} {np.mean(S[:, j] >= thr):12.3%} {np.mean(P[:, j] >= thr):10.3%}")
    print(f"{'any':18s} {np.mean((S >= thr).any(1)):12.3%} {np.mean((P >= thr).any(1)):10.3%}")
  print("\npeak percentiles (substep-max) p50/p90/p99:")
  for j, l in enumerate(VULN):
    print(f"  {l:18s}", np.round(np.percentile(S[:, j], [50, 90, 99])).astype(int))


if __name__ == "__main__":
  main()
