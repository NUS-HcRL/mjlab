"""Stability / speed probe of a fall env: zero, random or policy actions for N steps.

Reports NaN / invalid_physics / termination counts, contact-buffer use (nacon vs naconmax,
max nefc per world vs njmax), max contact sensor forces, env steps/s and GPU memory.

Usage: python scripts_eval/ros2phys_stability.py --task <id> [--num_envs 256] [--steps 2000]
         [--actions zero|random|policy] [--ckpt model.pt] [--iters N --ls_iters M]
"""
import argparse
import os
import subprocess
import sys
import time

import numpy as np
import torch

import mjlab.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def gpu_mem_mib() -> float:
  out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                       capture_output=True, text=True).stdout
  for line in out.strip().splitlines():
    pid, mem = [x.strip() for x in line.split(",")]
    if int(pid) == os.getpid():
      return float(mem)
  return float("nan")


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--task", required=True)
  ap.add_argument("--num_envs", type=int, default=256)
  ap.add_argument("--steps", type=int, default=2000)
  ap.add_argument("--actions", default="zero", choices=("zero", "random", "policy"))
  ap.add_argument("--ckpt", default="")
  ap.add_argument("--iters", type=int, default=0, help="override solver iterations")
  ap.add_argument("--ls_iters", type=int, default=0)
  ap.add_argument("--tol", type=float, default=0.0)
  ap.add_argument("--dt", type=float, default=0.0, help="override timestep (decimation keeps 0.02 s)")
  ap.add_argument("--integrator", default="")
  ap.add_argument("--nconmax", type=int, default=0)
  ap.add_argument("--njmax", type=int, default=0)
  ap.add_argument("--random_scale", type=float, default=1.0)
  ap.add_argument("--device", default="cuda:0")
  a = ap.parse_args()

  cfg = load_env_cfg(a.task)
  cfg.scene.num_envs = a.num_envs
  if a.iters:
    cfg.sim.mujoco.iterations = a.iters
  if a.ls_iters:
    cfg.sim.mujoco.ls_iterations = a.ls_iters
  if a.tol:
    cfg.sim.mujoco.tolerance = a.tol
  if a.dt:
    cfg.sim.mujoco.timestep = a.dt
    cfg.decimation = int(round(0.02 / a.dt))
    for s in cfg.scene.sensors:
      if getattr(s, "peak_force_substeps", 0):
        s.peak_force_substeps = cfg.decimation
  if a.integrator:
    cfg.sim.mujoco.integrator = a.integrator
  if a.nconmax:
    cfg.sim.nconmax = a.nconmax
  if a.njmax:
    cfg.sim.njmax = a.njmax
  env = ManagerBasedRlEnv(cfg=cfg, device=a.device)
  env.common_step_counter = 10**9
  m = env.sim.mj_model
  print(f"task {a.task} envs {a.num_envs} dt {m.opt.timestep} decimation {cfg.decimation} integrator {m.opt.integrator} "
        f"cone {m.opt.cone} iters {m.opt.iterations} ls {m.opt.ls_iterations} tol {m.opt.tolerance} ccd {m.opt.ccd_iterations} "
        f"nconmax {cfg.sim.nconmax} njmax {cfg.sim.njmax}", flush=True)
  actor = None
  if a.actions == "policy":
    from eval_substep_contact import Actor
    actor = Actor(torch.load(a.ckpt, map_location=a.device, weights_only=False)["model_state_dict"]).to(a.device).eval()
  obs, _ = env.reset()
  wd = env.sim.wp_data
  naconmax = int(wd.naconmax) if hasattr(wd, "naconmax") else -1
  sensor = env.scene["body_contact_force"]
  tm = env.termination_manager
  term_counts = {n: 0 for n in tm.active_terms}
  max_nacon = 0
  max_nefc = 0
  fmax = 0.0
  nonfinite_obs = 0
  episodes = 0
  t0 = None
  na = env.action_manager.total_action_dim
  with torch.no_grad():
    for t in range(a.steps):
      if t == 20:
        torch.cuda.synchronize()
        t0 = time.time()
      if actor is not None:
        act = actor(obs["policy"])
      elif a.actions == "random":
        act = a.random_scale * torch.randn(a.num_envs, na, device=a.device)
      else:
        act = torch.zeros(a.num_envs, na, device=a.device)
      obs, rew, term, trunc, extras = env.step(act)
      for n in term_counts:
        term_counts[n] += int(tm.get_term(n).sum().item())
      episodes += int((term | trunc).sum().item())
      if t % 10 == 0:
        max_nacon = max(max_nacon, int(wd.nacon.numpy()[0]))
        max_nefc = max(max_nefc, int(wd.nefc.numpy().max()))
        f = torch.linalg.vector_norm(sensor.data.force, dim=-1)
        f = f[torch.isfinite(f)]
        if f.numel():
          fmax = max(fmax, float(f.max()))
        nonfinite_obs += int((~torch.isfinite(obs["policy"])).any(dim=-1).sum())
  torch.cuda.synchronize()
  el = time.time() - t0
  sps = (a.steps - 20) * a.num_envs / el
  print(f"env steps/s {sps:.0f}  ({(a.steps - 20) / el:.1f} vec-steps/s, {el:.1f}s)  GPU mem {gpu_mem_mib():.0f} MiB  "
        f"torch max alloc {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB")
  print(f"episodes ended {episodes}; terminations: {term_counts}")
  print(f"nonfinite policy obs rows {nonfinite_obs}; max contact sensor |f| {fmax:.0f} N")
  print(f"max nacon (all worlds) {max_nacon} / naconmax {naconmax} (per world avg {max_nacon / a.num_envs:.1f}); "
        f"max nefc per world {max_nefc} / njmax {cfg.sim.njmax}")


if __name__ == "__main__":
  main()
