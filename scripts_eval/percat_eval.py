"""First-episode forbidden-contact termination per reset category, several checkpoints in one env.

Usage: percat_eval.py <task> <ckpt> [<ckpt> ...]   (SMOKE_ENVS, SEED)
Categories: walkpush (data reset with residual push), slip, trip vx+1/vx-1/vy+1/vy-1,
other (stable-state / remaining pool rows with a base push). Same seed -> same resets per ckpt.
"""
import os, sys, torch, mjlab.tasks  # noqa: F401
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_substep_contact import Actor
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg

dev = "cuda:0"
task, ckpts = sys.argv[1], sys.argv[2:]
cfg = load_env_cfg(task)
cfg.scene.num_envs = int(os.environ.get("SMOKE_ENVS", 4096))
env = ManagerBasedRlEnv(cfg=cfg, device=dev)
for ck in ckpts:
  torch.manual_seed(int(os.environ.get("SEED", 0)))
  env.common_step_counter = 10**9
  sd = torch.load(ck, map_location=dev, weights_only=False)["model_state_dict"]
  actor = Actor(sd).to(dev).eval()
  obs, _ = env.reset()
  td = env._fall_trip_dir.clone(); slip = env._fall_slip_reset_mask.clone()
  wp = (env._fall_push_residual_s > 0) & (td == 0) & ~slip
  hit = torch.zeros(env.num_envs, dtype=torch.bool, device=dev); done = torch.zeros_like(hit)
  with torch.no_grad():
    for _ in range(150):
      obs, _, term, trunc, _ = env.step(actor(obs["policy"]))
      fb = env.termination_manager.get_term("forbidden_body_contact_force")
      hit |= fb & ~done; done |= term | trunc
  groups = {"walkpush": wp, "other": (td == 0) & ~slip & ~wp, "slip": slip}
  for k, n in enumerate(["vx+1", "vx-1", "vy+1", "vy-1"], 1):
    groups["trip " + n] = td == k
  tot = hit.float().mean().item()
  print(f"== {ck}\n  all {tot:.3f}  " + "  ".join(
    f"{n}={hit[s].float().mean().item():.3f}(n{int(s.sum())})" for n, s in groups.items()), flush=True)
