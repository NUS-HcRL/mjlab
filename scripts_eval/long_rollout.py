"""10 s rollout without forbidden-contact termination: does the torso keep slapping after landing?

Usage: long_rollout.py <task> <ckpt> <out.npz>   (SMOKE_ENVS, SEED, ROLL_S)
One checkpoint per process. Episode length is raised past ROLL_S and the forbidden-body
termination is disabled, so every env runs the whole window from its first reset.
Prints per reset category the torso >=400 N hit rate in time windows, hits per env after 2 s,
and torso-height std over 3 s..end (oscillation).
"""
import os, sys, numpy as np, torch, mjlab.tasks  # noqa: F401
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_substep_contact import Actor
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg

dev = "cuda:0"
task, ck, out = sys.argv[1:4]
roll_s = float(os.environ.get("ROLL_S", 10.0))
cfg = load_env_cfg(task)
cfg.scene.num_envs = int(os.environ.get("SMOKE_ENVS", 4096))
cfg.episode_length_s = roll_s + 2.0
cfg.terminations["forbidden_body_contact_force"].params["body_names"] = ()
env = ManagerBasedRlEnv(cfg=cfg, device=dev)
torch.manual_seed(int(os.environ.get("SEED", 0)))
env.common_step_counter = 10**9
actor = Actor(torch.load(ck, map_location=dev, weights_only=False)["model_state_dict"]).to(dev).eval()
obs, _ = env.reset()
td = env._fall_trip_dir.clone(); slip = env._fall_slip_reset_mask.clone()
wp = (env._fall_push_residual_s > 0) & (td == 0) & ~slip
sensor = env.scene["body_contact_force"]
names = []
for s in sensor._slots:
  if s.primary_name not in names: names.append(s.primary_name)
ti = names.index("LINK_TORSO_YAW"); hi = names.index("LINK_HEAD") if "LINK_HEAD" in names else None
robot = env.scene["robot"]
tb = robot.body_names.index("LINK_TORSO_YAW"); pb = robot.body_names.index("LINK_BASE")
n = int(round(roll_s / env.step_dt))
F = torch.zeros(n, env.num_envs, device=dev); Z = torch.zeros_like(F); P = torch.zeros_like(F)
done = torch.zeros(env.num_envs, dtype=torch.bool, device=dev)
with torch.no_grad():
  for k in range(n):
    obs, _, term, trunc, _ = env.step(actor(obs["policy"]))
    F[k] = sensor.data.force[:, ti].norm(dim=-1)
    Z[k] = robot.data.body_link_pos_w[:, tb, 2]; P[k] = robot.data.body_link_pos_w[:, pb, 2]
    done |= term | trunc
F, Z, P = F.cpu().numpy(), Z.cpu().numpy(), P.cpu().numpy()
cats = {"walkpush": wp, "other": (td == 0) & ~slip & ~wp, "slip": slip}
for j, nm in enumerate(["vx+1", "vx-1", "vy+1", "vy-1"], 1): cats["trip " + nm] = td == j
cats = {k: v.cpu().numpy() for k, v in cats.items()}; cats["ALL"] = np.ones(env.num_envs, bool)
np.savez_compressed(out, F=F.astype(np.float16), Z=Z.astype(np.float16), P=P.astype(np.float16),
                    dt=env.step_dt, done=done.cpu().numpy(), **{"cat_" + k: v for k, v in cats.items()})
t = np.arange(1, n + 1) * env.step_dt
hit = F >= 400
# count hits as rising edges (separated events)
edges = hit & ~np.vstack([np.zeros((1, hit.shape[1]), bool), hit[:-1]])
wins = [(0, 1), (1, 3), (3, 5), (5, roll_s)]
print(f"== {ck}  steps={n} dt={env.step_dt}  early-done(nonfinite/invalid)={done.float().mean().item():.3f}")
print(f"  {'cat':10s} {'n':>5s} " + " ".join(f"hit[{a}-{b:g}s]" for a, b in wins) + "  hits/env>2s  torsoZstd3s+  pelvisZ>3s")
for k, m in cats.items():
  row = [hit[(t > a) & (t <= b)][:, m].any(0).mean() for a, b in wins]
  late = edges[t > 2][:, m].sum(0).mean()
  zs = Z[t > 3][:, m].std(0).mean(); pz = P[t > 3][:, m].mean()
  print(f"  {k:10s} {m.sum():5d} " + " ".join(f"{r:11.3f}" for r in row) + f"  {late:10.2f}  {zs:10.3f}  {pz:9.3f}")
