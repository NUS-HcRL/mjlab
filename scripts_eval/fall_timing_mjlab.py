"""How fast does a policy fall in mjlab, and does it hold the kneel? (compare with ros2 runs)

Rolls out the deterministic policy with the final curricula (Q25 70 %, strongest push pulses) and
records the root (LINK_BASE) height and tilt of each env's first episode. Per fall:
  t0    = first step with tilt > 10 deg (ros2 switches at 8-17 deg),
  t_low = first step after t0 with root height < 0.35 m,
  kneel = time spent with root height in [0.36, 0.50] m between t0 and t_low,
  dir   = lean direction at tilt 30 deg in the heading frame (forward / backward / side).
Usage: fall_timing_mjlab.py <ckpt> [task]   env: ENVS (1024), STEPS (300)
"""
import os, sys, numpy as np, torch, mjlab.tasks  # noqa
sys.path.insert(0, "/home/romoya-1/SpringWang/mjlab/scripts_eval")
from eval_substep_contact import Actor
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg
dev = "cuda:0"
cfg = load_env_cfg(sys.argv[2] if len(sys.argv) > 2 else "Mjlab-Falling-Flat-PM1-AMP")
cfg.scene.num_envs = int(os.environ.get("ENVS", 1024))
env = ManagerBasedRlEnv(cfg=cfg, device=dev); env.common_step_counter = 10**9
actor = Actor(torch.load(sys.argv[1], map_location=dev, weights_only=False)["model_state_dict"]).to(dev).eval()
obs, _ = env.reset()
robot = env.scene["robot"]
T = int(os.environ.get("STEPS", 300)); N = env.num_envs
H = np.full((T, N), np.nan); Q = np.full((T, N, 4), np.nan)
alive = torch.ones(N, dtype=torch.bool, device=dev)
with torch.no_grad():
  for t in range(T):
    h = robot.data.root_link_pos_w[:, 2].clone(); q = robot.data.root_link_quat_w.clone()
    m = alive.cpu().numpy()
    H[t, m] = h.cpu().numpy()[m]; Q[t, m] = q.cpu().numpy()[m]
    obs, _, term, trunc, _ = env.step(actor(obs["policy"]))
    alive &= ~(term | trunc)
dt = env.step_dt
w, x, y, z = (Q[..., i] for i in range(4))
tilt = np.degrees(np.arccos(np.clip(1 - 2 * (x * x + y * y), -1, 1)))
# body z axis in world, rotated into the heading (yaw) frame
zx, zy = 2 * (x * z + w * y), 2 * (y * z - w * x)
yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
fx = np.cos(yaw) * zx + np.sin(yaw) * zy; fy = -np.sin(yaw) * zx + np.cos(yaw) * zy
rows = []
for e in range(N):
  i0 = np.where(tilt[:, e] > 10)[0]
  if not len(i0): continue
  i0 = i0[0]; il = np.where(H[i0:, e] < 0.35)[0]
  if not len(il): continue
  il = i0 + il[0]; i30 = np.where(tilt[i0:, e] > 30)[0]
  i30 = i0 + (i30[0] if len(i30) else 0)
  ang = np.degrees(np.arctan2(fy[i30, e], fx[i30, e]))
  d = "forward" if abs(ang) < 45 else "backward" if abs(ang) > 135 else "side"
  kneel = ((H[i0:il, e] > 0.36) & (H[i0:il, e] < 0.50)).sum() * dt
  rows.append((d, (il - i0) * dt, kneel, H[i0, e]))
print(f"{sys.argv[1]}  dt={dt:.3f}s  falls={len(rows)}/{N}")
for d in ("forward", "side", "backward"):
  r = np.array([[a, b, c] for dd, a, b, c in rows if dd == d])
  if len(r):
    print(f"  {d:8s} n={len(r):4d}  t0->h<0.35: median {np.median(r[:,0]):.2f}s (p10 {np.percentile(r[:,0],10):.2f}, p90 {np.percentile(r[:,0],90):.2f})"
          f"  kneel(0.36-0.50m): median {np.median(r[:,1]):.2f}s, >=0.2s in {np.mean(r[:,1]>=0.2)*100:.0f}%  h@t0 {np.median(r[:,2]):.2f}")
