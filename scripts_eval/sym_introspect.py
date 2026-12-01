"""Print obs/action layout of the Pads3 fall task (for mirror-symmetry mapping)."""
import importlib, os, sys, torch, numpy as np, mjlab.tasks  # noqa
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg
task = sys.argv[1] if len(sys.argv) > 1 else "Mjlab-Falling-Flat-PM1-AMP-Contact-Peak-Finetune-Scenario-8-Pads3"
cfg = load_env_cfg(task); cfg.scene.num_envs = 4
env = ManagerBasedRlEnv(cfg=cfg, device=os.environ.get("DEV", "cuda:0"))
om = env.observation_manager
for g, names in om.active_terms.items():
  print(g, list(zip(names, om.group_obs_term_dim[g])), om.group_obs_dim[g])
rob = env.scene["robot"]
print("joints", list(rob.joint_names))
print("default", rob.data.default_joint_pos[0].cpu().numpy().round(4).tolist())
am = env.action_manager
for n in am.active_terms:
  t = am.get_term(n); print("action", n, t.action_dim, getattr(t, "_scale", None), getattr(t, "_offset", None))
m = env.sim.mj_model
print("sensors", [m.sensor(i).name for i in range(m.nsensor)])
for i in range(m.nsite):
  if "imu" in m.site(i).name: print("site", m.site(i).name, m.site_pos[i], m.site_quat[i], m.body(m.site_bodyid[i]).name)
print("body0..", [m.body(i).name for i in range(m.nbody)])
for k in ("amp",):
  print("amp cfg", getattr(cfg, "amp", None))
