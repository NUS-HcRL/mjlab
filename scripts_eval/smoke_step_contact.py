import mujoco, torch, mjlab.tasks
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg
dev = "cuda:0"
cfg = load_env_cfg("Mjlab-Falling-Flat-PM1-AMP-Contact-Peak-Finetune-Scenario")
cfg.scene.num_envs = 512
env = ManagerBasedRlEnv(cfg=cfg, device=dev); env.common_step_counter = 10**9
env.reset()
m = env.sim.mj_model
gx = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "trip_step_x"); gy = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "trip_step_y")
print("contype/conaff step_x", m.geom_contype[gx], m.geom_conaffinity[gx], "body", m.geom_bodyid[gx], "rbound", m.geom_rbound[gx])
foot = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "robot/collision_left_foot"); print("foot contype/conaff", m.geom_contype[foot], m.geom_conaffinity[foot])
td = env._fall_trip_dir; i = int(torch.nonzero(td == 1)[0, 0])
org = env.scene.env_origins[i]
for t in range(60):
    env.step(torch.zeros(env.num_envs, 24, device=dev))
d = env.sim.data
print("geom_xpos step_x (rel) env", i, (d.geom_xpos[i, gx] - org).tolist(), " model pos rel", (env.sim.model.geom_pos[i, gx] - org).tolist())
# count contacts involving step geoms
c = d.contact
geom = c.geom  # [nconmax, 2]
wid = c.worldid
nact = int(d.nacon[0]) if hasattr(d, "nacon") else geom.shape[0]
g = geom[:nact]; w = wid[:nact]
hit = ((g == gx) | (g == gy)).any(-1)
print("active contacts", nact, "with steps:", int(hit.sum()), "worlds:", sorted(set(w[hit].tolist()))[:10], "trip envs:", torch.nonzero(td > 0).squeeze(-1)[:10].tolist())
