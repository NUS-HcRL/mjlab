"""Roll a policy in mjlab from ONE ros2 takeover row and compare joint trajectories with
the ros2 recording of the same run (pm_data.npy, 500 Hz: t, base xyz, quat wxyz, 24 joints).
Usage: rollout_compare.py <ckpt> <one_row_csv> <ros2_run_dir> [--dt 0.005]"""
import argparse, csv, importlib, math, os, sys, numpy as np, torch, mjlab.tasks  # noqa
sys.path.insert(0, "/home/romoya-1/SpringWang/mjlab/scripts_eval")
from eval_substep_contact import Actor
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg
ap = argparse.ArgumentParser(); ap.add_argument("ckpt"); ap.add_argument("row"); ap.add_argument("run")
ap.add_argument("--dt", type=float, default=0.005); ap.add_argument("--ros2_dyn", action="store_true"); ap.add_argument("--ros2_effort", action="store_true"); ap.add_argument("--envs", type=int, default=32)
ap.add_argument("--ros2_contact", action="store_true")
a = ap.parse_args(); dev = "cuda:0"
cfg = load_env_cfg("Mjlab-Falling-Flat-PM1-AMP-Scratch-1"); cfg.scene.num_envs = a.envs
dec = int(round(0.02 / a.dt)); cfg.sim.mujoco.timestep = a.dt; cfg.decimation = dec
if a.ros2_dyn:
  import copy, dataclasses
  rc = copy.deepcopy(cfg.scene.entities["robot"])
  rc.articulation = dataclasses.replace(rc.articulation, actuators=tuple(
    dataclasses.replace(x, frictionloss=0.8, **({"armature": 0.039175} if abs(x.armature - 0.0067) < 1e-6 else {}))
    for x in rc.articulation.actuators))
  cfg.scene.entities = {**cfg.scene.entities, "robot": rc}
if a.ros2_contact:
  import dataclasses
  from mjlab.asset_zoo.robots.engineai_pm01 import pm01_8 as _P
  _o = cfg.scene.entities["robot"]
  cfg.scene.entities = {**cfg.scene.entities, "robot": dataclasses.replace(_o, spec_fn=_P.PM_ROS2_CONTACT_ROBOT_CFG.spec_fn, collisions=_P.PM_ROS2_CONTACT_ROBOT_CFG.collisions)}
  cfg.sim.nconmax = 120
rb = cfg.events["reset_base"].params; rb["motion_files"] = (a.row,); rb["data_probability"] = 1.0; rb["data_category_probabilities"] = {}
for k in ("push_robot", "slip_friction"): cfg.events.pop(k, None)
cfg.curriculum.pop("reset_force_pulse", None)
env = ManagerBasedRlEnv(cfg=cfg, device=dev); env.common_step_counter = 10**9
actor = Actor(torch.load(a.ckpt, map_location=dev, weights_only=False)["model_state_dict"]).to(dev).eval()
obs, _ = env.reset(); rob = env.scene["robot"]; jn = list(rob.joint_names)
_m = env.sim.mj_model; _j = [i for i in range(_m.njnt) if _m.joint(i).name.endswith("J13_SHOULDER_PITCH_L")][0]
if a.ros2_effort:  # ros2 sim actuator limits are the XML ones (164 / 52); the 131.2 / 36.4 caps are only q_des clipping at 100 Hz
  ids = torch.arange(env.num_envs, device=dev, dtype=torch.int)
  for act in rob.actuators:
    lim = 164.0 if act.cfg.effort_limit > 100 else 52.0
    c = act.ctrl_ids
    env.sim.model.actuator_forcerange[ids[:, None], c, 0] = -lim
    env.sim.model.actuator_forcerange[ids[:, None], c, 1] = lim
print("shoulder armature", _m.dof_armature[_m.jnt_dofadr[_j]], "frictionloss", _m.dof_frictionloss[_m.jnt_dofadr[_j]])
T = 60; traj = np.zeros((T + 1, a.envs, 24)); bz = np.zeros((T + 1, a.envs))
traj[0] = rob.data.joint_pos.cpu().numpy(); bz[0] = rob.data.root_link_pos_w[:, 2].cpu().numpy()
with torch.no_grad():
  for t in range(T):
    obs, *_ = env.step(actor(obs["policy"]))
    traj[t + 1] = rob.data.joint_pos.cpu().numpy(); bz[t + 1] = rob.data.root_link_pos_w[:, 2].cpu().numpy()
pm = np.load(os.path.join(a.run, "pm_data.npy"))
sw = [float(r["timestamp"]) for r in csv.DictReader(open(os.path.join(a.run, "policy_switch.csv"))) if r["to_mode"].strip('"') == "amp"][0]
ts = np.arange(T + 1) * 0.02
idx = np.clip(np.searchsorted(pm[:, 0], sw + ts), 0, len(pm) - 1)
ros_q = pm[idx, 8:32]; ros_z = pm[idx, 3]
mj = traj.mean(1)
print("joint order check (mjlab):", jn)
print("max |mjlab_mean - ros2| per joint over 1.2 s (rad):")
err = np.abs(mj - ros_q).max(0)
for k in np.argsort(-err)[:8]:
  print(f"  {jn[k]:22s} {err[k]:.2f}  ros2 range [{ros_q[:, k].min():+.2f},{ros_q[:, k].max():+.2f}]  mjlab range [{mj[:, k].min():+.2f},{mj[:, k].max():+.2f}]  mjlab env-spread {traj[:, :, k].std(1).max():.2f}")
for t in (0, 5, 10, 15, 17, 20, 30):
  print(f"t={ts[t]:.2f} base_z ros2 {ros_z[t]:.2f} mjlab {bz[t].mean():.2f} | " + " ".join(f"{jn[k][:14]} r{ros_q[t, k]:+.2f}/m{mj[t, k]:+.2f}" for k in np.argsort(-err)[:3]))
