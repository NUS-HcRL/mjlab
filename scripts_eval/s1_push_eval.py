"""mjlab replica of the ros2 S1 standing push, at a chosen physics timestep.

Every env starts from a stable standing state (no data resets, no random pushes, normal
friction), gets 200 N for 0.4 s on LINK_TORSO_YAW in one of 8 directions (relative to
its heading; env i -> direction i % 8), and the policy acts from t=0 (no walking
controller, unlike ros2). Peak (all-substep) ground force on head/torso/hands over the
episode; no forbidden-contact termination.
Usage: s1_push_eval.py <ckpt> [--dt 0.005] [--envs 1024] [--task ...] [--seconds 4]
"""
import argparse, math, os, sys, torch, mjlab.tasks  # noqa
sys.path.insert(0, "/home/romoya-1/SpringWang/mjlab/scripts_eval")
from eval_substep_contact import Actor
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg
from mjlab.tasks.fall.mdp.rewards import _get_sensor_body_names

ap = argparse.ArgumentParser()
ap.add_argument("ckpt"); ap.add_argument("--dt", type=float, default=0.005)
ap.add_argument("--envs", type=int, default=1024); ap.add_argument("--seconds", type=float, default=4.0)
ap.add_argument("--task", default="Mjlab-Falling-Flat-PM1-AMP-Scratch-1")
ap.add_argument("--takeover", default="", help="reset CSV of ros2 takeover states (walkpush-style, with direction); replaces the manual push")
ap.add_argument("--ros2_dyn", action="store_true", help="use the ros2 sim joint dynamics: Q25 armature 0.039175, frictionloss 0.8 on all joints")
ap.add_argument("--ros2_geom", action="store_true", help="ros2 mesh collision geometry (PM_ROS2_GEOM_ROBOT_CFG)")
ap.add_argument("--ros2_contact", action="store_true", help="ros2 mesh geometry + ros2 contact params (PM_ROS2_CONTACT_ROBOT_CFG)")
ap.add_argument("--body_frame", action="store_true", help="push in the torso frame like the ros2 sim (rotates with the torso)")
ap.add_argument("--force", type=float, default=200.0); ap.add_argument("--push_s", type=float, default=0.4)
a = ap.parse_args()
dev = os.environ.get("DEV", "cuda:0")
cfg = load_env_cfg(a.task)
cfg.scene.num_envs = a.envs
dec = int(round(0.02 / a.dt))
cfg.sim.mujoco.timestep = a.dt
cfg.decimation = dec
for s in cfg.scene.sensors:
  if getattr(s, "name", "") == "body_contact_force":
    s.peak_force_substeps = dec
cfg.episode_length_s = a.seconds + 1.0
if a.ros2_dyn:
  import copy, dataclasses
  rob_cfg = copy.deepcopy(cfg.scene.entities["robot"])
  acts = rob_cfg.articulation.actuators
  new = []
  for act in acts:
    kw = {"frictionloss": 0.8}
    if abs(act.armature - 0.0067) < 1e-6:
      kw["armature"] = 0.039175
    new.append(dataclasses.replace(act, **kw))
  rob_cfg.articulation = dataclasses.replace(rob_cfg.articulation, actuators=tuple(new))
  cfg.scene.entities = {**cfg.scene.entities, "robot": rob_cfg}
if a.ros2_geom or a.ros2_contact:
  import dataclasses
  from mjlab.asset_zoo.robots.engineai_pm01 import pm01_8 as _P
  R = _P.PM_ROS2_CONTACT_ROBOT_CFG if a.ros2_contact else _P.PM_ROS2_GEOM_ROBOT_CFG
  old = cfg.scene.entities["robot"]
  new = dataclasses.replace(old, spec_fn=R.spec_fn, collisions=R.collisions)
  cfg.scene.entities = {**cfg.scene.entities, "robot": new}
  cfg.sim.nconmax = 120
rb = cfg.events["reset_base"].params
rb["data_probability"] = 0.0
for k in ("push_robot", "slip_friction") + (() if (a.takeover and not a.body_frame) else ("push_force_pulse",)):
  cfg.events.pop(k, None)
if a.takeover:
  # every env starts from a recorded ros2 takeover state; residual push replayed by push_force_pulse
  rb["motion_files"] = (a.takeover,)
  rb["data_probability"] = 1.0
  rb["data_category_probabilities"] = {}
cfg.curriculum.pop("forbidden_contact_thresholds", None)
for k in cfg.terminations["forbidden_body_contact_force"].params["body_force_thresholds"]:
  cfg.terminations["forbidden_body_contact_force"].params["body_force_thresholds"][k] = 1e9
cfg.curriculum.pop("reset_force_pulse", None)
env = ManagerBasedRlEnv(cfg=cfg, device=dev); env.common_step_counter = 10**9
actor = Actor(torch.load(a.ckpt, map_location=dev, weights_only=False)["model_state_dict"]).to(dev).eval()
obs, _ = env.reset()
rob = env.scene["robot"]
torso = rob.find_bodies(("LINK_TORSO_YAW",))[0]
sensor = env.scene["body_contact_force"]
names = _get_sensor_body_names(sensor)
groups = {"head": ["LINK_HEAD_YAW"], "torso": ["LINK_TORSO_YAW"], "hand": ["LINK_ELBOW_END_L", "LINK_ELBOW_END_R"]}
gidx = {g: [names.index(b) for b in bs] for g, bs in groups.items()}
DIRS = ["forward", "forward_left", "left", "backward_left", "backward", "backward_right", "right", "forward_right"]
ang = torch.tensor([0, 45, 90, 135, 180, 225, 270, 315], device=dev, dtype=torch.float32) * math.pi / 180
q = rob.data.root_link_quat_w  # wxyz
yaw = torch.atan2(2 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]), 1 - 2 * (q[:, 2] ** 2 + q[:, 3] ** 2))
di = torch.arange(env.num_envs, device=dev) % 8
if a.takeover:
  dw = getattr(env, "_fall_last_reset_data_direction_w")
  da = torch.atan2(dw[:, 1], dw[:, 0])  # world-frame push direction (robot yaw ~0 in ros2 logs)
  di = torch.round(torch.remainder(da, 2 * math.pi) / (math.pi / 4)).long() % 8
th = yaw + ang[di]
if a.takeover and a.body_frame:
  # ros2 pushes in the torso frame: horizontal (+-200,0,0)-style vector in body axes for the
  # remaining push time recorded in the takeover row; rotates with the torso as it falls.
  resid = getattr(env, "_fall_push_residual_s").clone()
  rel = da - yaw
  f_local_to = torch.stack([torch.cos(rel), torch.sin(rel), torch.zeros_like(rel)], -1) * a.force
fvec = torch.stack([torch.cos(th), torch.sin(th), torch.zeros_like(th)], -1) * a.force
peak = {g: torch.zeros(env.num_envs, device=dev) for g in groups}
alive = torch.ones(env.num_envs, dtype=torch.bool, device=dev)
# arm extent: max |shoulder pitch| and max horizontal hand-to-torso distance
sh_ids = rob.find_joints((".*SHOULDER_PITCH_L", ".*SHOULDER_PITCH_R"))[0]
hand_ids = rob.find_bodies(("LINK_ELBOW_END_L", "LINK_ELBOW_END_R"))[0]
sh_max = torch.zeros(env.num_envs, device=dev); hand_far = torch.zeros(env.num_envs, device=dev)
push_steps = int(round(a.push_s / 0.02))
with torch.no_grad():
  for t in range(int(a.seconds / 0.02)):
    if a.takeover and a.body_frame:
      from mjlab.utils.lab_api.math import quat_apply as _qa
      fw = _qa(rob.data.body_link_quat_w[:, torso[0]], f_local_to)
      fw = torch.where((t * 0.02 < resid).unsqueeze(-1), fw, torch.zeros_like(fw))
      rob.write_external_wrench_to_sim(fw.unsqueeze(1), torch.zeros_like(fw).unsqueeze(1), body_ids=torso)
    if not a.takeover:
      if a.body_frame:
        if t == 0:
          from mjlab.utils.lab_api.math import quat_apply_inverse, quat_apply
          f_local = quat_apply_inverse(rob.data.body_link_quat_w[:, torso[0]], fvec)
        fw = quat_apply(rob.data.body_link_quat_w[:, torso[0]], f_local)
        f = fw if t < push_steps else torch.zeros_like(fvec)
      else:
        f = fvec if t < push_steps else torch.zeros_like(fvec)
      rob.write_external_wrench_to_sim(f.unsqueeze(1), torch.zeros_like(f).unsqueeze(1), body_ids=torso)
    obs, _, term, trunc, _ = env.step(actor(obs["policy"]))
    fn = torch.linalg.vector_norm(sensor.data.force, dim=-1)
    for g in groups:
      peak[g] = torch.where(alive, torch.maximum(peak[g], fn[:, gidx[g]].amax(-1)), peak[g])
    sh = rob.data.joint_pos[:, sh_ids].abs().amax(-1)
    hd = torch.linalg.vector_norm(rob.data.body_link_pos_w[:, hand_ids, :2] - rob.data.body_link_pos_w[:, torso, :2], dim=-1).amax(-1)
    sh_max = torch.where(alive, torch.maximum(sh_max, sh), sh_max)
    hand_far = torch.where(alive, torch.maximum(hand_far, hd), hand_far)
    alive &= ~(term | trunc)
anyp = torch.stack(list(peak.values()), -1).amax(-1)
print(f"ros2_contact={a.ros2_contact} ros2_geom={a.ros2_geom} ros2_dyn={a.ros2_dyn} dt={a.dt} decimation={dec} envs={env.num_envs} ckpt={a.ckpt.split('/')[-2]}/{a.ckpt.split('/')[-1]}  alive_to_end={int(alive.sum())}")
print(f"{'dir':15s} n   any>=400  head  torso  hand   p90_any(N)  shoulder|q|max  hand-torso xy max")
for k, n in enumerate(DIRS):
  m = di == k
  print(f"{n:15s} {int(m.sum()):3d}  {float((anyp[m] >= 400).float().mean()):.2f}     " +
        "  ".join(f"{float((peak[g][m] >= 400).float().mean()):.2f}" for g in groups) +
        f"   {float(anyp[m].quantile(0.9)):.0f}        {float(sh_max[m].mean()):.2f}           {float(hand_far[m].mean()):.2f}")
print(f"{'ALL':15s} {env.num_envs:3d}  {float((anyp >= 400).float().mean()):.2f}")
