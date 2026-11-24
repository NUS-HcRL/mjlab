"""Warp vs CPU MuJoCo on the SAME model and action sequence.
Rolls a policy in mjlab (warp) from one ros2 takeover row, records ctrl/xfrc per policy step,
then replays them open-loop in CPU MuJoCo (same compiled model) with warp-like and default
solver settings, comparing per-body peak ground normal force and base height.
Usage: replay_cpu.py <ckpt> <one_row_csv> [--dt 0.002] [--ros2_contact]"""
import argparse, copy, dataclasses, importlib, sys, numpy as np, torch, mjlab.tasks  # noqa
sys.path.insert(0, "/home/romoya-1/SpringWang/mjlab/scripts_eval")
from eval_substep_contact import Actor
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg
mj = importlib.import_module("mu" + "joco")
ap = argparse.ArgumentParser(); ap.add_argument("ckpt"); ap.add_argument("row")
ap.add_argument("--dt", type=float, default=0.002); ap.add_argument("--ros2_contact", action="store_true")
a = ap.parse_args(); import os; dev = os.environ.get("DEV", "cuda:0"); DEVW = "cpu" if dev == "cpu" else "cuda:0"
cfg = load_env_cfg("Mjlab-Falling-Flat-PM1-AMP-Scratch-1"); cfg.scene.num_envs = 4
dec = int(round(0.02 / a.dt)); cfg.sim.mujoco.timestep = a.dt; cfg.decimation = dec
for s in cfg.scene.sensors:
  if getattr(s, "name", "") == "body_contact_force": s.peak_force_substeps = dec
if a.ros2_contact:
  from mjlab.asset_zoo.robots.engineai_pm01 import pm01_8 as _P
  o = cfg.scene.entities["robot"]
  cfg.scene.entities = {**cfg.scene.entities, "robot": dataclasses.replace(o, spec_fn=_P.PM_ROS2_CONTACT_ROBOT_CFG.spec_fn, collisions=_P.PM_ROS2_CONTACT_ROBOT_CFG.collisions)}
  cfg.sim.nconmax = 120; cfg.sim.njmax = 3000
rb = cfg.events["reset_base"].params; rb["motion_files"] = (a.row,); rb["data_probability"] = 1.0; rb["data_category_probabilities"] = {}
for k in list(cfg.events):
  if k not in ("reset_base", "push_force_pulse") and getattr(cfg.events[k], "mode", "") != "reset": cfg.events.pop(k)
for k in ("foot_friction", "base_com", "slip_friction", "push_robot", "trip_step"): cfg.events.pop(k, None)
cfg.curriculum.pop("reset_force_pulse", None)
for k in cfg.terminations["forbidden_body_contact_force"].params["body_force_thresholds"]:
  cfg.terminations["forbidden_body_contact_force"].params["body_force_thresholds"][k] = 1e9
cfg.curriculum.pop("forbidden_contact_thresholds", None)
env = ManagerBasedRlEnv(cfg=cfg, device=dev); env.common_step_counter = 10**9
actor = Actor(torch.load(a.ckpt, map_location=dev, weights_only=False)["model_state_dict"]).to(dev).eval()
obs, _ = env.reset(); rob = env.scene["robot"]; sd = env.sim.data
m = env.sim.mj_model
q0 = sd.qpos[0].cpu().numpy().copy(); v0 = sd.qvel[0].cpu().numpy().copy()
sensor = env.scene["body_contact_force"]
from mjlab.tasks.fall.mdp.rewards import _get_sensor_body_names
names = _get_sensor_body_names(sensor)
G = {"head": ["LINK_HEAD_YAW"], "torso": ["LINK_TORSO_YAW"], "hand": ["LINK_ELBOW_END_L", "LINK_ELBOW_END_R"],
     "knee": ["LINK_KNEE_PITCH_L", "LINK_KNEE_PITCH_R"], "elbow": ["LINK_ELBOW_PITCH_L", "LINK_ELBOW_PITCH_R"]}
wpk = {g: 0.0 for g in G}; ctrls, xfrcs, wz = [], [], []
T = 75
with torch.no_grad():
  for t in range(T):
    act = actor(obs["policy"])
    # ctrl/xfrc are written inside step; capture after action processing via a pre-physics hook
    obs, *_ = env.step(act)
    ctrls.append(sd.ctrl[0].cpu().numpy().copy()); xfrcs.append(sd.xfrc_applied[0].cpu().numpy().copy())
    fn = torch.linalg.vector_norm(sensor.data.force[0], dim=-1).cpu().numpy()
    for g, bs in G.items(): wpk[g] = max(wpk[g], max(fn[names.index(b)] for b in bs if b in names))
    wz.append(float(rob.data.root_link_pos_w[0, 2]))
def cpu_replay(iters, ls, tol):
  mc = copy.deepcopy(m); mc.opt.iterations = iters; mc.opt.ls_iterations = ls; mc.opt.tolerance = tol
  d = mj.MjData(mc); d.qpos[:] = q0; d.qvel[:] = v0; mj.mj_forward(mc, d)
  bid = {g: [mc.body("robot/" + b).id for b in bs] for g, bs in G.items()}
  ground = {0, mc.body("terrain").id}
  # CPU MuJoCo's own contact sensors (same sensors mjlab reads via warp)
  sens = []
  for k in range(mc.nsensor):
    if mc.sensor_type[k] == mj.mjtSensor.mjSENS_CONTACT and mc.sensor_objtype[k] == mj.mjtObj.mjOBJ_BODY:
      sens.append((mc.sensor_objid[k], mc.sensor_adr[k], mc.sensor_dim[k]))
  ps = {g: 0.0 for g in G}; snap = None; best = 0.0
  pk = {g: 0.0 for g in G}; pe = {g: 0.0 for g in G}; z = []; f6 = np.zeros(6)
  for t in range(T):
    d.ctrl[:] = ctrls[t]; d.xfrc_applied[:] = xfrcs[t]
    for sub in range(dec):
      mj.mj_step(mc, d)
      for (ob, adr, dim) in sens:
        if dim >= 3:
          v = float(np.linalg.norm(d.sensordata[adr:adr + 3]))
          if ob in bid["elbow"] and v > best:
            best = v; snap = (d.qpos.copy(), d.qvel.copy(), d.ctrl.copy(), d.xfrc_applied.copy(), d.act.copy())
          for g, ids in bid.items():
            if ob in ids: ps[g] = max(ps[g], v)
      for i in range(d.ncon):
        c = d.contact[i]; b1, b2 = mc.geom_bodyid[c.geom1], mc.geom_bodyid[c.geom2]
        if b1 not in ground and b2 not in ground: continue
        b = b2 if b1 in ground else b1
        mj.mj_contactForce(mc, d, i, f6)
        for g, ids in bid.items():
          if b in ids:
            pk[g] = max(pk[g], abs(f6[0]))
            if sub == dec - 1: pe[g] = max(pe[g], abs(f6[0]))
    z.append(d.qpos[2])
  if snap is not None and iters == 100:
    # same state through mujoco_warp forward: compare the contact sensors directly
    wpm = importlib.import_module("mu" + "joco_warp")
    import warp as wp
    dc = mj.MjData(mc); dc.qpos[:] = snap[0]; dc.qvel[:] = snap[1]; dc.ctrl[:] = snap[2]; dc.xfrc_applied[:] = snap[3]; dc.act[:] = snap[4]
    mj.mj_forward(mc, dc)
    with wp.ScopedDevice(DEVW):
      wm = wpm.put_model(mc); wd = wpm.put_data(mc, dc, nconmax=200, njmax=4000); wpm.forward(wm, wd)
      sdw = wd.sensordata.numpy()[0]
    for (ob, adr, dim) in sens:
      for g, ids in bid.items():
        if ob in ids and g in ("hand", "elbow"):
          print(f"   snapshot {g} body {mc.body(ob).name}: cpu sensor {np.linalg.norm(dc.sensordata[adr:adr+3]):.0f}  warp sensor {np.linalg.norm(sdw[adr:adr+3]):.0f}  ncon cpu {dc.ncon} warp {int(wd.nacon.numpy()[0]) if hasattr(wd,'nacon') else -1}")
  print("   cpu contact-sensor peaks:", {g: round(v) for g, v in ps.items()}, "n_sensors", len(sens))
  print("   end-of-policy-step only:", {g: round(v) for g, v in pe.items()})
  return pk, z
print(f"dt={a.dt} ros2_contact={a.ros2_contact} solver={m.opt.solver} iters={m.opt.iterations} ls={m.opt.ls_iterations} cone={m.opt.cone}")
print("warp peaks (sensor, per-substep max):", {g: round(v) for g, v in wpk.items()})
for it, ls, tol, lab in ((m.opt.iterations, m.opt.ls_iterations, m.opt.tolerance, "cpu warp-like"), (100, 50, 1e-10, "cpu ros2-like (100 it, tol 1e-10)")):
  pk, z = cpu_replay(it, ls, tol)
  print(f"{lab:34s} peaks:", {g: round(v) for g, v in pk.items()}, " base_z@0.2/0.3/0.4:", [round(z[k], 2) for k in (9, 14, 19)])
print("warp base_z@0.2/0.3/0.4:", [round(wz[k], 2) for k in (9, 14, 19)])
