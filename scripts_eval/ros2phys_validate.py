"""Validate mjlab contact physics against the ros2 acceptance sim (CPU MuJoCo, pm_v2_mesh.xml).

Stages (outputs under --dir):
  record      GPU, Ros2Phys env: ft12pads3 closed loop from N reset states (data / stable resets
              + push pulses as in training, no DR, no noise, no terminations). Saves initial
              qpos/qvel, policy obs at t=0, raw actions, applied external wrenches, and the
              per-run peaks / trajectories of the run itself (= (a) closed loop).
  gpu         GPU replay in an mjlab env (--task): same initial state, then either the recorded
              actions open loop (--mode open) or the policy closed loop with our own obs
              (--mode closed). Ros2Phys -> (a), Pads3 -> (c).
  cpu         CPU MuJoCo on the ros2 XML (+ solref_6mm preset) with the ros2 options (Euler,
              dt 0.002, 100 Newton iterations, tol 1e-10), PD every substep with motor
              ctrlrange 164/61 and the controller's 100 Hz q_des torque clip (131.2/36.4) -> (b).
  report      agreement tables (a)-vs-(b), (c)-vs-(b).

Contact metrics per run (max over the run and over all physics substeps), per body group:
  sens  max over the body's ground contacts of |f| (normal + friction), as mjlab's
        ``maxforce`` contact sensor (training metric; GPU runs report this one)
  norm  max over the body's ground contacts of the normal force (ros2 analyze_vulnerable.py
        metric; CPU only)
"""
import argparse
import importlib
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

GROUPS = {
  "head": ["LINK_HEAD_YAW"], "torso": ["LINK_TORSO_YAW"],
  "hand": ["LINK_ELBOW_END_L", "LINK_ELBOW_END_R"],
  "knee": ["LINK_KNEE_PITCH_L", "LINK_KNEE_PITCH_R"],
  "elbow": ["LINK_ELBOW_PITCH_L", "LINK_ELBOW_PITCH_R"],
  "shoulder_yaw": ["LINK_SHOULDER_YAW_L", "LINK_SHOULDER_YAW_R"],
  "hip": ["LINK_HIP_PITCH_L", "LINK_HIP_PITCH_R"],
  "base": ["LINK_BASE"],
}
ROS2_TASK = "Mjlab-Falling-Flat-PM1-AMP-Contact-Peak-Finetune-Scenario-8-Pads3-Ros2Phys"
DEFAULT_CKPT = ("/home/romoya-1/SpringWang/mjlab/logs/rsl_rl/pm1_falling_amp_contact_peak_finetune/"
                "2026-11-27_23-37-27_ft12pads3/model_93000.pt")
H = 5  # obs history
NJ = 24


# ----------------------------------------------------------------------------- obs (numpy)
def split_obs(obs0: np.ndarray) -> dict:
  """policy obs (390,) -> per-term history (H, D), oldest first."""
  dims = (("ang", 3), ("grav", 3), ("q", NJ), ("qd", NJ), ("act", NJ))
  out, o = {}, 0
  for k, d in dims:
    out[k] = obs0[o:o + H * d].reshape(H, d).copy()
    o += H * d
  return out


def join_obs(hist: dict) -> np.ndarray:
  return np.concatenate([hist[k].reshape(-1) for k in ("ang", "grav", "q", "qd", "act")])


def frame_from_state(qpos, qvel, default_q, last_act, qpos_pre=None, qvel_pre=None):
  """One policy obs frame. MuJoCo sensors (gyro) and xquat are evaluated in the forward pass
  of the LAST substep, i.e. before its integration (mjlab and the ros2 IMU message alike), so
  the base terms use the state before the last substep (``*_pre``); joints use the current
  qpos / qvel (mjlab reads qpos/qvel, ros2 publishes d->qpos / d->qvel)."""
  qpos_pre = qpos if qpos_pre is None else qpos_pre
  qvel_pre = qvel if qvel_pre is None else qvel_pre
  w, x, y, z = qpos_pre[3:7]
  R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
  return {"ang": qvel_pre[3:6].copy(), "grav": R.T @ np.array([0.0, 0.0, -1.0]),
          "q": qpos[7:7 + NJ] - default_q, "qd": qvel[6:6 + NJ].copy(), "act": last_act.copy()}


def push_frame(hist, fr):
  for k in hist:
    hist[k] = np.concatenate([hist[k][1:], fr[k][None]], axis=0)


# ----------------------------------------------------------------------------- GPU side
def make_env(task, num_envs, record):
  import torch  # noqa: F401
  import mjlab.tasks  # noqa: F401
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.tasks.registry import load_env_cfg

  cfg = load_env_cfg(task)
  cfg.scene.num_envs = num_envs
  cfg.episode_length_s = 1e6
  cfg.observations["policy"].enable_corruption = False
  keep = ("reset_base", "push_force_pulse") if record else ("reset_base",)
  for k in list(cfg.events):
    if k not in keep:
      cfg.events.pop(k)
  # No terminations (rewards reference the terms, so disable them by thresholds).
  th = cfg.terminations["forbidden_body_contact_force"].params["body_force_thresholds"]
  for k in th:
    th[k] = 1e9
  inv = cfg.terminations["invalid_physics_state"].params
  inv.update(max_body_linear_speed=1e9, max_joint_speed=1e9, max_contact_force=1e12)
  if cfg.curriculum is not None:
    cfg.curriculum.pop("forbidden_contact_thresholds", None)
  if cfg.curriculum is not None:
    cfg.curriculum.pop("reset_force_pulse", None)
  rb = cfg.events["reset_base"].params
  rb["data_category_probabilities"] = {}
  # Same contacts, summed per body (global-frame net force) for a contact-count-free metric.
  import dataclasses
  base = [s for s in cfg.scene.sensors if s.name == "body_contact_force"][0]
  cfg.scene.sensors = cfg.scene.sensors + (
    dataclasses.replace(base, name="body_contact_net", reduce="netforce", fields=("force",), track_air_time=False),)
  env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
  env.common_step_counter = 10**9
  return env


class GpuProbe:
  def __init__(self, env):
    import torch
    from mjlab.tasks.fall.mdp.rewards import _get_sensor_body_names
    self.env = env
    self.sensor = env.scene["body_contact_force"]
    self.net_sensor = env.scene["body_contact_net"]
    names = _get_sensor_body_names(self.sensor)
    assert names == _get_sensor_body_names(self.net_sensor)
    self.gidx = {g: [names.index(b) for b in bs if b in names] for g, bs in GROUPS.items()}
    self.peak = {g: torch.zeros(env.num_envs, device=env.device) for g in GROUPS}
    self.peak_net = {g: torch.zeros(env.num_envs, device=env.device) for g in GROUPS}
    m = env.sim.mj_model
    self.robot_bodies = [b for b in range(m.nbody) if m.body(b).name.startswith("robot/")]
    self.robot_body_names = [m.body(b).name[len("robot/"):] for b in self.robot_bodies]

  def update(self):
    import torch
    f = torch.linalg.vector_norm(self.sensor.data.force, dim=-1)
    fn = torch.linalg.vector_norm(self.net_sensor.data.force, dim=-1)
    for g, ids in self.gidx.items():
      self.peak[g] = torch.maximum(self.peak[g], f[:, ids].max(dim=-1).values)
      self.peak_net[g] = torch.maximum(self.peak_net[g], fn[:, ids].max(dim=-1).values)

  def extra(self):
    return {f"net_{g}": v.cpu().numpy() for g, v in self.peak_net.items()}


def gpu_record(a):
  import torch
  from eval_substep_contact import Actor
  env = make_env(ROS2_TASK, a.envs, record=True)
  torch.manual_seed(a.seed)
  dev = env.device
  actor = Actor(torch.load(a.ckpt, map_location=dev, weights_only=False)["model_state_dict"]).to(dev).eval()
  obs, _ = env.reset()
  rob = env.scene["robot"]
  sd = env.sim.data
  probe = GpuProbe(env)
  term = env.action_manager.get_term("joint_pos")
  default_q = rob.data.default_joint_pos[0].cpu().numpy()
  rec = {"qpos0": sd.qpos.cpu().numpy().copy(), "qvel0": sd.qvel.cpu().numpy().copy(),
         "obs0": obs["policy"].cpu().numpy().copy(), "default_q": default_q,
         "joint_names": np.array(rob.joint_names), "body_names": np.array(probe.robot_body_names),
         "scale": (term._scale[0].cpu().numpy() if isinstance(term._scale, torch.Tensor) else np.full(NJ, term._scale))}
  acts, xfrc, root, jpos = [], [], [], []
  obs_err = 0.0
  hist = [split_obs(rec["obs0"][i]) for i in range(min(4, a.envs))]
  with torch.no_grad():
    for t in range(a.steps):
      xfrc.append(sd.xfrc_applied[:, probe.robot_bodies].cpu().numpy().copy())
      act = actor(obs["policy"])
      acts.append(act.cpu().numpy().copy())
      obs, *_ = env.step(act)
      probe.update()
      qp = sd.qpos.cpu().numpy()
      qv = sd.qvel.cpu().numpy()
      root.append(qp[:, :7].copy())
      jpos.append(qp[:, 7:7 + NJ].copy())
      for i, h in enumerate(hist):  # history layout check: newest frame from env, older ours
        new = {k: v[-1] for k, v in split_obs(obs["policy"][i].cpu().numpy()).items()}
        fr = frame_from_state(qp[i], qv[i], default_q, acts[-1][i])
        for k in ("q", "qd", "act"):
          obs_err = max(obs_err, float(np.abs(fr[k] - new[k]).max()))
        push_frame(h, new)
        obs_err = max(obs_err, float(np.abs(join_obs(h) - obs["policy"][i].cpu().numpy()).max()))
  print(f"obs reconstruction max |err| over {len(hist)} envs x {a.steps} steps: {obs_err:.2e}")
  rec.update(actions=np.stack(acts, 1), xfrc=np.stack(xfrc, 1))
  os.makedirs(a.dir, exist_ok=True)
  np.savez_compressed(os.path.join(a.dir, "rec.npz"), **rec)
  save_run(os.path.join(a.dir, "a_record.npz"), {g: v.cpu().numpy() for g, v in probe.peak.items()},
           np.stack(root, 1), np.stack(jpos, 1), np.zeros(a.envs, bool), probe.extra())
  print("saved", a.dir)


def save_run(path, peaks, root, jpos, bad, extra=None):
  d = {f"sens_{g}": v for g, v in peaks.items()}
  d.update(root=root, jpos=jpos, bad=bad)
  if extra:
    d.update(extra)
  np.savez_compressed(path, **d)


def gpu_replay(a):
  import torch
  from eval_substep_contact import Actor
  rec = dict(np.load(os.path.join(a.dir, "rec.npz")))
  n, T = rec["actions"].shape[:2]
  env = make_env(a.task, n, record=False)
  dev = env.device
  rob = env.scene["robot"]
  assert list(rob.joint_names) == list(rec["joint_names"]), "joint order differs"
  term = env.action_manager.get_term("joint_pos")
  obs, _ = env.reset()
  sc = term._scale[0].cpu().numpy() if isinstance(term._scale, torch.Tensor) else np.full(NJ, term._scale)
  print("action scale max |diff| vs record:", float(np.abs(sc - rec["scale"]).max()))
  sd = env.sim.data
  sd.qpos[:] = torch.as_tensor(rec["qpos0"], device=dev)
  sd.qvel[:] = torch.as_tensor(rec["qvel0"], device=dev)
  sd.qacc_warmstart[:] = 0.0
  env.sim.forward()
  probe = GpuProbe(env)
  assert probe.robot_body_names == list(rec["body_names"])
  actor = None
  if a.mode == "closed":
    actor = Actor(torch.load(a.ckpt, map_location=dev, weights_only=False)["model_state_dict"]).to(dev).eval()
    hist = [split_obs(rec["obs0"][i]) for i in range(n)]
    obs_t = torch.as_tensor(rec["obs0"], device=dev)
  default_q = rec["default_q"]
  root, jpos = [], []
  with torch.no_grad():
    for t in range(T):
      sd.xfrc_applied[:, probe.robot_bodies] = torch.as_tensor(rec["xfrc"][:, t], device=dev)
      if actor is None:
        act = torch.as_tensor(rec["actions"][:, t], device=dev)
      else:
        act = actor(obs_t)
      obs, *_ = env.step(act)
      probe.update()
      qp = sd.qpos.cpu().numpy()
      qv = sd.qvel.cpu().numpy()
      root.append(qp[:, :7].copy())
      jpos.append(qp[:, 7:7 + NJ].copy())
      if actor is not None:
        on = obs["policy"].cpu().numpy()  # newest frame: env's (state was overwritten at t=0)
        for i in range(n):
          push_frame(hist[i], {k: v[-1] for k, v in split_obs(on[i]).items()})
        obs_t = torch.as_tensor(np.stack([join_obs(h) for h in hist]), device=dev, dtype=torch.float32)
  bad = ~np.isfinite(np.stack(root, 1)).all(axis=(1, 2))
  save_run(os.path.join(a.dir, f"{a.name}_{a.mode}.npz"), {g: v.cpu().numpy() for g, v in probe.peak.items()},
           np.stack(root, 1), np.stack(jpos, 1), bad, probe.extra())
  print("saved", a.name, a.mode, "nonfinite runs", int(bad.sum()))


# ----------------------------------------------------------------------------- CPU side
_CPU = {}


def _cpu_init(iters, ls, tol, ckpt):
  os.environ.setdefault("OMP_NUM_THREADS", "1")
  from ros2phys_compare_models import load_ros2_model
  mj = importlib.import_module("mu" + "joco")
  m = load_ros2_model()
  m.opt.iterations, m.opt.ls_iterations, m.opt.tolerance = iters, ls, tol
  _CPU.update(mj=mj, m=m)
  if ckpt:
    import torch
    torch.set_num_threads(1)
    from eval_substep_contact import Actor
    _CPU["actor"] = Actor(torch.load(ckpt, map_location="cpu", weights_only=False)["model_state_dict"]).eval()


# ros2 controller / sim actuation (rl_basic_param_AMP.yaml, serial_actuators.xml)
KP = np.array([178.8, 178.8, 26.5, 178.8, 26.5, 26.5] * 2 + [26.5] * 12)
KD = np.array([11.4, 11.4, 1.7, 11.4, 0.5, 0.5] * 2 + [1.7] * 12)
TAU_CLIP = np.array([131.2, 131.2, 36.4, 131.2, 36.4, 36.4] * 2 + [36.4] * 12)


def _cpu_run(args):
  i, qpos0, qvel0, obs0, actions, xfrc, body_names, default_q, scale, mode, dec, clip_every = args
  mj, m = _CPU["mj"], _CPU["m"]
  d = mj.MjData(m)
  d.qpos[:] = qpos0
  d.qvel[:] = qvel0
  mj.mj_forward(m, d)
  bids = [m.body(b).id for b in body_names]
  gb = {g: [m.body(b).id for b in bs] for g, bs in GROUPS.items()}
  body2g = {b: g for g, bs in gb.items() for b in bs}
  sens = {g: 0.0 for g in GROUPS}
  norm = {g: 0.0 for g in GROUPS}
  net = {g: 0.0 for g in GROUPS}
  f6 = np.zeros(6)
  T = actions.shape[0]
  root, jpos = np.zeros((T, 7)), np.zeros((T, NJ))
  hist = split_obs(obs0) if mode == "closed" else None
  bad = False
  for t in range(T):
    if mode == "closed":
      import torch
      with torch.no_grad():
        act = _CPU["actor"](torch.as_tensor(join_obs(hist), dtype=torch.float32)[None])[0].numpy().astype(float)
    else:
      act = actions[t]
    q_pol = default_q + scale * act
    d.xfrc_applied[:] = 0.0
    d.xfrc_applied[bids] = xfrc[t]
    for sub in range(dec):
      q = d.qpos[7:7 + NJ]
      qd = d.qvel[6:6 + NJ]
      if sub % clip_every == 0:  # controller tick: ApplyTorqueLimits on the held target
        q_des = np.clip(q_pol, q + (-TAU_CLIP + KD * qd) / KP, q + (TAU_CLIP + KD * qd) / KP)
      d.ctrl[:] = KP * (q_des - q) - KD * qd  # sim TorqueController; ctrlrange clamps 164 / 61
      if sub == dec - 1:
        qpos_pre, qvel_pre = d.qpos.copy(), d.qvel.copy()
      mj.mj_step(m, d)
      fsum = {}
      for k in range(d.ncon):
        c = d.contact[k]
        b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
        if b1 != 0 and b2 != 0:
          continue
        b = b2 if b1 == 0 else b1
        g = body2g.get(b)
        if g is None:
          continue
        mj.mj_contactForce(m, d, k, f6)
        sens[g] = max(sens[g], float(np.linalg.norm(f6[:3])))
        norm[g] = max(norm[g], max(0.0, float(f6[0])))
        fsum[b] = fsum.get(b, 0.0) + c.frame.reshape(3, 3).T @ f6[:3]
      for b, fv in fsum.items():
        g = body2g[b]
        net[g] = max(net[g], float(np.linalg.norm(fv)))
    if not np.isfinite(d.qpos).all():
      bad = True
      break
    root[t] = d.qpos[:7]
    jpos[t] = d.qpos[7:7 + NJ]
    if mode == "closed":
      push_frame(hist, frame_from_state(d.qpos, d.qvel, default_q, act, qpos_pre, qvel_pre))
  return i, sens, norm, net, root, jpos, bad


def cpu_replay(a):
  rec = dict(np.load(os.path.join(a.dir, "rec.npz")))
  n, T = rec["actions"].shape[:2]
  n = min(n, a.max_runs) if a.max_runs else n
  dec = int(round(0.02 / 0.002))
  jobs = [(i, rec["qpos0"][i], rec["qvel0"][i], rec["obs0"][i], rec["actions"][i], rec["xfrc"][i],
           list(rec["body_names"]), rec["default_q"], rec["scale"], a.mode, dec, 5) for i in range(n)]
  sens = {g: np.zeros(n) for g in GROUPS}
  norm = {g: np.zeros(n) for g in GROUPS}
  net = {g: np.zeros(n) for g in GROUPS}
  root, jpos, bad = np.zeros((n, T, 7)), np.zeros((n, T, NJ)), np.zeros(n, bool)
  with ProcessPoolExecutor(a.workers, initializer=_cpu_init,
                           initargs=(a.iters, a.ls_iters, a.tol, a.ckpt if a.mode == "closed" else "")) as ex:
    for i, s, nm, nt, r, j, b in ex.map(_cpu_run, jobs):
      for g in GROUPS:
        sens[g][i], norm[g][i], net[g][i] = s[g], nm[g], nt[g]
      root[i], jpos[i], bad[i] = r, j, b
  tag = f"b_cpu{'' if a.iters == 100 else f'_it{a.iters}'}_{a.mode}"
  save_run(os.path.join(a.dir, f"{tag}.npz"), sens, root, jpos, bad,
           {**{f"norm_{g}": v for g, v in norm.items()}, **{f"net_{g}": v for g, v in net.items()}})
  print("saved", tag, "nonfinite", int(bad.sum()))


# ----------------------------------------------------------------------------- report
def agreement(x, y, floor=50.0):
  m = (x > floor) | (y > floor)
  if m.sum() < 3:
    return dict(n=int(m.sum()))
  xs, ys = x[m], y[m]
  both = (xs > floor) & (ys > floor)
  r = float(np.corrcoef(xs, ys)[0, 1]) if xs.std() > 0 and ys.std() > 0 else float("nan")
  ratio = float(np.median(xs[both] / ys[both])) if both.sum() else float("nan")
  o400 = int(((xs >= 400) & (ys >= 400)).sum()), int((xs >= 400).sum()), int((ys >= 400).sum())
  return dict(n=int(m.sum()), r=r, med_ratio=ratio, med_x=float(np.median(xs)), med_y=float(np.median(ys)),
              ge400_both_x_y=o400)


def report(a):
  ref_name = a.ref
  ref = dict(np.load(os.path.join(a.dir, ref_name + ".npz")))
  out = {}
  for f in sorted(os.listdir(a.dir)):
    if not f.endswith(".npz") or f in ("rec.npz", ref_name + ".npz"):
      continue
    x = dict(np.load(os.path.join(a.dir, f)))
    ok = ~(x["bad"] | ref["bad"])
    row = {}
    for g in GROUPS:
      # maxc: max single-contact |f| (mjlab training sensor) vs the same on the reference
      row[g + ":maxc"] = agreement(x[f"sens_{g}"][ok], ref[f"sens_{g}"][ok])
      if f"net_{g}" in x and f"net_{g}" in ref:  # net: |sum of the body's contact forces|
        row[g + ":net"] = agreement(x[f"net_{g}"][ok], ref[f"net_{g}"][ok])
      if f"norm_{g}" in ref:  # vs the ros2 acceptance metric (max single-contact normal)
        row[g + ":maxc/ros2"] = agreement(x[f"sens_{g}"][ok], ref[f"norm_{g}"][ok])
        if f"net_{g}" in x:
          row[g + ":net/ros2"] = agreement(x[f"net_{g}"][ok], ref[f"norm_{g}"][ok])
    # trajectories: base height, base xy displacement, joints
    rz, xz = ref["root"][ok, :, 2], x["root"][ok, :, 2]
    dxy = np.linalg.norm((x["root"][ok, :, :2] - x["root"][ok, :1, :2]) - (ref["root"][ok, :, :2] - ref["root"][ok, :1, :2]), axis=-1)
    row["traj"] = dict(
      base_z_rmse=float(np.sqrt(np.mean((rz - xz) ** 2))),
      base_z_end_mae=float(np.mean(np.abs(rz[:, -1] - xz[:, -1]))),
      base_xy_end_err_median=float(np.median(dxy[:, -1])),
      joint_rmse_rad=float(np.sqrt(np.mean((x["jpos"][ok] - ref["jpos"][ok]) ** 2))),
      joint_rmse_first_0p4s=float(np.sqrt(np.mean((x["jpos"][ok, :20] - ref["jpos"][ok, :20]) ** 2))),
    )
    out[f[:-4]] = row
    print(f"\n### {f[:-4]}  vs  {ref_name}   (runs {ok.sum()})")
    print(f"{'group:metric':24s} {'n':>4s} {'corr':>6s} {'med ratio':>9s} {'med X':>7s} {'med ref':>7s}  >=400N both/X/ref")
    for g in GROUPS:
      for k in (g + ":maxc", g + ":net", g + ":maxc/ros2", g + ":net/ros2"):
        if k in row and "r" in row[k]:
          s = row[k]
          print(f"{k:24s} {s['n']:4d} {s['r']:6.2f} {s['med_ratio']:9.2f} {s['med_x']:7.0f} {s['med_y']:7.0f}  {s['ge400_both_x_y']}")
    print("traj:", {k: round(v, 3) for k, v in row["traj"].items()})
  with open(os.path.join(a.dir, f"report_vs_{ref_name}.json"), "w") as fh:
    json.dump(out, fh, indent=1)


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("stage", choices=("record", "gpu", "cpu", "report"))
  ap.add_argument("--dir", required=True)
  ap.add_argument("--envs", type=int, default=128)
  ap.add_argument("--steps", type=int, default=100)
  ap.add_argument("--seed", type=int, default=0)
  ap.add_argument("--ckpt", default=DEFAULT_CKPT)
  ap.add_argument("--task", default=ROS2_TASK)
  ap.add_argument("--name", default="a_ros2phys")
  ap.add_argument("--mode", default="open", choices=("open", "closed"))
  ap.add_argument("--workers", type=int, default=4)
  ap.add_argument("--iters", type=int, default=100)
  ap.add_argument("--ls_iters", type=int, default=50)
  ap.add_argument("--tol", type=float, default=1e-10)
  ap.add_argument("--max_runs", type=int, default=0)
  ap.add_argument("--ref", default="b_cpu_open")
  a = ap.parse_args()
  {"record": gpu_record, "gpu": gpu_replay, "cpu": cpu_replay, "report": report}[a.stage](a)


if __name__ == "__main__":
  main()
