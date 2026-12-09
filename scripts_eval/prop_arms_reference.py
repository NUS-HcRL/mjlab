"""Raise the upper body in the forward-fall AMP references by propping on the arms.

The end of Front_3 / LeftFront_3 / RightFront_3 lies flat on the elbow pads: the head ends
about 3 cm and the chest about 7 cm above the floor. Per frame, a small kinematic least-squares
problem moves the root pose and all joints:
- the knees and feet stay where they are (anchors);
- the elbow pads keep their floor clearance (they stay on the ground) but may slide a little;
- head, chest and shoulders are lifted to a required clearance;
- the hands stay above HAND_CLEAR;
- no geom goes deeper into the floor than it did in the source;
- otherwise the pose stays as close as possible to the source.
The required lift is ramped in time (dilation and then a Gaussian on the lift deficit), so the
change grows smoothly instead of jumping. Each frame is warm-started from the previous one.
The final delta is lightly Gaussian-smoothed.
Derived fields are rebuilt as in lift_hands_reference.py: body poses = source + FK delta,
velocities = source + finite-difference delta.

Usage: prop_arms_reference.py <out_dir> [--head H] [--torso T] [npz ...]
(default: the three front clips of motion_file/pm_fall4_handlift:v0)
"""
import argparse, importlib, os
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as Rot

mj = importlib.import_module("mu" + "joco")
ROOT = "/home/romoya-1/SpringWang/mjlab"
XML = f"{ROOT}/src/mjlab/asset_zoo/robots/engineai_pm01/xmls/pm01.xml"
SRC = f"{ROOT}/motion_file/pm_fall4_handlift:v0"
FRONT = ["Front_3_converted", "LeftFront_3_converted", "RightFront_3_converted"]
ap = argparse.ArgumentParser()
ap.add_argument("out_dir"); ap.add_argument("files", nargs="*")
ap.add_argument("--head", type=float, default=0.15); ap.add_argument("--torso", type=float, default=0.13)
ap.add_argument("--shoulder", type=float, default=0.10)
args = ap.parse_args()
HAND_CLEAR, W, S = 0.03, 0.15, 0.06

spec = mj.MjSpec.from_file(XML)
spec.worldbody.add_geom(name="floor", type=mj.mjtGeom.mjGEOM_PLANE, size=[50, 50, .1])
m = spec.compile(); d = mj.MjData(m)
FL = m.geom("floor").id
gid = lambda *n: [m.geom(x).id for x in n]
GROUPS = {
  "head": gid("collision_head1"), "torso": gid("collision_torso_upper"),
  "shoulder": gid("collision_left_shoulder_roll", "collision_right_shoulder_roll"),
  "hand": gid("collision_left_elbow_end", "collision_right_elbow_end"),
}
PADS = gid("collision_left_elbow_pitch", "collision_right_elbow_pitch")
ALL = [g for g in range(m.ngeom) if g != FL and (m.geom_contype[g] or m.geom_conaffinity[g])]
ANCHOR = [m.body(n).id for n in ("LINK_KNEE_PITCH_L", "LINK_KNEE_PITCH_R", "LINK_ANKLE_ROLL_L",
                                 "LINK_ANKLE_ROLL_R", "LINK_FOOT_L", "LINK_FOOT_R")]
ELB = [m.body(n).id for n in ("LINK_ELBOW_PITCH_L", "LINK_ELBOW_PITCH_R")]
lo, hi = m.jnt_range[1:, 0], m.jnt_range[1:, 1]
ARM = np.array(["SHOULDER" in m.joint(j).name or "ELBOW" in m.joint(j).name for j in range(1, m.njnt)])


def dist(g):
  return mj.mj_geomDistance(m, d, g, FL, 2.0, None)


def pose(p0, q0, x):
  d.qpos[:3] = p0 + x[:3]
  d.qpos[3:7] = (Rot.from_quat(q0, scalar_first=True) * Rot.from_rotvec(x[3:6])).as_quat(scalar_first=True)
  d.qpos[7:] = x[6:]
  mj.mj_kinematics(m, d)


def gauss(x, sigma):
  r = int(np.ceil(3 * sigma)); k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2); k /= k.sum()
  return np.convolve(np.pad(x, r, mode="edge"), k, mode="valid")


def ramp(deficit, fps):
  w = int(round(W * fps)); T = len(deficit)
  dil = np.array([deficit[max(0, t - w):t + w + 1].max() for t in range(T)])
  return np.maximum(gauss(dil, S * fps), deficit)


files = args.files or [f"{SRC}/{n}.npz" for n in FRONT]
os.makedirs(args.out_dir, exist_ok=True)
for f in files:
  z = dict(np.load(f)); fps = float(np.ravel(z["fps"])[0]); dt = 1 / fps
  bp, bq, jp0 = z["body_pos_w"], z["body_quat_w"], z["joint_pos"]
  T = len(jp0)
  # source clearances
  src = {k: np.zeros(T) for k in GROUPS}; pad0 = np.zeros((T, 2)); all0 = np.zeros((T, len(ALL)))
  anc0 = np.zeros((T, len(ANCHOR), 3)); elb0 = np.zeros((T, 2, 3))
  for t in range(T):
    pose(bp[t, 0], bq[t, 0], np.r_[np.zeros(6), jp0[t]])
    for k, v in GROUPS.items(): src[k][t] = min(dist(g) for g in v)
    pad0[t] = [dist(g) for g in PADS]; all0[t] = [dist(g) for g in ALL]
    anc0[t] = d.xpos[ANCHOR]; elb0[t] = d.xpos[ELB]
  goal = {"head": args.head, "torso": args.torso, "shoulder": args.shoulder}
  req = {k: src[k] + ramp(np.maximum(0, g - src[k]), fps) for k, g in goal.items()}
  req["hand"] = np.maximum(np.minimum(src["hand"], HAND_CLEAR), np.minimum(src["hand"], 10))
  req["hand"] = np.full(T, HAND_CLEAR)
  active = np.zeros(T, bool)
  for k in goal: active |= req[k] > src[k] + 1e-4
  X = np.zeros((T, 30)); X[:, 6:] = jp0
  x = X[0].copy()
  for t in range(T):
    if not active[t]:
      x = X[t].copy(); continue
    def res(x):
      pose(bp[t, 0], bq[t, 0], x)
      r = [0.3 * (x[6:] - jp0[t]) * np.where(ARM, 0.5, 1.0), 1.0 * x[:3], 0.5 * x[3:6]]
      r.append(10 * (d.xpos[ANCHOR] - anc0[t]).ravel())
      pc = np.array([dist(g) for g in PADS]); on = pad0[t] < 0.05
      r.append(40 * on * (pc - pad0[t]))               # pads stay on the ground
      r.append(1.0 * (d.xpos[ELB][:, :2] - elb0[t][:, :2]).ravel())  # limited sliding
      for k in ("head", "torso", "shoulder", "hand"):
        r.append(20 * np.maximum(0, req[k][t] - np.array([dist(g) for g in GROUPS[k]])))
      r.append(20 * np.maximum(0, np.minimum(all0[t], 0) - np.array([dist(g) for g in ALL])))
      return np.concatenate(r)
    lb = np.r_[-np.inf * np.ones(6), np.minimum(lo, jp0[t])]; ub = np.r_[np.inf * np.ones(6), np.maximum(hi, jp0[t])]
    x0 = np.clip(x, lb + 1e-9, ub - 1e-9)
    x = least_squares(res, x0, bounds=(lb, ub), diff_step=1e-4, max_nfev=400).x
    X[t] = x
  # light temporal smoothing of the delta
  delta = X - np.r_[np.zeros(6), 0 * jp0[0]][None] - np.c_[np.zeros((T, 6)), jp0]
  delta = np.stack([gauss(delta[:, i], 0.03 * fps) for i in range(30)], 1)
  X = np.c_[np.zeros((T, 6)), jp0] + delta
  X[:, 6:] = np.clip(X[:, 6:], np.minimum(lo, jp0), np.maximum(hi, jp0))
  # rebuild fields
  P0 = np.zeros_like(bp); Q0 = np.zeros_like(bq); P1 = np.zeros_like(bp); Q1 = np.zeros_like(bq)
  after = {k: np.zeros(T) for k in GROUPS}; padA = np.zeros((T, 2)); ancErr = np.zeros(T); pen = np.zeros(T)
  for t in range(T):
    pose(bp[t, 0], bq[t, 0], np.r_[np.zeros(6), jp0[t]]); P0[t] = d.xpos[1:]; Q0[t] = d.xquat[1:]
    pose(bp[t, 0], bq[t, 0], X[t]); P1[t] = d.xpos[1:]; Q1[t] = d.xquat[1:]
    for k, v in GROUPS.items(): after[k][t] = min(dist(g) for g in v)
    padA[t] = [dist(g) for g in PADS]; ancErr[t] = np.abs(d.xpos[ANCHOR] - anc0[t]).max()
    pen[t] = (np.minimum(all0[t], 0) - np.array([dist(g) for g in ALL])).max()
  new = {k: v.copy() for k, v in z.items()}
  new["joint_pos"] = X[:, 6:]
  new["joint_vel"] = z["joint_vel"] + np.gradient(X[:, 6:] - jp0, dt, axis=0)
  new["body_pos_w"] = bp + (P1 - P0)
  qn = bq.copy()
  for t in range(T):
    for b in range(bq.shape[1]):
      c = np.zeros(4); mj.mju_negQuat(c, Q0[t, b]); dq = np.zeros(4); mj.mju_mulQuat(dq, Q1[t, b], c)
      o = np.zeros(4); mj.mju_mulQuat(o, dq, bq[t, b]); qn[t, b] = o / np.linalg.norm(o)
  new["body_quat_w"] = qn
  new["body_lin_vel_w"] = z["body_lin_vel_w"] + np.gradient(P1 - P0, dt, axis=0)
  def angvel(q):
    w = np.zeros(q.shape[:-1] + (3,))
    for t in range(1, T - 1):
      for b in range(q.shape[1]):
        v = np.zeros(3); mj.mju_subQuat(v, q[t + 1, b], q[t - 1, b])
        R = np.zeros(9); mj.mju_quat2Mat(R, q[t, b]); w[t, b] = R.reshape(3, 3) @ v / (2 * dt)
    w[0], w[-1] = w[1], w[-2]; return w
  new["body_ang_vel_w"] = z["body_ang_vel_w"] + (angvel(Q1) - angvel(Q0))
  name = os.path.basename(f); np.savez(os.path.join(args.out_dir, name), **new)
  dj = X[:, 6:] - jp0; jv = np.gradient(dj, dt, axis=0)
  print(f"== {name} T={T} active {active.sum()} frames from {np.argmax(active) / fps:.2f}s")
  for k in GROUPS: print(f"  {k:8s} min clearance {src[k].min():+.3f} -> {after[k].min():+.3f} m (final {src[k][-1]:+.3f} -> {after[k][-1]:+.3f})")
  print(f"  elbow pads final {np.round(pad0[-1], 3)} -> {np.round(padA[-1], 3)} | anchor drift max {ancErr.max() * 100:.1f} cm | extra penetration max {pen.max() * 100:.1f} cm")
  big = np.argsort(-np.abs(dj).max(0))[:5]
  print("  largest joint changes:", ", ".join(f"{m.joint(j + 1).name} {np.degrees(np.abs(dj[:, j]).max()):.0f}deg" for j in big),
        f"| added joint vel max {np.abs(jv).max():.2f} rad/s | root lift max {X[:, 2].max() * 100:.1f} cm")
