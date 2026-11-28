"""Lift the hands in the AMP reference falls so the elbow-support phase does not put the hand
(elbow_end collision sphere) on the ground.

Only the elbow pitch joints are changed (more flexion). The elbow joint itself does not move,
so the elbow pad contact of the reference is kept, and the forearm is rotated up about it.
Per frame the minimal extra flexion that gives the hand sphere bottom >= CLEAR above the floor
is found by bisection. The per-frame offsets are then made smooth and continuous: a max-filter
(dilation) of +-W s followed by a Gaussian (sigma S s), re-scaled until every frame meets its
requirement, so the offset ramps in and out instead of jumping. Joint limits keep a margin.
Derived fields keep the clip's own conventions: joint_vel += d(offset)/dt; for the bodies below
the elbow, positions/orientations come from forward kinematics and their linear/angular
velocities get the finite-difference change added to the original values.
If elbow flexion alone cannot do it (elbow already at its flexion limit, e.g. Front_1), shoulder
yaw is used as well (2D grid, minimum-norm offset; one yaw direction per clip side). It rotates the
upper arm about its own axis, so the elbow pad stays where it is (< 7 mm). Joint-limit margin
applies to the added offset only; a source frame already inside the margin keeps its value.
Body poses are written as source + FK delta (untouched bodies stay bit-identical).
Checks printed per clip: hand clearance before/after, max |offset|, max |d offset/dt| and
|d2 offset/dt2|, and the elbow torque by rigid-body inverse dynamics (whole body incl. base
motion, contacts/constraints disabled) before/after vs the 36.4 N m limit.

Usage: lift_hands_reference.py <out_dir> [npz ...]   (default: the 8 hand-tuned AMP clips)
Source frames outside the hard joint limits are first clipped onto them.
"""
import importlib
import os
import sys

import numpy as np

mj = importlib.import_module("mu" + "joco")
ROOT = "/home/romoya-1/SpringWang/mjlab"
XML = f"{ROOT}/src/mjlab/asset_zoo/robots/engineai_pm01/xmls/pm01.xml"
# highest-numbered clip per direction = the hand-tuned one (Left/Right only have _1)
USED = ["Back_3_converted", "Front_3_converted", "Left_1_converted_50fps",
        "Right_1_converted_50fps", "LeftFront_3_converted", "LeftBack_3_converted",
        "RightFront_3_converted", "RightBack_3_converted"]
CLEAR = 0.03          # hand sphere bottom above the floor [m]
MARGIN = 0.05         # joint-limit margin [rad]
W, S = 0.15, 0.06     # dilation half-width, Gaussian sigma [s]
TAU_LIMIT = 36.4      # Q25 elbow effort limit used in training / ros2 [N m]

out_dir = sys.argv[1]
files = sys.argv[2:] or [f"{ROOT}/motion_file/pm_fall4:v0/{n}.npz" for n in USED]
os.makedirs(out_dir, exist_ok=True)
m = mj.MjModel.from_xml_path(XML)
d = mj.MjData(m)
bnames = [m.body(i).name for i in range(1, m.nbody)]
hinge = [j for j in range(m.njnt) if m.jnt_type[j] != mj.mjtJoint.mjJNT_FREE]
jnames = [m.joint(j).name for j in hinge]
SIDES = {
  "L": dict(joint="J16_ELBOW_PITCH_L", hand="LINK_ELBOW_END_L", off=np.array([0.03, -0.02, -0.14])),
  "R": dict(joint="J21_ELBOW_PITCH_R", hand="LINK_ELBOW_END_R", off=np.array([0.03, 0.02, -0.14])),
}
R_HAND = 0.045


def set_q(bp0, bq0, q):
  d.qpos[:3] = bp0
  d.qpos[3:7] = bq0
  d.qpos[7:] = q
  mj.mj_kinematics(m, d)


def hand_clear(side):
  s = SIDES[side]
  b = m.body(s["hand"]).id
  c = d.xpos[b] + d.xmat[b].reshape(3, 3) @ s["off"]
  return c[2] - R_HAND


def gauss(x, sigma):
  r = int(np.ceil(3 * sigma))
  k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
  k /= k.sum()
  return np.convolve(np.pad(x, r, mode="edge"), k, mode="valid")


for f in files:
  z = dict(np.load(f))
  fps = float(np.ravel(z["fps"])[0])
  dt = 1.0 / fps
  bp, bq, jp = z["body_pos_w"], z["body_quat_w"], z["joint_pos"].copy()
  T = jp.shape[0]
  # source frames beyond the hard joint limits are clipped onto them first
  jlo, jhi = m.jnt_range[hinge, 0], m.jnt_range[hinge, 1]
  nclip = int(((jp < jlo) | (jp > jhi)).sum()); clipmax = float(np.maximum(jlo - jp, jp - jhi).max())
  jp = np.clip(jp, jlo, jhi)
  report = []
  for side, s in SIDES.items():
    je = jnames.index(s["joint"])
    jy = jnames.index(s["joint"].replace("ELBOW_PITCH", "SHOULDER_YAW").replace("J16", "J15").replace("J21", "J20"))
    lims = {jj: (m.jnt_range[hinge[jj], 0] + MARGIN, m.jnt_range[hinge[jj], 1] - MARGIN) for jj in (je, jy)}
    before = np.zeros(T)
    for t in range(T):
      set_q(bp[t, 0], bq[t, 0], jp[t]); before[t] = hand_clear(side)
    def inlim(jj, t, dq):
      # margin applies to the added offset only: a source frame already inside the margin keeps its value
      q0, q = jp[t, jj], jp[t, jj] + dq
      return min(lims[jj][0], q0) - 1e-9 <= q <= max(lims[jj][1], q0) + 1e-9
    def clear_with(t, de, dy):
      if not (inlim(je, t, de) and inlim(jy, t, dy)):
        return -1.0
      q = jp[t].copy(); q[je] += de; q[jy] += dy
      set_q(bp[t, 0], bq[t, 0], q); return hand_clear(side)
    # direction of shoulder yaw chosen once per clip/side (continuity): the one that helps more
    bad = np.where(before < CLEAR)[0]
    sgn = 0.0
    if len(bad):
      gain = [sum(clear_with(t, 0.0, sg * 0.3) - before[t] for t in bad) for sg in (-1.0, 1.0)]
      sgn = (-1.0, 1.0)[int(np.argmax(gain))]
    need_e, need_y = np.zeros(T), np.zeros(T)
    grid_e = -np.linspace(0, 1.2, 25)     # more flexion only
    grid_y = sgn * np.linspace(0, 1.2, 25)
    for t in bad:
      best = None
      for de in grid_e:
        for dy in grid_y:
          if clear_with(t, de, dy) >= CLEAR:
            cost = de * de + dy * dy
            if best is None or cost < best[0]:
              best = (cost, de, dy)
      if best is None:  # best effort: maximise clearance on the grid
        cand = [(clear_with(t, de, dy), de, dy) for de in grid_e for dy in grid_y]
        best = (0.0,) + max(cand)[1:]
      need_e[t], need_y[t] = best[1], best[2]
    w = int(round(W * fps))
    def envelope(need, scale):
      x = need * scale
      dil = np.array([x[max(0, t - w):t + w + 1][np.argmax(np.abs(x[max(0, t - w):t + w + 1]))] for t in range(T)])
      return gauss(dil, S * fps)
    scale = np.ones(T)
    for _ in range(40):
      off_e, off_y = envelope(need_e, scale), envelope(need_y, scale)
      clr = np.array([clear_with(t, off_e[t], off_y[t]) for t in range(T)])
      fail = (clr < CLEAR - 1e-4) & (before < CLEAR + 0.02)
      if not fail.any():
        break
      scale = np.where(fail, scale * 1.15, scale)
    for jj, off in ((je, off_e), (jy, off_y)):
      lo = np.minimum(lims[jj][0], jp[:, jj]); hi = np.maximum(lims[jj][1], jp[:, jj])
      off = np.clip(jp[:, jj] + off, lo, hi) - jp[:, jj]
      jp[:, jj] = jp[:, jj] + off
      vel = np.gradient(off, dt); acc = np.gradient(vel, dt)
      report.append((side, jnames[jj], before.min(), np.abs(off).max(), np.abs(vel).max(), np.abs(acc).max(), off))
  # rebuild derived fields
  new = {k: v.copy() for k, v in z.items()}
  new["joint_pos"] = jp
  new["joint_vel"] = z["joint_vel"] + np.gradient(jp - z["joint_pos"], dt, axis=0)
  def fk_all(q_arr):
    P = np.zeros_like(bp); Q = np.zeros_like(bq)
    for t in range(T):
      set_q(bp[t, 0], bq[t, 0], q_arr[t]); P[t] = d.xpos[1:]; Q[t] = d.xquat[1:]
    return P, Q
  P0, Q0 = fk_all(z["joint_pos"]); P1, Q1 = fk_all(jp)
  moved = np.abs(P1 - P0).max(axis=(0, 2)) + np.abs(Q1 - Q0).max(axis=(0, 2)) > 1e-9
  pos_new = bp + (P1 - P0)
  quat_new = bq.copy()
  for t in range(T):
    for b in np.where(moved)[0]:
      # world-frame rotation change R1 R0^T applied to the stored orientation
      c = np.zeros(4); mj.mju_negQuat(c, Q0[t, b]); dq = np.zeros(4); mj.mju_mulQuat(dq, Q1[t, b], c)
      o = np.zeros(4); mj.mju_mulQuat(o, dq, bq[t, b]); quat_new[t, b] = o / np.linalg.norm(o)
  new["body_pos_w"], new["body_quat_w"] = pos_new, quat_new
  new["body_lin_vel_w"] = z["body_lin_vel_w"] + np.gradient(P1 - P0, dt, axis=0)
  def angvel(q):
    w = np.zeros(q.shape[:-1] + (3,))
    for t in range(1, T - 1):
      for b in np.where(moved)[0]:
        dq = np.zeros(3)
        mj.mju_subQuat(dq, q[t + 1, b], q[t - 1, b])  # local-frame rotation vector
        R = np.zeros(9); mj.mju_quat2Mat(R, q[t, b])
        w[t, b] = R.reshape(3, 3) @ dq / (2 * dt)
    w[0], w[-1] = w[1], w[-2]
    return w
  new["body_ang_vel_w"] = z["body_ang_vel_w"] + (angvel(Q1) - angvel(Q0))
  # check: hand clearance after, forearm torque via inverse dynamics (no contact)
  after = {}
  for side in SIDES:
    c = []
    for t in range(T):
      set_q(bp[t, 0], bq[t, 0], jp[t]); c.append(hand_clear(side))
    after[side] = min(c)
  tau = {"L": 0.0, "R": 0.0}
  tau_o = {"L": 0.0, "R": 0.0}
  m.opt.disableflags |= int(mj.mjtDisableBit.mjDSBL_CONSTRAINT)
  # base generalized velocity/acceleration from the stored root motion (free joint: world lin, local ang)
  vb = np.zeros((T, 6))
  for t in range(T):
    Rb = np.zeros(9); mj.mju_quat2Mat(Rb, bq[t, 0])
    vb[t, :3] = z["body_lin_vel_w"][t, 0]; vb[t, 3:] = Rb.reshape(3, 3).T @ z["body_ang_vel_w"][t, 0]
  ab = np.gradient(vb, dt, axis=0)
  for arr_q, arr_t in ((jp, tau), (z["joint_pos"], tau_o)):
    v = np.gradient(arr_q, dt, axis=0); a = np.gradient(v, dt, axis=0)
    for t in range(T):
      d.qpos[:3] = bp[t, 0]; d.qpos[3:7] = bq[t, 0]; d.qpos[7:] = arr_q[t]
      d.qvel[:6] = vb[t]; d.qvel[6:] = v[t]; d.qacc[:6] = ab[t]; d.qacc[6:] = a[t]
      mj.mj_inverse(m, d)
      for side, s_ in SIDES.items():
        dof = m.jnt_dofadr[hinge[jnames.index(s_["joint"])]]
        arr_t[side] = max(arr_t[side], abs(d.qfrc_inverse[dof]))
  m.opt.disableflags &= ~int(mj.mjtDisableBit.mjDSBL_CONSTRAINT)
  name = os.path.basename(f)
  np.savez(os.path.join(out_dir, name), **new)
  print(f"== {name}  T={T}  clipped to hard limits: {nclip} frame-joints (max {np.degrees(max(clipmax, 0)):.2f} deg)")
  for side, jn_, bmin, omax, vmax, amax, _ in report:
    print(f"  {side} {jn_:20s}: hand clearance min {bmin:+.3f} -> {after[side]:+.3f} m | offset max {np.degrees(omax):.1f} deg"
          f" | d/dt max {vmax:.2f} rad/s, d2/dt2 max {amax:.1f} rad/s2"
          f" | elbow torque (no contact) {tau_o[side]:.1f} -> {tau[side]:.1f} N m (limit {TAU_LIMIT})")
