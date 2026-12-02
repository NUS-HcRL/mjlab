"""CPU MuJoCo vs mujoco_warp on the SAME ros2 model from the SAME state, around an impact.

For recorded runs (ros2phys_validate.py rec.npz) the actions are replayed open loop on CPU; at
the CPU peak of a body group, both engines restart from the CPU state ``--back`` substeps
before and step side by side for ``--span`` substeps (ros2 PD + 100 Hz clip from each
engine's own state). Prints the peak net / single-contact floor normal force of the group in
both engines (+ per-substep traces with --verbose).

Usage: ros2phys_engine_diff.py --dir <validate dir> [--runs 0-15] [--group elbow]
"""
import argparse
import importlib
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ros2phys_compare_models import load_ros2_model  # noqa: E402
from ros2phys_validate import GROUPS, KD, KP, NJ, TAU_CLIP  # noqa: E402

mj = importlib.import_module("mu" + "joco")


def cpu_floor(m, d, bodies, f6):
  fs = []
  for k in range(d.ncon):
    c = d.contact[k]
    b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
    if (b1 == 0 and b2 in bodies) or (b2 == 0 and b1 in bodies):
      mj.mj_contactForce(m, d, k, f6)
      fs.append(f6[0])
  return fs


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--dir", required=True)
  ap.add_argument("--runs", default="0-15")
  ap.add_argument("--group", default="elbow")
  ap.add_argument("--back", type=int, default=10)
  ap.add_argument("--span", type=int, default=30)
  ap.add_argument("--verbose", action="store_true")
  a = ap.parse_args()
  lo, hi = (int(x) for x in a.runs.split("-"))
  rec = dict(np.load(os.path.join(a.dir, "rec.npz")))
  m = load_ros2_model()
  bodies = {m.body(b).id for b in GROUPS[a.group]}
  bids = [m.body(b).id for b in rec["body_names"]]
  mjw = importlib.import_module("mu" + "joco_warp")
  import warp as wp
  wm = mjw.put_model(m)
  f6 = np.zeros(6)
  gb = m.geom_bodyid
  res = []
  for run in range(lo, hi + 1):
    d = mj.MjData(m)
    d.qpos[:] = rec["qpos0"][run]
    d.qvel[:] = rec["qvel0"][run]
    mj.mj_forward(m, d)
    states, peak, peak_i, i = [], 0.0, 0, 0
    for t in range(rec["actions"].shape[1]):
      q_pol = rec["default_q"] + rec["scale"] * rec["actions"][run, t]
      xf = np.zeros((m.nbody, 6))
      xf[bids] = rec["xfrc"][run, t]
      for sub in range(10):
        states.append((d.qpos.copy(), d.qvel.copy(), q_pol, xf, sub))
        q, qd = d.qpos[7:7 + NJ], d.qvel[6:6 + NJ]
        if sub % 5 == 0:
          q_des = np.clip(q_pol, q + (-TAU_CLIP + KD * qd) / KP, q + (TAU_CLIP + KD * qd) / KP)
        d.ctrl[:] = KP * (q_des - q) - KD * qd
        d.xfrc_applied[:] = xf
        mj.mj_step(m, d)
        fs = cpu_floor(m, d, bodies, f6)
        if fs and sum(fs) > peak:
          peak, peak_i = sum(fs), i
        i += 1
    if peak < 200:
      continue
    start = max(0, peak_i - a.back)
    while states[start][4] % 5 != 0:
      start -= 1
    qpos, qvel = states[start][0], states[start][1]
    dc = mj.MjData(m)
    dc.qpos[:] = qpos
    dc.qvel[:] = qvel
    mj.mj_forward(m, dc)
    wd = mjw.put_data(m, dc, nconmax=128, njmax=2048)
    cid = wp.array(np.arange(128, dtype=np.int32), dtype=int)
    fw = wp.zeros(128, dtype=wp.spatial_vector)
    pc = pw = (0.0, 0.0)
    qdes = {}
    for k in range(a.span):
      j = start + k
      if j >= len(states):
        break
      q_pol, xf, sub = states[j][2], states[j][3], states[j][4]
      qw = wd.qpos.numpy()[0].astype(float)
      vw = wd.qvel.numpy()[0].astype(float)
      for eng, (qq, vv) in (("cpu", (dc.qpos, dc.qvel)), ("warp", (qw, vw))):
        q, qd = qq[7:7 + NJ], vv[6:6 + NJ]
        if sub % 5 == 0 or eng not in qdes:
          qdes[eng] = np.clip(q_pol, q + (-TAU_CLIP + KD * qd) / KP, q + (TAU_CLIP + KD * qd) / KP)
      dc.ctrl[:] = KP * (qdes["cpu"] - dc.qpos[7:7 + NJ]) - KD * dc.qvel[6:6 + NJ]
      dc.xfrc_applied[:] = xf
      mj.mj_step(m, dc)
      cw = KP * (qdes["warp"] - qw[7:7 + NJ]) - KD * vw[6:6 + NJ]
      wd.ctrl.assign(cw[None].astype(np.float32))
      wd.xfrc_applied.assign(xf[None].astype(np.float32))
      mjw.step(wm, wd)
      fs = cpu_floor(m, dc, bodies, f6)
      n = int(wd.nacon.numpy()[0])
      gw = wd.contact.geom.numpy()[:n]
      mjw.contact_force(wm, wd, cid, False, fw)
      fz = fw.numpy()[:n, 0]
      sel = [(gb[g[0]] == 0 and gb[g[1]] in bodies) or (gb[g[1]] == 0 and gb[g[0]] in bodies) for g in gw]
      fsw = fz[np.array(sel, bool)] if n else np.zeros(0)
      pc = max(pc, (float(sum(fs)), float(max(fs, default=0))))
      pw = max(pw, (float(fsw.sum()), float(fsw.max(initial=0))))
      if a.verbose and (fs or len(fsw)):
        print(f"  run {run} sub {k:2d} cpu n={len(fs)} net={sum(fs):7.0f} | warp n={len(fsw)} net={fsw.sum():7.0f}  z {dc.qpos[2]:.3f}/{wd.qpos.numpy()[0, 2]:.3f}")
    res.append((run, pc[0], pw[0], pc[1], pw[1]))
    print(f"run {run:3d} {a.group}: CPU net {pc[0]:7.0f} maxc {pc[1]:7.0f} | warp net {pw[0]:7.0f} maxc {pw[1]:7.0f}")
  r = np.array(res)
  print(f"median warp/cpu net {np.median(r[:, 2] / r[:, 1]):.2f}, maxc {np.median(r[:, 4] / r[:, 3]):.2f} over {len(r)} impacts")


if __name__ == "__main__":
  main()
