"""Limb-spread statistics of the AMP reference falls (motion_file/pm_fall4:v0/*.npz).

Used to set the scratch-training posture thresholds from data instead of guessing:
foot separation (xy), max ankle height, elbow_end lateral offset from the torso in
the torso frame, and knee angle in the last 0.5 s.
Usage: reference_limb_stats.py [npz ...]   (default: the 8 files used by AMP)
"""
import glob, importlib, sys
import numpy as np

mj = importlib.import_module("mu" + "joco")
XML = "/home/romoya-1/SpringWang/mjlab/src/mjlab/asset_zoo/robots/engineai_pm01/xmls/pm01.xml"
m = mj.MjModel.from_xml_path(XML)
names = [m.body(i).name for i in range(1, m.nbody)]
USED = ["Back_3_converted", "Front_1_converted_50fps", "Left_1_converted_50fps",
        "Right_1_converted_50fps", "LeftFront_1_converted_50fps", "LeftBack_3_converted",
        "RightFront_1_converted_50fps", "RightBack_3_converted"]
files = sys.argv[1:] or [f"/home/romoya-1/SpringWang/mjlab/motion_file/pm_fall4:v0/{n}.npz" for n in USED]


def quat_rot(q):  # wxyz -> rotation matrices
  w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
  return np.stack([
    np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
    np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
    np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1)], -2)


rows = {}
for f in files:
  d = np.load(f)
  bp, bq = d["body_pos_w"], d["body_quat_w"]
  assert bp.shape[1] == len(names), (bp.shape, len(names))
  idx = {n: i for i, n in enumerate(names)}
  fl, fr = bp[:, idx["LINK_ANKLE_ROLL_L"]], bp[:, idx["LINK_ANKLE_ROLL_R"]]
  ground = bp[:, :, 2].min()  # reference floor height
  sep = np.linalg.norm(fl[:, :2] - fr[:, :2], axis=-1)
  ankle_h = np.maximum(fl[:, 2], fr[:, 2]) - ground
  R = quat_rot(bq[:, idx["LINK_TORSO_YAW"]])
  tp = bp[:, idx["LINK_TORSO_YAW"]]
  hand = {}
  for s in "LR":
    rel = np.einsum("tji,tj->ti", R, bp[:, idx[f"LINK_ELBOW_END_{s}"]] - tp)  # torso frame
    hand[s] = rel
  lat = np.maximum(np.abs(hand["L"][:, 1]), np.abs(hand["R"][:, 1]))
  dist = np.maximum(np.linalg.norm(hand["L"], axis=-1), np.linalg.norm(hand["R"], axis=-1))
  jn = [m.joint(j).name for j in range(m.njnt) if m.jnt_type[j] != 0]
  kn = [jn.index(n) for n in jn if "KNEE" in n]
  knee_end = np.degrees(d["joint_pos"][-int(0.5 * float(np.ravel(d["fps"])[0])):, kn].mean())
  rows[f.split("/")[-1][:24]] = (sep.max(), ankle_h.max(), lat.max(), dist.max(), knee_end)

print(f"{'file':26s} sepMax ankleMax handLatMax handDistMax kneeEnd(deg)")
for k, v in rows.items():
  print(f"{k:26s} {v[0]:.2f}   {v[1]:.2f}     {v[2]:.2f}       {v[3]:.2f}        {v[4]:.0f}")
a = np.array(list(rows.values()))
print("max over files:", np.round(a.max(0), 2))
