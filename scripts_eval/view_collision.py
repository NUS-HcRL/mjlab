"""Open the mjlab PM1 model (the XML used for training) in the MuJoCo viewer with the
collision geoms visible; geoms of the bodies given on the command line are drawn red.

Usage (mjlab env):
  python scripts_eval/view_collision.py                       # highlight all protector links
  python scripts_eval/view_collision.py LINK_ELBOW_PITCH_L LINK_SHOULDER_YAW_L
  python scripts_eval/view_collision.py --ros2_geom           # mesh limbs used by con3..con9
  python scripts_eval/view_collision.py --ros2                # the engineai ros2 sim model (pm_v2_mesh.xml);
                                                               # hip_yaw/knee pads drawn as red overlays

Viewer: collision geoms are group 3 (toggle with key 3), visual meshes group 2 (key 2).
"""
import importlib
import sys

mj = importlib.import_module("mu" + "joco")
viewer = importlib.import_module("mu" + "joco.viewer")
sys.path.insert(0, "/home/romoya-1/SpringWang/mjlab/src")
from mjlab.asset_zoo.robots.engineai_pm01 import pm01_8 as P  # noqa: E402

args = [a for a in sys.argv[1:] if not a.startswith("--")]
# Protector links (user's intent): front fall = knee pad (HIP_YAW..KNEE_PITCH) + elbow pad
# (SHOULDER_YAW..ELBOW_PITCH); back fall = hip pad (HIP_PITCH..HIP_ROLL) + elbow pad.
PROTECTORS = [f"LINK_{n}_{s}" for s in ("L", "R") for n in (
  "HIP_YAW", "KNEE_PITCH", "SHOULDER_YAW", "ELBOW_PITCH", "HIP_PITCH", "HIP_ROLL")]
import numpy as np
highlight = set(args or PROTECTORS)
import glob
ROS2 = "--ros2" in sys.argv
if ROS2:
  # The engineai ros2 sim model (mesh collision, as used by the ros2 acceptance test).
  spec = mj.MjSpec.from_file(glob.glob(
    "/home/romoya-1/SpringWang/engineai_ros2_workspace/src/simulation/*/assets/resource/pm_v2_mesh.xml")[0])
else:
  spec = P.get_spec_ros2_geom() if "--ros2_geom" in sys.argv else P.get_spec()


def split_geom(g, keep_frac, pad_at_low_z):
  """Split a box/cylinder along its local z into a non-pad part (keeps the name) and a
  '<name>_pad' part; the pad is the low-z (toward the knee) or high-z end."""
  q = np.array(g.quat, float); q /= np.linalg.norm(q)
  R = np.zeros(9); mj.mju_quat2Mat(R, q); R = R.reshape(3, 3)
  h = float(g.size[1] if g.type == mj.mjtGeom.mjGEOM_CYLINDER else g.size[2])
  k = 1 if g.type == mj.mjtGeom.mjGEOM_CYLINDER else 2
  h_keep, h_pad = h * keep_frac, h * (1 - keep_frac)
  c = np.array(g.pos, float); sgn = -1.0 if pad_at_low_z else 1.0
  pad_c = c + R @ np.array([0, 0, sgn * (h - h_pad)])
  keep_c = c + R @ np.array([0, 0, -sgn * (h - h_keep)])
  pad = g.parent.add_geom(name=g.name + "_pad", type=g.type, quat=q, pos=pad_c,
                          contype=g.contype, conaffinity=g.conaffinity, group=g.group,
                          friction=g.friction, condim=g.condim, solref=g.solref, solimp=g.solimp)
  size = np.array(g.size, float); size[k] = h_pad; pad.size = size
  size = np.array(g.size, float); size[k] = h_keep; g.size = size; g.pos = keep_c


# Pads (user, 2026-11-27): hip_yaw cylinder = only its lower 1/3 (toward the knee);
# knee1 box (shin) = only its upper 1/2 (toward the knee).
PAD_GEOMS, NOT_PAD = set(), set()
if ROS2:
  # Meshes cannot be cut: overlay the mjlab pad primitives (same link frames) as
  # translucent, non-colliding red shapes on the hip_yaw / knee links.
  ref = P.get_spec_pads()
  for side, sfx in (("left", "L"), ("right", "R")):
    for gn, bn in ((f"collision_{side}_hip_yaw_pad", f"LINK_HIP_YAW_{sfx}"),
                   (f"collision_{side}_knee1_pad", f"LINK_KNEE_PITCH_{sfx}"),
                   (f"collision_{side}_knee_pitch", f"LINK_KNEE_PITCH_{sfx}")):
      rg = [x for x in ref.geoms if x.name == gn][0]
      spec.body(bn).add_geom(name="overlay_" + gn, type=rg.type, size=rg.size, pos=rg.pos,
                             quat=rg.quat, contype=0, conaffinity=0, group=2,
                             rgba=[1, 0.1, 0.1, 0.9])
      PAD_GEOMS.add("overlay_" + gn)
  NOT_PAD = {"__whole_link__"}
elif "--ros2_geom" not in sys.argv:
  for side in ("left", "right"):
    gy = [g for g in spec.geoms if g.name == f"collision_{side}_hip_yaw"][0]
    split_geom(gy, keep_frac=2 / 3, pad_at_low_z=True)
    gk = [g for g in spec.geoms if g.name == f"collision_{side}_knee1"][0]
    split_geom(gk, keep_frac=1 / 2, pad_at_low_z=False)
    PAD_GEOMS |= {f"collision_{side}_hip_yaw_pad", f"collision_{side}_knee1_pad"}
  NOT_PAD = {f"collision_{s}_{n}" for s in ("left", "right") for n in ("hip_yaw", "knee1")}
spec.worldbody.add_geom(type=mj.mjtGeom.mjGEOM_PLANE, size=[3, 3, 0.1], rgba=[0.8, 0.8, 0.8, 1])
m = spec.compile()
d = mj.MjData(m)
if m.nkey:
  mj.mj_resetDataKeyframe(m, d, 0)
mj.mj_forward(m, d)
for g in range(m.ngeom):
  if m.geom_contype[g] or m.geom_conaffinity[g] or m.geom(g).name.startswith("overlay_"):
    name = m.body(m.geom_bodyid[g]).name
    gname = m.geom(g).name
    if gname.startswith("overlay_"):
      print(f"{name:22s} {gname:32s} (pad overlay)"); continue
    whole = name in highlight and not (ROS2 and any(k in name for k in ("HIP_YAW", "KNEE_PITCH")))
    hl = (gname in PAD_GEOMS) or (whole and gname not in NOT_PAD) if not args else name in highlight
    m.geom_rgba[g] = [1, 0.1, 0.1, 0.8] if hl else [0.2, 0.6, 1.0, 0.35]
    print(f"{name:22s} {gname:32s} size={m.geom_size[g].round(3)} pos={m.geom_pos[g].round(3)}"
          + ("   <-- protector" if hl else ""))
with viewer.launch_passive(m, d) as v:
  v.opt.geomgroup[3] = 1  # show collision geoms
  v.opt.geomgroup[2] = 1  # keep visual meshes
  while v.is_running():
    v.sync()
