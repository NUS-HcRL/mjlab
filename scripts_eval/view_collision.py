"""Open the mjlab PM1 model (the XML used for training) in the MuJoCo viewer with the
collision geoms visible; geoms of the bodies given on the command line are drawn red.

Usage (mjlab env):
  python scripts_eval/view_collision.py                       # highlight all protector links
  python scripts_eval/view_collision.py LINK_ELBOW_PITCH_L LINK_SHOULDER_YAW_L
  python scripts_eval/view_collision.py --ros2_geom           # mesh limbs used by con3..con9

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
highlight = set(args or PROTECTORS)
spec = P.get_spec_ros2_geom() if "--ros2_geom" in sys.argv else P.get_spec()
spec.worldbody.add_geom(type=mj.mjtGeom.mjGEOM_PLANE, size=[3, 3, 0.1], rgba=[0.8, 0.8, 0.8, 1])
m = spec.compile()
d = mj.MjData(m)
if m.nkey:
  mj.mj_resetDataKeyframe(m, d, 0)
mj.mj_forward(m, d)
for g in range(m.ngeom):
  if m.geom_contype[g] or m.geom_conaffinity[g]:
    name = m.body(m.geom_bodyid[g]).name
    m.geom_rgba[g] = [1, 0.1, 0.1, 0.8] if name in highlight else [0.2, 0.6, 1.0, 0.35]
    print(f"{name:22s} {m.geom(g).name:32s} size={m.geom_size[g].round(3)}"
          + ("   <-- highlighted" if name in highlight else ""))
with viewer.launch_passive(m, d) as v:
  v.opt.geomgroup[3] = 1  # show collision geoms
  v.opt.geomgroup[2] = 1  # keep visual meshes
  while v.is_running():
    v.sync()
