"""Isolated impact test, CPU MuJoCo vs mujoco_warp: one ros2 collision mesh on a free 2 kg body
dropped onto the ros2 floor at 3 m/s in random orientations, ros2 options (dt 0.002, Euler,
Newton 100/50, tol 1e-10), robot/floor contact params of pm_v2_mesh.xml. Per mesh: median
warp/CPU ratio of the peak net normal force and of the peak single-contact normal force, and
the mean number of floor contacts at the peak.

Usage: python scripts_eval/ros2phys_drop_test.py [ndrops]
"""
import importlib
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ros2phys_compare_models import ROS2_XML  # noqa: E402

mj = importlib.import_module("mu" + "joco")
mjw = importlib.import_module("mu" + "joco_warp")
import warp as wp  # noqa: E402

MESHES = ("LINK_HEAD_YAW", "LINK_TORSO_YAW", "LINK_SHOULDER_YAW_L", "LINK_ELBOW_PITCH_L",
          "LINK_KNEE_PITCH_L", "LINK_HIP_PITCH_L", "LINK_BASE")


def build(mesh):
  spec = mj.MjSpec.from_file(ROS2_XML)
  for b in list(spec.worldbody.bodies):
    spec.delete(b)
  for coll in (spec.lights, spec.keys, spec.sensors, spec.actuators):
    for e in list(coll):
      spec.delete(e)
  body = spec.worldbody.add_body(name="probe")
  body.add_freejoint()
  body.add_geom(type=mj.mjtGeom.mjGEOM_MESH, meshname=mesh, contype=1, conaffinity=1, condim=6,
                friction=(1, 0.005, 0.0001), solref=(0.0005, 1), solimp=(0.9, 0.95, 0.001, 0.5, 2),
                mass=2.0)
  return spec.compile()


def floor_cpu(m, d, f6):
  fs = []
  for k in range(d.ncon):
    mj.mj_contactForce(m, d, k, f6)
    fs.append(f6[0])
  return fs


def main():
  nd = int(sys.argv[1]) if len(sys.argv) > 1 else 16
  rng = np.random.default_rng(1)
  print(f"{'mesh':22s} net warp/cpu  maxc warp/cpu  contacts@peak cpu/warp   (median over {nd} drops)")
  for mesh in MESHES:
    m = build(mesh)
    gid = m.ngeom - 1
    mid = m.geom_dataid[gid]
    v = m.mesh_vert[m.mesh_vertadr[mid]: m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
    wm = mjw.put_model(m)
    f6 = np.zeros(6)
    rn, rc, ncc, ncw = [], [], [], []
    for _ in range(nd):
      d = mj.MjData(m)
      q = rng.normal(size=4)
      q /= np.linalg.norm(q)
      d.qpos[3:7] = q
      mj.mj_kinematics(m, d)
      R = d.geom_xmat[gid].reshape(3, 3)
      zmin = (v @ R.T + d.geom_xpos[gid])[:, 2].min()
      d.qpos[2] = -zmin + 0.01
      d.qvel[2] = -3.0
      mj.mj_forward(m, d)
      wd = mjw.put_data(m, d, nconmax=16, njmax=128)
      cid = wp.array(np.arange(16, dtype=np.int32), dtype=int)
      fw = wp.zeros(16, dtype=wp.spatial_vector)
      pc = (0.0, 0.0, 0)
      pw = (0.0, 0.0, 0)
      for _step in range(40):
        mj.mj_step(m, d)
        fs = floor_cpu(m, d, f6)
        if fs and sum(fs) > pc[0]:
          pc = (sum(fs), max(fs), len(fs))
        mjw.step(wm, wd)
        n = int(wd.nacon.numpy()[0])
        if n:
          mjw.contact_force(wm, wd, cid, False, fw)
          fz = fw.numpy()[:n, 0]  # contact frame: normal first
          if fz.sum() > pw[0]:
            pw = (float(fz.sum()), float(fz.max()), n)
      if pc[0] > 0 and pw[0] > 0:
        rn.append(pw[0] / pc[0])
        rc.append(pw[1] / pc[1])
        ncc.append(pc[2])
        ncw.append(pw[2])
    print(f"{mesh:22s} {np.median(rn):12.2f} {np.median(rc):14.2f}   {np.mean(ncc):.1f}/{np.mean(ncw):.1f}")


if __name__ == "__main__":
  main()
