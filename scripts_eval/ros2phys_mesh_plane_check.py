"""Plane-vs-mesh collision: CPU MuJoCo vs mujoco_warp for every ros2 collision mesh.

Each mesh (as compiled in the ros2 model) is put on a free body over a plane in random
orientations with its lowest hull vertex 5 mm below the plane; reports per mesh how often
warp finds no contact although CPU does, and the deepest-contact difference.
"""
import importlib
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ros2phys_compare_models import ROS2_XML  # noqa: E402

mj = importlib.import_module("mu" + "joco")
mjw = importlib.import_module("mu" + "joco_warp")


def main():
  rng = np.random.default_rng(0)
  src = mj.MjSpec.from_file(ROS2_XML)
  meshes = sorted({g.meshname for g in src.geoms if g.type == mj.mjtGeom.mjGEOM_MESH and g.contype != 0})
  ntest = int(sys.argv[1]) if len(sys.argv) > 1 else 64
  print(f"{'mesh':26s} hullverts  cpu_hits  warp_miss  mean|ddist|mm  ncon cpu/warp")
  for mesh in meshes:
    spec = mj.MjSpec.from_file(ROS2_XML)
    for b in list(spec.worldbody.bodies):
      spec.delete(b)
    body = spec.worldbody.add_body(name="probe")
    body.add_freejoint()
    body.add_geom(type=mj.mjtGeom.mjGEOM_MESH, meshname=mesh, contype=1, conaffinity=1, condim=6)
    for li in list(spec.lights):
      spec.delete(li)
    for k in list(spec.keys):
      spec.delete(k)
    for s in list(spec.sensors):
      spec.delete(s)
    for a in list(spec.actuators):
      spec.delete(a)
    m = spec.compile()
    d = mj.MjData(m)
    gid = m.ngeom - 1
    mid = m.geom_dataid[gid]
    v = m.mesh_vert[m.mesh_vertadr[mid]: m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
    wm = mjw.put_model(m)
    wd = mjw.put_data(m, d, nconmax=64, njmax=512)
    hits = miss = 0
    dd, nc, nw = [], [], []
    for _ in range(ntest):
      q = rng.normal(size=4)
      q /= np.linalg.norm(q)
      d.qpos[3:7] = q
      d.qpos[:3] = 0
      mj.mj_kinematics(m, d)
      R = d.geom_xmat[gid].reshape(3, 3)
      zmin = (v @ R.T + d.geom_xpos[gid])[:, 2].min()
      d.qpos[2] = -zmin - 0.005
      mj.mj_forward(m, d)
      cpu = [d.contact[i].dist for i in range(d.ncon)]
      wd.qpos.assign(d.qpos[None].astype(np.float32))
      mjw.forward(wm, wd)
      n = int(wd.nacon.numpy()[0])
      wdist = list(wd.contact.dist.numpy()[:n])
      if cpu:
        hits += 1
        nc.append(len(cpu))
        nw.append(n)
        if n == 0:
          miss += 1
        else:
          dd.append(abs(min(cpu) - min(wdist)) * 1000)
    print(f"{mesh:26s} {m.mesh_vertnum[mid]:9d} {hits:9d} {miss:10d} {np.mean(dd) if dd else float('nan'):13.2f}  "
          f"{np.mean(nc) if nc else 0:.1f}/{np.mean(nw) if nw else 0:.1f}")


if __name__ == "__main__":
  main()
