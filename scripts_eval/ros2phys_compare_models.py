"""Compare the engineai ros2 acceptance-sim model (pm_v2_mesh.xml + runtime solref_6mm) with
the mjlab PM1 robot models: options, bodies (mass), joints (armature / damping /
frictionloss / range), actuators, collision geoms (type, contype/conaffinity, condim,
friction, solref, solimp, margin) and the floor.

Usage: python scripts_eval/ros2phys_compare_models.py [--cfg PM_PAD_ROBOT_CFG] [--geoms]
"""
import argparse
import glob
import importlib
import os

import numpy as np

mj = importlib.import_module("mu" + "joco")

ROS2_SIM = glob.glob(os.path.expanduser("~/SpringWang/engineai_ros2_workspace/src/simulation/mu*oco"))[0]
ROS2_XML = os.path.join(ROS2_SIM, "assets", "resource", "pm_v2_mesh.xml")
SOLREF_6MM_BODIES = ("LINK_ELBOW_PITCH_L", "LINK_ELBOW_PITCH_R", "LINK_KNEE_PITCH_L", "LINK_KNEE_PITCH_R",
                     "LINK_HIP_YAW_L", "LINK_HIP_YAW_R", "LINK_SHOULDER_YAW_L", "LINK_SHOULDER_YAW_R")


def load_ros2_model(solref_6mm=(0.0005, 1.0)):
  """ros2 sim: mj_loadXML(pm_v2_mesh.xml) + ApplySolref6mmMeshCollisionPreset (sim_manager.cc)."""
  m = mj.MjModel.from_xml_path(ROS2_XML)
  for b in SOLREF_6MM_BODIES:
    bid = m.body(b).id
    for g in range(m.ngeom):
      if m.geom_bodyid[g] == bid and m.geom_contype[g] != 0:
        m.geom_solref[g] = solref_6mm
  return m


def gname(m, g):
  n = m.geom(g).name
  return n if n else f"<{m.body(m.geom_bodyid[g]).name}#{g}>"


def opt_str(m):
  o = m.opt
  return (f"timestep {o.timestep} integrator {o.integrator} cone {o.cone} solver {o.solver} "
          f"iterations {o.iterations} ls_iterations {o.ls_iterations} tolerance {o.tolerance} "
          f"impratio {o.impratio} noslip {o.noslip_iterations} ccd_iterations {o.ccd_iterations} "
          f"disableflags {o.disableflags} enableflags {o.enableflags} o_margin {o.o_margin}")


def dump_geoms(m, prefix=""):
  rows = []
  for g in range(m.ngeom):
    if m.geom_contype[g] == 0 and m.geom_conaffinity[g] == 0:
      continue
    t = mj.mjtGeom(m.geom_type[g]).name.replace("mjGEOM_", "")
    rows.append((m.body(m.geom_bodyid[g]).name.replace(prefix, ""), gname(m, g).replace(prefix, ""), t,
                 int(m.geom_contype[g]), int(m.geom_conaffinity[g]), int(m.geom_condim[g]),
                 tuple(np.round(m.geom_friction[g], 4)), tuple(np.round(m.geom_solref[g], 4)),
                 tuple(np.round(m.geom_solimp[g][:3], 4)), round(float(m.geom_margin[g]), 4),
                 int(m.geom_priority[g])))
  return rows


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--cfg", default="PM_PAD_ROBOT_CFG")
  ap.add_argument("--geoms", action="store_true")
  a = ap.parse_args()
  r = load_ros2_model()
  print("ROS2 option:", opt_str(r))
  from mjlab.asset_zoo.robots.engineai_pm01 import pm01_8 as P
  from mjlab.entity import Entity
  ent = Entity(getattr(P, a.cfg))
  ml = ent.spec.compile()
  print("mjlab entity option (env overrides it):", opt_str(ml))
  # bodies
  print("\n== body masses (ros2 vs mjlab) ==")
  tot_r = tot_m = 0.0
  for b in range(1, r.nbody):
    n = r.body(b).name
    try:
      bm = ml.body(n).id
    except KeyError:
      print(f"  {n:24s} ros2 {r.body_mass[b]:.4f}  mjlab MISSING"); continue
    tot_r += r.body_mass[b]; tot_m += ml.body_mass[bm]
    d = abs(r.body_mass[b] - ml.body_mass[bm])
    di = np.abs(r.body_inertia[b] - ml.body_inertia[bm]).max()
    dp = np.abs(r.body_ipos[b] - ml.body_ipos[bm]).max()
    if d > 1e-4 or di > 1e-6 or dp > 1e-5:
      print(f"  {n:24s} mass {r.body_mass[b]:.4f} vs {ml.body_mass[bm]:.4f}  dinertia {di:.2e} dipos {dp:.2e}")
  print(f"  total robot mass ros2 {tot_r:.3f} mjlab {tot_m:.3f}")
  print("\n== joints: armature / damping / frictionloss / range (ros2 | mjlab) ==")
  for j in range(r.njnt):
    n = r.joint(j).name
    if not n.startswith("J"):
      continue
    jm = ml.joint(n).id
    dr, dm = r.jnt_dofadr[j], ml.jnt_dofadr[jm]
    print(f"  {n:22s} arm {r.dof_armature[dr]:.6f}|{ml.dof_armature[dm]:.6f}  damp {r.dof_damping[dr]:.2f}|{ml.dof_damping[dm]:.2f}"
          f"  fl {r.dof_frictionloss[dr]:.2f}|{ml.dof_frictionloss[dm]:.2f}  range {np.round(r.jnt_range[j], 3)}|{np.round(ml.jnt_range[jm], 3)}"
          f"  actfrc {np.round(r.jnt_actfrcrange[j],1)}|{np.round(ml.jnt_actfrcrange[jm],1)}")
  print("\n== actuators ==")
  for i in range(r.nu):
    print(f"  ros2 {r.actuator(i).name:26s} gain {r.actuator_gainprm[i][0]:.1f} bias {np.round(r.actuator_biasprm[i][:3],2)} ctrlrange {r.actuator_ctrlrange[i]} forcerange {r.actuator_forcerange[i]}")
  for i in range(ml.nu):
    print(f"  mjlab {ml.actuator(i).name:26s} gain {ml.actuator_gainprm[i][0]:.1f} bias {np.round(ml.actuator_biasprm[i][:3],2)} forcerange {ml.actuator_forcerange[i]}")
  # Geom-by-geom check (compiled values, incl. mesh hulls) ros2 vs this mjlab cfg.
  def key(m, g):
    return (m.body(m.geom_bodyid[g]).name, int(m.geom_type[g]), tuple(np.round(m.geom_size[g], 5)))
  rg = sorted((key(r, g), g) for g in range(r.ngeom) if (r.geom_contype[g] or r.geom_conaffinity[g]) and r.geom_bodyid[g] != 0)
  mg = sorted((key(ml, g), g) for g in range(ml.ngeom) if (ml.geom_contype[g] or ml.geom_conaffinity[g]))
  print(f"\n== geom-by-geom check: ros2 {len(rg)} collision geoms, mjlab {len(mg)} ==")
  bad = 0
  fields = ("geom_type", "geom_contype", "geom_conaffinity", "geom_condim", "geom_priority", "geom_solmix",
            "geom_friction", "geom_solref", "geom_solimp", "geom_margin", "geom_gap", "geom_size", "geom_pos",
            "geom_quat", "geom_rbound", "geom_aabb")
  for (kr, gr), (km, gm) in zip(rg, mg):
    diffs = [f for f in fields if np.abs(np.asarray(getattr(r, f)[gr], float) - np.asarray(getattr(ml, f)[gm], float)).max() > 1e-6]
    if r.geom_type[gr] == mj.mjtGeom.mjGEOM_MESH:
      mr, mm = r.geom_dataid[gr], ml.geom_dataid[gm]
      vr = r.mesh_vert[r.mesh_vertadr[mr]: r.mesh_vertadr[mr] + r.mesh_vertnum[mr]]
      vm = ml.mesh_vert[ml.mesh_vertadr[mm]: ml.mesh_vertadr[mm] + ml.mesh_vertnum[mm]]
      if vr.shape != vm.shape or np.abs(vr - vm).max() > 1e-6:
        diffs.append("mesh_vert")
    if kr[0] != km[0] or diffs:
      bad += 1
      print(f"  MISMATCH {kr[0]} vs {km[0]} ({gname(ml, gm)}): {diffs}")
  print(f"  {len(rg) - bad}/{len(rg)} identical" + ("" if len(rg) == len(mg) else "  (COUNT MISMATCH)"))
  if a.geoms:
    hdr = ("body", "geom", "type", "ct", "ca", "cd", "friction", "solref", "solimp", "margin", "prio")
    print("\n== ROS2 collision geoms ==")
    for row in dump_geoms(r):
      print("  ", row)
    print(f"\n== mjlab {a.cfg} collision geoms ==")
    for row in dump_geoms(ml):
      print("  ", row)
    print(hdr)


if __name__ == "__main__":
  main()
