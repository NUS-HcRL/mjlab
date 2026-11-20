"""Export one ros2 fall run (pm_data.npy) to CSV for FEM (Abaqus).

Usage: python export_fall_traj.py <run_dir> <out_dir> [t_start t_end]
Writes:
  qpos.csv        time, base pos (m), base quat wxyz, 24 joint angles (rad, MJCF joint names)
  link_poses.csv  time, per body: x y z (m), qw qx qy qz (world frame, body frame origin)
  README.txt
"""
import sys, glob, os, numpy as np, csv
import importlib; sim = importlib.import_module("mu" + "joco")
run, out = sys.argv[1], sys.argv[2]
t0, t1 = (float(sys.argv[3]), float(sys.argv[4])) if len(sys.argv) > 4 else (None, None)
xml = glob.glob(os.path.expanduser("~/SpringWang/engineai_ros2_workspace/src/simulation/*/assets/resource/pm_v2_mesh.xml"))[0]
m = sim.MjModel.from_xml_path(xml); d = sim.MjData(m)
q = np.load(glob.glob(os.path.join(run, "pm_data.npy"))[0])
assert q.shape[1] == 1 + m.nq, (q.shape, m.nq)
if t0 is not None: q = q[(q[:, 0] >= t0) & (q[:, 0] <= t1)]
jn = [m.joint(i).name for i in range(m.njnt) if m.jnt_type[i] != 0]
os.makedirs(out, exist_ok=True)
with open(f"{out}/qpos.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["time", "base_x", "base_y", "base_z", "base_qw", "base_qx", "base_qy", "base_qz"] + jn)
    for r in q: w.writerow([f"{v:.6f}" for v in r])
bodies = [m.body(i).name for i in range(1, m.nbody) if m.body_rootid[i] == m.body_rootid[m.body("LINK_BASE").id]]
bid = [m.body(n).id for n in bodies]
with open(f"{out}/link_poses.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["time"] + [f"{b}_{c}" for b in bodies for c in ("x", "y", "z", "qw", "qx", "qy", "qz")])
    for r in q:
        d.qpos[:] = r[1:]; sim.mj_kinematics(m, d)
        w.writerow([f"{r[0]:.6f}"] + [f"{v:.6f}" for i in bid for v in (*d.xpos[i], *d.xquat[i])])
open(f"{out}/README.txt", "w").write(f"""source run: {run}
model: {os.path.basename(xml)} (nq={m.nq}); sample period 0.002 s; rows {len(q)}; time {q[0,0]:.3f}-{q[-1,0]:.3f} s
qpos.csv: base free joint (pos m, quat w x y z, world) + {len(jn)} hinge joints (rad), MJCF order.
link_poses.csv: world pose of each body frame origin ({len(bodies)} bodies), from forward kinematics of qpos.
Units: m, rad, s. World z up, ground at z=0.
""")
print(out, len(q), "rows", len(jn), "joints", len(bodies), "bodies")
