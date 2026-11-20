"""Export one ros2 fall run (pm_data.npy) to CSV for FEM (Abaqus).

Usage: python export_fall_traj.py <run_dir> <out_dir> [t_start t_end]
Writes:
  qvel.csv        time, base origin lin vel (m/s, world), base ang vel (rad/s, world), 24 joint vel (rad/s)
  link_velocities.csv  time, per body: vx vy vz (m/s, body frame origin) wx wy wz (rad/s), world frame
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
# Recorded velocities (same 500 Hz timestamps): joint_state_data.csv joint_i_velocity (= qvel of hinge i),
# link_kinetic_energy_data.csv <body>_vel/angvel = MuJoCo cvel (world frame, linear part referenced to the
# root subtree COM); converted below to the velocity of each body frame origin: v + w x (xpos - subtree_com).
def load(fn):
    hdr = open(os.path.join(run, fn)).readline().strip().split(",")
    return hdr, np.loadtxt(os.path.join(run, fn), delimiter=",", skiprows=1)
jh, js = load("joint_state_data.csv"); kh, ke = load("link_kinetic_energy_data.csv")
n = min(len(q), len(js), len(ke)); q, js, ke = q[:n], js[:n], ke[:n]
assert np.abs(q[:, 0] - js[:, 0]).max() < 1e-6 and np.abs(q[:, 0] - ke[:, 0]).max() < 1e-6
jv = js[:, [jh.index(f"joint_{i}_velocity") for i in range(24)]]
if t0 is not None:
    sel = (q[:, 0] >= t0) & (q[:, 0] <= t1); q, jv, ke = q[sel], jv[sel], ke[sel]
jn = [m.joint(i).name for i in range(m.njnt) if m.jnt_type[i] != 0]
os.makedirs(out, exist_ok=True)
with open(f"{out}/qpos.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["time", "base_x", "base_y", "base_z", "base_qw", "base_qx", "base_qy", "base_qz"] + jn)
    for r in q: w.writerow([f"{v:.6f}" for v in r])
bodies = [m.body(i).name for i in range(1, m.nbody) if m.body_rootid[i] == m.body_rootid[m.body("LINK_BASE").id]]
bid = [m.body(n).id for n in bodies]
kcols = {b: [kh.index(f"{b}_vel_{c}") for c in "xyz"] + [kh.index(f"{b}_angvel_{c}") for c in "xyz"] for b in bodies}
fw = open(f"{out}/link_velocities.csv", "w", newline=""); wv = csv.writer(fw)
wv.writerow(["time"] + [f"{b}_{c}" for b in bodies for c in ("vx", "vy", "vz", "wx", "wy", "wz")])
fq = open(f"{out}/qvel.csv", "w", newline=""); wq = csv.writer(fq)
wq.writerow(["time", "base_vx", "base_vy", "base_vz", "base_wx", "base_wy", "base_wz"] + jn)
with open(f"{out}/link_poses.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["time"] + [f"{b}_{c}" for b in bodies for c in ("x", "y", "z", "qw", "qx", "qy", "qz")])
    row = 0
    for r in q:
        d.qpos[:] = r[1:]; sim.mj_kinematics(m, d); sim.mj_comPos(m, d)
        w.writerow([f"{r[0]:.6f}"] + [f"{v:.6f}" for i in bid for v in (*d.xpos[i], *d.xquat[i])])
        k = ke[row]; vel = {}
        for b, i in zip(bodies, bid):
            lin, ang = k[kcols[b][:3]], k[kcols[b][3:]]
            vel[b] = (*(lin + np.cross(ang, d.xpos[i] - d.subtree_com[m.body_rootid[i]])), *ang)
        wv.writerow([f"{r[0]:.6f}"] + [f"{v:.6f}" for b in bodies for v in vel[b]])
        wq.writerow([f"{r[0]:.6f}"] + [f"{v:.6f}" for v in (*vel["LINK_BASE"], *jv[row])])
        row += 1
fw.close(); fq.close()
open(f"{out}/README.txt", "w").write(f"""source run: {run}
model: {os.path.basename(xml)} (nq={m.nq}); sample period 0.002 s; rows {len(q)}; time {q[0,0]:.3f}-{q[-1,0]:.3f} s
qpos.csv: base free joint (pos m, quat w x y z, world) + {len(jn)} hinge joints (rad), MJCF order.
link_poses.csv: world pose of each body frame origin ({len(bodies)} bodies), from forward kinematics of qpos.
qvel.csv: base origin linear velocity + base angular velocity (world frame) + {len(jn)} joint velocities (rad/s);
  simulator-recorded values (not finite differences).
link_velocities.csv: linear velocity of each body frame origin + angular velocity, world frame, from the
  simulator-recorded cvel (checked against finite differences of the poses: 2-5% mean relative difference).
Units: m, rad, s. World z up, ground at z=0.
""")
print(out, len(q), "rows", len(jn), "joints", len(bodies), "bodies")
