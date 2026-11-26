"""For forward-ish pushes in ros2 S1 records: does the robot land face-down (front fall) or
turn and land on its back? Uses pelvis orientation at switch+2.8 s (torso x-axis vs world z).
Usage: fall_turn_stats.py <label>=<8dir_batch_dir> ...  """
import csv, glob, os, sys, numpy as np
def quat_rot(q):
    w, x, y, z = q
    return np.array([[1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y)], [2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x)], [2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)]])
for arg in sys.argv[1:]:
    lab, b = arg.split("=", 1); res = {}
    for p in glob.glob(b + "/*N-*/*/pm_data.npy"):
        run = os.path.basename(os.path.dirname(os.path.dirname(p)))
        if run.endswith("N-1"): continue
        d = run.rsplit("-", 2)[0]
        try: sw = [float(r["timestamp"]) for r in csv.DictReader(open(os.path.dirname(p) + "/policy_switch.csv")) if r["to_mode"].strip('"') == "amp"][0]
        except Exception: continue
        pm = np.load(p); i0 = np.searchsorted(pm[:, 0], sw); i1 = min(np.searchsorted(pm[:, 0], sw + 2.8), len(pm) - 1)
        R0, R1 = quat_rot(pm[i0, 4:8]), quat_rot(pm[i1, 4:8])
        fwd_z = R1[2, 0]  # pelvis forward axis z: <0 face down, >0 face up
        yaw0, yaw1 = np.arctan2(R0[1, 0], R0[0, 0]), np.arctan2(R1[1, 0], R1[0, 0])
        dyaw = abs((yaw1 - yaw0 + np.pi) % (2 * np.pi) - np.pi)
        res.setdefault(d, []).append((fwd_z < -0.5, fwd_z > 0.5, dyaw > np.pi / 2))
    print(f"== {lab}  (face-down / face-up / turned >90deg yaw)")
    for d in sorted(res):
        a = np.array(res[d]); print(f"  {d:15s} n={len(a):3d}  face-down {a[:,0].mean():.2f}  face-up {a[:,1].mean():.2f}  turned {a[:,2].mean():.2f}")
