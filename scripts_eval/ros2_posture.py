"""Post-landing posture from ros2 recordings (pm_data.npy) at switch+T s via CPU FK on the ros2 model.
Usage: ros2_posture.py <label>=<8dir_batch_dir> [...]   (env T=2.8, MAXRUNS=80)"""
import csv, glob, importlib, os, sys, numpy as np
mj = importlib.import_module("mu" + "joco")
xml = glob.glob("/home/romoya-1/SpringWang/engineai_ros2_workspace/src/simulation/*/assets/resource/pm_v2_mesh.xml")[0]
m = mj.MjModel.from_xml_path(xml); d = mj.MjData(m)
T = float(os.environ.get("T", 2.8)); MAXR = int(os.environ.get("MAXRUNS", 80))
fl, fr = m.body("LINK_ANKLE_ROLL_L").id, m.body("LINK_ANKLE_ROLL_R").id
hl, hr = m.body("LINK_ELBOW_END_L").id, m.body("LINK_ELBOW_END_R").id
tor = m.body("LINK_TORSO_YAW").id
for arg in sys.argv[1:]:
    lab, b = arg.split("=", 1); rows = []
    runs = sorted(glob.glob(b + "/*N-*/*/pm_data.npy"), key=lambda p: int(p.split("/")[-3].rsplit("-", 1)[1]))
    runs = [p for p in runs if not p.split("/")[-3].endswith("N-1")][:MAXR]
    for p in runs:
        run = os.path.dirname(p)
        try:
            sw = [float(r["timestamp"]) for r in csv.DictReader(open(run + "/policy_switch.csv")) if r["to_mode"].strip('"') == "amp"][0]
        except Exception: continue
        pm = np.load(p); i = min(np.searchsorted(pm[:, 0], sw + T), len(pm) - 1)
        d.qpos[:7] = pm[i, 1:8]; d.qpos[7:] = pm[i, 8:32]; mj.mj_kinematics(m, d)
        x = d.xpos; R = d.xmat[tor].reshape(3, 3)
        hand_lat = max(abs((R.T @ (x[h] - x[tor]))[1]) for h in (hl, hr))
        body = x[1:, :2]; box = np.ptp(body, 0)
        rows.append((np.linalg.norm(x[fl, :2] - x[fr, :2]), max(x[fl, 2], x[fr, 2]), hand_lat, box[0] * box[1]))
    a = np.array(rows)
    q = lambda k: f"median {np.median(a[:, k]):.2f}  p90 {np.percentile(a[:, k], 90):.2f}  max {a[:, k].max():.2f}"
    print(f"== {lab}  n={len(a)}  (t = switch + {T}s)")
    print(f"  foot separation (m)   {q(0)}   >0.8: {(a[:, 0] > 0.8).mean():.2f}")
    print(f"  max ankle height (m)  {q(1)}   >0.35: {(a[:, 1] > 0.35).mean():.2f}")
    print(f"  hand lateral (m)      {q(2)}   >0.5: {(a[:, 2] > 0.5).mean():.2f}")
    print(f"  xy box area (m^2)     {q(3)}")
