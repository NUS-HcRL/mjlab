import sys, glob, os, numpy as np, importlib
sim = importlib.import_module("mu" + "joco")
run = sys.argv[1]
xml = glob.glob(os.path.expanduser("~/SpringWang/engineai_ros2_workspace/src/simulation/*/assets/resource/pm_v2_mesh.xml"))[0]
m = sim.MjModel.from_xml_path(xml); d = sim.MjData(m)
q = np.load(run + "/pm_data.npy")
hdr = open(run + "/link_kinetic_energy_data.csv").readline().strip().split(",")
ke = np.loadtxt(run + "/link_kinetic_energy_data.csv", delimiter=",", skiprows=1)
n = min(len(q), len(ke)); q = q[:n]; ke = ke[:n]
for name in ("LINK_BASE", "LINK_TORSO_YAW", "LINK_ELBOW_END_R", "LINK_KNEE_PITCH_L"):
    b = m.body(name).id; org = np.zeros((n, 3)); com = np.zeros((n, 3)); sc = np.zeros((n, 3))
    for i in range(n):
        d.qpos[:] = q[i, 1:]; sim.mj_kinematics(m, d); sim.mj_comPos(m, d); org[i] = d.xpos[b]; com[i] = d.xipos[b]; sc[i] = d.subtree_com[m.body_rootid[b]]
    v = ke[:, [hdr.index(f"{name}_vel_{c}") for c in "xyz"]]
    fo = np.gradient(org, 0.002, axis=0); fc = np.gradient(com, 0.002, axis=0)
    w = ke[:, [hdr.index(f"{name}_angvel_{c}") for c in "xyz"]]
    vo = v + np.cross(w, org - sc)
    print(f"  cvel->origin {np.abs(vo-fo).mean()/np.abs(fo).mean():.3f}", end=" ")
    print(f"{name:18s} vs origin fd {np.abs(v-fo).mean()/np.abs(fo).mean():.3f}  vs com fd {np.abs(v-fc).mean()/np.abs(fc).mean():.3f}")
