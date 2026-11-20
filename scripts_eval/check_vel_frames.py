import sys, glob, numpy as np, pandas as pd
run = sys.argv[1]
q = np.load(glob.glob(run + "/pm_data.npy")[0])
js = pd.read_csv(run + "/joint_state_data.csv"); ke = pd.read_csv(run + "/link_kinetic_energy_data.csv")
n = min(len(q), len(js), len(ke)); q = q[:n]; js = js.iloc[:n]; ke = ke.iloc[:n]
print("time match", np.abs(q[:, 0] - js.timestamp.values).max(), np.abs(q[:, 0] - ke.timestamp.values).max())
dt = 0.002
jv = js[[f"joint_{i}_velocity" for i in range(24)]].values
fd = np.gradient(q[:, 8:], dt, axis=0)
print("joint vel vs finite diff: rel err", np.abs(jv - fd).mean() / np.abs(fd).mean())
jp = js[[f"joint_{i}_position" for i in range(24)]].values
print("joint pos vs qpos max diff", np.abs(jp - q[:, 8:]).max())
bv = ke[["LINK_BASE_vel_x", "LINK_BASE_vel_y", "LINK_BASE_vel_z"]].values
fdb = np.gradient(q[:, 1:4], dt, axis=0)
print("base lin vel (world?) vs fd: rel err", np.abs(bv - fdb).mean() / np.abs(fdb).mean())
# body-frame variant
def rot(qw):
    w, x, y, z = qw.T
    return np.stack([np.stack([1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y)], -1),
                     np.stack([2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x)], -1),
                     np.stack([2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)], -1)], -2)
R = rot(q[:, 4:8])
fdb_local = np.einsum("nji,nj->ni", R, fdb)
print("base lin vel vs fd in body frame: rel err", np.abs(bv - fdb_local).mean() / np.abs(fdb_local).mean())
# angular velocity from quaternion derivative (world frame): w = 2 * dq * conj(q)
dq = np.gradient(q[:, 4:8], dt, axis=0); qq = q[:, 4:8]
def qmul(a, b):
    w1,x1,y1,z1 = a.T; w2,x2,y2,z2 = b.T
    return np.stack([w1*w2-x1*x2-y1*y2-z1*z2, w1*x2+x1*w2+y1*z2-z1*y2, w1*y2-x1*z2+y1*w2+z1*x2, w1*z2+x1*y2-y1*x2+z1*w2], -1)
conj = qq * np.array([1, -1, -1, -1])
ww = 2 * qmul(dq, conj)[:, 1:]; wl = 2 * qmul(conj, dq)[:, 1:]
ba = ke[["LINK_BASE_angvel_x", "LINK_BASE_angvel_y", "LINK_BASE_angvel_z"]].values
print("base ang vel vs world fd", np.abs(ba - ww).mean() / np.abs(ww).mean(), " vs body fd", np.abs(ba - wl).mean() / np.abs(wl).mean())
