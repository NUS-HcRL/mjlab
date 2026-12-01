"""Numerical check of the PM1 left/right mirror (src/mjlab/rl/symmetry.py).

For random configurations (random root orientation, random joint angles and velocities):
  q' = mirror(q): root pos (x,-y,z), root quat (w,-x,y,-z), joints signed-permuted,
  qvel': root lin vel (x,-y,z), root ang vel (local, axial) (-x,y,-z), joints signed-permuted.
Check, for every body B with mirror partner B' (L<->R by name):
  pos_B(q') = M pos_B'(q),  R_B(q') = M R_B'(q) M,  v_B(q') = M v_B'(q),  w_B(q') = -M w_B'(q),
and the sensors used by the observations: gyro (axial), framelinvel (polar), projected gravity.
Usage: python scripts_eval/sym_fk_check.py  (builds the Pads3 env with 2 envs on DEV)."""
import importlib, os, sys, numpy as np, torch, mjlab.tasks  # noqa
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg
from mjlab.rl.symmetry import build_env_mirror, joint_mirror_from_names

mj = importlib.import_module("mu" + "joco")
task = "Mjlab-Falling-Flat-PM1-AMP-Contact-Peak-Finetune-Scenario-8-Pads3"
cfg = load_env_cfg(task); cfg.scene.num_envs = 2
env = ManagerBasedRlEnv(cfg=cfg, device=os.environ.get("DEV", "cuda:0"))
mirror = build_env_mirror(env)  # also checks default pose / action scale consistency
rob = env.scene["robot"]; jn = list(rob.joint_names)
jperm, jsign = joint_mirror_from_names(jn)
print("joint mirror:")
for i, n in enumerate(jn):
  print(f"  {n:24s} -> {jn[jperm[i]]:24s} sign {jsign[i]:+.0f}")

m = env.sim.mj_model; d = mj.MjData(m)
# robot joints in model: free joint then hinge joints named robot/J..
fj = [i for i in range(m.njnt) if m.jnt_type[i] == mj.mjtJoint.mjJNT_FREE][0]
hinge = [m.joint("robot/" + n).id for n in jn]
qadr = [m.jnt_qposadr[j] for j in hinge]; vadr = [m.jnt_dofadr[j] for j in hinge]
f_q = m.jnt_qposadr[fj]; f_v = m.jnt_dofadr[fj]
bodies = [m.body(i).name for i in range(m.nbody) if m.body(i).name.startswith("robot/")]
def partner(b):
  if b.endswith("_L"): return b[:-2] + "_R"
  if b.endswith("_R"): return b[:-2] + "_L"
  return b
bid = {b: m.body(b).id for b in bodies}
M = np.diag([1.0, -1.0, 1.0])
rng = np.random.default_rng(0)
def sens(name):
  s = m.sensor(name); return d.sensordata[m.sensor_adr[s.id]: m.sensor_adr[s.id] + m.sensor_dim[s.id]].copy()
def run(qpos, qvel):
  d.qpos[:] = qpos; d.qvel[:] = qvel; mj.mj_forward(m, d)
  pos = {b: d.xpos[bid[b]].copy() for b in bodies}
  rot = {b: d.xmat[bid[b]].reshape(3, 3).copy() for b in bodies}
  vel = {}
  for b in bodies:
    v6 = np.zeros(6); mj.mj_objectVelocity(m, d, mj.mjtObj.mjOBJ_BODY, bid[b], v6, 0)
    # mj_objectVelocity reports the velocity at the body COM (xipos); body COMs are not
    # mirror-symmetric in the CAD inertials, so shift to the body frame origin (xpos).
    v6[3:] += np.cross(v6[:3], d.xpos[bid[b]] - d.xipos[bid[b]])
    vel[b] = v6  # (ang, lin) world frame at the body origin
  R0 = d.xmat[bid["robot/LINK_BASE"]].reshape(3, 3)
  pg = R0.T @ np.array([0, 0, -1.0])
  return pos, rot, vel, sens("robot/imu_angular_velocity"), sens("robot/imu_link_linear_velocity"), pg
worst = dict(pos=0, rot=0, lin=0, ang=0, gyro=0, linvel=0, pg=0); worst_body = {}; worst_noelbow = {}
lo = m.jnt_range[hinge, 0]; hi = m.jnt_range[hinge, 1]
for trial in range(200):
  q = m.qpos0.copy(); v = np.zeros(m.nv)
  q[f_q:f_q + 3] = [rng.normal() * 0.3, rng.normal() * 0.3, 0.8 + 0.2 * rng.random()]
  quat = rng.normal(size=4); quat /= np.linalg.norm(quat); q[f_q + 3:f_q + 7] = quat
  qj = rng.uniform(np.maximum(lo, -1.5), np.minimum(hi, 1.5)); q[qadr] = qj
  v[f_v:f_v + 6] = rng.normal(size=6); vj = rng.normal(size=24) * 2.0; v[vadr] = vj
  qm = q.copy(); vm = v.copy()
  qm[f_q:f_q + 3] = M @ q[f_q:f_q + 3]
  qm[f_q + 3:f_q + 7] = quat * np.array([1, -1, 1, -1])
  qm[qadr] = np.array(jsign) * qj[jperm]
  vm[f_v:f_v + 3] = M @ v[f_v:f_v + 3]          # free joint lin vel: world frame (polar)
  vm[f_v + 3:f_v + 6] = -M @ v[f_v + 3:f_v + 6]  # free joint ang vel: local frame (axial)
  vm[vadr] = np.array(jsign) * vj[jperm]
  A = run(q, v); B = run(qm, vm)
  for b in bodies:
    p = partner(b)
    e = dict(pos=np.abs(B[0][b] - M @ A[0][p]).max(),
             rot=np.abs(B[1][b] - M @ A[1][p] @ M).max(),
             ang=np.abs(B[2][b][:3] - (-M @ A[2][p][:3])).max(),
             lin=np.abs(B[2][b][3:] - M @ A[2][p][3:]).max())
    for k, x in e.items():
      if x > worst[k]: worst[k] = x; worst_body[k] = b
      if "ELBOW" not in b: worst_noelbow[k] = max(worst_noelbow.get(k, 0.0), x)
  for k, i, S in (("gyro", 3, -M), ("linvel", 4, M), ("pg", 5, M)):
    worst[k] = max(worst[k], np.abs(B[i] - S @ A[i]).max())
print("max abs mirror error over 200 random states:")
for k, x in worst.items():
  print(f"  {k:7s} {x:.2e}  {worst_body.get(k, '')}")
print("bodies excluding elbow links:", {k: f"{x:.1e}" for k, x in worst_noelbow.items()})
# observation-level check: policy obs of mirrored state == mirror_obs(policy obs) via the env itself
print("policy mirror dim", mirror.group_mirrors["policy"].perm.numel(), "critic", mirror.group_mirrors["critic"].perm.numel())

# ---- env-level check: write a state and its mirror into env 0 / env 1, recompute every
# policy/critic observation term (single frame) and compare term(env1) with mirror(term(env0)).
from mjlab.rl.symmetry import DEFAULT_TERM_KINDS, _term_mirror
dev = env.device; Mt = torch.tensor([1.0, -1.0, 1.0], device=dev)
om = env.observation_manager
obs, _ = env.reset()
for _ in range(30):  # get into a generic non-default state
  obs, *_ = env.step(torch.randn(2, 24, device=dev) * 0.5)
# history layout: last D block of the flattened term == current frame
o = obs["policy"]; jp_now = (rob.data.joint_pos - rob.data.default_joint_pos)[0]
blk = o[0, 30:150].reshape(5, 24)
print("history layout: |joint_pos block[-1] - q_rel| =", (blk[-1] - jp_now).abs().max().item(),
      " block[0] =", (blk[0] - jp_now).abs().max().item(), "(noise <= 0.01)")
pos = rob.data.root_link_pos_w.clone(); quat = rob.data.root_link_quat_w.clone()
lin = rob.data.root_link_lin_vel_w.clone(); ang = rob.data.root_link_ang_vel_w.clone()
q = rob.data.joint_pos.clone(); qd = rob.data.joint_vel.clone()
org = env.scene.env_origins
jp_t = torch.tensor(jperm, device=dev); js_t = torch.tensor(jsign, device=dev)
st = torch.zeros(2, 13, device=dev)
st[0, :3] = pos[0]; st[0, 3:7] = quat[0]; st[0, 7:10] = lin[0]; st[0, 10:13] = ang[0]
st[1, :3] = (pos[0] - org[0]) * Mt + org[1]
st[1, 3:7] = quat[0] * torch.tensor([1.0, -1.0, 1.0, -1.0], device=dev)
st[1, 7:10] = lin[0] * Mt; st[1, 10:13] = -ang[0] * Mt
qq = torch.stack([q[0], q[0][jp_t] * js_t]); qqd = torch.stack([qd[0], qd[0][jp_t] * js_t])
# gravity direction is randomized per env (randomize_gravity, symmetric roll range): mirror it too
rob.data.gravity_vec_w[1] = rob.data.gravity_vec_w[0] * Mt
rob.write_root_state_to_sim(st); rob.write_joint_state_to_sim(qq, qqd); env.sim.forward()
env.scene.update(dt=0.0) if hasattr(env.scene, "update") else None
for g in ("policy", "critic"):
  for name, tcfg in zip(om.active_terms[g], om._group_obs_term_cfgs[g]):
    if name == "actions":
      continue  # last action is just the action vector (mirrored like the action itself)
    x = tcfg.func(env, **tcfg.params)
    p, s = _term_mirror(DEFAULT_TERM_KINDS[name], x.shape[1], jperm, jsign)
    xm = x[0][torch.tensor(p, device=dev)] * torch.tensor(s, device=dev)
    print(f"  {g:6s} {name:18s} |x(mirror state) - mirror(x)| = {(x[1] - xm).abs().max().item():.2e}"
          f"   (|x| = {x[0].abs().max().item():.2f})")
