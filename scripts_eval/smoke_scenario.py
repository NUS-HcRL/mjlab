import sys, mujoco, torch, numpy as np, mjlab.tasks
sys.path.insert(0, "/home/romoya-1/SpringWang/mjlab/scripts_eval")
from eval_substep_contact import Actor, VULN
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg
dev = "cuda:0"
cfg = load_env_cfg(sys.argv[2] if len(sys.argv) > 2 else "Mjlab-Falling-Flat-PM1-AMP-Contact-Peak-Finetune-Scenario")
import os; cfg.scene.num_envs = int(os.environ.get("SMOKE_ENVS", 4096))
env = ManagerBasedRlEnv(cfg=cfg, device=dev); env.common_step_counter = 10**9
sd = torch.load(sys.argv[1], map_location=dev, weights_only=False)["model_state_dict"]
actor = Actor(sd).to(dev).eval()
obs, _ = env.reset()
m = env.sim.mj_model
gx = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "trip_step_x"); gy = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "trip_step_y")
td = env._fall_trip_dir.clone(); slip = env._fall_slip_reset_mask.clone(); data = env._fall_last_reset_data_mask.clone()
print(f"data {data.float().mean():.3f} slip {slip.float().mean():.3f} trip {(td>0).float().mean():.3f}  trip dirs {torch.bincount(td, minlength=5).tolist()}")
pos = env.sim.model.geom_pos; org = env.scene.env_origins
i = torch.nonzero(td == 2)[0, 0]; j = torch.nonzero(td == 3)[0, 0]; k = torch.nonzero(td == 0)[0, 0]
print("trip -x env: step_x rel", (pos[i, gx] - org[i]).tolist(), "step_y rel z", (pos[i, gy] - org[i])[2].item())
print("trip +y env: step_y rel", (pos[j, gy] - org[j]).tolist())
print("none env: step_x z", (pos[k, gx] - org[k])[2].item())
base = env.scene["robot"].data.root_link_pos_w - org
print("trip -x base rel (first 3):", base[td == 2][:3].round(decimals=2).tolist())
sensor = env.scene.sensors["body_contact_force"]
names = []
for s in sensor._slots:
    if s.primary_name not in names: names.append(s.primary_name)
idx = torch.tensor([names.index(n) for n in VULN], device=dev)
wp = getattr(env, "_fall_push_residual_s", torch.zeros(env.num_envs, device=dev)).clone() > 0
cat0 = torch.where(td > 0, 1, torch.where(slip, 2, torch.where(wp, 3, 0)))  # 0 other, 1 trip, 2 slip, 3 walk-push w/ residual push
ep_peak = torch.zeros(env.num_envs, 4, device=dev); done_any = torch.zeros(env.num_envs, dtype=torch.bool, device=dev)
first_step_force = None
with torch.no_grad():
    for t in range(150):
        obs, _, term, trunc, _ = env.step(actor(obs["policy"]))
        f = torch.norm(sensor.data.force[:, idx], dim=-1)
        if t == 0:
            first_step_force = f.max(dim=1).values.clone()
            xf = env.scene["robot"].data.body_external_wrench[:, :, :3].norm(dim=-1).amax(dim=1)
            if wp.any(): print(f"walk-push residual envs {int(wp.sum())}: applied force at step 0 mean {xf[wp].mean():.0f} N (others {xf[~wp].mean():.0f} N)")
        fb = env.termination_manager.get_term("forbidden_body_contact_force")
        ep_peak[:, 0] = torch.where(done_any, ep_peak[:, 0], torch.maximum(ep_peak[:, 0], fb.float() * 1e4))
        done_any |= term | trunc
for c, nm in enumerate(["other", "trip", "slip", "wpush"]):
    sel = cat0 == c
    if not sel.any(): continue
    print(f"{nm:5s} n={int(sel.sum()):4d}  first-step max vuln force p99={np.percentile(first_step_force[sel].cpu(), 99):7.0f}  "
          f"first-episode forbidden-contact termination {(ep_peak[sel] >= 400).any(1).float().mean():.3f}")
gid, _ = env._fall_slip_friction_cache
fr = env.sim.model.geom_friction[:, gid, 0]
print(f"slip-friction geoms: {gid.numel()} / {m.ngeom}; slip env mean friction {fr[slip].mean():.3f}  non-slip env mean friction {fr[~slip].mean():.3f}")
