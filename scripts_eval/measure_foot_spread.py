"""Measure horizontal foot (ankle-roll) separation during falls for a policy."""
import sys, os, torch, numpy as np, mjlab.tasks
sys.path.insert(0, "/home/romoya-1/SpringWang/mjlab/scripts_eval")
from eval_substep_contact import Actor
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg
dev = "cuda:0"
cfg = load_env_cfg(sys.argv[2] if len(sys.argv) > 2 else "Mjlab-Falling-Flat-PM1-AMP-Contact-Peak-Finetune-Scenario-3")
cfg.scene.num_envs = int(os.environ.get("SMOKE_ENVS", 1024))
env = ManagerBasedRlEnv(cfg=cfg, device=dev); env.common_step_counter = 10**9
actor = Actor(torch.load(sys.argv[1], map_location=dev, weights_only=False)["model_state_dict"]).to(dev).eval()
obs, _ = env.reset()
rob = env.scene["robot"]
bl, br = rob.body_names.index("LINK_ANKLE_ROLL_L"), rob.body_names.index("LINK_ANKLE_ROLL_R")
jn = rob.joint_names
hr = [jn.index("J01_HIP_ROLL_L"), jn.index("J07_HIP_ROLL_R")]
def sep():
    p = rob.data.body_link_pos_w
    return torch.norm(p[:, bl, :2] - p[:, br, :2], dim=-1)
d0 = sep().clone(); dmax = d0.clone(); done = torch.zeros_like(d0, dtype=torch.bool)
hrmax = torch.zeros_like(d0)
T = 150; seps = torch.zeros(T, d0.numel(), device=dev); alive = torch.zeros(T, d0.numel(), dtype=torch.bool, device=dev)
with torch.no_grad():
    for t in range(150):
        obs, _, term, trunc, _ = env.step(actor(obs["policy"]))
        d = sep(); q = rob.data.joint_pos[:, hr]
        abd = torch.maximum(q[:, 0], -q[:, 1])  # outward hip roll (L +, R -)
        dmax = torch.where(done, dmax, torch.maximum(dmax, d))
        hrmax = torch.where(done, hrmax, torch.maximum(hrmax, abd))
        seps[t] = d; alive[t] = ~done
        done |= term | trunc
pc = lambda x: np.percentile(x.cpu().numpy(), [50, 90, 99]).round(3).tolist()
print("initial foot sep p50/90/99", pc(d0))
print("max foot sep in episode p50/90/99", pc(dmax), "mean", round(dmax.mean().item(), 3))
print("frac max sep > 0.5/0.6/0.7:", [round((dmax > x).float().mean().item(), 3) for x in (0.5, 0.6, 0.7)])
print("max outward hip roll (rad) p50/90/99", pc(hrmax))
al = alive.float(); over = ((seps > 0.6).float() * al).sum(0) / al.sum(0).clamp(min=1)
print("frac of alive steps with sep>0.6: mean", round(over.mean().item(), 3))
for t0 in (0, 10, 25, 50, 100, 149):
    m = alive[t0]
    print(f"t={t0*0.02:.1f}s sep p50 {seps[t0][m].median().item():.2f} (n={int(m.sum())})")
