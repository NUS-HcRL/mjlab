"""Fall-posture envelope stats: xy bounding box of all links, max link distance from
the pelvis, and legs-up (ankle height above the pelvis)."""
import sys, os, torch, numpy as np, mjlab.tasks
sys.path.insert(0, "/home/romoya-1/SpringWang/mjlab/scripts_eval")
from eval_substep_contact import Actor
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg
dev = "cuda:0"
cfg = load_env_cfg(sys.argv[2] if len(sys.argv) > 2 else "Mjlab-Falling-Flat-PM1-AMP-Contact-Peak-Finetune-Scenario-5")
cfg.scene.num_envs = int(os.environ.get("SMOKE_ENVS", 1024))
env = ManagerBasedRlEnv(cfg=cfg, device=dev); env.common_step_counter = 10**9
actor = Actor(torch.load(sys.argv[1], map_location=dev, weights_only=False)["model_state_dict"]).to(dev).eval()
obs, _ = env.reset()
rob = env.scene["robot"]
names = rob.body_names
base = names.index("LINK_BASE")
feet = [names.index("LINK_ANKLE_ROLL_L"), names.index("LINK_ANKLE_ROLL_R")]
def stats():
    p = rob.data.body_link_pos_w
    xy = p[..., :2]
    ext = xy.amax(1) - xy.amin(1)                     # (N,2) bbox side lengths
    area = ext[:, 0] * ext[:, 1]
    rad = torch.norm(xy - xy[:, base:base + 1], dim=-1).amax(1)
    up = (p[:, feet, 2] - p[:, base, 2][:, None]).amax(1)   # >0: an ankle above the pelvis
    footz = p[:, feet, 2].amax(1)
    return area, ext.amax(1), rad, up, footz
N = cfg.scene.num_envs; T = 150
keys = ["area", "long", "rad", "up", "footz"]
hist = {k: torch.zeros(T, N, device=dev) for k in keys}
alive = torch.zeros(T, N, dtype=torch.bool, device=dev); done = torch.zeros(N, dtype=torch.bool, device=dev)
with torch.no_grad():
    for t in range(T):
        obs, _, term, trunc, _ = env.step(actor(obs["policy"]))
        for k, v in zip(keys, stats()): hist[k][t] = v
        alive[t] = ~done; done |= term | trunc
pc = lambda x: np.percentile(x.cpu().numpy(), [50, 90, 99]).round(2).tolist()
neg = torch.tensor(-1e9, device=dev)
for k, lab in zip(keys, ["xy bbox area m2", "xy bbox long side m", "max link dist from pelvis m", "ankle above pelvis m", "max ankle height m"]):
    mx = torch.where(alive, hist[k], neg).amax(0)
    print(f"{lab:30s} episode-max p50/90/99 {pc(mx)} | t=3s p50 {hist[k][-1][alive[-1]].median().item():.2f}")
upmax = torch.where(alive, hist["up"], neg).amax(0)
print("frac episodes ankle above pelvis by >0 / 0.2 / 0.4 m:", [round((upmax > x).float().mean().item(), 3) for x in (0, 0.2, 0.4)])
print("frac episodes max ankle height >0.5 / 0.8 m:", [round((torch.where(alive, hist['footz'], neg).amax(0) > x).float().mean().item(), 3) for x in (0.5, 0.8)])
print("alive at end", int(alive[-1].sum()), "/", N)
