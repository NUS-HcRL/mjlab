"""First-episode forbidden-contact termination per reset category / trip direction."""
import sys, os, torch, mjlab.tasks
sys.path.insert(0, "/home/romoya-1/SpringWang/mjlab/scripts_eval")
from eval_substep_contact import Actor
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg
dev = "cuda:0"
cfg = load_env_cfg(sys.argv[2] if len(sys.argv) > 2 else "Mjlab-Falling-Flat-PM1-AMP-Contact-Peak-Finetune-Scenario-9")
cfg.scene.num_envs = int(os.environ.get("SMOKE_ENVS", 4096))
env = ManagerBasedRlEnv(cfg=cfg, device=dev); env.common_step_counter = 10**9
sd = torch.load(sys.argv[1], map_location=dev, weights_only=False)["model_state_dict"]
actor = Actor(sd).to(dev).eval()
# STOCHASTIC=1: sample actions like during training (mean + exp(log_std) noise)
noise = sd["log_std"].exp() if os.environ.get("STOCHASTIC") == "1" else None
obs, _ = env.reset()
td = env._fall_trip_dir.clone(); slip = env._fall_slip_reset_mask.clone()
fb_hit = torch.zeros(env.num_envs, dtype=torch.bool, device=dev); done = torch.zeros_like(fb_hit)
with torch.no_grad():
    for t in range(150):
        obs, _, term, trunc, _ = env.step(actor(obs["policy"]) if noise is None else actor(obs["policy"]) + noise * torch.randn(env.num_envs, 24, device=dev))
        fb = env.termination_manager.get_term("forbidden_body_contact_force")
        fb_hit |= fb & ~done; done |= term | trunc
groups = {"other": (td == 0) & ~slip, "slip": slip}
for k, n in enumerate(["vx+1", "vx-1", "vy+1", "vy-1"], 1): groups["trip " + n] = td == k
for n, s in groups.items():
    print(f"{n:9s} n={int(s.sum()):4d}  forbidden-contact termination {fb_hit[s].float().mean():.3f}")
