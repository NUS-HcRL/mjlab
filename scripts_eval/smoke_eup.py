"""Smoke: EUP task builds, early_upper_contact term fires; per-category early rate of a policy."""
import os, sys, torch, mjlab.tasks  # noqa: F401
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_substep_contact import Actor
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg
dev = "cuda:0"
cfg = load_env_cfg("Mjlab-Falling-Flat-PM1-AMP-Contact-Peak-Finetune-Scenario-8-ArmProp-EUP")
cfg.scene.num_envs = int(os.environ.get("SMOKE_ENVS", 2048))
assert "early_upper_contact" in cfg.rewards
env = ManagerBasedRlEnv(cfg=cfg, device=dev); env.common_step_counter = 10**9
sd = torch.load(sys.argv[1], map_location=dev, weights_only=False)["model_state_dict"]
actor = Actor(sd).to(dev).eval()
obs, _ = env.reset()
term = env.reward_manager.get_term_cfg("early_upper_contact").func
td = env._fall_trip_dir.clone(); slip = env._fall_slip_reset_mask.clone()
hit = torch.zeros(env.num_envs, dtype=torch.bool, device=dev); done = torch.zeros_like(hit); rsum = 0.0
with torch.no_grad():
  for _ in range(150):
    obs, r, te, tr, _ = env.step(actor(obs["policy"]))
    hit |= term._penalized & ~done; done |= te | tr
    rsum += float(env.reward_manager._step_reward[:, env.reward_manager.active_terms.index("early_upper_contact")].mean()) if hasattr(env.reward_manager, "_step_reward") else 0.0
print("lower ids", term._lower_ids, "early ids", term._early_ids)
g = {"other": (td == 0) & ~slip, "slip": slip}
for k, n in enumerate(["vx+1", "vx-1", "vy+1", "vy-1"], 1): g["trip " + n] = td == k
print("early-upper rate (first ep):", "  ".join(f"{n}={hit[s].float().mean().item():.3f}" for n, s in g.items()), " mean step reward", rsum / 150)
