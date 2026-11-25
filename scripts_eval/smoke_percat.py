"""CPU smoke test of per-category Lagrangian (Constrained-6)."""
import torch, mjlab.tasks  # noqa
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg
cfg = load_env_cfg("Mjlab-Falling-Flat-PM1-AMP-Constrained-6"); cfg.scene.num_envs = 64
env = ManagerBasedRlEnv(cfg=cfg, device="cpu"); env.common_step_counter = 10**9
obs, _ = env.reset()
term = env.reward_manager.get_term_cfg("lagrangian").func
for t in range(260):
    obs, r, te, tr, ext = env.step(torch.zeros(env.num_envs, env.action_manager.total_action_dim))
print("cats", term.cats, "cat counts", torch.bincount(term._cat, minlength=4).tolist())
print("rate\n", term.rate); print("lam\n", term.lam)
print("penalty mean", float(env._lagrangian_penalty.mean()))
