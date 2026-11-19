import torch, mjlab.tasks
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg
cfg = load_env_cfg("Mjlab-Falling-Flat-PM1-AMP-Contact-Peak-Finetune-Slip")
cfg.scene.num_envs = 2048
env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
env.common_step_counter = 10**9
obs, _ = env.reset()
m = env._fall_slip_reset_mask
gids, default = env._fall_slip_friction_cache
fr = env.sim.model.geom_friction[:, gids, 0]
data = env._fall_last_reset_data_mask
print("data frac", data.float().mean().item(), "slip frac", m.float().mean().item(), "slip|data", (m & data).sum().item() / max(data.sum().item(), 1))
low = (fr[:, 0] < 0.25)
print("low-friction envs", low.float().mean().item(), "slip envs all low:", bool(low[m].all()), "nonslip low frac", low[~m].float().mean().item())
print("friction sample slip", fr[m][:2].tolist(), "nonslip", fr[~m][:2].tolist())
for _ in range(200):
    obs, *_ = env.step(torch.zeros(env.num_envs, 24, device="cuda:0"))
m2 = env._fall_slip_reset_mask; fr2 = env.sim.model.geom_friction[:, gids, 0]
print("after 200 steps: slip frac", m2.float().mean().item(), "consistency", bool(((fr2[:, 0] < 0.25) | ~m2).all()))
