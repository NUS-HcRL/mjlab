"""Which reward term pays for post-landing motion? Per-term task reward + AMP style reward,
"still" vs "moving" envs while lying (window LO..HI s, inside the 5 s training episode).

Usage: reward_breakdown.py <task> <ckpt>   (SMOKE_ENVS, SEED, LO=2, HI=5)
Episode lengthened to 12 s and the forbidden-body termination disabled; style reward from the
checkpoint's frozen discriminator on (amp_t, amp_t+1) over the whole batch, as in training.
moving = top quartile of mean |joint vel| over the window, still = bottom quartile.
"""
import os, sys, numpy as np, torch, mjlab.tasks  # noqa: F401
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_substep_contact import Actor
from amp_rsl_rl.networks import Discriminator
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg

dev = "cuda:0"
task, ck = sys.argv[1:3]
lo, hi = float(os.environ.get("LO", 2)), float(os.environ.get("HI", 5))
cfg = load_env_cfg(task)
cfg.scene.num_envs = int(os.environ.get("SMOKE_ENVS", 4096))
cfg.episode_length_s = 12.0
cfg.terminations["forbidden_body_contact_force"].params["body_names"] = ()
env = ManagerBasedRlEnv(cfg=cfg, device=dev)
torch.manual_seed(int(os.environ.get("SEED", 0)))
env.common_step_counter = 10**9
d = torch.load(ck, map_location=dev, weights_only=False)
actor = Actor(d["model_state_dict"]).to(dev).eval()
obs, _ = env.reset()
amp = lambda: env._amp_helper.get_disc_obs()
disc = Discriminator(input_dim=2 * amp().shape[1], hidden_layer_sizes=[512, 512], reward_scale=2.0,
                     device=dev, loss_type="BCEWithLogits", empirical_normalization=True).to(dev)
disc.load_state_dict(d["discriminator_state_dict"]); disc.eval()
rm = env.reward_manager; names = list(rm._term_names) + ["STYLE(disc)"]
robot = env.scene["robot"]
n = int(round(hi / env.step_dt)); k0 = int(round(lo / env.step_dt))
R = torch.zeros(len(names), env.num_envs, device=dev); V = torch.zeros(env.num_envs, device=dev)
alive = torch.ones(env.num_envs, dtype=torch.bool, device=dev)
with torch.no_grad():
  for k in range(n):
    a_prev = amp().clone()
    obs, _, term, trunc, _ = env.step(actor(obs["policy"]))
    alive &= ~(term | trunc)
    if k >= k0:
      R[:-1] += rm._step_reward.T; R[-1] += disc.predict_reward(a_prev, amp())
      V += robot.data.joint_vel.abs().mean(-1)
R /= (n - k0); V /= (n - k0)
m = alive
q1, q3 = torch.quantile(V[m], 0.25), torch.quantile(V[m], 0.75)
still, mov = m & (V <= q1), m & (V >= q3)
print(f"== {ck}  window {lo}-{hi}s  alive {m.float().mean():.3f}  mean|qd| still {V[still].mean():.3f} moving {V[mov].mean():.3f} rad/s")
print(f"  {'term':34s} {'all':>9s} {'still':>9s} {'moving':>9s} {'mov-still':>10s}")
for i, nm in enumerate(names):
  a, s, v = R[i, m].mean().item(), R[i, still].mean().item(), R[i, mov].mean().item()
  print(f"  {nm:34s} {a:9.4f} {s:9.4f} {v:9.4f} {v - s:10.4f}")
c = np.corrcoef(V[m].cpu().numpy(), R[-1, m].cpu().numpy())[0, 1]
print(f"  corr(|qd|, style) = {c:.3f}")
