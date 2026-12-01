"""Baseline left/right asymmetry of a fall policy and symmetry of the AMP reference set.

L_sym = mean_(samples, action dims) (mu(mirror(o)) - mirror(mu(o)))^2 -- the same quantity
MjlabAmpPPO logs as Loss/symmetry -- on on-policy observations of the training env.
Usage: sym_baseline.py <ckpt> [--envs 128] [--steps 250] [--task ...]"""
import argparse, os, sys, math, numpy as np, torch, mjlab.tasks  # noqa
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_substep_contact import Actor
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg
from mjlab.rl.symmetry import build_env_mirror, joint_mirror_from_names

ap = argparse.ArgumentParser(); ap.add_argument("ckpt")
ap.add_argument("--task", default="Mjlab-Falling-Flat-PM1-AMP-Contact-Peak-Finetune-Scenario-8-Pads3")
ap.add_argument("--envs", type=int, default=128); ap.add_argument("--steps", type=int, default=250)
ap.add_argument("--stochastic", action="store_true", help="sample actions with the policy noise")
a = ap.parse_args(); dev = os.environ.get("DEV", "cuda:0")
torch.manual_seed(0)
cfg = load_env_cfg(a.task); cfg.scene.num_envs = a.envs
env = ManagerBasedRlEnv(cfg=cfg, device=dev); env.common_step_counter = 10**9  # final curriculum stage
mirror = build_env_mirror(env)
sd = torch.load(a.ckpt, map_location=dev, weights_only=False)["model_state_dict"]
actor = Actor(sd).to(dev).eval()
noise_std = (sd["log_std"].exp() if "log_std" in sd else sd["std"]).to(dev)
obs, _ = env.reset()
sq = torch.zeros(24, device=dev); n = 0; per_step = []; shuf = 0.0; mu_sq = 0.0
with torch.inference_mode():
  for t in range(a.steps):
    o = obs["policy"]
    mu = actor(o); mu_m = actor(mirror.mirror_group("policy", o))
    d2 = (mu_m - mirror.mirror_actions(mu)).pow(2)
    sq += d2.sum(0); n += d2.shape[0]; per_step.append(d2.mean().item())
    # reference: same statistic against the mirrored action of a random other env
    shuf += (mu_m - mirror.mirror_actions(mu)[torch.randperm(mu.shape[0], device=dev)]).pow(2).mean().item()
    mu_sq += mu.pow(2).mean().item()
    act = mu + noise_std * torch.randn_like(mu) if a.stochastic else mu
    obs, *_ = env.step(act)
jn = list(env.scene["robot"].joint_names)
L = (sq / n).mean().item()
print(f"ckpt {a.ckpt}")
print(f"L_sym (mean over {n} samples x 24 dims) = {L:.5f}   RMS per dim = {math.sqrt(L):.4f}")
print(f"reference: mean mu^2 = {mu_sq / a.steps:.4f}; same loss vs a random other sample = {shuf / a.steps:.4f}")
print(f"policy noise std: mean {noise_std.mean().item():.4f} (min {noise_std.min().item():.4f}, max {noise_std.max().item():.4f});"
      f" mean sigma^2 = {noise_std.pow(2).mean().item():.5f}")
ps = np.array(per_step)
print("L_sym by episode phase (steps): " + ", ".join(
  f"{i*50}-{i*50+49}: {ps[i*50:(i+1)*50].mean():.4f}" for i in range(math.ceil(len(ps) / 50))))
rms = (sq / n).sqrt().cpu().numpy()
print("per-joint RMS |mu(Mo) - M mu(o)| (action units):")
for i in np.argsort(-rms):
  print(f"  {jn[i]:24s} {rms[i]:.4f}  (noise std {noise_std[i].item():.4f})")

# --- AMP reference set: is it mirror-symmetric?  AMP obs per step:
# [root z, joint pos(24), root lin vel(3, heading frame), root ang vel(3), joint vel(24)].
helper = env._amp_helper
jp, js = joint_mirror_from_names(jn)
perm = [0] + [1 + p for p in jp] + [25, 26, 27, 28, 29, 30] + [31 + p for p in jp]
sign = [1.0] + js + [1, -1, 1, -1, 1, -1] + js
perm_t = torch.tensor(perm, device=dev); sign_t = torch.tensor(sign, device=dev)
names = [os.path.basename(str(f)).split("_converted")[0] for f in env.cfg.amp.motion_file]
seqs = [helper._compute_demo_disc_sequence(d) for d in helper._demo_data]
print("demos", len(seqs), [tuple(x.shape) for x in seqs], [list(d.keys())[:4] if isinstance(d, dict) else type(d).__name__ for d in helper._demo_data[:1]])
def mir(x):
  s = x.reshape(x.shape[0], -1, 55); return (s[..., perm_t] * sign_t).reshape(x.shape[0], -1)
allx = torch.cat(seqs); sd_ = allx.std(0) + 1e-3
def nn(x, y):  # mean nearest-neighbour distance from x to y, standardized
  return torch.cdist(x / sd_, y / sd_).min(1).values.mean().item()
print("\nAMP reference set: mean NN distance (standardized) from mirror(clip row) to clip col")
print(" " * 14 + "".join(f"{nm[:11]:>12s}" for nm in names))
for i, x in enumerate(seqs):
  print(f"{names[i][:13]:14s}" + "".join(f"{nn(mir(x), y):12.2f}" for y in seqs))
print("reference: unmirrored self-distance is 0; NN distance between consecutive-frame-"
      "subsampled halves of a clip:", " ".join(f"{nn(x[::2], x[1::2]):.2f}" for x in seqs))
