"""Compare first-episode vs steady-state forbidden-contact termination (deterministic policy).
Usage: steady_state_term.py <ckpt> [task]   (SMOKE_ENVS, STEPS)
Steady state = all episodes that end after the first 250 steps, counted the way the
training log does (Episode_Termination counts per reset / total resets)."""
import sys, os, torch, mjlab.tasks  # noqa
sys.path.insert(0, "/home/romoya-1/SpringWang/mjlab/scripts_eval")
from eval_substep_contact import Actor
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg
dev = "cuda:0"
if os.environ.get("TF32") == "1":
  from mjlab.utils.torch import configure_torch_backends; configure_torch_backends()
cfg = load_env_cfg(sys.argv[2] if len(sys.argv) > 2 else "Mjlab-Falling-Flat-PM1-AMP-Scratch-1")
cfg.scene.num_envs = int(os.environ.get("SMOKE_ENVS", 2048))
if os.environ.get("SEED"): cfg.seed = int(os.environ["SEED"])
env = ManagerBasedRlEnv(cfg=cfg, device=dev); env.common_step_counter = int(os.environ.get("COUNTER", 10**9))
sd = torch.load(sys.argv[1], map_location=dev, weights_only=False)["model_state_dict"]
actor = Actor(sd).to(dev).eval()
noise = sd["log_std"].exp() if os.environ.get("STOCHASTIC") == "1" else None
pol = (lambda o: actor(o)) if noise is None else (lambda o: actor(o) + noise * torch.randn(o.shape[0], 24, device=dev))
obs, _ = env.reset()
tm = env.termination_manager
names = tm.active_terms
first = {n: 0 for n in names}; first_n = 0; first_done = torch.zeros(env.num_envs, dtype=torch.bool, device=dev)
steady = {n: 0 for n in names}; steady_n = 0
logsum = {n: 0.0 for n in names}
T = int(os.environ.get("STEPS", 1500))
with torch.no_grad():
    for t in range(T):
        obs, _, term, trunc, ex = env.step(pol(obs["policy"]))
        d = term | trunc
        if t >= 250:
            steady_n += int(d.sum())
            for n in names: steady[n] += int((tm.get_term(n) & d).sum())
            for n in names: logsum[n] += float(ex.get("log", {}).get("Episode_Termination/" + n, 0))
        new = d & ~first_done
        first_n += int(new.sum())
        for n in names: first[n] += int((tm.get_term(n) & new).sum())
        first_done |= d
print(f"first episode: {first_n} ended  " + "  ".join(f"{n}={first[n]/max(first_n,1):.3f}" for n in names))
print(f"steady state : {steady_n} ended  " + "  ".join(f"{n}={steady[n]/max(steady_n,1):.3f}" for n in names))
tot = sum(logsum.values()) or 1
print("log-style    : " + "  ".join(f"{n}={logsum[n]/tot:.3f}" for n in names))
