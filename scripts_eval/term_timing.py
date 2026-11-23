"""When (episode step) and on which body forbidden-contact terminations happen.
Usage: term_timing.py <ckpt> [task]  (SMOKE_ENVS, STEPS, COUNTER)"""
import sys, os, torch, mjlab.tasks  # noqa
sys.path.insert(0, "/home/romoya-1/SpringWang/mjlab/scripts_eval")
from eval_substep_contact import Actor
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg
dev = "cuda:0"
cfg = load_env_cfg(sys.argv[2] if len(sys.argv) > 2 else "Mjlab-Falling-Flat-PM1-AMP-Scratch-1")
cfg.scene.num_envs = int(os.environ.get("SMOKE_ENVS", 4096))
env = ManagerBasedRlEnv(cfg=cfg, device=dev); env.common_step_counter = int(os.environ.get("COUNTER", 10**9))
actor = Actor(torch.load(sys.argv[1], map_location=dev, weights_only=False)["model_state_dict"]).to(dev).eval()
obs, _ = env.reset()
sensor = env.scene["body_contact_force"]
tm = env.termination_manager
tcfg = tm._term_cfgs[tm._term_names.index("forbidden_body_contact_force")]
th = tcfg.params["body_force_thresholds"]; names = list(tcfg.params["body_names"])
sb = list(sensor.body_names) if hasattr(sensor, "body_names") else None
steps_at = []; who = {n: 0 for n in names}
with torch.no_grad():
    for t in range(int(os.environ.get("STEPS", 600))):
        ep = env.episode_length_buf.clone()
        obs, _, term, trunc, _ = env.step(actor(obs["policy"]))
        fb = tm.get_term("forbidden_body_contact_force")
        if t >= 250 and fb.any():
            steps_at.append(ep[fb] + 1)
            f = torch.linalg.vector_norm(sensor.data.force, dim=-1)  # NOTE: post-reset for reset envs
print("thresholds", {k: th[k] for k in names})
s = torch.cat(steps_at).float()
print("forbidden terminations:", len(s), " episode step at termination: quantiles 10/25/50/75/90 =",
      [int(s.quantile(q)) for q in (0.1, 0.25, 0.5, 0.75, 0.9)])
for lo, hi in ((1, 3), (3, 10), (10, 25), (25, 50), (50, 100), (100, 251)):
    print(f"  steps {lo:3d}-{hi:3d}: {int(((s >= lo) & (s < hi)).sum())}")
