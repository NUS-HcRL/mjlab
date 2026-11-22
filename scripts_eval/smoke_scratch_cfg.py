"""Smoke-check a scratch task (no training): build env, step zero actions, and
force common_step_counter through the curriculum stages.
Usage: smoke_scratch_cfg.py [task]   (SMOKE_ENVS, default 16)
"""
import os, sys, torch, mjlab.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg

task = sys.argv[1] if len(sys.argv) > 1 else "Mjlab-Falling-Flat-PM1-AMP-Scratch-1"
cfg = load_env_cfg(task)
cfg.scene.num_envs = int(os.environ.get("SMOKE_ENVS", 16))
dev = "cuda:0" if torch.cuda.is_available() else "cpu"
env = ManagerBasedRlEnv(cfg=cfg, device=dev)
env.reset()
act = torch.zeros(env.num_envs, env.action_manager.total_action_dim, device=dev)
tm = env.termination_manager
term = tm._term_cfgs[tm._term_names.index("forbidden_body_contact_force")]
pen = env.reward_manager.get_term_cfg("forbidden_contact_force_penalty").func
for step in (0, 5_000 * 30, 10_000 * 30, 20_000 * 30, 35_000 * 30):
  env.common_step_counter = step
  ls_sum, n, dones = 0.0, 0, 0
  for _ in range(100):
    _, rew, term_buf, trunc, extras = env.step(act)
    ls = env.reward_manager._step_reward[:, env.reward_manager._term_names.index("limb_spread")]
    ls_sum += float(ls.mean()); n += 1; dones += int((term_buf | trunc).sum())
    assert torch.isfinite(rew).all()
  env.curriculum_manager.compute(env_ids=torch.arange(env.num_envs, device=dev))
  th = term.params["body_force_thresholds"]
  print(f"iter {step // 30:6d}: limb_spread w={env.reward_manager.get_term_cfg('limb_spread').weight:4.1f} "
        f"mean/step={ls_sum / n:+.4f}  dones={dones}  term head/torso/elbow="
        f"{th['LINK_HEAD_YAW']:.0f}/{th['LINK_TORSO_YAW']:.0f}/{th['LINK_ELBOW_END_L']:.0f}  "
        f"pen torso={pen.body_force_thresholds['LINK_TORSO_YAW']:.0f} cached={pen._thresholds is not None}")
print("OK")
