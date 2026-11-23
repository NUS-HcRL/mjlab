"""Run the real training loop on a fixed checkpoint (lr 0) with every curriculum at its
final stage, to read the training-log termination stats of exactly that policy.
Usage: train_probe.py <task_id> [train.py args...]  -> registers <task_id>-Final and trains it.
"""
import sys
import mjlab.tasks  # noqa: F401
from mjlab.tasks import registry
from mjlab.scripts import train

base = sys.argv[1]
env_cfg = registry.load_env_cfg(base)
for term in env_cfg.curriculum.values():
  for key in ("stages", "pulse_stages", "effort_stages", "weight_stages"):
    st = term.params.get(key)
    if st:
      term.params[key] = [{**st[-1], "step": 0}]
registry.register_mjlab_task(
  task_id=base + "-Final", env_cfg=env_cfg, play_env_cfg=registry.load_env_cfg(base, play=True),
  rl_cfg=registry.load_rl_cfg(base), runner_cls=registry.load_runner_cls(base),
)
# PROBE_COUNT=1: count true per-episode terminations inside the training process
import os, atexit, torch
if os.environ.get("PROBE_COUNT") == "1":
  from mjlab.envs import ManagerBasedRlEnv
  _orig_step = ManagerBasedRlEnv.step
  stats = {"t": 0, "n": 0, "fb": 0, "to": 0}
  def _step(self, action):
    out = _orig_step(self, action)
    stats["t"] += 1
    if stats["t"] > 250:
      d = out[2] | out[3]
      stats["n"] += int(d.sum())
      stats["fb"] += int((self.termination_manager.get_term("forbidden_body_contact_force") & d).sum())
      stats["to"] += int((self.termination_manager.get_term("time_out") & d).sum())
    return out
  ManagerBasedRlEnv.step = _step
  atexit.register(lambda: print(f"PROBE_COUNT ended={stats['n']} forbidden={stats['fb'] / max(stats['n'], 1):.3f} time_out={stats['to'] / max(stats['n'], 1):.3f}", flush=True))
# PROBE_DET=1: deterministic actions (act -> act_inference) in the training loop
if os.environ.get("PROBE_DET") == "1":
  from rsl_rl.modules import ActorCritic
  _orig_act = ActorCritic.act
  def _act(self, obs, **kw):
    _orig_act(self, obs, **kw)
    return self.distribution.mean
  ActorCritic.act = _act
sys.argv = [sys.argv[0], base + "-Final"] + sys.argv[2:]
train.main()
