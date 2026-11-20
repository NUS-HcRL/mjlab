"""Build the Scenario env and print reset-pool category sizes."""
import sys, mjlab.tasks, torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg
from mjlab.tasks.fall.mdp import events as ev
cfg = load_env_cfg(sys.argv[1]); cfg.scene.num_envs = 64
env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0"); env.reset()
print(cfg.events["reset_base"].params["data_category_probabilities"])
pools = [v for k, v in vars(ev).items() if isinstance(v, dict) and v and isinstance(next(iter(v.values())), dict)]
for c in pools:
  for pool in c.values():
    if "category" in pool:
      print("rows", pool["root_state"].shape[0], {k: int(v.sum()) for k, v in pool["category"].items()})
