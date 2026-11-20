import sys, torch, mjlab.tasks
sys.path.insert(0, "/home/romoya-1/SpringWang/mjlab/scripts_eval")
from eval_substep_contact import Actor
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg
cfg = load_env_cfg("Mjlab-Falling-Flat-PM1-AMP-Contact-Peak-Finetune-Scenario-4"); cfg.scene.num_envs = 256
env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0"); env.common_step_counter = 10**9
actor = Actor(torch.load(sys.argv[1], map_location="cuda:0", weights_only=False)["model_state_dict"]).to("cuda:0").eval()
obs, _ = env.reset(); i = env.reward_manager.active_terms.index("feet_spread"); tot = torch.zeros(256, device="cuda:0")
with torch.no_grad():
  for t in range(150):
    obs, r, *_ = env.step(actor(obs["policy"]))
    tot += env.reward_manager._step_reward[:, i] * env.step_dt
print("feet_spread weighted sum over 150 steps: mean %.3f" % tot.mean().item())
