"""At t=2s compare hip-roll joint pos vs policy target (default + scale*action)."""
import sys, torch, mjlab.tasks
sys.path.insert(0, "/home/romoya-1/SpringWang/mjlab/scripts_eval")
from eval_substep_contact import Actor
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg
cfg = load_env_cfg("Mjlab-Falling-Flat-PM1-AMP-Contact-Peak-Finetune-Scenario-3"); cfg.scene.num_envs = 512
env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0"); env.common_step_counter = 10**9
actor = Actor(torch.load(sys.argv[1], map_location="cuda:0", weights_only=False)["model_state_dict"]).to("cuda:0").eval()
rob = env.scene["robot"]; hr = [rob.joint_names.index(n) for n in ("J01_HIP_ROLL_L", "J07_HIP_ROLL_R")]
at = env.action_manager.get_term("joint_pos")
obs, _ = env.reset()
with torch.no_grad():
  for t in range(100):
    a = actor(obs["policy"]); obs, *_ = env.step(a)
q = rob.data.joint_pos[:, hr]; tgt = at._processed_actions[:, hr]
print("t=2s hipL q p50 %.2f target p50 %.2f | hipR q p50 %.2f target p50 %.2f" % (q[:,0].median(), tgt[:,0].median(), q[:,1].median(), tgt[:,1].median()))
print("raw action hip roll p50", a[:, hr].median(0).values.tolist(), "scale", at._scale[0, hr].tolist() if torch.is_tensor(at._scale) else at._scale)
print("torque hip roll p50", rob.data.actuator_force[:, hr].median(0).values.tolist() if hasattr(rob.data, "actuator_force") else "n/a")
