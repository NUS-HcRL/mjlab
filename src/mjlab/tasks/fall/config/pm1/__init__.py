from mjlab.tasks.registry import register_mjlab_task
from mjlab.tasks.fall.rl import FallOnPolicyRunner
from mjlab.rl.mj_amp_runner import MjlabAmpOnPolicyRunner

from .env_cfgs import pm1_flat_falling_env_cfg
from .two_stage import two_stage_env_cfg, two_stage_runner_cfg
from .rl_cfg import (
  pm1_falling_amp_contact_peak_finetune_runner_cfg,
  pm1_falling_amp_contact_peak_finetune_sym_runner_cfg,
  pm1_falling_amp_refswap_runner_cfg,
  pm1_falling_amp_protective_finetune_runner_cfg,
  pm1_falling_amp_runner_cfg,
  pm1_falling_amp_scratch_runner_cfg,
  pm1_falling_amp_scratch_stabilize_runner_cfg,
  pm1_falling_amp_constrained_runner_cfg,
  pm1_falling_amp_constrained_frozen_disc_runner_cfg,
  pm1_falling_ppo_runner_cfg,
)

try:
  import importlib

  import rsl_rl.utils as _rsl_utils

  # Compatibility shim:
  # amp-rsl-rl expects `rsl_rl.utils.store_code_state` in some versions,
  # but newer rsl-rl may not expose it. Provide a safe no-op fallback.
  if not hasattr(_rsl_utils, "store_code_state"):
    def _store_code_state_noop(*_args, **_kwargs):
      return []

    setattr(_rsl_utils, "store_code_state", _store_code_state_noop)
except ImportError:
  pass

for _stage in (1, 2):
  register_mjlab_task(
    task_id=f"Mjlab-Falling-Flat-PM1-AMP-TwoStage-{_stage}",
    env_cfg=two_stage_env_cfg(_stage),
    play_env_cfg=two_stage_env_cfg(_stage, play=True),
    rl_cfg=two_stage_runner_cfg(_stage),
    runner_cls=MjlabAmpOnPolicyRunner,
  )

def _two_stage_q100to70_runner_cfg():
  cfg = two_stage_runner_cfg(1)
  cfg.experiment_name = "pm1_falling_amp_two_stage_s1_q100to70"
  return cfg


register_mjlab_task(
  task_id="Mjlab-Falling-Flat-PM1-AMP-TwoStage-1-Q100to70",
  env_cfg=two_stage_env_cfg(1, q25_schedule="base"),
  play_env_cfg=two_stage_env_cfg(1, play=True, q25_schedule="base"),
  rl_cfg=_two_stage_q100to70_runner_cfg(),
  runner_cls=MjlabAmpOnPolicyRunner,
)

register_mjlab_task(
  task_id="Mjlab-Falling-Flat-PM1",
  env_cfg=pm1_flat_falling_env_cfg(),
  play_env_cfg=pm1_flat_falling_env_cfg(play=True),
  rl_cfg=pm1_falling_ppo_runner_cfg(),
  runner_cls=FallOnPolicyRunner,
)

register_mjlab_task(
  task_id="Mjlab-Falling-Flat-PM1-No-State-Estimation",
  env_cfg=pm1_flat_falling_env_cfg(has_state_estimation=False),
  play_env_cfg=pm1_flat_falling_env_cfg(has_state_estimation=False, play=True),
  rl_cfg=pm1_falling_ppo_runner_cfg(),
  runner_cls=FallOnPolicyRunner,
)

register_mjlab_task(
  task_id="Mjlab-Falling-Flat-PM1-AMP",
  env_cfg=pm1_flat_falling_env_cfg(),
  play_env_cfg=pm1_flat_falling_env_cfg(play=True),
  rl_cfg=pm1_falling_amp_runner_cfg(),
  runner_cls=MjlabAmpOnPolicyRunner,
)

register_mjlab_task(
  task_id="Mjlab-Falling-Flat-PM1-AMP-Protective-Finetune",
  env_cfg=pm1_flat_falling_env_cfg(protective_finetune=True),
  play_env_cfg=pm1_flat_falling_env_cfg(play=True, protective_finetune=True),
  rl_cfg=pm1_falling_amp_protective_finetune_runner_cfg(),
  runner_cls=MjlabAmpOnPolicyRunner,
)

register_mjlab_task(
  task_id="Mjlab-Falling-Flat-PM1-AMP-Contact-Peak-Finetune",
  env_cfg=pm1_flat_falling_env_cfg(contact_peak_finetune=True),
  play_env_cfg=pm1_flat_falling_env_cfg(play=True, contact_peak_finetune=True),
  rl_cfg=pm1_falling_amp_contact_peak_finetune_runner_cfg(),
  runner_cls=MjlabAmpOnPolicyRunner,
)

# Round 2 (ft2): ros2 test left only hand_L 400-431 N in forward_left falls -> elbow_end
# termination 500 -> 350 N (margin below the 400 N acceptance threshold).
register_mjlab_task(
  task_id="Mjlab-Falling-Flat-PM1-AMP-Contact-Peak-Finetune-2",
  env_cfg=pm1_flat_falling_env_cfg(
    contact_peak_finetune=True, contact_peak_elbow_end_term_force=350.0
  ),
  play_env_cfg=pm1_flat_falling_env_cfg(
    play=True, contact_peak_finetune=True, contact_peak_elbow_end_term_force=350.0
  ),
  rl_cfg=pm1_falling_amp_contact_peak_finetune_runner_cfg(),
  runner_cls=MjlabAmpOnPolicyRunner,
)

register_mjlab_task(
  task_id="Mjlab-Falling-Flat-PM1-AMP-Contact-Peak-Finetune-3",
  env_cfg=pm1_flat_falling_env_cfg(
    contact_peak_finetune=True, contact_peak_elbow_end_term_force=200.0
  ),
  play_env_cfg=pm1_flat_falling_env_cfg(
    play=True, contact_peak_finetune=True, contact_peak_elbow_end_term_force=200.0
  ),
  rl_cfg=pm1_falling_amp_contact_peak_finetune_runner_cfg(),
  runner_cls=MjlabAmpOnPolicyRunner,
)

register_mjlab_task(
  task_id="Mjlab-Falling-Flat-PM1-AMP-Contact-Peak-Finetune-Scenario",
  env_cfg=pm1_flat_falling_env_cfg(
    contact_peak_finetune=True, contact_peak_elbow_end_term_force=200.0, scenario_finetune=True
  ),
  play_env_cfg=pm1_flat_falling_env_cfg(
    play=True, contact_peak_finetune=True, contact_peak_elbow_end_term_force=200.0, scenario_finetune=True
  ),
  rl_cfg=pm1_falling_amp_contact_peak_finetune_runner_cfg(),
  runner_cls=MjlabAmpOnPolicyRunner,
)

register_mjlab_task(
  task_id="Mjlab-Falling-Flat-PM1-AMP-Contact-Peak-Finetune-Scenario-2",
  env_cfg=pm1_flat_falling_env_cfg(
    contact_peak_finetune=True,
    contact_peak_elbow_end_term_force=200.0,
    scenario_finetune=True,
    scenario_version=2,
  ),
  play_env_cfg=pm1_flat_falling_env_cfg(
    play=True,
    contact_peak_finetune=True,
    contact_peak_elbow_end_term_force=200.0,
    scenario_finetune=True,
    scenario_version=2,
  ),
  rl_cfg=pm1_falling_amp_contact_peak_finetune_runner_cfg(),
  runner_cls=MjlabAmpOnPolicyRunner,
)

register_mjlab_task(
  task_id="Mjlab-Falling-Flat-PM1-AMP-Contact-Peak-Finetune-Scenario-3",
  env_cfg=pm1_flat_falling_env_cfg(
    contact_peak_finetune=True,
    contact_peak_elbow_end_term_force=200.0,
    scenario_finetune=True,
    scenario_version=3,
  ),
  play_env_cfg=pm1_flat_falling_env_cfg(
    play=True,
    contact_peak_finetune=True,
    contact_peak_elbow_end_term_force=200.0,
    scenario_finetune=True,
    scenario_version=3,
  ),
  rl_cfg=pm1_falling_amp_contact_peak_finetune_runner_cfg(),
  runner_cls=MjlabAmpOnPolicyRunner,
)

register_mjlab_task(
  task_id="Mjlab-Falling-Flat-PM1-AMP-Contact-Peak-Finetune-Scenario-4",
  env_cfg=pm1_flat_falling_env_cfg(
    contact_peak_finetune=True,
    contact_peak_elbow_end_term_force=200.0,
    scenario_finetune=True,
    scenario_version=4,
  ),
  play_env_cfg=pm1_flat_falling_env_cfg(
    play=True,
    contact_peak_finetune=True,
    contact_peak_elbow_end_term_force=200.0,
    scenario_finetune=True,
    scenario_version=4,
  ),
  rl_cfg=pm1_falling_amp_contact_peak_finetune_runner_cfg(),
  runner_cls=MjlabAmpOnPolicyRunner,
)

register_mjlab_task(
  task_id="Mjlab-Falling-Flat-PM1-AMP-Contact-Peak-Finetune-Scenario-5",
  env_cfg=pm1_flat_falling_env_cfg(
    contact_peak_finetune=True,
    contact_peak_elbow_end_term_force=200.0,
    scenario_finetune=True,
    scenario_version=5,
  ),
  play_env_cfg=pm1_flat_falling_env_cfg(
    play=True,
    contact_peak_finetune=True,
    contact_peak_elbow_end_term_force=200.0,
    scenario_finetune=True,
    scenario_version=5,
  ),
  rl_cfg=pm1_falling_amp_contact_peak_finetune_runner_cfg(),
  runner_cls=MjlabAmpOnPolicyRunner,
)

register_mjlab_task(
  task_id="Mjlab-Falling-Flat-PM1-AMP-Contact-Peak-Finetune-Scenario-6",
  env_cfg=pm1_flat_falling_env_cfg(
    contact_peak_finetune=True,
    contact_peak_elbow_end_term_force=200.0,
    scenario_finetune=True,
    scenario_version=6,
  ),
  play_env_cfg=pm1_flat_falling_env_cfg(
    play=True,
    contact_peak_finetune=True,
    contact_peak_elbow_end_term_force=200.0,
    scenario_finetune=True,
    scenario_version=6,
  ),
  rl_cfg=pm1_falling_amp_contact_peak_finetune_runner_cfg(),
  runner_cls=MjlabAmpOnPolicyRunner,
)

register_mjlab_task(
  task_id="Mjlab-Falling-Flat-PM1-AMP-Contact-Peak-Finetune-Scenario-7",
  env_cfg=pm1_flat_falling_env_cfg(
    contact_peak_finetune=True,
    contact_peak_elbow_end_term_force=200.0,
    scenario_finetune=True,
    scenario_version=7,
  ),
  play_env_cfg=pm1_flat_falling_env_cfg(
    play=True,
    contact_peak_finetune=True,
    contact_peak_elbow_end_term_force=200.0,
    scenario_finetune=True,
    scenario_version=7,
  ),
  rl_cfg=pm1_falling_amp_contact_peak_finetune_runner_cfg(),
  runner_cls=MjlabAmpOnPolicyRunner,
)

register_mjlab_task(
  task_id="Mjlab-Falling-Flat-PM1-AMP-Contact-Peak-Finetune-Scenario-8",
  env_cfg=pm1_flat_falling_env_cfg(
    contact_peak_finetune=True,
    contact_peak_elbow_end_term_force=200.0,
    scenario_finetune=True,
    scenario_version=8,
  ),
  play_env_cfg=pm1_flat_falling_env_cfg(
    play=True,
    contact_peak_finetune=True,
    contact_peak_elbow_end_term_force=200.0,
    scenario_finetune=True,
    scenario_version=8,
  ),
  rl_cfg=pm1_falling_amp_contact_peak_finetune_runner_cfg(),
  runner_cls=MjlabAmpOnPolicyRunner,
)

# Option-1 stage-one fine-tune of the arm-prop base (2026-12-10): ft12 environment (Scenario-8,
# no pads) with the arm-propped references; frozen discriminator from the new base.
_ARMPROP_S8 = dict(contact_peak_finetune=True, contact_peak_elbow_end_term_force=200.0,
                   scenario_finetune=True, scenario_version=8, amp_motion_set=4)
register_mjlab_task(
  task_id="Mjlab-Falling-Flat-PM1-AMP-Contact-Peak-Finetune-Scenario-8-ArmProp",
  env_cfg=pm1_flat_falling_env_cfg(**_ARMPROP_S8),
  play_env_cfg=pm1_flat_falling_env_cfg(play=True, **_ARMPROP_S8),
  rl_cfg=pm1_falling_amp_contact_peak_finetune_runner_cfg(),
  runner_cls=MjlabAmpOnPolicyRunner,
)

# Same, plus the early torso / hand contact penalty that ft12 had (lost with the 11-27
# upper-list change for no-pad tasks).
_ARMPROP_S8_EUP = dict(_ARMPROP_S8, early_upper_no_pads=True)
register_mjlab_task(
  task_id="Mjlab-Falling-Flat-PM1-AMP-Contact-Peak-Finetune-Scenario-8-ArmProp-EUP",
  env_cfg=pm1_flat_falling_env_cfg(**_ARMPROP_S8_EUP),
  play_env_cfg=pm1_flat_falling_env_cfg(play=True, **_ARMPROP_S8_EUP),
  rl_cfg=pm1_falling_amp_contact_peak_finetune_runner_cfg(),
  runner_cls=MjlabAmpOnPolicyRunner,
)

register_mjlab_task(
  task_id="Mjlab-Falling-Flat-PM1-AMP-Contact-Peak-Finetune-Scenario-9",
  env_cfg=pm1_flat_falling_env_cfg(
    contact_peak_finetune=True,
    contact_peak_elbow_end_term_force=200.0,
    scenario_finetune=True,
    scenario_version=9,
  ),
  play_env_cfg=pm1_flat_falling_env_cfg(
    play=True,
    contact_peak_finetune=True,
    contact_peak_elbow_end_term_force=200.0,
    scenario_finetune=True,
    scenario_version=9,
  ),
  rl_cfg=pm1_falling_amp_contact_peak_finetune_runner_cfg(),
  runner_cls=MjlabAmpOnPolicyRunner,
)

register_mjlab_task(
  task_id="Mjlab-Falling-Flat-PM1-AMP-Contact-Peak-Finetune-Scenario-10",
  env_cfg=pm1_flat_falling_env_cfg(
    contact_peak_finetune=True,
    contact_peak_elbow_end_term_force=200.0,
    scenario_finetune=True,
    scenario_version=10,
  ),
  play_env_cfg=pm1_flat_falling_env_cfg(
    play=True,
    contact_peak_finetune=True,
    contact_peak_elbow_end_term_force=200.0,
    scenario_finetune=True,
    scenario_version=10,
  ),
  rl_cfg=pm1_falling_amp_contact_peak_finetune_runner_cfg(),
  runner_cls=MjlabAmpOnPolicyRunner,
)

register_mjlab_task(
  task_id="Mjlab-Falling-Flat-PM1-AMP-Contact-Peak-Finetune-Scenario-11",
  env_cfg=pm1_flat_falling_env_cfg(
    contact_peak_finetune=True,
    contact_peak_elbow_end_term_force=200.0,
    scenario_finetune=True,
    scenario_version=11,
  ),
  play_env_cfg=pm1_flat_falling_env_cfg(
    play=True,
    contact_peak_finetune=True,
    contact_peak_elbow_end_term_force=200.0,
    scenario_finetune=True,
    scenario_version=11,
  ),
  rl_cfg=pm1_falling_amp_contact_peak_finetune_runner_cfg(),
  runner_cls=MjlabAmpOnPolicyRunner,
)

# From-scratch AMP training (not a finetune); see ``scratch_version`` in env_cfgs.
register_mjlab_task(
  task_id="Mjlab-Falling-Flat-PM1-AMP-Scratch-1",
  env_cfg=pm1_flat_falling_env_cfg(scratch_version=1),
  play_env_cfg=pm1_flat_falling_env_cfg(play=True, scratch_version=1),
  rl_cfg=pm1_falling_amp_scratch_runner_cfg(),
  runner_cls=MjlabAmpOnPolicyRunner,
)

# Stabilize Scratch-1: resume with lr 2e-5 + KL early stop, curricula pinned to final.
register_mjlab_task(
  task_id="Mjlab-Falling-Flat-PM1-AMP-Scratch-1-Stabilize",
  env_cfg=pm1_flat_falling_env_cfg(scratch_version=1, scratch_final_stage=True),
  play_env_cfg=pm1_flat_falling_env_cfg(play=True, scratch_version=1, scratch_final_stage=True),
  rl_cfg=pm1_falling_amp_scratch_stabilize_runner_cfg(),
  runner_cls=MjlabAmpOnPolicyRunner,
)

# Constrained AMP: Lagrangian multipliers instead of hand-tuned constraint weights.
register_mjlab_task(
  task_id="Mjlab-Falling-Flat-PM1-AMP-Constrained-1",
  env_cfg=pm1_flat_falling_env_cfg(scratch_version=1, scratch_final_stage=True, constrained_version=1),
  play_env_cfg=pm1_flat_falling_env_cfg(
    play=True, scratch_version=1, scratch_final_stage=True, constrained_version=1
  ),
  rl_cfg=pm1_falling_amp_constrained_runner_cfg(),
  runner_cls=MjlabAmpOnPolicyRunner,
)

# Constrained AMP with the discriminator frozen (ft-chain regime, Lagrangian weights).
register_mjlab_task(
  task_id="Mjlab-Falling-Flat-PM1-AMP-Constrained-2",
  env_cfg=pm1_flat_falling_env_cfg(scratch_version=1, scratch_final_stage=True, constrained_version=1),
  play_env_cfg=pm1_flat_falling_env_cfg(
    play=True, scratch_version=1, scratch_final_stage=True, constrained_version=1
  ),
  rl_cfg=pm1_falling_amp_constrained_frozen_disc_runner_cfg(),
  runner_cls=MjlabAmpOnPolicyRunner,
)


# Constrained AMP on the ft12 (Scenario-8) env with ros2 mesh collision geometry,
# discriminator frozen (ft-chain regime), Lagrangian instead of hand-tuned penalties.
register_mjlab_task(
  task_id="Mjlab-Falling-Flat-PM1-AMP-Constrained-3",
  env_cfg=pm1_flat_falling_env_cfg(
    contact_peak_finetune=True,
    contact_peak_elbow_end_term_force=200.0,
    scenario_finetune=True,
    scenario_version=8,
    constrained_scenario=1,
  ),
  play_env_cfg=pm1_flat_falling_env_cfg(
    play=True,
    contact_peak_finetune=True,
    contact_peak_elbow_end_term_force=200.0,
    scenario_finetune=True,
    scenario_version=8,
    constrained_scenario=1,
  ),
  rl_cfg=pm1_falling_amp_constrained_frozen_disc_runner_cfg(),
  runner_cls=MjlabAmpOnPolicyRunner,
)

# Constrained-4: Constrained-3 with tighter limb limits (feet 0.6 m apart, ankles 0.3 m).
register_mjlab_task(
  task_id="Mjlab-Falling-Flat-PM1-AMP-Constrained-4",
  env_cfg=pm1_flat_falling_env_cfg(
    contact_peak_finetune=True,
    contact_peak_elbow_end_term_force=200.0,
    scenario_finetune=True,
    scenario_version=8,
    constrained_scenario=2,
  ),
  play_env_cfg=pm1_flat_falling_env_cfg(
    play=True,
    contact_peak_finetune=True,
    contact_peak_elbow_end_term_force=200.0,
    scenario_finetune=True,
    scenario_version=8,
    constrained_scenario=2,
  ),
  rl_cfg=pm1_falling_amp_constrained_frozen_disc_runner_cfg(),
  runner_cls=MjlabAmpOnPolicyRunner,
)

# Constrained-5: limb limits feet 0.45 m apart, ankles 0.18 m (user: like ft12, no lifted soles).
register_mjlab_task(
  task_id="Mjlab-Falling-Flat-PM1-AMP-Constrained-5",
  env_cfg=pm1_flat_falling_env_cfg(
    contact_peak_finetune=True,
    contact_peak_elbow_end_term_force=200.0,
    scenario_finetune=True,
    scenario_version=8,
    constrained_scenario=3,
  ),
  play_env_cfg=pm1_flat_falling_env_cfg(
    play=True,
    contact_peak_finetune=True,
    contact_peak_elbow_end_term_force=200.0,
    scenario_finetune=True,
    scenario_version=8,
    constrained_scenario=3,
  ),
  rl_cfg=pm1_falling_amp_constrained_frozen_disc_runner_cfg(),
  runner_cls=MjlabAmpOnPolicyRunner,
)

# Constrained-6: Constrained-5 + per-scenario (slip/trip/walkpush/other) Lagrange multipliers.
register_mjlab_task(
  task_id="Mjlab-Falling-Flat-PM1-AMP-Constrained-6",
  env_cfg=pm1_flat_falling_env_cfg(
    contact_peak_finetune=True,
    contact_peak_elbow_end_term_force=200.0,
    scenario_finetune=True,
    scenario_version=8,
    constrained_scenario=4,
  ),
  play_env_cfg=pm1_flat_falling_env_cfg(
    play=True,
    contact_peak_finetune=True,
    contact_peak_elbow_end_term_force=200.0,
    scenario_finetune=True,
    scenario_version=8,
    constrained_scenario=4,
  ),
  rl_cfg=pm1_falling_amp_constrained_frozen_disc_runner_cfg(),
  runner_cls=MjlabAmpOnPolicyRunner,
)

# Constrained-7: Constrained-6 + no turning around while falling (front falls stay front falls).
register_mjlab_task(
  task_id="Mjlab-Falling-Flat-PM1-AMP-Constrained-7",
  env_cfg=pm1_flat_falling_env_cfg(
    contact_peak_finetune=True,
    contact_peak_elbow_end_term_force=200.0,
    scenario_finetune=True,
    scenario_version=8,
    constrained_scenario=5,
  ),
  play_env_cfg=pm1_flat_falling_env_cfg(
    play=True,
    contact_peak_finetune=True,
    contact_peak_elbow_end_term_force=200.0,
    scenario_finetune=True,
    scenario_version=8,
    constrained_scenario=5,
  ),
  rl_cfg=pm1_falling_amp_constrained_frozen_disc_runner_cfg(),
  runner_cls=MjlabAmpOnPolicyRunner,
)

# Constrained-8: Constrained-7 with the hand limit at 300 N (front falls on the forearms).
register_mjlab_task(
  task_id="Mjlab-Falling-Flat-PM1-AMP-Constrained-8",
  env_cfg=pm1_flat_falling_env_cfg(
    contact_peak_finetune=True,
    contact_peak_elbow_end_term_force=200.0,
    scenario_finetune=True,
    scenario_version=8,
    constrained_scenario=6,
  ),
  play_env_cfg=pm1_flat_falling_env_cfg(
    play=True,
    contact_peak_finetune=True,
    contact_peak_elbow_end_term_force=200.0,
    scenario_finetune=True,
    scenario_version=8,
    constrained_scenario=6,
  ),
  rl_cfg=pm1_falling_amp_constrained_frozen_disc_runner_cfg(),
  runner_cls=MjlabAmpOnPolicyRunner,
)

# Constrained-9: Constrained-6 + contact-model randomization (solref/solimp/friction/margin).
register_mjlab_task(
  task_id="Mjlab-Falling-Flat-PM1-AMP-Constrained-9",
  env_cfg=pm1_flat_falling_env_cfg(
    contact_peak_finetune=True,
    contact_peak_elbow_end_term_force=200.0,
    scenario_finetune=True,
    scenario_version=8,
    constrained_scenario=7,
  ),
  play_env_cfg=pm1_flat_falling_env_cfg(
    play=True,
    contact_peak_finetune=True,
    contact_peak_elbow_end_term_force=200.0,
    scenario_finetune=True,
    scenario_version=8,
    constrained_scenario=7,
  ),
  rl_cfg=pm1_falling_amp_constrained_frozen_disc_runner_cfg(),
  runner_cls=MjlabAmpOnPolicyRunner,
)

# Scenario-8 (ft12 env) with protector pads: contact-order reward on pad geoms
# (knee/hip pads first, then elbow pads).
register_mjlab_task(
  task_id="Mjlab-Falling-Flat-PM1-AMP-Contact-Peak-Finetune-Scenario-8-Pads",
  env_cfg=pm1_flat_falling_env_cfg(
    contact_peak_finetune=True,
    contact_peak_elbow_end_term_force=200.0,
    scenario_finetune=True,
    scenario_version=8,
    protector_pads=True,
  ),
  play_env_cfg=pm1_flat_falling_env_cfg(
    play=True,
    contact_peak_finetune=True,
    contact_peak_elbow_end_term_force=200.0,
    scenario_finetune=True,
    scenario_version=8,
    protector_pads=True,
  ),
  rl_cfg=pm1_falling_amp_contact_peak_finetune_runner_cfg(),
  runner_cls=MjlabAmpOnPolicyRunner,
)

# Pads + upper-arm cylinder (elbow pad reachable, like the ros2 mesh).
register_mjlab_task(
  task_id="Mjlab-Falling-Flat-PM1-AMP-Contact-Peak-Finetune-Scenario-8-Pads2",
  env_cfg=pm1_flat_falling_env_cfg(
    contact_peak_finetune=True,
    contact_peak_elbow_end_term_force=200.0,
    scenario_finetune=True,
    scenario_version=8,
    protector_pads=2,
  ),
  play_env_cfg=pm1_flat_falling_env_cfg(
    play=True,
    contact_peak_finetune=True,
    contact_peak_elbow_end_term_force=200.0,
    scenario_finetune=True,
    scenario_version=8,
    protector_pads=2,
  ),
  rl_cfg=pm1_falling_amp_contact_peak_finetune_runner_cfg(),
  runner_cls=MjlabAmpOnPolicyRunner,
)

# Pads2 + slow torso-settle bonus (controlled lie-down at the end of back falls).
register_mjlab_task(
  task_id="Mjlab-Falling-Flat-PM1-AMP-Contact-Peak-Finetune-Scenario-8-Pads3",
  env_cfg=pm1_flat_falling_env_cfg(
    contact_peak_finetune=True,
    contact_peak_elbow_end_term_force=200.0,
    scenario_finetune=True,
    scenario_version=8,
    protector_pads=3,
  ),
  play_env_cfg=pm1_flat_falling_env_cfg(
    play=True,
    contact_peak_finetune=True,
    contact_peak_elbow_end_term_force=200.0,
    scenario_finetune=True,
    scenario_version=8,
    protector_pads=3,
  ),
  rl_cfg=pm1_falling_amp_contact_peak_finetune_runner_cfg(),
  runner_cls=MjlabAmpOnPolicyRunner,
)

# Pads3 (ft12pads3 setup) simulated with the ros2 acceptance-sim physics: dt 0.002 x 10,
# ros2 mesh collision model / contact params / actuation (docs/fall_ros2_physics.md).
register_mjlab_task(
  task_id="Mjlab-Falling-Flat-PM1-AMP-Contact-Peak-Finetune-Scenario-8-Pads3-Ros2Phys",
  env_cfg=pm1_flat_falling_env_cfg(
    contact_peak_finetune=True,
    contact_peak_elbow_end_term_force=200.0,
    scenario_finetune=True,
    scenario_version=8,
    protector_pads=3,
    ros2_physics=True,
  ),
  play_env_cfg=pm1_flat_falling_env_cfg(
    play=True,
    contact_peak_finetune=True,
    contact_peak_elbow_end_term_force=200.0,
    scenario_finetune=True,
    scenario_version=8,
    protector_pads=3,
    ros2_physics=True,
  ),
  rl_cfg=pm1_falling_amp_contact_peak_finetune_runner_cfg(),
  runner_cls=MjlabAmpOnPolicyRunner,
)

# Pads3 with the revised AMP references (the hand-tuned clip of every direction, hands lifted,
# limits clipped) and a training discriminator.
register_mjlab_task(
  task_id="Mjlab-Falling-Flat-PM1-AMP-Contact-Peak-Finetune-Scenario-8-Pads3-Ref2",
  env_cfg=pm1_flat_falling_env_cfg(
    contact_peak_finetune=True,
    contact_peak_elbow_end_term_force=200.0,
    scenario_finetune=True,
    scenario_version=8,
    protector_pads=3,
    amp_motion_set=1,
  ),
  play_env_cfg=pm1_flat_falling_env_cfg(
    play=True,
    contact_peak_finetune=True,
    contact_peak_elbow_end_term_force=200.0,
    scenario_finetune=True,
    scenario_version=8,
    protector_pads=3,
    amp_motion_set=1,
  ),
  rl_cfg=pm1_falling_amp_refswap_runner_cfg(),
  runner_cls=MjlabAmpOnPolicyRunner,
)

# Ref2 + scenario v9 data mix (explicit forward walk-push share): ref2c/ref2d failed ros2
# S2 only on forward pushes (18 / 27 of 395).
register_mjlab_task(
  task_id="Mjlab-Falling-Flat-PM1-AMP-Contact-Peak-Finetune-Scenario-9-Pads3-Ref2",
  env_cfg=pm1_flat_falling_env_cfg(
    contact_peak_finetune=True,
    contact_peak_elbow_end_term_force=200.0,
    scenario_finetune=True,
    scenario_version=9,
    protector_pads=3,
    amp_motion_set=1,
  ),
  play_env_cfg=pm1_flat_falling_env_cfg(
    play=True,
    contact_peak_finetune=True,
    contact_peak_elbow_end_term_force=200.0,
    scenario_finetune=True,
    scenario_version=9,
    protector_pads=3,
    amp_motion_set=1,
  ),
  rl_cfg=pm1_falling_amp_refswap_runner_cfg(),
  runner_cls=MjlabAmpOnPolicyRunner,
)

# Ref2 + scenario v11 data mix (explicit forward walk-push share): ref2c/ref2d failed ros2
# S2 only on forward pushes (18 / 27 of 395).
register_mjlab_task(
  task_id="Mjlab-Falling-Flat-PM1-AMP-Contact-Peak-Finetune-Scenario-11-Pads3-Ref2",
  env_cfg=pm1_flat_falling_env_cfg(
    contact_peak_finetune=True,
    contact_peak_elbow_end_term_force=200.0,
    scenario_finetune=True,
    scenario_version=11,
    protector_pads=3,
    amp_motion_set=1,
  ),
  play_env_cfg=pm1_flat_falling_env_cfg(
    play=True,
    contact_peak_finetune=True,
    contact_peak_elbow_end_term_force=200.0,
    scenario_finetune=True,
    scenario_version=11,
    protector_pads=3,
    amp_motion_set=1,
  ),
  rl_cfg=pm1_falling_amp_refswap_runner_cfg(),
  runner_cls=MjlabAmpOnPolicyRunner,
)

# Reference set 3 = set 2 refs + hand-lifted Front_1 / LeftFront_1 / RightFront_1.
register_mjlab_task(
  task_id="Mjlab-Falling-Flat-PM1-AMP-Contact-Peak-Finetune-Scenario-8-Pads3-Ref3",
  env_cfg=pm1_flat_falling_env_cfg(
    contact_peak_finetune=True,
    contact_peak_elbow_end_term_force=200.0,
    scenario_finetune=True,
    scenario_version=8,
    protector_pads=3,
    amp_motion_set=2,
  ),
  play_env_cfg=pm1_flat_falling_env_cfg(
    play=True,
    contact_peak_finetune=True,
    contact_peak_elbow_end_term_force=200.0,
    scenario_finetune=True,
    scenario_version=8,
    protector_pads=3,
    amp_motion_set=2,
  ),
  rl_cfg=pm1_falling_amp_refswap_runner_cfg(),
  runner_cls=MjlabAmpOnPolicyRunner,
)

# Reference set 4 = ft12pads3's set with the hand lift only (Front_1, Left_1, Right_1).
register_mjlab_task(
  task_id="Mjlab-Falling-Flat-PM1-AMP-Contact-Peak-Finetune-Scenario-8-Pads3-Ref4",
  env_cfg=pm1_flat_falling_env_cfg(
    contact_peak_finetune=True,
    contact_peak_elbow_end_term_force=200.0,
    scenario_finetune=True,
    scenario_version=8,
    protector_pads=3,
    amp_motion_set=3,
  ),
  play_env_cfg=pm1_flat_falling_env_cfg(
    play=True,
    contact_peak_finetune=True,
    contact_peak_elbow_end_term_force=200.0,
    scenario_finetune=True,
    scenario_version=8,
    protector_pads=3,
    amp_motion_set=3,
  ),
  rl_cfg=pm1_falling_amp_refswap_runner_cfg(),
  runner_cls=MjlabAmpOnPolicyRunner,
)

# ft12pads3 setup (original AMP refs, frozen discriminator) with the scenario v11 data mix
# (explicit forward walk-push share, more trip-back states).
register_mjlab_task(
  task_id="Mjlab-Falling-Flat-PM1-AMP-Contact-Peak-Finetune-Scenario-11-Pads3",
  env_cfg=pm1_flat_falling_env_cfg(
    contact_peak_finetune=True,
    contact_peak_elbow_end_term_force=200.0,
    scenario_finetune=True,
    scenario_version=11,
    protector_pads=3,
  ),
  play_env_cfg=pm1_flat_falling_env_cfg(
    play=True,
    contact_peak_finetune=True,
    contact_peak_elbow_end_term_force=200.0,
    scenario_finetune=True,
    scenario_version=11,
    protector_pads=3,
  ),
  rl_cfg=pm1_falling_amp_contact_peak_finetune_runner_cfg(),
  runner_cls=MjlabAmpOnPolicyRunner,
)

# Pads3 (ft12pads3 setup: same env, original AMP refs, frozen discriminator) plus the left/right
# mirror-symmetry loss on the policy mean. ros2 showed walk-push forward_left -> knees but
# forward_right -> turn and fall back onto the hips; see docs/fall_symmetry.md.
register_mjlab_task(
  task_id="Mjlab-Falling-Flat-PM1-AMP-Contact-Peak-Finetune-Scenario-8-Pads3-Sym",
  env_cfg=pm1_flat_falling_env_cfg(
    contact_peak_finetune=True,
    contact_peak_elbow_end_term_force=200.0,
    scenario_finetune=True,
    scenario_version=8,
    protector_pads=3,
  ),
  play_env_cfg=pm1_flat_falling_env_cfg(
    play=True,
    contact_peak_finetune=True,
    contact_peak_elbow_end_term_force=200.0,
    scenario_finetune=True,
    scenario_version=8,
    protector_pads=3,
  ),
  rl_cfg=pm1_falling_amp_contact_peak_finetune_sym_runner_cfg(),
  runner_cls=MjlabAmpOnPolicyRunner,
)


# 12-16 ablation (post-landing fidgeting): apft without body_envelope. Pair with
# --agent.algorithm.freeze-discriminator False for the unfrozen-discriminator arms.
_ARMPROP_S8_NOENV = dict(_ARMPROP_S8, drop_body_envelope=True)
register_mjlab_task(
  task_id="Mjlab-Falling-Flat-PM1-AMP-Contact-Peak-Finetune-Scenario-8-ArmProp-NoEnv",
  env_cfg=pm1_flat_falling_env_cfg(**_ARMPROP_S8_NOENV),
  play_env_cfg=pm1_flat_falling_env_cfg(play=True, **_ARMPROP_S8_NOENV),
  rl_cfg=pm1_falling_amp_contact_peak_finetune_runner_cfg(),
  runner_cls=MjlabAmpOnPolicyRunner,
)

# 12-19: NoEnv + torso termination at the acceptance limit (400 N) + 8 s episodes, so the
# post-landing roll onto the back (550-600 N, 1-5 s) is terminated in training.
_ARMPROP_S8_NOENV_T400 = dict(_ARMPROP_S8_NOENV, torso_termination_force=400.0, episode_length_s=8.0)
register_mjlab_task(
  task_id="Mjlab-Falling-Flat-PM1-AMP-Contact-Peak-Finetune-Scenario-8-ArmProp-NoEnv-T400",
  env_cfg=pm1_flat_falling_env_cfg(**_ARMPROP_S8_NOENV_T400),
  play_env_cfg=pm1_flat_falling_env_cfg(play=True, **_ARMPROP_S8_NOENV_T400),
  rl_cfg=pm1_falling_amp_contact_peak_finetune_runner_cfg(),
  runner_cls=MjlabAmpOnPolicyRunner,
)

# 12-19: apt400 slip torso peaks sit at 400-500 N in ros2 (just over the limit); ros2 reads
# ~1.1-1.25x the mjlab force, so terminate torso at 250 N and penalize from 150 N.
_ARMPROP_S8_NOENV_T250 = dict(
  _ARMPROP_S8_NOENV, torso_termination_force=250.0, torso_penalty_force=150.0, episode_length_s=8.0
)
register_mjlab_task(
  task_id="Mjlab-Falling-Flat-PM1-AMP-Contact-Peak-Finetune-Scenario-8-ArmProp-NoEnv-T250",
  env_cfg=pm1_flat_falling_env_cfg(**_ARMPROP_S8_NOENV_T250),
  play_env_cfg=pm1_flat_falling_env_cfg(play=True, **_ARMPROP_S8_NOENV_T250),
  rl_cfg=pm1_falling_amp_contact_peak_finetune_runner_cfg(),
  runner_cls=MjlabAmpOnPolicyRunner,
)

# 12-19 stage 2 (pads) on top of apt250 (stage 1 best, 14): same task + ros2 protector pads
# and the Pads3 contact-order terms, as ft12 -> ft12pads3.
_ARMPROP_S8_NOENV_T250_PADS3 = dict(_ARMPROP_S8_NOENV_T250, protector_pads=3)
register_mjlab_task(
  task_id="Mjlab-Falling-Flat-PM1-AMP-Contact-Peak-Finetune-Scenario-8-ArmProp-NoEnv-T250-Pads3",
  env_cfg=pm1_flat_falling_env_cfg(**_ARMPROP_S8_NOENV_T250_PADS3),
  play_env_cfg=pm1_flat_falling_env_cfg(play=True, **_ARMPROP_S8_NOENV_T250_PADS3),
  rl_cfg=pm1_falling_amp_contact_peak_finetune_runner_cfg(),
  runner_cls=MjlabAmpOnPolicyRunner,
)

# 12-20: aptpads (T250-Pads3) was 19 (S2 0, but trips 10: delayed sideways fall then torso slam).
# Pads as hardware only: protector geometry, stage-1 rewards unchanged (no pad-geom contact order,
# no extra early-upper penalty).
_ARMPROP_S8_NOENV_T250_PADHW = dict(_ARMPROP_S8_NOENV_T250, protector_pads=3, pads_hardware_only=True)
register_mjlab_task(
  task_id="Mjlab-Falling-Flat-PM1-AMP-Contact-Peak-Finetune-Scenario-8-ArmProp-NoEnv-T250-PadHW",
  env_cfg=pm1_flat_falling_env_cfg(**_ARMPROP_S8_NOENV_T250_PADHW),
  play_env_cfg=pm1_flat_falling_env_cfg(play=True, **_ARMPROP_S8_NOENV_T250_PADHW),
  rl_cfg=pm1_falling_amp_contact_peak_finetune_runner_cfg(),
  runner_cls=MjlabAmpOnPolicyRunner,
)
