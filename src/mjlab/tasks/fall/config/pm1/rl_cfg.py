"""RL configuration for PM1 falling task."""

from mjlab.rl import (
  RslRlAmpAlgorithmCfg,
  RslRlOnPolicyRunnerCfg,
  RslRlPpoActorCriticCfg,
  RslRlPpoAlgorithmCfg,
)


def pm1_falling_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  """Create RL runner configuration for PM1 falling task."""
  return RslRlOnPolicyRunnerCfg(
    policy=RslRlPpoActorCriticCfg(
      init_noise_std=1.0,
      actor_obs_normalization=True,
      critic_obs_normalization=True,
      actor_hidden_dims=(512, 256, 128),
      critic_hidden_dims=(512, 256, 128),
      activation="elu",
    ),
    algorithm=RslRlPpoAlgorithmCfg(
      value_loss_coef=1.0,
      use_clipped_value_loss=True,
      clip_param=0.2,
      entropy_coef=0.005,
      num_learning_epochs=5,
      num_mini_batches=4,
      learning_rate=1.0e-3,
      schedule="adaptive",
      gamma=0.99,
      lam=0.95,
      desired_kl=0.01,
      max_grad_norm=1.0,
    ),
    experiment_name="pm1_falling",
    save_interval=2000,
    num_steps_per_env=24,
    max_iterations=40_000,
  )

def pm1_falling_amp_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  """Create RL runner configuration for PM1 falling task with AMP (MimicKit-style for speed)."""
  return RslRlOnPolicyRunnerCfg(
    policy=RslRlPpoActorCriticCfg(
      init_noise_std=0.1,
      noise_std_type="log",
      actor_obs_normalization=True,
      critic_obs_normalization=True,
      actor_hidden_dims=(512, 256, 128),
      critic_hidden_dims=(512, 256, 128),
      activation="elu",
    ),
    algorithm=RslRlAmpAlgorithmCfg(
      value_loss_coef=1.0,
      use_clipped_value_loss=True,
      clip_param=0.15,
      entropy_coef=0.001,
      num_learning_epochs=5,
      num_mini_batches=2,
      learning_rate=1.0e-4,
      schedule="fixed",
      gamma=0.99,
      lam=0.95,
      desired_kl=0.01,
      max_grad_norm=1.0,
      task_reward_weight=1.0,
      disc_reward_weight=1.0,
      reward_mix_mode="ema_balance",
      reward_mix_ema_decay=0.99,
      reward_mix_scale_clip=(0.1, 4.0),
      reward_mix_task_abs_clip=5.0,
      invalid_physics_termination_term="invalid_physics_state",
      invalid_physics_terminal_reward=-5.0,
      disc_reward_scale=2.0,
      disc_epochs=1,
      disc_batch_size_scale=2.0 / 32.0,
      disc_replay_samples=1000,
      disc_replay_buffer_size=200000,
      disc_lr=1.0e-4,
      disc_grad_penalty=10.0,
      disc_logit_reg=0.01,
      disc_input_noise_std=0.02,
      disc_hidden_dims=(512, 512),
    ),
    experiment_name="pm1_falling_amp",
    save_interval=5000,
    num_steps_per_env=30,
    max_iterations=40_000,
  )


def pm1_falling_amp_protective_finetune_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  """Create AMP runner config for PM1 protective-contact finetuning."""
  cfg = pm1_falling_amp_runner_cfg()
  assert isinstance(cfg.algorithm, RslRlAmpAlgorithmCfg)
  cfg.algorithm.learning_rate = 2.0e-5
  cfg.algorithm.clip_param = 0.1
  cfg.algorithm.desired_kl = 0.006
  cfg.algorithm.use_clipped_value_loss = True
  cfg.algorithm.kl_early_stop = True
  cfg.algorithm.kl_early_stop_multiplier = 2.0
  cfg.algorithm.actor_freeze_iterations = 300
  cfg.algorithm.freeze_discriminator = True
  cfg.experiment_name = "pm1_falling_amp_protective_finetune"
  cfg.save_interval = 1000
  cfg.max_iterations = 10_000
  cfg.load_optimizer = False
  return cfg


def pm1_falling_amp_contact_peak_finetune_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  """AMP runner config for substep-peak contact-force finetuning (resume from a base run)."""
  cfg = pm1_falling_amp_protective_finetune_runner_cfg()
  cfg.experiment_name = "pm1_falling_amp_contact_peak_finetune"
  cfg.save_interval = 1000
  cfg.max_iterations = 5_000
  return cfg


def pm1_falling_amp_contact_peak_finetune_sym_runner_cfg(
  symmetry_coef: float = 1.0,
) -> RslRlOnPolicyRunnerCfg:
  """Contact-peak finetune (frozen discriminator, same PPO settings) plus the left/right
  mirror loss on the policy mean (mjlab.rl.symmetry, docs/fall_symmetry.md).

  Also settable from the CLI: --agent.algorithm.symmetry-coef X.
  """
  cfg = pm1_falling_amp_contact_peak_finetune_runner_cfg()
  assert isinstance(cfg.algorithm, RslRlAmpAlgorithmCfg)
  cfg.algorithm.symmetry_coef = symmetry_coef
  cfg.algorithm.symmetry_data_augmentation = False
  return cfg


def pm1_falling_amp_refswap_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  """Contact-peak finetune runner for a changed AMP reference set: the discriminator keeps
  training (a frozen one still encodes the old clips); the actor stays frozen for the first
  300 iterations so the discriminator adapts to the new clips first."""
  cfg = pm1_falling_amp_contact_peak_finetune_runner_cfg()
  assert isinstance(cfg.algorithm, RslRlAmpAlgorithmCfg)
  cfg.algorithm.freeze_discriminator = False
  return cfg


def pm1_falling_amp_scratch_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  """AMP runner config for from-scratch training (discriminator trains throughout)."""
  cfg = pm1_falling_amp_runner_cfg()
  cfg.experiment_name = "pm1_falling_amp_scratch"
  return cfg


def pm1_falling_amp_scratch_stabilize_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  """Continue a scratch run with small, KL-limited policy steps so checkpoints are stable.

  sc1 (lr 1e-4 fixed, no KL stop) only looked good while it kept updating: frozen
  snapshots were 3-6x worse than the training log. Discriminator keeps training.
  """
  cfg = pm1_falling_amp_scratch_runner_cfg()
  assert isinstance(cfg.algorithm, RslRlAmpAlgorithmCfg)
  cfg.algorithm.learning_rate = 2.0e-5
  cfg.algorithm.clip_param = 0.1
  cfg.algorithm.desired_kl = 0.006
  cfg.algorithm.kl_early_stop = True
  cfg.algorithm.kl_early_stop_multiplier = 2.0
  cfg.algorithm.freeze_discriminator = False
  cfg.experiment_name = "pm1_falling_amp_scratch"
  cfg.save_interval = 500
  cfg.max_iterations = 8_000
  cfg.load_optimizer = False
  return cfg


def pm1_falling_amp_constrained_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  """Constrained AMP finetune: same stable PPO settings as stabilize, own experiment."""
  cfg = pm1_falling_amp_scratch_stabilize_runner_cfg()
  cfg.experiment_name = "pm1_falling_amp_constrained"
  cfg.max_iterations = 12_000
  return cfg


def pm1_falling_amp_constrained_frozen_disc_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  """Constrained AMP with the discriminator frozen, as in the ft1..ft15 finetunes.

  Same regime as the hand-tuned ft chain (frozen disc, lr 2e-5, KL stop), only the
  constraint weights are replaced by Lagrangian multipliers -> clean comparison.
  The disc-training variants (sc1/stab1/con1) failed ros2 S1 backward/forward_left.
  """
  cfg = pm1_falling_amp_constrained_runner_cfg()
  assert isinstance(cfg.algorithm, RslRlAmpAlgorithmCfg)
  cfg.algorithm.freeze_discriminator = True
  cfg.algorithm.actor_freeze_iterations = 300
  return cfg
