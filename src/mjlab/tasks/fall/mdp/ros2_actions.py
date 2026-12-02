"""Joint position action with the engineai ros2 controller's torque clip.

The ros2 AMP controller (interface_example rl_basic_example_AMP.cc) runs at 100 Hz, infers the
policy every 2nd tick (50 Hz) and, at EVERY tick, clips the held (unclipped) target with the
current joint state so that the PD torque at that instant stays inside ``max_torque_joint``:

  q_des = clip(q_des_policy, q + (-tau_max + kd qd) / kp, q + (tau_max + kd qd) / kp)

The simulator then applies tau = kp (q_des - q) - kd qd every 2 ms, clipped only by the motor
ctrlrange (164 / 61 N m), so between ticks the torque can exceed ``tau_max``. This term
reproduces that: the clip is evaluated every ``clip_period_substeps`` physics substeps from
the policy target (actuator force ranges must be the sim limits, see PM_ROS2_PHYS_ROBOT_CFG).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import torch

from mjlab.envs.mdp.actions.actions_config import JointPositionActionCfg
from mjlab.envs.mdp.actions.joint_actions import JointPositionAction
from mjlab.utils.lab_api.string import resolve_matching_names_values

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


class Ros2TorqueClipJointPositionAction(JointPositionAction):
  cfg: Ros2TorqueClipJointPositionActionCfg

  def __init__(self, cfg: Ros2TorqueClipJointPositionActionCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg=cfg, env=env)

    def per_joint(values: dict[str, float]) -> torch.Tensor:
      out = torch.full((self.action_dim,), float("nan"), device=self.device)
      idx, _, vals = resolve_matching_names_values(values, self._joint_names)
      out[idx] = torch.tensor(vals, device=self.device)
      if torch.isnan(out).any():
        raise ValueError(f"ros2 clip parameters missing for some joints: {values}")
      return out

    self._kp = per_joint(cfg.clip_stiffness)
    self._kd = per_joint(cfg.clip_damping)
    # Per-env so curricula (Q25 effort stages) can edit it like a model field.
    self._tau_max = per_joint(cfg.clip_torque_limit).unsqueeze(0).repeat(self.num_envs, 1)
    self._held = torch.zeros(self.num_envs, self.action_dim, device=self.device)
    self._substep = 0

  @property
  def torque_limit(self) -> torch.Tensor:
    """[num_envs, action_dim] clip torque (editable)."""
    return self._tau_max

  def process_actions(self, actions: torch.Tensor):
    super().process_actions(actions)
    self._substep = 0

  def apply_actions(self) -> None:
    if self._substep % self.cfg.clip_period_substeps == 0:
      q = self._asset.data.joint_pos[:, self._joint_ids]
      qd = self._asset.data.joint_vel[:, self._joint_ids]
      lo = q + (-self._tau_max + self._kd * qd) / self._kp
      hi = q + (self._tau_max + self._kd * qd) / self._kp
      self._held = torch.minimum(torch.maximum(self._processed_actions, lo), hi)
    self._substep += 1
    self._asset.set_joint_position_target(self._held, joint_ids=self._joint_ids)


@dataclass(kw_only=True)
class Ros2TorqueClipJointPositionActionCfg(JointPositionActionCfg):
  class_type: type = Ros2TorqueClipJointPositionAction
  clip_period_substeps: int = 5
  """Physics substeps per controller tick (0.01 s / 0.002 s)."""
  clip_stiffness: dict[str, float] = field(default_factory=dict)
  clip_damping: dict[str, float] = field(default_factory=dict)
  clip_torque_limit: dict[str, float] = field(default_factory=dict)
