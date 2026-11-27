from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, cast

import torch
import torch.nn.functional as F

from mjlab.entity import Entity
from mjlab.managers.manager_term_config import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import BuiltinSensor, ContactSensor
from mjlab.utils.lab_api.math import quat_apply_inverse
from mjlab.utils.lab_api.string import (
  resolve_matching_names_values,
)

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")


def _mean_selected(value: torch.Tensor, env_ids: torch.Tensor | slice) -> torch.Tensor:
  selected = value[env_ids]
  if selected.numel() == 0:
    return torch.zeros((), device=value.device, dtype=value.dtype)
  return selected.float().mean()


def _body_log_name(body_name: str) -> str:
  return body_name.removeprefix("LINK_").lower()


def _get_sensor_body_names(sensor: ContactSensor) -> list[str]:
  """Extract unique body names from sensor slots, preserving order."""
  body_names = []
  seen = set()
  for slot in sensor._slots:
    if slot.primary_name not in seen:
      body_names.append(slot.primary_name)
      seen.add(slot.primary_name)
  return body_names


def _build_body_weight_tensor(
  body_names: list[str],
  device: torch.device,
  dtype: torch.dtype,
  high_weight_bodies: tuple[str, ...] = (),
  shoulder_weight_bodies: tuple[str, ...] = (),
  medium_weight_bodies: tuple[str, ...] = (),
  high_weight: float = 10.0,
  shoulder_weight: float = 5.0,
  medium_weight: float = 1.0,
  low_weight: float = 0.1,
) -> torch.Tensor:
  """Build per-body vulnerability weights matching contact-force reward groups."""
  weights = torch.full((len(body_names),), low_weight, device=device, dtype=dtype)
  for i, body_name in enumerate(body_names):
    if body_name in high_weight_bodies:
      weights[i] = high_weight
    elif body_name in shoulder_weight_bodies:
      weights[i] = shoulder_weight
    elif body_name in medium_weight_bodies:
      weights[i] = medium_weight
  return weights


def self_collision_cost(env: ManagerBasedRlEnv, sensor_name: str) -> torch.Tensor:
  """Penalize self-collisions.

  Returns the number of self-collisions detected by the specified contact sensor.
  """
  sensor: ContactSensor = env.scene[sensor_name]
  assert sensor.data.found is not None
  return sensor.data.found.squeeze(-1)


def body_envelope_penalty(
  env: ManagerBasedRlEnv,
  max_xy_area: float = 0.9,
  max_xy_side: float = 1.15,
  foot_body_names: tuple[str, ...] = ("LINK_ANKLE_ROLL_L", "LINK_ANKLE_ROLL_R"),
  max_foot_height: float = 0.3,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Keep the fall compact: penalise the xy bounding box of all links (area above
  ``max_xy_area`` m^2, longest side above ``max_xy_side`` m) and ankles higher than
  ``max_foot_height`` m above the ground (legs-up). Thresholds ~ the base policy."""
  asset = env.scene[asset_cfg.name]
  pos = asset.data.body_link_pos_w
  ext = pos[..., :2].amax(dim=1) - pos[..., :2].amin(dim=1)
  cost = torch.clamp(ext[:, 0] * ext[:, 1] - max_xy_area, min=0.0)
  cost = cost + torch.clamp(ext.amax(dim=-1) - max_xy_side, min=0.0)
  foot_ids, _ = asset.find_bodies(foot_body_names, preserve_order=True)
  foot_z = pos[:, foot_ids, 2] - env.scene.env_origins[:, 2:3]
  cost = cost + torch.clamp(foot_z - max_foot_height, min=0.0).sum(dim=-1)
  return -cost


def feet_spread_penalty(
  env: ManagerBasedRlEnv,
  foot_body_names: tuple[str, str] = ("LINK_ANKLE_ROLL_L", "LINK_ANKLE_ROLL_R"),
  hip_roll_joint_names: tuple[str, str] = ("J01_HIP_ROLL_L", "J07_HIP_ROLL_R"),
  max_foot_separation: float = 0.6,
  max_hip_abduction: float = 0.4,
  hip_weight: float = 1.0,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Penalize legs splaying apart (large footprint that can hit surroundings).

  Cost = relu(horizontal foot distance - max_foot_separation)
       + hip_weight * sum(relu(outward hip roll - max_hip_abduction)).
  Outward hip roll is +q for the left leg and -q for the right leg.
  """
  asset: Entity = env.scene[asset_cfg.name]
  body_ids, _ = asset.find_bodies(foot_body_names, preserve_order=True)
  joint_ids, _ = asset.find_joints(hip_roll_joint_names, preserve_order=True)
  pos = asset.data.body_link_pos_w
  sep = torch.norm(pos[:, body_ids[0], :2] - pos[:, body_ids[1], :2], dim=-1)
  cost = torch.clamp(sep - max_foot_separation, min=0.0)
  q = asset.data.joint_pos[:, joint_ids]
  abduction = torch.stack((q[:, 0], -q[:, 1]), dim=-1)
  cost = cost + hip_weight * torch.clamp(abduction - max_hip_abduction, min=0.0).sum(-1)
  return -cost


def limb_spread_penalty(
  env: ManagerBasedRlEnv,
  foot_body_names: tuple[str, str] = ("LINK_ANKLE_ROLL_L", "LINK_ANKLE_ROLL_R"),
  hip_roll_joint_names: tuple[str, str] = ("J01_HIP_ROLL_L", "J07_HIP_ROLL_R"),
  hand_body_names: tuple[str, str] = ("LINK_ELBOW_END_L", "LINK_ELBOW_END_R"),
  torso_body_name: str = "LINK_TORSO_YAW",
  max_foot_separation: float = 0.8,
  max_hip_abduction: float = 0.4,
  max_foot_height: float = 0.4,
  max_hand_lateral: float = 0.5,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Penalize limbs flung away from the body; orientation independent.

  Guards against splits (foot xy separation, hip-roll abduction), legs up (ankle
  height above the ground) and arms flung out (elbow_end lateral offset from the
  torso, in the torso frame). Defaults sit just above the AMP reference maxima
  (scripts_eval/reference_limb_stats.py: sep 0.80, ankle 0.35, hand lateral 0.46 m)
  so the term never fights the style reward. Unlike ``body_envelope_penalty`` it
  does not depend on the lying direction and does not ask for a curled-up pose.
  """
  asset: Entity = env.scene[asset_cfg.name]
  foot_ids, _ = asset.find_bodies(foot_body_names, preserve_order=True)
  hand_ids, _ = asset.find_bodies(hand_body_names, preserve_order=True)
  torso_ids, _ = asset.find_bodies((torso_body_name,), preserve_order=True)
  joint_ids, _ = asset.find_joints(hip_roll_joint_names, preserve_order=True)
  pos = asset.data.body_link_pos_w
  # splits
  sep = torch.norm(pos[:, foot_ids[0], :2] - pos[:, foot_ids[1], :2], dim=-1)
  cost = torch.clamp(sep - max_foot_separation, min=0.0)
  q = asset.data.joint_pos[:, joint_ids]
  abduction = torch.stack((q[:, 0], -q[:, 1]), dim=-1)
  cost = cost + torch.clamp(abduction - max_hip_abduction, min=0.0).sum(-1)
  # legs up
  foot_z = pos[:, foot_ids, 2] - env.scene.env_origins[:, 2:3]
  cost = cost + torch.clamp(foot_z - max_foot_height, min=0.0).sum(-1)
  # arms out
  torso_pos = pos[:, torso_ids[0]].unsqueeze(1).expand(-1, len(hand_ids), -1)
  torso_quat = asset.data.body_link_quat_w[:, torso_ids[0]].unsqueeze(1).expand(
    -1, len(hand_ids), -1
  )
  hand_b = quat_apply_inverse(
    torso_quat.reshape(-1, 4), (pos[:, hand_ids] - torso_pos).reshape(-1, 3)
  ).reshape(env.num_envs, len(hand_ids), 3)
  cost = cost + torch.clamp(hand_b[..., 1].abs() - max_hand_lateral, min=0.0).sum(-1)
  return -cost


def control_descent_speed(
  env: ManagerBasedRlEnv,
  torso_body_name: str = "LINK_TORSO_YAW",
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
  threshold: float = 0.5,
  max_downward_speed: float = 5.0,
) -> torch.Tensor:
  """Penalize torso downward speed beyond a safe threshold."""
  asset: Entity = env.scene[asset_cfg.name]
  body_ids, _ = asset.find_bodies((torso_body_name,), preserve_order=True)
  if not body_ids:
    return torch.zeros(env.num_envs, device=env.device)
  torso_lin_vel_z = asset.data.body_link_lin_vel_w[:, body_ids[0], 2]
  downward_speed = torch.clamp(
    -torso_lin_vel_z - threshold,
    min=0.0,
    max=max_downward_speed,
  )
  return -(downward_speed**2)


def termination_event(
  env: ManagerBasedRlEnv,
  termination_term_name: str,
) -> torch.Tensor:
  """Return a one-shot termination indicator that survives reward dt scaling.

  RewardManager interprets reward functions as rates and multiplies them by ``dt``.
  Dividing the event indicator by ``step_dt`` makes a configured weight the exact
  one-step terminal reward instead of shrinking it by the control timestep.
  """
  terminated = env.termination_manager.get_term(termination_term_name)
  return terminated.float() / max(float(env.step_dt), 1e-6)


class ImpactVelocityReward:
  """Penalize each body's first ground contact once per episode."""

  def __init__(
    self,
    sensor_name: str,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    high_weight_bodies: tuple[str, ...] = (),
    shoulder_weight_bodies: tuple[str, ...] = (),
    medium_weight_bodies: tuple[str, ...] = (),
    high_weight: float = 10.0,
    shoulder_weight: float = 5.0,
    medium_weight: float = 1.0,
    low_weight: float = 0.1,
    squash_scale: float = 0.02,
  ) -> None:
    self.sensor_name = sensor_name
    self.asset_cfg = asset_cfg
    self.high_weight_bodies = high_weight_bodies
    self.shoulder_weight_bodies = shoulder_weight_bodies
    self.medium_weight_bodies = medium_weight_bodies
    self.high_weight = high_weight
    self.shoulder_weight = shoulder_weight
    self.medium_weight = medium_weight
    self.low_weight = low_weight
    self.squash_scale = squash_scale
    self._body_ids: list[int] | None = None
    self._body_names: list[str] | None = None
    self._contacted_once: torch.Tensor | None = None

  def _maybe_initialize(self, env: ManagerBasedRlEnv) -> bool:
    sensor: ContactSensor = env.scene[self.sensor_name]
    assert sensor.data.found is not None
    if self._body_names is None:
      self._body_names = _get_sensor_body_names(sensor)
    if not self._body_names:
      return False
    if self._body_ids is None:
      asset: Entity = env.scene[self.asset_cfg.name]
      self._body_ids, _ = asset.find_bodies(
        tuple(self._body_names), preserve_order=True
      )
    if not self._body_ids:
      return False
    if (
      self._contacted_once is None
      or self._contacted_once.shape != sensor.data.found.shape
    ):
      self._contacted_once = torch.zeros_like(sensor.data.found, dtype=torch.bool)
    return True

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    if self._contacted_once is None:
      return
    if env_ids is None:
      self._contacted_once[:] = False
    else:
      self._contacted_once[env_ids] = False

  def __call__(self, env: ManagerBasedRlEnv) -> torch.Tensor:
    if not self._maybe_initialize(env):
      return torch.zeros(env.num_envs, device=env.device)

    sensor: ContactSensor = env.scene[self.sensor_name]
    assert sensor.data.found is not None
    assert self._body_names is not None
    assert self._body_ids is not None
    assert self._contacted_once is not None

    contact_now = sensor.data.found > 0
    first_contact_once = contact_now & ~self._contacted_once

    asset: Entity = env.scene[self.asset_cfg.name]
    body_lin_vel = asset.data.body_link_lin_vel_w[:, self._body_ids, :]
    downward_speed = torch.clamp(-body_lin_vel[..., 2], min=0.0)
    weights = _build_body_weight_tensor(
      body_names=self._body_names,
      device=body_lin_vel.device,
      dtype=body_lin_vel.dtype,
      high_weight_bodies=self.high_weight_bodies,
      shoulder_weight_bodies=self.shoulder_weight_bodies,
      medium_weight_bodies=self.medium_weight_bodies,
      high_weight=self.high_weight,
      shoulder_weight=self.shoulder_weight,
      medium_weight=self.medium_weight,
      low_weight=self.low_weight,
    )
    weighted_impact = (
      first_contact_once.float() * downward_speed.square() * weights.unsqueeze(0)
    )
    num_impacts = torch.clamp(first_contact_once.float().sum(dim=-1), min=1.0)
    penalty = weighted_impact.sum(dim=-1) / num_impacts
    if self.squash_scale > 0.0:
      # Keep small impacts near-linear while compressing outliers.
      penalty = torch.log1p(self.squash_scale * penalty) / self.squash_scale
    self._contacted_once |= contact_now
    return -penalty


class LowerBodyThenUpperBodyContactReward:
  """Encourage lower-body ground contact before delayed upper-body contact."""

  def __init__(
    self,
    sensor_name: str,
    lower_body_names: tuple[str, ...],
    upper_body_names: tuple[str, ...],
    min_delay_s: float = 0.12,
    max_delay_s: float = 0.45,
    lower_first_bonus: float = 0.5,
    timely_upper_bonus: float = 1.0,
    early_upper_penalty: float = 2.0,
    late_upper_penalty: float = 0.2,
    early_upper_force_scale: float = 0.0,
    max_upper_force: float = 1000.0,
    min_lower_contact_force: float = 20.0,
  ) -> None:
    self.sensor_name = sensor_name
    self.lower_body_names = lower_body_names
    self.upper_body_names = upper_body_names
    self.min_delay_s = min_delay_s
    self.max_delay_s = max_delay_s
    self.lower_first_bonus = lower_first_bonus
    self.timely_upper_bonus = timely_upper_bonus
    self.early_upper_penalty = early_upper_penalty
    self.late_upper_penalty = late_upper_penalty
    self.early_upper_force_scale = early_upper_force_scale
    self.max_upper_force = max_upper_force
    self.min_lower_contact_force = min_lower_contact_force
    self._body_names: list[str] | None = None
    self._lower_body_ids: list[int] | None = None
    self._upper_body_ids: list[int] | None = None
    self._lower_contact_time: torch.Tensor | None = None
    self._upper_contacted_once: torch.Tensor | None = None
    self._lower_contacted_once: torch.Tensor | None = None
    self._first_upper_before_lower_once: torch.Tensor | None = None
    self._timely_upper_once: torch.Tensor | None = None
    self._early_upper_once: torch.Tensor | None = None
    self._late_upper_once: torch.Tensor | None = None
    self._upper_delay_sum: torch.Tensor | None = None
    self._upper_delay_count: torch.Tensor | None = None

  def _maybe_initialize(self, env: ManagerBasedRlEnv) -> bool:
    sensor: ContactSensor = env.scene[self.sensor_name]
    assert sensor.data.found is not None
    if self._body_names is None:
      self._body_names = _get_sensor_body_names(sensor)
    if self._lower_body_ids is None:
      self._lower_body_ids = [
        i for i, name in enumerate(self._body_names) if name in self.lower_body_names
      ]
    if self._upper_body_ids is None:
      self._upper_body_ids = [
        i for i, name in enumerate(self._body_names) if name in self.upper_body_names
      ]
    if not self._lower_body_ids or not self._upper_body_ids:
      return False
    if (
      self._lower_contact_time is None
      or self._lower_contact_time.shape[0] != env.num_envs
    ):
      self._lower_contact_time = torch.full((env.num_envs,), -1.0, device=env.device)
    if (
      self._upper_contacted_once is None
      or self._upper_contacted_once.shape[0] != env.num_envs
    ):
      self._upper_contacted_once = torch.zeros(
        env.num_envs, dtype=torch.bool, device=env.device
      )
    for attr, dtype in (
      ("_lower_contacted_once", torch.bool),
      ("_first_upper_before_lower_once", torch.bool),
      ("_timely_upper_once", torch.bool),
      ("_early_upper_once", torch.bool),
      ("_late_upper_once", torch.bool),
    ):
      value = getattr(self, attr)
      if value is None or value.shape[0] != env.num_envs:
        setattr(
          self,
          attr,
          torch.zeros(env.num_envs, dtype=dtype, device=env.device),
        )
    for attr in ("_upper_delay_sum", "_upper_delay_count"):
      value = getattr(self, attr)
      if value is None or value.shape[0] != env.num_envs:
        setattr(self, attr, torch.zeros(env.num_envs, device=env.device))
    return True

  def reset(
    self,
    env_ids: torch.Tensor | slice | None = None,
  ) -> dict[str, torch.Tensor]:
    if self._lower_contact_time is None or self._upper_contacted_once is None:
      return {}
    if env_ids is None:
      env_ids = slice(None)
    assert self._lower_contacted_once is not None
    assert self._first_upper_before_lower_once is not None
    assert self._timely_upper_once is not None
    assert self._early_upper_once is not None
    assert self._late_upper_once is not None
    assert self._upper_delay_sum is not None
    assert self._upper_delay_count is not None

    delay_count = self._upper_delay_count[env_ids].clamp_min(1.0)
    extras = {
      "Metrics/lower_then_upper/lower_contact_rate": _mean_selected(
        self._lower_contacted_once.float(), env_ids
      ),
      "Metrics/lower_then_upper/upper_contact_rate": _mean_selected(
        self._upper_contacted_once.float(), env_ids
      ),
      "Metrics/lower_then_upper/upper_before_lower_rate": _mean_selected(
        self._first_upper_before_lower_once.float(), env_ids
      ),
      "Metrics/lower_then_upper/early_upper_rate": _mean_selected(
        self._early_upper_once.float(), env_ids
      ),
      "Metrics/lower_then_upper/timely_upper_rate": _mean_selected(
        self._timely_upper_once.float(), env_ids
      ),
      "Metrics/lower_then_upper/late_upper_rate": _mean_selected(
        self._late_upper_once.float(), env_ids
      ),
      "Metrics/lower_then_upper/upper_delay_mean": (
        self._upper_delay_sum[env_ids] / delay_count
      ).mean(),
    }
    self._lower_contact_time[env_ids] = -1.0
    self._upper_contacted_once[env_ids] = False
    self._lower_contacted_once[env_ids] = False
    self._first_upper_before_lower_once[env_ids] = False
    self._timely_upper_once[env_ids] = False
    self._early_upper_once[env_ids] = False
    self._late_upper_once[env_ids] = False
    self._upper_delay_sum[env_ids] = 0.0
    self._upper_delay_count[env_ids] = 0.0
    return extras

  def __call__(self, env: ManagerBasedRlEnv) -> torch.Tensor:
    if not self._maybe_initialize(env):
      return torch.zeros(env.num_envs, device=env.device)

    sensor: ContactSensor = env.scene[self.sensor_name]
    assert sensor.data.found is not None
    assert self._lower_body_ids is not None
    assert self._upper_body_ids is not None
    assert self._lower_contact_time is not None
    assert self._upper_contacted_once is not None
    assert self._lower_contacted_once is not None
    assert self._first_upper_before_lower_once is not None
    assert self._timely_upper_once is not None
    assert self._early_upper_once is not None
    assert self._late_upper_once is not None
    assert self._upper_delay_sum is not None
    assert self._upper_delay_count is not None

    contact_now = sensor.data.found > 0
    first_contact = sensor.compute_first_contact(dt=env.step_dt)
    upper_first = torch.any(first_contact[:, self._upper_body_ids], dim=-1)
    upper_contact_now = torch.any(contact_now[:, self._upper_body_ids], dim=-1)
    assert sensor.data.force is not None
    lower_force = (
      torch.norm(sensor.data.force[:, self._lower_body_ids], dim=-1).max(dim=-1).values
    )
    lower_contact_valid = torch.any(contact_now[:, self._lower_body_ids], dim=-1) & (
      lower_force >= self.min_lower_contact_force
    )

    current_time = env.sim.data.time
    has_lower_contact = self._lower_contact_time >= 0.0
    delay_since_lower = current_time - self._lower_contact_time

    event_reward = torch.zeros(env.num_envs, device=env.device)
    rate_reward = torch.zeros(env.num_envs, device=env.device)
    first_lower_contact = lower_contact_valid & ~has_lower_contact
    event_reward += self.lower_first_bonus * first_lower_contact.float()
    self._lower_contacted_once |= first_lower_contact

    early_upper = upper_contact_now & (
      ~has_lower_contact | (delay_since_lower < self.min_delay_s)
    )
    early_upper_event = early_upper & ~self._early_upper_once
    event_reward -= self.early_upper_penalty * early_upper_event.float()
    first_upper_before_lower = upper_first & ~has_lower_contact
    self._first_upper_before_lower_once |= first_upper_before_lower
    self._early_upper_once |= early_upper
    if self.early_upper_force_scale > 0.0:
      assert sensor.data.force is not None
      upper_force = (
        torch.norm(sensor.data.force[:, self._upper_body_ids], dim=-1)
        .max(dim=-1)
        .values
      )
      upper_force = torch.nan_to_num(
        upper_force,
        nan=self.max_upper_force,
        posinf=self.max_upper_force,
        neginf=0.0,
      ).clamp_max(self.max_upper_force)
      rate_reward -= self.early_upper_force_scale * upper_force * early_upper.float()

    timely_upper = (
      upper_first
      & has_lower_contact
      & ~self._upper_contacted_once
      & (delay_since_lower >= self.min_delay_s)
      & (delay_since_lower <= self.max_delay_s)
    )
    event_reward += self.timely_upper_bonus * timely_upper.float()
    self._timely_upper_once |= timely_upper
    valid_upper_delay = upper_first & has_lower_contact & ~self._upper_contacted_once
    self._upper_delay_sum += torch.where(
      valid_upper_delay,
      delay_since_lower.clamp_min(0.0),
      torch.zeros_like(delay_since_lower),
    )
    self._upper_delay_count += valid_upper_delay.float()

    late_upper = (
      has_lower_contact
      & ~self._upper_contacted_once
      & (delay_since_lower > self.max_delay_s)
      & ~upper_contact_now
    )
    late_upper_event = late_upper & ~self._late_upper_once
    event_reward -= self.late_upper_penalty * late_upper_event.float()
    self._late_upper_once |= late_upper_event

    self._lower_contact_time = torch.where(
      first_lower_contact, current_time, self._lower_contact_time
    )
    self._upper_contacted_once |= upper_contact_now
    # Event values are exact one-step rewards after RewardManager multiplies by dt;
    # force shaping remains a per-second rate while contact persists.
    return rate_reward + event_reward / max(float(env.step_dt), 1e-6)


class ProtectiveContactReward:
  """Encourage large or first ground contacts to land on protective bodies."""

  def __init__(
    self,
    sensor_name: str,
    protected_body_names: tuple[str, ...],
    force_scale: float = 250.0,
    first_contact_bonus: float = 1.0,
    protected_force_bonus: float = 1.0,
    unprotected_force_penalty: float = 0.25,
  ) -> None:
    self.sensor_name = sensor_name
    self.protected_body_names = protected_body_names
    self.force_scale = force_scale
    self.first_contact_bonus = first_contact_bonus
    self.protected_force_bonus = protected_force_bonus
    self.unprotected_force_penalty = unprotected_force_penalty
    self._body_names: list[str] | None = None
    self._protected_body_ids: list[int] | None = None
    self._metric_sums: dict[str, torch.Tensor] = {}
    self._metric_steps: torch.Tensor | None = None

  def _maybe_initialize(self, env: ManagerBasedRlEnv) -> bool:
    sensor: ContactSensor = env.scene[self.sensor_name]
    assert sensor.data.force is not None
    assert sensor.data.found is not None
    if self._body_names is None:
      self._body_names = _get_sensor_body_names(sensor)
    if self._protected_body_ids is None:
      self._protected_body_ids = [
        i
        for i, name in enumerate(self._body_names)
        if name in self.protected_body_names
      ]
    if not self._protected_body_ids:
      return False
    if self._metric_steps is None or self._metric_steps.shape[0] != env.num_envs:
      self._metric_steps = torch.zeros(env.num_envs, device=env.device)
      self._metric_sums = {}
    return True

  def _accumulate(self, name: str, value: torch.Tensor) -> None:
    if name not in self._metric_sums:
      self._metric_sums[name] = torch.zeros_like(value)
    self._metric_sums[name] += value

  def reset(
    self,
    env_ids: torch.Tensor | slice | None = None,
  ) -> dict[str, torch.Tensor]:
    if self._metric_steps is None:
      return {}
    if env_ids is None:
      env_ids = slice(None)
    denom = self._metric_steps[env_ids].clamp_min(1.0)
    extras = {
      f"Metrics/protective_contact/{name}": (value[env_ids] / denom).mean()
      for name, value in self._metric_sums.items()
    }
    self._metric_steps[env_ids] = 0.0
    for value in self._metric_sums.values():
      value[env_ids] = 0.0
    return extras

  def __call__(self, env: ManagerBasedRlEnv) -> torch.Tensor:
    if not self._maybe_initialize(env):
      return torch.zeros(env.num_envs, device=env.device)
    assert self._protected_body_ids is not None
    assert self._metric_steps is not None

    sensor: ContactSensor = env.scene[self.sensor_name]
    assert sensor.data.force is not None
    assert sensor.data.found is not None

    contact_indicators = (sensor.data.found > 0).float()
    force_norm = torch.norm(
      contact_indicators.unsqueeze(-1) * sensor.data.force, dim=-1
    )
    protected_force = force_norm[:, self._protected_body_ids]
    protected_max = protected_force.max(dim=-1).values

    protected_mask = torch.zeros_like(force_norm, dtype=torch.bool)
    protected_mask[:, self._protected_body_ids] = True
    unprotected_force = torch.where(
      protected_mask,
      torch.zeros_like(force_norm),
      force_norm,
    )
    unprotected_max = unprotected_force.max(dim=-1).values

    first_contact = sensor.compute_first_contact(dt=env.step_dt)
    protected_first = torch.any(first_contact[:, self._protected_body_ids], dim=-1)
    any_first = torch.any(first_contact, dim=-1)
    unprotected_first = any_first & ~protected_first

    force_scale = max(self.force_scale, 1e-6)
    protected_score = torch.log1p(protected_max / force_scale)
    unprotected_score = torch.log1p(unprotected_max / force_scale)
    reward = (
      self.protected_force_bonus * protected_score
      + self.first_contact_bonus * protected_first.float()
      - self.unprotected_force_penalty * unprotected_score
      - self.first_contact_bonus
      * self.unprotected_force_penalty
      * unprotected_first.float()
    )

    total_force = force_norm.sum(dim=-1).clamp_min(1e-6)
    protected_share = protected_force.sum(dim=-1) / total_force
    self._metric_steps += 1.0
    self._accumulate("protected_force_share", protected_share)
    self._accumulate("protected_force_max", protected_max)
    self._accumulate("unprotected_force_max", unprotected_max)
    self._accumulate("protected_first_contact_rate", protected_first.float())
    self._accumulate("unprotected_first_contact_rate", unprotected_first.float())
    return reward


def soft_landing(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  command_name: str | None = None,
  command_threshold: float = 0.05,
) -> torch.Tensor:
  """Penalize high impact forces at landing to encourage soft footfalls."""
  contact_sensor: ContactSensor = env.scene[sensor_name]
  sensor_data = contact_sensor.data
  assert sensor_data.force is not None
  forces = sensor_data.force  # [B, N, 3]
  force_magnitude = torch.norm(forces, dim=-1)  # [B, N]
  first_contact = contact_sensor.compute_first_contact(dt=env.step_dt)  # [B, N]
  landing_impact = force_magnitude * first_contact.float()  # [B, N]
  cost = torch.sum(landing_impact, dim=1)  # [B]
  num_landings = torch.sum(first_contact.float())
  mean_landing_force = torch.sum(landing_impact) / torch.clamp(num_landings, min=1)
  env.extras["log"]["Metrics/landing_force_mean"] = mean_landing_force
  if command_name is not None:
    command = env.command_manager.get_command(command_name)
    if command is not None:
      linear_norm = torch.norm(command[:, :2], dim=1)
      angular_norm = torch.abs(command[:, 2])
      total_command = linear_norm + angular_norm
      active = (total_command > command_threshold).float()
      cost = cost * active
  return cost


class ReduceContactForceWeighted:
  """Reward for reducing contact force based on paper formula.

  Uses a monotonic normalized peak-plus-cumulative contact force penalty.

  Args:
    env: The environment.
    sensor_name: Name of the contact sensor (e.g., "body_contact_force").
    high_weight_bodies: List of body names with high vulnerability (e.g., head, hands).
    shoulder_weight_bodies: List of shoulder body names with dedicated vulnerability weight.
    medium_weight_bodies: List of body names with medium vulnerability.
    high_weight: Sensitivity weight for high vulnerability bodies (default: 10.0).
    shoulder_weight: Sensitivity weight for shoulder bodies (default: 5.0).
    medium_weight: Sensitivity weight for medium vulnerability bodies (default: 1.0).
    low_weight: Sensitivity weight for low vulnerability bodies (default: 0.1).
    sum_weight: Weight on cumulative normalized force in addition to the peak.
    squash_scale: Log-compression scale; set to zero to keep the penalty linear.
    max_penalty: Optional upper bound applied before compression for numerical safety.
    body_force_scales: Optional per-body reference forces. When provided, the reward
      multiplies physical force divided by its reference by the body weight.
    default_force_scale: Reference force for bodies absent from body_force_scales.

  Returns:
    Reward tensor of shape [B] where higher values indicate lower contact forces.
    This is a penalty (negative reward), so higher values mean less penalty.
  """

  def __init__(
    self,
    sensor_name: str,
    high_weight_bodies: tuple[str, ...] = (),
    shoulder_weight_bodies: tuple[str, ...] = (),
    medium_weight_bodies: tuple[str, ...] = (),
    high_weight: float = 10.0,
    shoulder_weight: float = 5.0,
    medium_weight: float = 1.0,
    low_weight: float = 0.1,
    sum_weight: float = 0.25,
    squash_scale: float = 0.02,
    max_penalty: float | None = None,
    body_force_scales: dict[str, float] | None = None,
    default_force_scale: float = 1000.0,
    tracked_body_names: tuple[str, ...] = (),
  ) -> None:
    self.sensor_name = sensor_name
    self.high_weight_bodies = high_weight_bodies
    self.shoulder_weight_bodies = shoulder_weight_bodies
    self.medium_weight_bodies = medium_weight_bodies
    self.high_weight = high_weight
    self.shoulder_weight = shoulder_weight
    self.medium_weight = medium_weight
    self.low_weight = low_weight
    self.sum_weight = sum_weight
    self.squash_scale = squash_scale
    self.max_penalty = max_penalty
    self.body_force_scales = body_force_scales
    self.default_force_scale = default_force_scale
    self.tracked_body_names = tracked_body_names
    self._body_names: list[str] | None = None
    self._force_scales: torch.Tensor | None = None
    self._metric_sums: dict[str, torch.Tensor] = {}
    self._metric_steps: torch.Tensor | None = None

  def _maybe_initialize(self, env: ManagerBasedRlEnv) -> bool:
    sensor: ContactSensor = env.scene[self.sensor_name]
    assert sensor.data.force is not None
    if self._body_names is None:
      self._body_names = _get_sensor_body_names(sensor)
    if not self._body_names:
      return False
    if self.body_force_scales is not None and self._force_scales is None:
      if self.default_force_scale <= 0.0 or any(
        scale <= 0.0 for scale in self.body_force_scales.values()
      ):
        raise ValueError("Contact-force reference scales must be positive")
      self._force_scales = torch.tensor(
        [
          self.body_force_scales.get(name, self.default_force_scale)
          for name in self._body_names
        ],
        device=sensor.data.force.device,
        dtype=sensor.data.force.dtype,
      )
    if self._metric_steps is None or self._metric_steps.shape[0] != env.num_envs:
      self._metric_steps = torch.zeros(env.num_envs, device=env.device)
      self._metric_sums = {}
    return True

  def _accumulate(self, name: str, value: torch.Tensor) -> None:
    if name not in self._metric_sums:
      self._metric_sums[name] = torch.zeros_like(value)
    self._metric_sums[name] += value

  def _group_max(
    self,
    force_norm: torch.Tensor,
    body_names: tuple[str, ...],
  ) -> torch.Tensor:
    assert self._body_names is not None
    indexes = [i for i, name in enumerate(self._body_names) if name in body_names]
    if not indexes:
      return torch.zeros(force_norm.shape[0], device=force_norm.device)
    return force_norm[:, indexes].max(dim=-1).values

  def reset(
    self,
    env_ids: torch.Tensor | slice | None = None,
  ) -> dict[str, torch.Tensor]:
    if self._metric_steps is None:
      return {}
    if env_ids is None:
      env_ids = slice(None)
    denom = self._metric_steps[env_ids].clamp_min(1.0)
    extras = {
      f"Metrics/contact_force/{name}": (value[env_ids] / denom).mean()
      for name, value in self._metric_sums.items()
    }
    self._metric_steps[env_ids] = 0.0
    for value in self._metric_sums.values():
      value[env_ids] = 0.0
    return extras

  def __call__(self, env: ManagerBasedRlEnv) -> torch.Tensor:
    if not self._maybe_initialize(env):
      return torch.zeros(env.num_envs, device=env.device)
    assert self._body_names is not None
    assert self._metric_steps is not None
    sensor: ContactSensor = env.scene[self.sensor_name]
    assert sensor.data.force is not None
    assert sensor.data.found is not None

    forces = sensor.data.force
    contact_indicators = (sensor.data.found > 0).float()
    active_forces = torch.where(
      contact_indicators.unsqueeze(-1).bool(), forces, torch.zeros_like(forces)
    )
    force_norm = torch.norm(active_forces, dim=-1)
    invalid_force = (~torch.isfinite(forces)).any(dim=-1).any(dim=-1) | (
      ~torch.isfinite(force_norm)
    ).any(dim=-1)
    # Only replace invalid norms; finite physical forces are never capped here.
    # This sentinel is above the invalid-physics threshold, whose termination
    # path supplies a separate terminal cost in the AMP runner.
    force_norm = torch.nan_to_num(
      force_norm, nan=1_000_000.0, posinf=1_000_000.0, neginf=1_000_000.0
    )
    weights = _build_body_weight_tensor(
      body_names=self._body_names,
      device=forces.device,
      dtype=forces.dtype,
      high_weight_bodies=self.high_weight_bodies,
      shoulder_weight_bodies=self.shoulder_weight_bodies,
      medium_weight_bodies=self.medium_weight_bodies,
      high_weight=self.high_weight,
      shoulder_weight=self.shoulder_weight,
      medium_weight=self.medium_weight,
      low_weight=self.low_weight,
    )
    weighted_force_norm = force_norm * weights.unsqueeze(0)

    num_active_contacts = contact_indicators.sum(dim=-1, keepdim=True).clamp(min=1.0)
    weighted_average_term = weighted_force_norm.sum(
      dim=-1
    ) / num_active_contacts.squeeze(-1)
    weighted_peak_term = weighted_force_norm.max(dim=-1)[0]

    if self.body_force_scales is not None:
      assert self._force_scales is not None
      reward_force_norm = weighted_force_norm / self._force_scales.unsqueeze(0)
    else:
      reward_force_norm = weighted_force_norm

    average_term = reward_force_norm.sum(dim=-1) / num_active_contacts.squeeze(-1)
    sum_term = reward_force_norm.sum(dim=-1)
    peak_term = reward_force_norm.max(dim=-1)[0]
    # This form is monotonic in every body's force. Dividing by the number of active
    # contacts allowed tiny additional contacts to reduce the old average-based cost.
    penalty = peak_term + self.sum_weight * sum_term

    self._metric_steps += 1.0
    self._accumulate("invalid_force_rate", invalid_force.float())
    high_max = self._group_max(force_norm, self.high_weight_bodies)
    shoulder_max = self._group_max(force_norm, self.shoulder_weight_bodies)
    medium_max = self._group_max(force_norm, self.medium_weight_bodies)
    protected = (
      set(self.high_weight_bodies)
      | set(self.shoulder_weight_bodies)
      | set(self.medium_weight_bodies)
    )
    low_bodies = tuple(name for name in self._body_names if name not in protected)
    self._accumulate("high_max", high_max)
    self._accumulate("shoulder_max", shoulder_max)
    self._accumulate("medium_max", medium_max)
    self._accumulate("low_max", self._group_max(force_norm, low_bodies))
    self._accumulate("weighted_average", weighted_average_term)
    self._accumulate("weighted_peak", weighted_peak_term)
    if self.body_force_scales is not None:
      self._accumulate("normalized_average", average_term)
      self._accumulate("normalized_sum", sum_term)
      self._accumulate("normalized_peak", peak_term)
    self._accumulate("raw_penalty", penalty)
    for body_name in self.tracked_body_names:
      self._accumulate(
        f"{_body_log_name(body_name)}_max",
        self._group_max(force_norm, (body_name,)),
      )

    if self.max_penalty is not None:
      penalty = torch.nan_to_num(
        penalty,
        nan=self.max_penalty,
        posinf=self.max_penalty,
        neginf=0.0,
      ).clamp(min=0.0, max=self.max_penalty)
    if self.squash_scale > 0.0:
      penalty = torch.log1p(self.squash_scale * penalty) / self.squash_scale
    self._accumulate("reward_penalty", penalty)
    return -penalty


class ForbiddenContactForcePenalty:
  """Penalize forbidden bodies as contact forces approach termination thresholds."""

  def __init__(
    self,
    sensor_name: str,
    body_force_thresholds: dict[str, float],
    start_ratio: float = 0.4,
    sharpness: float = 12.0,
    alpha: float = 1.0,
    squash_scale: float = 2.0,
  ) -> None:
    self.sensor_name = sensor_name
    self.body_force_thresholds = body_force_thresholds
    self.start_ratio = start_ratio
    self.sharpness = sharpness
    self.alpha = alpha
    self.squash_scale = squash_scale
    self._body_names: list[str] | None = None
    self._body_indexes: list[int] | None = None
    self._thresholds: torch.Tensor | None = None
    self._metric_sums: dict[str, torch.Tensor] = {}
    self._metric_steps: torch.Tensor | None = None

  def _maybe_initialize(self, env: ManagerBasedRlEnv) -> bool:
    sensor: ContactSensor = env.scene[self.sensor_name]
    assert sensor.data.force is not None
    sensor_body_names = _get_sensor_body_names(sensor)
    if self._body_names is None:
      sensor_body_name_set = set(sensor_body_names)
      self._body_names = [
        name for name in self.body_force_thresholds if name in sensor_body_name_set
      ]
      self._body_indexes = [sensor_body_names.index(name) for name in self._body_names]
    if not self._body_names or self._body_indexes is None:
      return False
    if self._thresholds is None or self._thresholds.device != env.device:
      self._thresholds = torch.tensor(
        [self.body_force_thresholds[name] for name in self._body_names],
        device=env.device,
        dtype=sensor.data.force.dtype,
      ).clamp_min(1.0)
    if self._metric_steps is None or self._metric_steps.shape[0] != env.num_envs:
      self._metric_steps = torch.zeros(env.num_envs, device=env.device)
      self._metric_sums = {}
    return True

  def _accumulate(self, name: str, value: torch.Tensor) -> None:
    if name not in self._metric_sums:
      self._metric_sums[name] = torch.zeros_like(value)
    self._metric_sums[name] += value

  def reset(
    self,
    env_ids: torch.Tensor | slice | None = None,
  ) -> dict[str, torch.Tensor]:
    if self._metric_steps is None:
      return {}
    if env_ids is None:
      env_ids = slice(None)
    denom = self._metric_steps[env_ids].clamp_min(1.0)
    extras = {
      f"Metrics/forbidden_contact_force/{name}": (value[env_ids] / denom).mean()
      for name, value in self._metric_sums.items()
    }
    self._metric_steps[env_ids] = 0.0
    for value in self._metric_sums.values():
      value[env_ids] = 0.0
    return extras

  def __call__(self, env: ManagerBasedRlEnv) -> torch.Tensor:
    if not self._maybe_initialize(env):
      return torch.zeros(env.num_envs, device=env.device)
    assert self._body_names is not None
    assert self._body_indexes is not None
    assert self._thresholds is not None
    assert self._metric_steps is not None
    sensor: ContactSensor = env.scene[self.sensor_name]
    assert sensor.data.force is not None
    assert sensor.data.found is not None

    indexes = torch.tensor(self._body_indexes, device=env.device, dtype=torch.long)
    forces = sensor.data.force[:, indexes]
    contact = (sensor.data.found[:, indexes] > 0).unsqueeze(-1)
    force_norm = torch.norm(
      torch.where(contact, forces, torch.zeros_like(forces)), dim=-1
    )
    force_ratio = force_norm / self._thresholds.unsqueeze(0)
    excess = (
      F.softplus((force_ratio - self.start_ratio) * self.sharpness) / self.sharpness
    )
    baseline = (
      F.softplus(
        torch.as_tensor(
          -self.start_ratio * self.sharpness,
          device=force_ratio.device,
          dtype=force_ratio.dtype,
        )
      )
      / self.sharpness
    )
    excess = (excess - baseline).clamp_min(0.0)
    excess_sq = excess.square()
    average_term = excess_sq.mean(dim=-1)
    peak_term = excess_sq.max(dim=-1).values
    raw_penalty = average_term + self.alpha * peak_term
    penalty = raw_penalty
    if self.squash_scale > 0.0:
      penalty = torch.log1p(self.squash_scale * penalty) / self.squash_scale

    self._metric_steps += 1.0
    self._accumulate("penalty", penalty)
    self._accumulate("raw_penalty", raw_penalty)
    self._accumulate("average_term", average_term)
    self._accumulate("peak_term", peak_term)
    self._accumulate("threshold_ratio_max", force_ratio.max(dim=-1).values)
    for idx, body_name in enumerate(self._body_names):
      self._accumulate(
        f"{_body_log_name(body_name)}_threshold_ratio",
        force_ratio[:, idx],
      )
    return -penalty


def reduce_contact_force_weighted(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  high_weight_bodies: tuple[str, ...] = (),
  shoulder_weight_bodies: tuple[str, ...] = (),
  medium_weight_bodies: tuple[str, ...] = (),
  high_weight: float = 10.0,
  shoulder_weight: float = 5.0,
  medium_weight: float = 1.0,
  low_weight: float = 0.1,
  sum_weight: float = 0.25,
  squash_scale: float = 0.02,
  max_penalty: float | None = None,
  body_force_scales: dict[str, float] | None = None,
  default_force_scale: float = 1000.0,
) -> torch.Tensor:
  reward = ReduceContactForceWeighted(
    sensor_name=sensor_name,
    high_weight_bodies=high_weight_bodies,
    shoulder_weight_bodies=shoulder_weight_bodies,
    medium_weight_bodies=medium_weight_bodies,
    high_weight=high_weight,
    shoulder_weight=shoulder_weight,
    medium_weight=medium_weight,
    low_weight=low_weight,
    sum_weight=sum_weight,
    squash_scale=squash_scale,
    max_penalty=max_penalty,
    body_force_scales=body_force_scales,
    default_force_scale=default_force_scale,
  )
  return reward(env)


def joint_wrench_penalty(
  env: ManagerBasedRlEnv,
  command_name: str,
  scale: float = 1.0,
  threshold: float = 500.0,
  wrench_type: str = "total",
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """关节广义力（joint wrench）惩罚：仅当关节总广义力范数超过阈值时才惩罚。

  使用 EntityData 的 joint_qfrc_*。wrench_type 可选 "total"（默认）、"constraint"、"actuator"。
  对每个 env 取关节广义力向量的 L2 范数，超过 threshold（单位与 qfrc 一致，如 Nm）时对超出部分做平方惩罚。

  Returns:
    负值惩罚，仅在超过阈值时有非零惩罚。
  """
  asset: Entity = env.scene[asset_cfg.name]
  if not asset.data.is_articulated:
    return torch.zeros(env.num_envs, device=asset.data.joint_pos.device)
  data_any = cast(Any, asset.data)
  if wrench_type == "total":
    qfrc = data_any.joint_qfrc_total  # (num_envs, num_joint_dofs)
  elif wrench_type == "constraint":
    qfrc = data_any.joint_qfrc_constraint
  elif wrench_type == "actuator":
    qfrc = data_any.joint_qfrc_actuator
  else:
    raise ValueError(f"joint_wrench_penalty: unknown wrench_type={wrench_type!r}")
  wrench_norm = torch.norm(qfrc, dim=-1)  # (num_envs,)
  excess = torch.clamp(wrench_norm - threshold, min=0.0)
  return -scale * (excess**2)


def motor_overcurrent_penalty(
  env: ManagerBasedRlEnv,
  command_name: str,
  scale: float = 1.0,
  threshold: float = 1.0,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """电机过流惩罚：用 |tau|/tau_max 近似 i/Imax，仅当超过 threshold 时惩罚。

  从 env.sim.mj_model.actuator_forcerange 取每轴 tau_max，对每个 env 取所有电机
  中 max(0, ratio - threshold) 的最大值再做平方惩罚。
  """
  asset: Entity = env.scene[asset_cfg.name]
  if not asset.data.is_actuated:
    return torch.zeros(env.num_envs, device=asset.data.actuator_force.device)
  device = asset.data.actuator_force.device
  tau = asset.data.actuator_force  # (num_envs, nu)
  ctrl_ids = asset.indexing.ctrl_ids
  if isinstance(ctrl_ids, slice):
    ctrl_ids = torch.arange(env.sim.mj_model.nu, device=device, dtype=torch.long)
  else:
    ctrl_ids = ctrl_ids.to(device)
  forcerange = env.sim.mj_model.actuator_forcerange  # (nu, 2)
  tau_max = torch.from_numpy(forcerange[ctrl_ids.cpu().numpy(), 1].copy()).to(
    device=device, dtype=tau.dtype
  )
  tau_max = tau_max.unsqueeze(0).clamp(min=1e-6)  # (1, nu)
  ratio = torch.abs(tau) / tau_max  # (num_envs, nu)
  excess = torch.clamp(ratio - threshold, min=0.0)
  max_excess = excess.max(dim=-1).values  # (num_envs,)
  return -scale * (max_excess**2)


def motor_back_emf_penalty(
  env: ManagerBasedRlEnv,
  command_name: str,
  scale: float = 1.0,
  threshold: float = 0.1,
  p_max: float = 100.0,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """电机反电动势惩罚：当 torque 与 velocity 反向时 -tau*w 为再生功率，-tau*w/Pmax 超过阈值则惩罚。

  仅当 -tau*w > 0（反向）时计算 -tau*w/Pmax，超过 threshold 的部分做平方惩罚。
  对每个 env 先对全部电机求和再与阈值比较，或按轴超过阈值再求和（这里按轴 excess 求和）。
  """
  asset: Entity = env.scene[asset_cfg.name]
  if not asset.data.is_actuated:
    return torch.zeros(env.num_envs, device=asset.data.actuator_force.device)
  joint_ids, _ = asset.find_joints_by_actuator_names((".*",))
  if not joint_ids:
    return torch.zeros(env.num_envs, device=asset.data.actuator_force.device)
  device = asset.data.actuator_force.device
  tau = asset.data.actuator_force  # (num_envs, nu)
  joint_ids_t = torch.tensor(joint_ids, device=device, dtype=torch.long)
  w = asset.data.joint_vel[:, joint_ids_t]  # (num_envs, nu)
  # -tau*w > 0 表示反向（再生），归一化 -tau*w / Pmax
  neg_power = -tau * w  # (num_envs, nu)
  neg_power = torch.clamp(neg_power, min=0.0)  # 只考虑再生
  norm_regen = neg_power / (p_max + 1e-9)  # (num_envs, nu)
  excess = torch.clamp(norm_regen - threshold, min=0.0)
  # 对每个 env 取所有电机 excess 之和（或 max），这里用 sum
  total_excess = excess.sum(dim=-1)  # (num_envs,)
  return -scale * (total_excess**2)


class LagrangianConstraintCost:
  """Constraint costs with online dual ascent (PPO-Lagrangian style), for AMP.

  Constraints (all measured on substep-peak contact forces when the sensor has
  ``peak_force_substeps``):
    - one per contact group (e.g. head / torso / hands): episode violation = any step
      with force >= ``limit``; shaped per-step cost
      c = log1p(relu(F - start_ratio * limit) / ((1 - start_ratio) * limit)),
      i.e. 0 well below the limit, 0.69 at the limit;
    - ``limb``: the ``limb_spread_penalty`` hinge (splits / legs up / arms out);
      episode measure = mean per-step hinge.
  Each constraint g has a multiplier lambda_g >= 0 updated from completed episodes:
    rate_g <- EMA(episode measure);  lambda_g <- clip(lambda_g + lr * (rate_g - budget_g), 0, max)
  The penalty sum_g lambda_g * c_g * step_dt is stored on ``env._lagrangian_penalty`` and
  subtracted by the AMP runner AFTER the task/style reward mixing, so the style-balance
  EMA does not rescale it away. The term itself returns zeros (use weight 1).
  """

  def __init__(
    self,
    sensor_name: str,
    contact_groups: dict[str, tuple[str, ...]],
    contact_limits: dict[str, float],
    budgets: dict[str, float],
    limb_params: dict | None = None,
    start_ratio: float = 0.5,
    init_lambda: float = 1.0,
    lambda_lr: float = 0.5,
    lambda_max: float = 100.0,
    rate_ema: float = 0.99,
    update_every: int = 30,
    per_category: bool = False,
    turn_params: dict | None = None,
  ) -> None:
    self.sensor_name = sensor_name
    # per_category: one multiplier per (constraint, reset scenario) so that rare
    # scenarios (walk-push, slip) cannot be traded off against the common ones under a
    # single global budget; scenario = slip / trip / walkpush / other (see _categories).
    self.per_category = per_category
    self.cats = ["other", "slip", "trip", "walkpush"] if per_category else ["all"]
    self._cat: torch.Tensor | None = None
    self.contact_groups = contact_groups
    self.contact_limits = contact_limits
    self.budgets = budgets
    self.limb_params = limb_params
    self.start_ratio = start_ratio
    self.lambda_lr = lambda_lr
    self.lambda_max = lambda_max
    self.rate_ema = rate_ema
    self.update_every = update_every
    # turn: no large heading change while falling (keeps front falls front falls instead
    # of turning around into a back fall). Heading = horizontal direction of the pelvis
    # lateral (y) axis, which stays horizontal in front/back falls; ignored while the
    # y axis is near vertical (side falls). Episode measure = any step with
    # |heading change| > max_turn; per-step cost = hinge in rad.
    self.turn_params = turn_params
    self.names = (list(contact_groups) + (["limb"] if limb_params is not None else [])
                  + (["turn"] if turn_params is not None else []))
    self._limb_k = len(contact_groups) if limb_params is not None else None
    self._turn_k = len(self.names) - 1 if turn_params is not None else None
    self._head0: torch.Tensor | None = None
    self.lam = torch.full((len(self.names), len(self.cats)), float(init_lambda))
    self.rate = torch.zeros(len(self.names), len(self.cats))
    self.budget_vec = torch.tensor([budgets[n] for n in self.names]).unsqueeze(1)
    self._group_idx: dict[str, list[int]] | None = None
    self._viol: torch.Tensor | None = None  # (N, G) episode violation / cost sum
    self._steps: torch.Tensor | None = None
    self._calls = 0

  def _init(self, env: ManagerBasedRlEnv) -> None:
    sensor: ContactSensor = env.scene[self.sensor_name]
    names = _get_sensor_body_names(sensor)
    self._group_idx = {g: [names.index(b) for b in bodies] for g, bodies in self.contact_groups.items()}
    self._viol = torch.zeros(env.num_envs, len(self.names), device=env.device)
    self._steps = torch.zeros(env.num_envs, device=env.device)
    self._cat = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)

  def _categories(self, env: ManagerBasedRlEnv) -> torch.Tensor:
    n = env.num_envs
    cat = torch.zeros(n, dtype=torch.long, device=env.device)
    if not self.per_category:
      return cat
    slip = getattr(env, "_fall_slip_reset_mask", None)
    trip = getattr(env, "_fall_trip_dir", None)
    dirw = getattr(env, "_fall_last_reset_data_direction_w", None)
    if isinstance(dirw, torch.Tensor) and dirw.shape[0] == n:
      cat = torch.where(torch.linalg.vector_norm(dirw, dim=-1) > 0, 3, cat)
    if isinstance(trip, torch.Tensor) and trip.shape[0] == n:
      cat = torch.where(trip > 0, 2, cat)
    if isinstance(slip, torch.Tensor) and slip.shape[0] == n:
      cat = torch.where(slip, 1, cat)
    return cat

  def __call__(self, env: ManagerBasedRlEnv) -> torch.Tensor:
    if self._group_idx is None or self._viol is None or self._viol.shape[0] != env.num_envs:
      self._init(env)
    assert self._group_idx is not None and self._viol is not None and self._steps is not None
    sensor: ContactSensor = env.scene[self.sensor_name]
    assert sensor.data.force is not None
    fnorm = torch.linalg.vector_norm(sensor.data.force, dim=-1)
    if sensor.data.found is not None:
      fnorm = torch.where(sensor.data.found > 0, fnorm, torch.zeros_like(fnorm))
    costs = []
    for k, g in enumerate(self.contact_groups):
      f = fnorm[:, self._group_idx[g]].amax(dim=-1)
      lim = self.contact_limits[g]
      c = torch.log1p(
        torch.clamp(f - self.start_ratio * lim, min=0.0) / ((1.0 - self.start_ratio) * lim)
      )
      costs.append(c)
      self._viol[:, k] = torch.maximum(self._viol[:, k], (f >= lim).float())
    if self.limb_params is not None:
      c = -limb_spread_penalty(env, **self.limb_params)
      costs.append(c)
      self._viol[:, self._limb_k] += c
    if self.turn_params is not None:
      rob = env.scene["robot"]
      q = rob.data.root_link_quat_w  # wxyz
      w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
      yx, yy, yz = 2 * (x * y - w * z), 1 - 2 * (x * x + z * z), 2 * (y * z + w * x)
      head = torch.atan2(-yx, yy)  # heading of the body x-axis implied by the lateral axis
      valid = yz.abs() < 0.7
      if self._head0 is None or self._head0.shape[0] != env.num_envs:
        self._head0 = head.clone()
      first = self._steps == 0
      self._head0 = torch.where(first, head, self._head0)
      d = torch.remainder(head - self._head0 + math.pi, 2 * math.pi) - math.pi
      mt = float(self.turn_params.get("max_turn", 1.0))
      c = torch.where(valid, torch.clamp(d.abs() - mt, min=0.0), torch.zeros_like(d))
      costs.append(c)
      self._viol[:, self._turn_k] = torch.maximum(self._viol[:, self._turn_k], (c > 0).float())
    self._steps += 1.0
    # Non-finite physics (later terminated as invalid) must not poison the EMA rates.
    cost = torch.nan_to_num(torch.stack(costs, dim=-1), nan=0.0, posinf=0.0, neginf=0.0)
    self._viol.nan_to_num_(nan=0.0, posinf=0.0, neginf=0.0)
    assert self._cat is not None
    self._cat = self._categories(env)
    lam = self.lam.to(env.device)[:, self._cat].T  # (N, G)
    env._lagrangian_penalty = (cost * lam).sum(dim=-1) * env.step_dt  # type: ignore[attr-defined]
    self._calls += 1
    if self._calls % self.update_every == 0:
      self.lam = torch.clamp(self.lam + self.lambda_lr * (self.rate - self.budget_vec), 0.0, self.lambda_max)
    return torch.zeros(env.num_envs, device=env.device)

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> dict[str, torch.Tensor]:
    if self._viol is None or self._steps is None:
      return {}
    if env_ids is None:
      env_ids = slice(None)
    steps = self._steps[env_ids]
    done = steps > 0
    if bool(done.any()):
      v = self._viol[env_ids][done]
      if self.limb_params is not None:
        v = v.clone()
        v[:, self._limb_k] = v[:, self._limb_k] / steps[done]  # mean per-step hinge
      assert self._cat is not None
      cats = self._cat[env_ids][done].cpu()
      v = v.cpu()
      for j in range(len(self.cats)):
        sel = cats == j
        cnt = int(sel.sum())
        if cnt == 0:
          continue
        batch = v[sel].mean(dim=0)
        w = 1.0 - self.rate_ema ** cnt  # EMA weight grows with batch size
        ok = torch.isfinite(batch)
        self.rate[:, j] = torch.nan_to_num(self.rate[:, j], nan=0.0)
        self.rate[ok, j] = (1.0 - w) * self.rate[ok, j] + w * batch[ok]
    self._viol[env_ids] = 0.0
    self._steps[env_ids] = 0.0
    out = {}
    for k, n in enumerate(self.names):
      out[f"Lagrangian/lambda_{n}"] = self.lam[k].max()
      out[f"Lagrangian/rate_{n}"] = self.rate[k].max()
      if self.per_category:
        for j, c in enumerate(self.cats):
          out[f"Lagrangian/lambda_{n}_{c}"] = self.lam[k, j].clone()
          out[f"Lagrangian/rate_{n}_{c}"] = self.rate[k, j].clone()
    return out


class TorsoSettleReward:
  """One-time bonus when the torso first touches the ground SLOWLY after a lower-body pad
  contact (the end of a controlled back fall: hips, then elbows, then lie down).

  Not a reward for hitting with the torso: the torso contact counts only if it happens at
  least ``min_delay_s`` after the first pad contact and the torso speed is below
  ``max_speed``; a fast torso contact gives nothing (the force / impact / forbidden terms
  handle it). No penalty when the torso never touches the ground.
  """

  def __init__(
    self,
    pad_sensor_name: str,
    body_sensor_name: str,
    lower_pad_names: tuple[str, ...],
    torso_body_name: str = "LINK_TORSO_YAW",
    min_delay_s: float = 0.15,
    max_speed: float = 0.5,
    min_lower_contact_force: float = 20.0,
    bonus: float = 1.0,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
  ) -> None:
    self.pad_sensor_name = pad_sensor_name
    self.body_sensor_name = body_sensor_name
    self.lower_pad_names = lower_pad_names
    self.torso_body_name = torso_body_name
    self.min_delay_s = min_delay_s
    self.max_speed = max_speed
    self.min_lower_contact_force = min_lower_contact_force
    self.bonus = bonus
    self.asset_cfg = asset_cfg
    self._lower_ids: list[int] | None = None
    self._torso_sensor_id: int | None = None
    self._torso_body_id: int | None = None
    self._lower_time: torch.Tensor | None = None
    self._done: torch.Tensor | None = None
    self._settled: torch.Tensor | None = None

  def _init(self, env: ManagerBasedRlEnv) -> None:
    pad = env.scene[self.pad_sensor_name]
    body = env.scene[self.body_sensor_name]
    pnames = _get_sensor_body_names(pad)
    bnames = _get_sensor_body_names(body)
    self._lower_ids = [i for i, n in enumerate(pnames) if n in self.lower_pad_names]
    self._torso_sensor_id = bnames.index(self.torso_body_name)
    asset: Entity = env.scene[self.asset_cfg.name]
    self._torso_body_id = asset.find_bodies((self.torso_body_name,), preserve_order=True)[0][0]
    n = env.num_envs
    self._lower_time = torch.full((n,), -1.0, device=env.device)
    self._done = torch.zeros(n, dtype=torch.bool, device=env.device)
    self._settled = torch.zeros(n, dtype=torch.bool, device=env.device)

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> dict[str, torch.Tensor]:
    if self._done is None:
      return {}
    if env_ids is None:
      env_ids = slice(None)
    assert self._lower_time is not None and self._settled is not None
    out = {"Metrics/torso_settle/rate": _mean_selected(self._settled.float(), env_ids)}
    self._lower_time[env_ids] = -1.0
    self._done[env_ids] = False
    self._settled[env_ids] = False
    return out

  def __call__(self, env: ManagerBasedRlEnv) -> torch.Tensor:
    if self._done is None or self._done.shape[0] != env.num_envs:
      self._init(env)
    assert self._lower_ids is not None and self._lower_time is not None
    assert self._done is not None and self._settled is not None
    pad = env.scene[self.pad_sensor_name]
    body = env.scene[self.body_sensor_name]
    assert pad.data.found is not None and pad.data.force is not None
    assert body.data.found is not None
    now = env.sim.data.time
    lower_f = torch.norm(pad.data.force[:, self._lower_ids], dim=-1).max(dim=-1).values
    lower_ok = torch.any(pad.data.found[:, self._lower_ids] > 0, dim=-1) & (
      lower_f >= self.min_lower_contact_force
    )
    first_lower = lower_ok & (self._lower_time < 0.0)
    self._lower_time = torch.where(first_lower, now, self._lower_time)
    torso_first = body.compute_first_contact(dt=env.step_dt)[:, self._torso_sensor_id]
    asset: Entity = env.scene[self.asset_cfg.name]
    speed = torch.norm(asset.data.body_link_lin_vel_w[:, self._torso_body_id], dim=-1)
    ok = (
      torso_first
      & ~self._done
      & (self._lower_time >= 0.0)
      & ((now - self._lower_time) >= self.min_delay_s)
      & (speed < self.max_speed)
    )
    self._done |= torso_first
    self._settled |= ok
    return self.bonus * ok.float() / max(float(env.step_dt), 1e-6)


class EarlyUpperContactPenalty:
  """Penalty (no reward) when torso / hands / shoulders touch the ground BEFORE a lower-body
  pad contact, or within ``min_delay_s`` after it. Restores the early-contact penalty that
  ``LowerBodyThenUpperBodyContactReward`` applied to these links when they were in its
  upper list, without rewarding their later ("timely") contact.
  """

  def __init__(
    self,
    pad_sensor_name: str,
    body_sensor_name: str,
    lower_pad_names: tuple[str, ...],
    early_body_names: tuple[str, ...],
    min_delay_s: float = 0.15,
    min_lower_contact_force: float = 20.0,
    early_penalty: float = 4.0,
    early_force_scale: float = 0.002,
    max_force: float = 1000.0,
  ) -> None:
    self.pad_sensor_name = pad_sensor_name
    self.body_sensor_name = body_sensor_name
    self.lower_pad_names = lower_pad_names
    self.early_body_names = early_body_names
    self.min_delay_s = min_delay_s
    self.min_lower_contact_force = min_lower_contact_force
    self.early_penalty = early_penalty
    self.early_force_scale = early_force_scale
    self.max_force = max_force
    self._lower_ids: list[int] | None = None
    self._early_ids: list[int] | None = None
    self._lower_time: torch.Tensor | None = None
    self._penalized: torch.Tensor | None = None

  def _init(self, env: ManagerBasedRlEnv) -> None:
    pnames = _get_sensor_body_names(env.scene[self.pad_sensor_name])
    bnames = _get_sensor_body_names(env.scene[self.body_sensor_name])
    self._lower_ids = [i for i, n in enumerate(pnames) if n in self.lower_pad_names]
    self._early_ids = [i for i, n in enumerate(bnames) if n in self.early_body_names]
    n = env.num_envs
    self._lower_time = torch.full((n,), -1.0, device=env.device)
    self._penalized = torch.zeros(n, dtype=torch.bool, device=env.device)

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> dict[str, torch.Tensor]:
    if self._penalized is None:
      return {}
    if env_ids is None:
      env_ids = slice(None)
    assert self._lower_time is not None
    out = {"Metrics/early_upper/rate": _mean_selected(self._penalized.float(), env_ids)}
    self._lower_time[env_ids] = -1.0
    self._penalized[env_ids] = False
    return out

  def __call__(self, env: ManagerBasedRlEnv) -> torch.Tensor:
    if self._penalized is None or self._penalized.shape[0] != env.num_envs:
      self._init(env)
    assert self._lower_ids is not None and self._early_ids is not None
    assert self._lower_time is not None and self._penalized is not None
    pad = env.scene[self.pad_sensor_name]
    body = env.scene[self.body_sensor_name]
    assert pad.data.found is not None and pad.data.force is not None
    assert body.data.found is not None and body.data.force is not None
    now = env.sim.data.time
    lower_f = torch.norm(pad.data.force[:, self._lower_ids], dim=-1).max(dim=-1).values
    lower_ok = torch.any(pad.data.found[:, self._lower_ids] > 0, dim=-1) & (
      lower_f >= self.min_lower_contact_force
    )
    self._lower_time = torch.where(lower_ok & (self._lower_time < 0.0), now, self._lower_time)
    has_lower = self._lower_time >= 0.0
    early_now = torch.any(body.data.found[:, self._early_ids] > 0, dim=-1) & (
      ~has_lower | ((now - self._lower_time) < self.min_delay_s)
    )
    event = early_now & ~self._penalized
    self._penalized |= early_now
    f = torch.norm(body.data.force[:, self._early_ids], dim=-1).max(dim=-1).values
    f = torch.nan_to_num(f, nan=self.max_force, posinf=self.max_force, neginf=0.0).clamp_max(self.max_force)
    rate = -self.early_force_scale * f * early_now.float()
    return rate - self.early_penalty * event.float() / max(float(env.step_dt), 1e-6)
