from __future__ import annotations

import csv
from typing import TYPE_CHECKING, Sequence

import numpy as np
import torch

from mjlab.entity import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.tasks.fall.mdp.adaptive_sampling import FallAdaptiveResetSampler
from mjlab.utils.lab_api.math import (
  quat_apply,
  quat_apply_inverse,
  quat_from_euler_xyz,
  quat_mul,
  sample_uniform,
)

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")
_MOTION_RESET_CACHE: dict[
  tuple[str, int, str, int, float | None, float | None], dict[str, torch.Tensor]
] = {}
_MOTION_RESET_POOL_CACHE: dict[
  tuple[tuple[str, ...], int, str, int, float | None, float | None],
  dict[str, torch.Tensor],
] = {}
_STABLE_STATE_CACHE: dict[tuple, dict[str, torch.Tensor]] = {}
_STABLE_STATE_POOL_CACHE: dict[tuple, dict[str, torch.Tensor]] = {}
_LAST_RESET_DATA_MASK_ATTR = "_fall_last_reset_data_mask"
_LAST_RESET_DATA_DIRECTION_ATTR = "_fall_last_reset_data_direction_w"
_FORCE_PULSE_STEPS_LEFT_ATTR = "_fall_force_pulse_steps_left"
_FORCE_PULSE_COOLDOWN_STEPS_LEFT_ATTR = "_fall_force_pulse_cooldown_steps_left"
_FORCE_PULSE_PENDING_ATTR = "_fall_force_pulse_pending"
_DATA_RESET_OBS_PENDING_ATTR = "_fall_data_reset_obs_pending"
_DATA_RESET_POOL_ROW_ATTR = "_fall_data_reset_pool_row"
_DATA_RESET_MOTION_POOL_ATTR = "_fall_data_reset_motion_pool"
_ADAPTIVE_SAMPLER_ATTR = "_fall_adaptive_reset_sampler"
_PRE_SWITCH_HISTORY_SUFFIXES = ("m4", "m3", "m2", "m1")
_INV_SQRT_2 = 2.0**-0.5
_DIRECTION_VECTORS_W = {
  "forward": (1.0, 0.0, 0.0),
  "forward_left": (_INV_SQRT_2, _INV_SQRT_2, 0.0),
  "left": (0.0, 1.0, 0.0),
  "backward_left": (-_INV_SQRT_2, _INV_SQRT_2, 0.0),
  "backward": (-1.0, 0.0, 0.0),
  "backward_right": (-_INV_SQRT_2, -_INV_SQRT_2, 0.0),
  "right": (0.0, -1.0, 0.0),
  "forward_right": (_INV_SQRT_2, -_INV_SQRT_2, 0.0),
}


def _get_adaptive_sampler(
  env: ManagerBasedRlEnv,
  capacity: int,
  replay_probability: float,
  min_failures: int,
  neighbor_scale: float,
  uniform_ratio: float,
  priority_alpha: float,
) -> FallAdaptiveResetSampler:
  sampler = getattr(env, _ADAPTIVE_SAMPLER_ATTR, None)
  if not isinstance(sampler, FallAdaptiveResetSampler):
    sampler = FallAdaptiveResetSampler(
      env=env,
      capacity=capacity,
      replay_probability=replay_probability,
      min_failures=min_failures,
      neighbor_scale=neighbor_scale,
      uniform_ratio=uniform_ratio,
      priority_alpha=priority_alpha,
    )
    setattr(env, _ADAPTIVE_SAMPLER_ATTR, sampler)
  else:
    sampler.replay_probability = min(max(float(replay_probability), 0.0), 1.0)
    sampler.min_failures = max(int(min_failures), 1)
    sampler.neighbor_scale = max(float(neighbor_scale), 0.0)
    sampler.uniform_ratio = min(max(float(uniform_ratio), 0.0), 1.0)
    sampler.priority_alpha = min(max(float(priority_alpha), 0.0), 1.0)
  return sampler


def _adaptive_failure_mask(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor,
  term_names: Sequence[str],
) -> torch.Tensor:
  failed = torch.zeros(len(env_ids), dtype=torch.bool, device=env.device)
  active_terms = set(env.termination_manager.active_terms)
  for term_name in term_names:
    if term_name in active_terms:
      failed |= env.termination_manager.get_term(term_name)[env_ids]
  return failed


def _normalize_quat(quat: torch.Tensor) -> torch.Tensor:
  norm = torch.linalg.vector_norm(quat, dim=-1, keepdim=True).clamp_min(1e-6)
  return quat / norm


def _csv_body_idx(asset_body_idx: int) -> int:
  """CSV body ids follow MuJoCo nbody and include world at index 0."""
  return asset_body_idx + 1


def _has_pre_switch_history_columns(fieldnames: Sequence[str]) -> bool:
  return "pre_m4_joint_pos_0" in fieldnames


def _load_direction_vectors_w(
  rows: list[dict[str, str]], fieldnames: Sequence[str], device: str
) -> torch.Tensor:
  """Convert CSV fall directions to unit vectors in the world XY frame."""
  if "direction" not in fieldnames:
    return torch.zeros((len(rows), 3), dtype=torch.float32, device=device)

  vectors = []
  unknown_directions = set()
  for row in rows:
    direction = row.get("direction", "").strip().lower()
    vector = _DIRECTION_VECTORS_W.get(direction)
    if vector is None:
      unknown_directions.add(direction or "<empty>")
      vector = (0.0, 0.0, 0.0)
    vectors.append(vector)
  if unknown_directions:
    unknown = ", ".join(sorted(unknown_directions))
    raise ValueError(f"Reset motion CSV has unsupported directions: {unknown}")
  return torch.tensor(vectors, dtype=torch.float32, device=device)


def _pre_switch_joint_cols(prefix: str, num_joints: int, kind: str) -> list[str]:
  return [f"pre_{prefix}_joint_{kind}_{joint_idx}" for joint_idx in range(num_joints)]


def _pre_switch_base_quat_cols(prefix: str) -> list[str]:
  return [f"pre_{prefix}_base_quat_{axis}" for axis in ("w", "x", "y", "z")]


def _pre_switch_base_pos_cols(prefix: str) -> list[str]:
  return [f"pre_{prefix}_base_pos_w_{axis}" for axis in ("x", "y", "z")]


def _pre_switch_base_lin_vel_cols(prefix: str) -> list[str]:
  return [f"pre_{prefix}_base_lin_vel_w_{axis}" for axis in ("x", "y", "z")]


def _pre_switch_base_ang_vel_cols(prefix: str) -> list[str]:
  return [f"pre_{prefix}_base_ang_vel_w_{axis}" for axis in ("x", "y", "z")]


def _load_pre_switch_history_tensors(
  rows: list[dict[str, str]],
  fieldnames: Sequence[str],
  num_joints: int,
  device: str,
) -> dict[str, torch.Tensor] | None:
  """Load pre-switch observation history (4 frames: m4..m1) when CSV provides it."""
  if not _has_pre_switch_history_columns(fieldnames):
    return None

  num_rows = len(rows)
  num_frames = len(_PRE_SWITCH_HISTORY_SUFFIXES)
  joint_pos = torch.zeros(
    (num_rows, num_frames, num_joints), dtype=torch.float32, device=device
  )
  joint_vel = torch.zeros_like(joint_pos)
  base_pos_w = torch.zeros(
    (num_rows, num_frames, 3), dtype=torch.float32, device=device
  )
  base_quat = torch.zeros((num_rows, num_frames, 4), dtype=torch.float32, device=device)
  base_lin_vel_w = torch.zeros_like(base_pos_w)
  base_ang_vel_w = torch.zeros(
    (num_rows, num_frames, 3), dtype=torch.float32, device=device
  )

  for frame_idx, prefix in enumerate(_PRE_SWITCH_HISTORY_SUFFIXES):
    joint_pos_cols = _pre_switch_joint_cols(prefix, num_joints, "pos")
    joint_vel_cols = _pre_switch_joint_cols(prefix, num_joints, "vel")
    pos_cols = _pre_switch_base_pos_cols(prefix)
    quat_cols = _pre_switch_base_quat_cols(prefix)
    lin_cols = _pre_switch_base_lin_vel_cols(prefix)
    ang_cols = _pre_switch_base_ang_vel_cols(prefix)
    missing = [
      col
      for col in (
        joint_pos_cols + joint_vel_cols + pos_cols + quat_cols + lin_cols + ang_cols
      )
      if col not in fieldnames
    ]
    if missing:
      raise ValueError(
        "Reset motion CSV has pre-switch history marker but is missing columns: "
        f"{', '.join(missing[:8])}" + ("..." if len(missing) > 8 else "")
      )
    joint_pos[:, frame_idx] = torch.tensor(
      [[float(row[col]) for col in joint_pos_cols] for row in rows],
      dtype=torch.float32,
      device=device,
    )
    joint_vel[:, frame_idx] = torch.tensor(
      [[float(row[col]) for col in joint_vel_cols] for row in rows],
      dtype=torch.float32,
      device=device,
    )
    base_pos_w[:, frame_idx] = torch.tensor(
      [[float(row[col]) for col in pos_cols] for row in rows],
      dtype=torch.float32,
      device=device,
    )
    base_quat[:, frame_idx] = torch.tensor(
      [[float(row[col]) for col in quat_cols] for row in rows],
      dtype=torch.float32,
      device=device,
    )
    base_lin_vel_w[:, frame_idx] = torch.tensor(
      [[float(row[col]) for col in lin_cols] for row in rows],
      dtype=torch.float32,
      device=device,
    )
    base_ang_vel_w[:, frame_idx] = torch.tensor(
      [[float(row[col]) for col in ang_cols] for row in rows],
      dtype=torch.float32,
      device=device,
    )

  base_quat = _normalize_quat(base_quat.reshape(-1, 4)).reshape(num_rows, num_frames, 4)
  return {
    "pre_joint_pos": joint_pos,
    "pre_joint_vel": joint_vel,
    "pre_base_pos_w": base_pos_w,
    "pre_base_quat": base_quat,
    "pre_base_lin_vel_w": base_lin_vel_w,
    "pre_base_ang_vel_w": base_ang_vel_w,
    "has_pre_history": torch.ones(num_rows, dtype=torch.bool, device=device),
  }


def _root_state_is_placeholder(root_state: torch.Tensor) -> bool:
  if root_state.numel() == 0:
    return True
  identity_quat = torch.tensor([1.0, 0.0, 0.0, 0.0], device=root_state.device)
  pos_is_zero = torch.max(torch.abs(root_state[:, 0:3])).item() < 1e-6
  quat_is_identity = (
    torch.max(torch.abs(root_state[:, 3:7] - identity_quat.unsqueeze(0))).item() < 1e-6
  )
  vel_is_zero = torch.max(torch.abs(root_state[:, 7:13])).item() < 1e-6
  return pos_is_zero and quat_is_identity and vel_is_zero


def _load_motion_reset_csv(
  path: str,
  root_body_idx: int,
  device: str,
  expected_num_joints: int,
  min_root_height: float | None = None,
  max_abs_joint_velocity: float | None = None,
) -> dict[str, torch.Tensor]:
  with open(path, newline="", encoding="utf-8") as csv_file:
    reader = csv.DictReader(csv_file)
    fieldnames = reader.fieldnames or []
    rows = list(reader)

  if not rows:
    raise ValueError(f"Reset motion '{path}' is empty.")

  csv_root_body_idx = _csv_body_idx(root_body_idx)
  joint_pos_cols = [
    f"joint_pos_{joint_idx}" for joint_idx in range(expected_num_joints)
  ]
  joint_vel_cols = [
    f"joint_vel_{joint_idx}" for joint_idx in range(expected_num_joints)
  ]
  root_pos_cols = [f"body_pos_w_{csv_root_body_idx}_{axis}" for axis in ("x", "y", "z")]
  root_quat_cols = [
    f"body_quat_w_{csv_root_body_idx}_{axis}" for axis in ("w", "x", "y", "z")
  ]
  root_lin_vel_cols = [
    f"body_lin_vel_w_{csv_root_body_idx}_{axis}" for axis in ("x", "y", "z")
  ]
  root_ang_vel_cols = [
    f"body_ang_vel_w_{csv_root_body_idx}_{axis}" for axis in ("x", "y", "z")
  ]

  required_cols = joint_pos_cols + joint_vel_cols + root_pos_cols + root_quat_cols
  missing_required = [col for col in required_cols if col not in fieldnames]
  if missing_required:
    raise ValueError(
      f"Reset motion '{path}' is missing required csv columns: "
      f"{', '.join(missing_required[:8])}"
      + ("..." if len(missing_required) > 8 else "")
    )

  has_root_lin_vel = all(col in fieldnames for col in root_lin_vel_cols)
  has_root_ang_vel = all(col in fieldnames for col in root_ang_vel_cols)
  if has_root_lin_vel != has_root_ang_vel:
    raise ValueError(
      f"Reset motion '{path}' must contain both root linear/angular velocity "
      "columns or neither of them."
    )

  joint_pos = torch.tensor(
    [[float(row[col]) for col in joint_pos_cols] for row in rows],
    dtype=torch.float32,
    device=device,
  )
  joint_vel = torch.tensor(
    [[float(row[col]) for col in joint_vel_cols] for row in rows],
    dtype=torch.float32,
    device=device,
  )
  root_pos = torch.tensor(
    [[float(row[col]) for col in root_pos_cols] for row in rows],
    dtype=torch.float32,
    device=device,
  )
  root_quat = torch.tensor(
    [[float(row[col]) for col in root_quat_cols] for row in rows],
    dtype=torch.float32,
    device=device,
  )
  if has_root_lin_vel:
    root_lin_vel = torch.tensor(
      [[float(row[col]) for col in root_lin_vel_cols] for row in rows],
      dtype=torch.float32,
      device=device,
    )
    root_ang_vel = torch.tensor(
      [[float(row[col]) for col in root_ang_vel_cols] for row in rows],
      dtype=torch.float32,
      device=device,
    )
  else:
    root_lin_vel = torch.zeros_like(root_pos)
    root_ang_vel = torch.zeros_like(root_pos)

  num_rows = len(rows)
  num_frames = len(_PRE_SWITCH_HISTORY_SUFFIXES)
  pre_joint_pos = torch.zeros(
    (num_rows, num_frames, expected_num_joints),
    dtype=torch.float32,
    device=device,
  )
  dataset: dict[str, torch.Tensor] = {
    "root_state": torch.cat(
      [root_pos, root_quat, root_lin_vel, root_ang_vel],
      dim=-1,
    ),
    "joint_pos": joint_pos,
    "joint_vel": joint_vel,
    "push_direction_w": _load_direction_vectors_w(rows, fieldnames, device),
    "has_pre_history": torch.zeros(num_rows, dtype=torch.bool, device=device),
    "pre_joint_pos": pre_joint_pos,
    "pre_joint_vel": torch.zeros_like(pre_joint_pos),
    "pre_base_pos_w": torch.zeros(
      (num_rows, num_frames, 3), dtype=torch.float32, device=device
    ),
    "pre_base_quat": torch.zeros(
      (num_rows, num_frames, 4), dtype=torch.float32, device=device
    ),
    "pre_base_lin_vel_w": torch.zeros(
      (num_rows, num_frames, 3), dtype=torch.float32, device=device
    ),
    "pre_base_ang_vel_w": torch.zeros(
      (num_rows, num_frames, 3), dtype=torch.float32, device=device
    ),
  }
  pre_history = _load_pre_switch_history_tensors(
    rows=rows,
    fieldnames=fieldnames,
    num_joints=expected_num_joints,
    device=device,
  )
  if pre_history is not None:
    dataset.update(pre_history)
  # ros2 push still acting when AMP took over (walk-push data): seconds left of the
  # push at the switch, along ``direction`` (0 = none / column missing).
  dataset["push_residual_s"] = torch.tensor(
    [float(row.get("push_residual_s") or 0.0) for row in rows],
    dtype=torch.float32,
    device=device,
  )
  # ros2 push towards the robot's front (forward / forward_left / forward_right).
  dataset["push_fwd"] = torch.tensor(
    [str(row.get("direction") or "").startswith("forward") for row in rows],
    dtype=torch.bool,
    device=device,
  )
  # Trip step direction from the ros2 scenario name (0 = none).
  dataset["trip_dir"] = torch.tensor(
    [_trip_dir_from_scenario(row.get("scenario", "")) for row in rows],
    dtype=torch.long,
    device=device,
  )

  valid_rows = torch.isfinite(dataset["root_state"]).all(dim=-1)
  valid_rows &= torch.isfinite(dataset["joint_pos"]).all(dim=-1)
  valid_rows &= torch.isfinite(dataset["joint_vel"]).all(dim=-1)
  if min_root_height is not None and not _root_state_is_placeholder(
    dataset["root_state"]
  ):
    valid_rows &= dataset["root_state"][:, 2] >= float(min_root_height)
  if max_abs_joint_velocity is not None:
    valid_rows &= dataset["joint_vel"].abs().amax(dim=-1) <= float(
      max_abs_joint_velocity
    )

  num_filtered = int((~valid_rows).sum().item())
  if num_filtered:
    num_total = int(valid_rows.numel())
    if not valid_rows.any().item():
      raise ValueError(
        f"Reset motion '{path}' has no rows remaining after safety filtering."
      )
    print(
      f"[INFO] Filtered {num_filtered}/{num_total} unsafe reset rows from '{path}'."
    )
    dataset = {name: values[valid_rows] for name, values in dataset.items()}
  return dataset


def _load_motion_reset_file(
  path: str,
  root_body_idx: int,
  device: str,
  expected_num_joints: int,
  min_root_height: float | None = None,
  max_abs_joint_velocity: float | None = None,
) -> dict[str, torch.Tensor]:
  cache_key = (
    path,
    root_body_idx,
    device,
    expected_num_joints,
    min_root_height,
    max_abs_joint_velocity,
  )
  cached = _MOTION_RESET_CACHE.get(cache_key)
  if cached is not None:
    return cached

  cached = _load_motion_reset_csv(
    path=path,
    root_body_idx=root_body_idx,
    device=device,
    expected_num_joints=expected_num_joints,
    min_root_height=min_root_height,
    max_abs_joint_velocity=max_abs_joint_velocity,
  )
  _MOTION_RESET_CACHE[cache_key] = cached
  return cached


def _get_motion_reset_pool(
  motion_files: Sequence[str],
  root_body_idx: int,
  device: str,
  expected_num_joints: int,
  min_root_height: float | None = None,
  max_abs_joint_velocity: float | None = None,
) -> dict[str, torch.Tensor]:
  cache_key = (
    tuple(motion_files),
    root_body_idx,
    device,
    expected_num_joints,
    min_root_height,
    max_abs_joint_velocity,
  )
  cached = _MOTION_RESET_POOL_CACHE.get(cache_key)
  if cached is not None:
    return cached

  datasets = [
    _load_motion_reset_file(
      path=path,
      root_body_idx=root_body_idx,
      device=device,
      expected_num_joints=expected_num_joints,
      min_root_height=min_root_height,
      max_abs_joint_velocity=max_abs_joint_velocity,
    )
    for path in motion_files
  ]
  if not datasets:
    raise ValueError("data reset requested but no motion files were configured.")

  # Categories come from the file name: "*slip*" = low-friction slip takeover states,
  # "*trip*" = trip-over-step states (step pose from the per-row scenario),
  # "*walkpush*" = walking-push takeover states.
  def _flag(key: str) -> torch.Tensor:
    return torch.cat([
      torch.full(
        (motion["root_state"].shape[0],),
        key in path.rsplit("/", 1)[-1].lower(),
        dtype=torch.bool,
        device=device,
      )
      for path, motion in zip(motion_files, datasets, strict=True)
    ])

  trip_dir = torch.cat([motion["trip_dir"] for motion in datasets], dim=0)
  trip_dir = torch.where(_flag("trip"), trip_dir, torch.zeros_like(trip_dir))
  cached = {
    "is_slip": _flag("slip"),
    "trip_dir": trip_dir,
    "category": {
      "slip": _flag("slip"),
      "trip": trip_dir > 0,
      # ros2 S4 trip walking backward (vx=-1): the hardest trip direction.
      "trip_back": trip_dir == 2,
      "walkpush": _flag("walkpush"),
      # walk-push from the front: ros2 S2 failures are ~all forward_right/left.
      "walkpush_fwd": _flag("walkpush")
      & torch.cat([motion["push_fwd"] for motion in datasets], dim=0),
    },
    "root_state": torch.cat([motion["root_state"] for motion in datasets], dim=0),
    "joint_pos": torch.cat([motion["joint_pos"] for motion in datasets], dim=0),
    "joint_vel": torch.cat([motion["joint_vel"] for motion in datasets], dim=0),
    "push_direction_w": torch.cat(
      [motion["push_direction_w"] for motion in datasets], dim=0
    ),
    "push_residual_s": torch.cat(
      [motion["push_residual_s"] for motion in datasets], dim=0
    ),
    "has_pre_history": torch.cat(
      [motion["has_pre_history"] for motion in datasets], dim=0
    ),
    "pre_joint_pos": torch.cat([motion["pre_joint_pos"] for motion in datasets], dim=0),
    "pre_joint_vel": torch.cat([motion["pre_joint_vel"] for motion in datasets], dim=0),
    "pre_base_pos_w": torch.cat(
      [motion["pre_base_pos_w"] for motion in datasets], dim=0
    ),
    "pre_base_quat": torch.cat([motion["pre_base_quat"] for motion in datasets], dim=0),
    "pre_base_lin_vel_w": torch.cat(
      [motion["pre_base_lin_vel_w"] for motion in datasets], dim=0
    ),
    "pre_base_ang_vel_w": torch.cat(
      [motion["pre_base_ang_vel_w"] for motion in datasets], dim=0
    ),
  }
  _MOTION_RESET_POOL_CACHE[cache_key] = cached
  return cached


def _default_states(
  env: ManagerBasedRlEnv,
  asset: Entity,
  env_ids: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
  default_root_state = asset.data.default_root_state
  default_joint_pos = asset.data.default_joint_pos
  default_joint_vel = asset.data.default_joint_vel
  assert default_root_state is not None
  assert default_joint_pos is not None
  assert default_joint_vel is not None

  root_state = default_root_state[env_ids].clone()
  root_state[:, 0:3] += env.scene.env_origins[env_ids]
  joint_pos = default_joint_pos[env_ids].clone()
  joint_vel = default_joint_vel[env_ids].clone()
  return root_state, joint_pos, joint_vel


def _load_stable_state_file(
  path: str,
  expected_num_joints: int,
  device: str,
  min_root_height: float | None = None,
  max_root_linear_speed: float | None = None,
  max_root_angular_speed: float | None = None,
  max_abs_joint_velocity: float | None = None,
  joint_pos_limits: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
  """Load complete trajectory states used by the normal reset distribution.

  The preferred layout is ``time + root_state(13) + joint_pos + joint_vel``.
  Legacy MuJoCo qpos-only files, with or without time, remain supported and
  receive zero root/joint velocity.
  """
  limits_key: tuple[float, ...] | None = None
  if joint_pos_limits is not None:
    limits_key = tuple(
      float(value) for value in joint_pos_limits.detach().cpu().reshape(-1).tolist()
    )
  cache_key = (
    path,
    expected_num_joints,
    device,
    min_root_height,
    max_root_linear_speed,
    max_root_angular_speed,
    max_abs_joint_velocity,
    limits_key,
  )
  cached = _STABLE_STATE_CACHE.get(cache_key)
  if cached is not None:
    return cached

  try:
    array = np.load(path, allow_pickle=False)
  except Exception as exc:
    raise ValueError(
      f"Could not load stable reset states from '{path}': {exc}"
    ) from exc
  if array.ndim != 2:
    raise ValueError(
      f"Stable reset file '{path}' must be a 2-D array, got shape {array.shape}."
    )

  qpos_dim = 7 + expected_num_joints
  complete_state_dim = 13 + 2 * expected_num_joints
  num_columns = array.shape[1]
  if num_columns in (complete_state_dim, complete_state_dim + 1):
    state_array = array[:, 1:] if num_columns == complete_state_dim + 1 else array
    root_state_array = state_array[:, :13]
    joint_pos_array = state_array[:, 13 : 13 + expected_num_joints]
    joint_vel_array = state_array[:, 13 + expected_num_joints :]
  elif num_columns in (qpos_dim, qpos_dim + 1):
    qpos_array = array[:, 1:] if num_columns == qpos_dim + 1 else array
    root_state_array = np.zeros((len(array), 13), dtype=array.dtype)
    root_state_array[:, :7] = qpos_array[:, :7]
    joint_pos_array = qpos_array[:, 7:]
    joint_vel_array = np.zeros_like(joint_pos_array)
  else:
    raise ValueError(
      f"Stable reset file '{path}' has {num_columns} columns; expected "
      f"{qpos_dim}/{qpos_dim + 1} legacy qpos columns or "
      f"{complete_state_dim}/{complete_state_dim + 1} complete-state columns."
    )

  root_state = torch.as_tensor(
    np.asarray(root_state_array, dtype=np.float32),
    device=device,
    dtype=torch.float32,
  )
  joint_pos = torch.as_tensor(
    np.asarray(joint_pos_array, dtype=np.float32),
    device=device,
    dtype=torch.float32,
  )
  joint_vel = torch.as_tensor(
    np.asarray(joint_vel_array, dtype=np.float32),
    device=device,
    dtype=torch.float32,
  )
  quat_norm = torch.linalg.vector_norm(root_state[:, 3:7], dim=-1)
  valid_rows = torch.isfinite(root_state).all(dim=-1)
  valid_rows &= torch.isfinite(joint_pos).all(dim=-1)
  valid_rows &= torch.isfinite(joint_vel).all(dim=-1)
  valid_rows &= quat_norm > 1e-6
  if min_root_height is not None:
    valid_rows &= root_state[:, 2] >= float(min_root_height)
  if max_root_linear_speed is not None:
    valid_rows &= torch.linalg.vector_norm(root_state[:, 7:10], dim=-1) <= float(
      max_root_linear_speed
    )
  if max_root_angular_speed is not None:
    valid_rows &= torch.linalg.vector_norm(root_state[:, 10:13], dim=-1) <= float(
      max_root_angular_speed
    )
  if max_abs_joint_velocity is not None:
    valid_rows &= joint_vel.abs().amax(dim=-1) <= float(max_abs_joint_velocity)
  if joint_pos_limits is not None:
    limits = joint_pos_limits.to(device=device, dtype=torch.float32)
    if limits.shape != (expected_num_joints, 2):
      raise ValueError(
        f"Expected joint limits with shape ({expected_num_joints}, 2), got "
        f"{tuple(limits.shape)}."
      )
    valid_rows &= (joint_pos >= limits[:, 0]).all(dim=-1)
    valid_rows &= (joint_pos <= limits[:, 1]).all(dim=-1)
  if not valid_rows.any().item():
    raise ValueError(
      f"Stable reset file '{path}' has no rows remaining after safety filtering."
    )
  filtered_count = int((~valid_rows).sum().item())
  if filtered_count:
    print(
      f"[INFO] Filtered {filtered_count}/{len(root_state)} invalid stable reset rows "
      f"from '{path}'."
    )
    root_state = root_state[valid_rows]
    joint_pos = joint_pos[valid_rows]
    joint_vel = joint_vel[valid_rows]
  root_state[:, 3:7] = _normalize_quat(root_state[:, 3:7])
  state = {
    "root_state": root_state,
    "joint_pos": joint_pos,
    "joint_vel": joint_vel,
  }
  _STABLE_STATE_CACHE[cache_key] = state
  return state


def _apply_world_pose_offset(
  root_state: torch.Tensor, pose_offset: torch.Tensor
) -> None:
  """Apply a world-frame pose offset and rotate world-frame velocities with it."""
  root_state[:, 0:3] += pose_offset[:, 0:3]
  rotation = quat_from_euler_xyz(
    pose_offset[:, 3], pose_offset[:, 4], pose_offset[:, 5]
  )
  root_state[:, 3:7] = _normalize_quat(quat_mul(rotation, root_state[:, 3:7]))
  root_state[:, 7:10] = quat_apply(rotation, root_state[:, 7:10])
  root_state[:, 10:13] = quat_apply(rotation, root_state[:, 10:13])


def _sample_centered_range_jitter(
  ranges: torch.Tensor,
  size: tuple[int, ...],
  device: str,
) -> torch.Tensor:
  """Sample zero-centered jitter using half of each configured range width."""
  half_width = 0.5 * (ranges[:, 1] - ranges[:, 0]).abs()
  return sample_uniform(-half_width, half_width, size=size, device=device)


def _sample_stable_states(
  env: ManagerBasedRlEnv,
  asset: Entity,
  env_ids: torch.Tensor,
  stable_state_files: Sequence[str],
  stable_pose_range: dict[str, tuple[float, float]] | None,
  stable_joint_position_std: float,
  stable_min_root_height: float | None,
  stable_max_root_linear_speed: float | None = None,
  stable_max_root_angular_speed: float | None = None,
  stable_max_abs_joint_velocity: float | None = None,
  stable_standing_probability: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
  if not 0.0 <= stable_standing_probability <= 1.0:
    raise ValueError("stable_standing_probability must be between 0 and 1.")
  root_state, joint_pos, joint_vel = _default_states(env, asset, env_ids)

  if stable_state_files:
    pool_key = (
      tuple(stable_state_files),
      asset.num_joints,
      env.device,
      stable_min_root_height,
      stable_max_root_linear_speed,
      stable_max_root_angular_speed,
      stable_max_abs_joint_velocity,
    )
    stable_pool = _STABLE_STATE_POOL_CACHE.get(pool_key)
    if stable_pool is None:
      default_joint_pos_limits = asset.data.default_joint_pos_limits
      assert default_joint_pos_limits is not None
      joint_pos_limits = default_joint_pos_limits[0]
      pools = [
        _load_stable_state_file(
          path=path,
          expected_num_joints=asset.num_joints,
          device=env.device,
          min_root_height=stable_min_root_height,
          max_root_linear_speed=stable_max_root_linear_speed,
          max_root_angular_speed=stable_max_root_angular_speed,
          max_abs_joint_velocity=stable_max_abs_joint_velocity,
          joint_pos_limits=joint_pos_limits,
        )
        for path in stable_state_files
      ]
      lengths = torch.tensor(
        [len(pool["root_state"]) for pool in pools],
        dtype=torch.long,
        device=env.device,
      )
      offsets = torch.cumsum(lengths, dim=0) - lengths
      stable_pool = {
        "root_state": torch.cat([pool["root_state"] for pool in pools], dim=0),
        "joint_pos": torch.cat([pool["joint_pos"] for pool in pools], dim=0),
        "joint_vel": torch.cat([pool["joint_vel"] for pool in pools], dim=0),
        "lengths": lengths,
        "offsets": offsets,
      }
      _STABLE_STATE_POOL_CACHE[pool_key] = stable_pool

    # Balance behaviors by file instead of allowing longer recordings to
    # dominate the reset distribution.  Dynamic per-file row bounds are
    # handled with one vectorized index, without reset-time GPU synchronization.
    file_ids = torch.randint(
      0,
      len(stable_state_files),
      (len(env_ids),),
      device=env.device,
    )
    file_lengths = stable_pool["lengths"][file_ids]
    row_ids = torch.floor(
      torch.rand(len(env_ids), device=env.device) * file_lengths
    ).long()
    pool_ids = stable_pool["offsets"][file_ids] + row_ids
    sampled_root_state = stable_pool["root_state"][pool_ids]

    # Discard accumulated trajectory XY translation and place each sample at
    # its vectorized environment origin.  Restore all recorded velocities.
    root_state[:, 0:2] = env.scene.env_origins[env_ids, 0:2]
    root_state[:, 2] = env.scene.env_origins[env_ids, 2] + sampled_root_state[:, 2]
    root_state[:, 3:13] = sampled_root_state[:, 3:13]
    joint_pos = stable_pool["joint_pos"][pool_ids].clone()
    joint_vel = stable_pool["joint_vel"][pool_ids].clone()

  if stable_pose_range is None:
    stable_pose_range = {}
  pose_ranges = torch.tensor(
    [
      stable_pose_range.get(key, (0.0, 0.0))
      for key in ("x", "y", "z", "roll", "pitch", "yaw")
    ],
    device=env.device,
    dtype=torch.float32,
  )
  pose_samples = sample_uniform(
    pose_ranges[:, 0], pose_ranges[:, 1], (len(env_ids), 6), device=env.device
  )
  _apply_world_pose_offset(root_state, pose_samples)

  # Optional legacy qpos noise. PM1 complete-state resets disable this because
  # changing joint positions without changing velocity breaks trajectory state
  # consistency.
  if stable_joint_position_std > 0.0:
    joint_pos += torch.randn_like(joint_pos).clamp_(-2.0, 2.0) * float(
      stable_joint_position_std
    )

  joint_pos_limits = asset.data.joint_pos_limits
  assert joint_pos_limits is not None
  joint_limits = joint_pos_limits[env_ids]
  joint_pos = joint_pos.clamp_(joint_limits[..., 0], joint_limits[..., 1])

  if stable_standing_probability > 0.0:
    # A separate fresh-reset source: exactly the configured initial standing
    # pose, with zero velocity and no trajectory pose/joint jitter. Replay is
    # applied by the caller afterwards and retains its stored initial state.
    standing = (
      torch.rand(len(env_ids), device=env.device) < stable_standing_probability
    )[:, None]
    standing_root, standing_joints, standing_joint_vel = _default_states(
      env, asset, env_ids
    )
    standing_root[:, 7:13] = 0.0
    standing_joint_vel.zero_()
    root_state = torch.where(standing, standing_root, root_state)
    joint_pos = torch.where(standing, standing_joints, joint_pos)
    joint_vel = torch.where(standing, standing_joint_vel, joint_vel)

  return root_state, joint_pos, joint_vel


def _sample_near_random_failure_states(
  env: ManagerBasedRlEnv,
  asset: Entity,
  env_ids: torch.Tensor,
  prototype_root_state_rel: torch.Tensor,
  prototype_joint_pos: torch.Tensor,
  prototype_joint_vel: torch.Tensor,
  stable_pose_range: dict[str, tuple[float, float]] | None,
  stable_joint_position_std: float,
  neighbor_scale: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
  """Sample a local neighborhood around a failed random-reset condition."""
  root_state = prototype_root_state_rel.clone()
  root_state[:, 0:3] += env.scene.env_origins[env_ids]
  joint_pos = prototype_joint_pos.clone()
  joint_vel = prototype_joint_vel.clone()

  if stable_pose_range is None:
    stable_pose_range = {}
  pose_ranges = torch.tensor(
    [
      stable_pose_range.get(key, (0.0, 0.0))
      for key in ("x", "y", "z", "roll", "pitch", "yaw")
    ],
    device=env.device,
    dtype=torch.float32,
  )
  pose_jitter = sample_uniform(
    pose_ranges[:, 0], pose_ranges[:, 1], (len(env_ids), 6), device=env.device
  ) * float(neighbor_scale)
  _apply_world_pose_offset(root_state, pose_jitter)

  if stable_joint_position_std > 0.0:
    joint_pos += (
      torch.randn_like(joint_pos).clamp_(-2.0, 2.0)
      * float(stable_joint_position_std)
      * float(neighbor_scale)
    )

  soft_joint_pos_limits = asset.data.soft_joint_pos_limits
  assert soft_joint_pos_limits is not None
  joint_limits = soft_joint_pos_limits[env_ids]
  joint_pos = joint_pos.clamp_(joint_limits[..., 0], joint_limits[..., 1])
  return root_state, joint_pos, joint_vel


def _zero_low_clearance_pose_tilt(
  pose_samples: torch.Tensor,
  root_height: torch.Tensor,
  low_clearance_height: float | None,
) -> None:
  """Suppress extra roll/pitch noise for reset states already near the ground."""
  if low_clearance_height is None:
    return
  low_clearance = root_height < float(low_clearance_height)
  pose_samples[low_clearance, 3:5] = 0.0


def _sample_motion_states(
  env: ManagerBasedRlEnv,
  asset: Entity,
  env_ids: torch.Tensor,
  motion_files: Sequence[str],
  data_root_body_name: str,
  data_pose_range: dict[str, tuple[float, float]] | None,
  data_velocity_range: dict[str, tuple[float, float]] | None,
  data_joint_position_range: tuple[float, float],
  data_joint_velocity_range: tuple[float, float],
  data_min_root_height: float | None,
  data_max_abs_joint_velocity: float | None,
  data_low_clearance_height: float | None,
  asset_name: str,
  use_data_reset_obs_history: bool,
  state_ids: torch.Tensor | None = None,
  perturbation_scale: torch.Tensor | None = None,
  data_category_probabilities: dict[str, float] | None = None,
) -> tuple[
  torch.Tensor,
  torch.Tensor,
  torch.Tensor,
  torch.Tensor,
  torch.Tensor,
]:
  root_ids, _ = asset.find_bodies((data_root_body_name,), preserve_order=True)
  if not root_ids:
    raise ValueError(
      f"Could not find data root body '{data_root_body_name}' in asset '{asset_name}'."
    )
  root_body_idx = root_ids[0]

  motion_pool = _get_motion_reset_pool(
    motion_files=motion_files,
    root_body_idx=root_body_idx,
    device=env.device,
    expected_num_joints=asset.num_joints,
    min_root_height=data_min_root_height,
    max_abs_joint_velocity=data_max_abs_joint_velocity,
  )
  root_state_pool = motion_pool["root_state"]
  joint_pos_pool = motion_pool["joint_pos"]
  joint_vel_pool = motion_pool["joint_vel"]
  if root_state_pool.shape[0] == 0:
    raise ValueError("data reset requested but loaded motion files contain no states.")

  if state_ids is None:
    state_ids = _draw_pool_rows(motion_pool, len(env_ids), data_category_probabilities)
  else:
    state_ids = state_ids.to(device=env.device, dtype=torch.long).clone()
    invalid_state = (state_ids < 0) | (state_ids >= root_state_pool.shape[0])
    if invalid_state.any():
      state_ids[invalid_state] = _draw_pool_rows(
        motion_pool, int(invalid_state.sum().item()), data_category_probabilities
      )
  _slip_reset_mask(env)[env_ids] = motion_pool["is_slip"][state_ids]
  _trip_dir(env)[env_ids] = motion_pool["trip_dir"][state_ids]
  _push_residual_s(env)[env_ids] = motion_pool["push_residual_s"][state_ids]
  if perturbation_scale is None:
    perturbation_scale = torch.ones(len(env_ids), device=env.device)
  else:
    perturbation_scale = perturbation_scale.to(device=env.device, dtype=torch.float32)
  if _root_state_is_placeholder(root_state_pool):
    default_root_state = asset.data.default_root_state
    assert default_root_state is not None
    root_state = default_root_state[env_ids].clone()
    root_state[:, 0:3] += env.scene.env_origins[env_ids]
  else:
    root_state = root_state_pool[state_ids].clone()
    root_state[:, 0:3] += env.scene.env_origins[env_ids]
    root_state[:, 3:7] = _normalize_quat(root_state[:, 3:7])
  joint_pos = joint_pos_pool[state_ids].clone()
  joint_vel = joint_vel_pool[state_ids].clone()

  if data_pose_range is None:
    data_pose_range = {}
  pose_ranges = torch.tensor(
    [
      data_pose_range.get(key, (0.0, 0.0))
      for key in ("x", "y", "z", "roll", "pitch", "yaw")
    ],
    device=env.device,
    dtype=torch.float32,
  )
  pose_samples = sample_uniform(
    pose_ranges[:, 0], pose_ranges[:, 1], (len(env_ids), 6), device=env.device
  )
  pose_samples *= perturbation_scale.unsqueeze(-1)
  root_height = root_state[:, 2] - env.scene.env_origins[env_ids, 2]
  _zero_low_clearance_pose_tilt(pose_samples, root_height, data_low_clearance_height)
  root_state[:, 0:3] += pose_samples[:, 0:3]
  root_state[:, 3:7] = quat_mul(
    root_state[:, 3:7],
    quat_from_euler_xyz(pose_samples[:, 3], pose_samples[:, 4], pose_samples[:, 5]),
  )
  root_state[:, 3:7] = _normalize_quat(root_state[:, 3:7])

  if data_velocity_range is None:
    data_velocity_range = {}
  vel_ranges = torch.tensor(
    [
      data_velocity_range.get(key, (0.0, 0.0))
      for key in ("x", "y", "z", "roll", "pitch", "yaw")
    ],
    device=env.device,
    dtype=torch.float32,
  )
  vel_samples = sample_uniform(
    vel_ranges[:, 0], vel_ranges[:, 1], (len(env_ids), 6), device=env.device
  )
  vel_samples *= perturbation_scale.unsqueeze(-1)
  root_state[:, 7:13] += vel_samples

  joint_pos_noise = sample_uniform(
    data_joint_position_range[0],
    data_joint_position_range[1],
    joint_pos.shape,
    device=env.device,
  )
  joint_vel_noise = sample_uniform(
    data_joint_velocity_range[0],
    data_joint_velocity_range[1],
    joint_vel.shape,
    device=env.device,
  )
  joint_pos += joint_pos_noise * perturbation_scale.unsqueeze(-1)
  joint_vel += joint_vel_noise * perturbation_scale.unsqueeze(-1)

  soft_joint_pos_limits = asset.data.soft_joint_pos_limits
  assert soft_joint_pos_limits is not None
  joint_limits = soft_joint_pos_limits[env_ids]
  joint_pos = joint_pos.clamp_(joint_limits[..., 0], joint_limits[..., 1])

  if use_data_reset_obs_history:
    _register_data_reset_obs_history(
      env=env,
      data_env_ids=env_ids,
      pool_row_ids=state_ids,
      motion_pool=motion_pool,
    )
  push_direction_w = motion_pool["push_direction_w"][state_ids]
  return root_state, joint_pos, joint_vel, push_direction_w, state_ids


def _init_data_reset_obs_history_state(env: ManagerBasedRlEnv) -> None:
  if getattr(env, _DATA_RESET_OBS_PENDING_ATTR, None) is None:
    setattr(
      env,
      _DATA_RESET_OBS_PENDING_ATTR,
      torch.zeros(env.num_envs, dtype=torch.bool, device=env.device),
    )
    setattr(
      env,
      _DATA_RESET_POOL_ROW_ATTR,
      torch.full((env.num_envs,), -1, dtype=torch.long, device=env.device),
    )


def _register_data_reset_obs_history(
  env: ManagerBasedRlEnv,
  data_env_ids: torch.Tensor,
  pool_row_ids: torch.Tensor,
  motion_pool: dict[str, torch.Tensor],
) -> None:
  """Mark envs that should receive CSV pre-switch frames in observation history."""
  _init_data_reset_obs_history_state(env)
  pending = getattr(env, _DATA_RESET_OBS_PENDING_ATTR)
  pool_row = getattr(env, _DATA_RESET_POOL_ROW_ATTR)
  assert isinstance(pending, torch.Tensor)
  assert isinstance(pool_row, torch.Tensor)
  pending[data_env_ids] = motion_pool["has_pre_history"][pool_row_ids]
  pool_row[data_env_ids] = pool_row_ids
  setattr(env, _DATA_RESET_MOTION_POOL_ATTR, motion_pool)


def clear_data_reset_obs_history_state(env: ManagerBasedRlEnv) -> None:
  """Clear pending data-reset observation history after it has been applied."""
  setattr(env, _DATA_RESET_OBS_PENDING_ATTR, None)
  setattr(env, _DATA_RESET_POOL_ROW_ATTR, None)
  setattr(env, _DATA_RESET_MOTION_POOL_ATTR, None)


def try_build_data_reset_obs_history_frames(
  env: ManagerBasedRlEnv,
  term_name: str,
  current_obs: torch.Tensor,
  history_length: int,
) -> tuple[torch.Tensor, torch.Tensor] | None:
  """Build chronological obs history ``[pre_m4, ..., pre_m1, current]`` for one term.

  Returns:
    ``(env_ids, frames)`` with ``frames`` shape ``(n, history_length, feat_dim)``, or
    ``None`` when this term should use the default append/backfill path.
  """
  pending = getattr(env, _DATA_RESET_OBS_PENDING_ATTR, None)
  pool_row = getattr(env, _DATA_RESET_POOL_ROW_ATTR, None)
  motion_pool = getattr(env, _DATA_RESET_MOTION_POOL_ATTR, None)
  if pending is None or pool_row is None or motion_pool is None or not pending.any():
    return None

  num_pre_frames = history_length - 1
  if num_pre_frames != len(_PRE_SWITCH_HISTORY_SUFFIXES):
    return None

  env_ids = pending.nonzero(as_tuple=False).squeeze(-1)
  if env_ids.ndim == 0:
    env_ids = env_ids.unsqueeze(0)
  row_ids = pool_row[env_ids]
  valid_mask = motion_pool["has_pre_history"][row_ids]
  if not valid_mask.any():
    return None
  env_ids = env_ids[valid_mask]
  row_ids = row_ids[valid_mask]

  asset: Entity = env.scene["robot"]
  default_joint_pos = asset.data.default_joint_pos
  default_joint_vel = asset.data.default_joint_vel
  assert default_joint_pos is not None
  assert default_joint_vel is not None
  gravity_w = asset.data.gravity_vec_w

  if term_name == "actions":
    frames = torch.zeros(
      (env_ids.numel(), history_length, current_obs.shape[-1]),
      device=env.device,
      dtype=current_obs.dtype,
    )
    return env_ids, frames

  if term_name == "joint_pos":
    pre = motion_pool["pre_joint_pos"][row_ids] - default_joint_pos[env_ids].unsqueeze(
      1
    )
    frames = torch.cat([pre, current_obs[env_ids].unsqueeze(1)], dim=1)
    return env_ids, frames

  if term_name == "joint_vel":
    pre = motion_pool["pre_joint_vel"][row_ids] - default_joint_vel[env_ids].unsqueeze(
      1
    )
    frames = torch.cat([pre, current_obs[env_ids].unsqueeze(1)], dim=1)
    return env_ids, frames

  if term_name == "base_ang_vel":
    pre_quat = motion_pool["pre_base_quat"][row_ids]
    pre_ang_w = motion_pool["pre_base_ang_vel_w"][row_ids]
    n, t, _ = pre_ang_w.shape
    pre_b = quat_apply_inverse(
      pre_quat.reshape(n * t, 4),
      pre_ang_w.reshape(n * t, 3),
    ).reshape(n, t, 3)
    frames = torch.cat([pre_b, current_obs[env_ids].unsqueeze(1)], dim=1)
    return env_ids, frames

  if term_name == "base_pos":
    frames = torch.cat(
      [motion_pool["pre_base_pos_w"][row_ids], current_obs[env_ids].unsqueeze(1)],
      dim=1,
    )
    return env_ids, frames

  if term_name == "base_lin_vel":
    frames = torch.cat(
      [motion_pool["pre_base_lin_vel_w"][row_ids], current_obs[env_ids].unsqueeze(1)],
      dim=1,
    )
    return env_ids, frames

  if term_name == "projected_gravity":
    pre_quat = motion_pool["pre_base_quat"][row_ids]
    gravity = gravity_w[env_ids].unsqueeze(1).expand(-1, num_pre_frames, -1)
    n, t, _ = gravity.shape
    pre_g = quat_apply_inverse(
      pre_quat.reshape(n * t, 4),
      gravity.reshape(n * t, 3),
    ).reshape(n, t, 3)
    frames = torch.cat([pre_g, current_obs[env_ids].unsqueeze(1)], dim=1)
    return env_ids, frames

  return None


def _write_state_and_forward(
  env: ManagerBasedRlEnv,
  asset: Entity,
  env_ids: torch.Tensor,
  root_state: torch.Tensor,
  joint_pos: torch.Tensor,
  joint_vel: torch.Tensor,
) -> None:
  asset.write_joint_state_to_sim(joint_pos, joint_vel, env_ids=env_ids)
  asset.write_root_state_to_sim(root_state, env_ids=env_ids)
  asset.clear_state(env_ids=env_ids)
  # ``forward()`` runs every simulation world, while mixed resets write the
  # tilt and data subsets separately.  Cold-start the subset immediately after
  # its qpos/qvel write so an earlier non-finite solver state cannot poison the
  # freshly written episode state.
  env.sim.clear_solver_state(env_ids)
  env.sim.forward()


_SLIP_RESET_MASK_ATTR = "_fall_slip_reset_mask"


def _slip_reset_mask(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Per-env flag: current episode was reset from a slip takeover state."""
  mask = getattr(env, _SLIP_RESET_MASK_ATTR, None)
  if not isinstance(mask, torch.Tensor) or mask.shape != (env.num_envs,):
    mask = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    setattr(env, _SLIP_RESET_MASK_ATTR, mask)
  return mask


_PUSH_RESIDUAL_ATTR = "_fall_push_residual_s"


def _push_residual_s(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Per-env seconds of ros2 push still to apply after a data reset (walk-push)."""
  r = getattr(env, _PUSH_RESIDUAL_ATTR, None)
  if not isinstance(r, torch.Tensor) or r.shape != (env.num_envs,):
    r = torch.zeros(env.num_envs, dtype=torch.float32, device=env.device)
    setattr(env, _PUSH_RESIDUAL_ATTR, r)
  return r


def _draw_pool_rows(
  motion_pool: dict, n: int, category_probabilities: dict[str, float] | None
) -> torch.Tensor:
  """Uniform pool rows, except a ``category_probabilities[c]`` share drawn uniformly
  from the rows of category ``c`` (see ``_get_motion_reset_pool``)."""
  num_rows = motion_pool["root_state"].shape[0]
  device = motion_pool["root_state"].device
  rows = torch.randint(0, num_rows, (n,), device=device)
  if not category_probabilities or n == 0:
    return rows
  u = torch.rand(n, device=device)
  lo = 0.0
  for cat, prob in category_probabilities.items():
    cat_rows = torch.nonzero(motion_pool["category"][cat], as_tuple=False).squeeze(-1)
    pick = (u >= lo) & (u < lo + float(prob))
    lo += float(prob)
    if cat_rows.numel() == 0 or not pick.any():
      continue
    rows[pick] = cat_rows[
      torch.randint(0, cat_rows.numel(), (int(pick.sum().item()),), device=device)
    ]
  if lo > 1.0:
    raise ValueError(f"category probabilities sum to {lo} > 1")
  return rows


def _trip_dir_from_scenario(scenario: str) -> int:
  for code, key in enumerate(("trip_vx+1", "trip_vx-1", "trip_vy+1", "trip_vy-1"), 1):
    if key in scenario:
      return code
  return 0


_TRIP_DIR_ATTR = "_fall_trip_dir"
# ros2 S4 step (environment/terrain.xml): centre 1.5 m ahead along the walking
# direction, half-size 0.075 x 5.0 x 0.075, long side perpendicular to the walk.
TRIP_STEP_HALF_SIZE = 0.075
TRIP_STEP_HALF_LENGTH = 5.0
TRIP_STEP_DISTANCE = 1.5
TRIP_STEP_PARK_Z = -5.0


def _trip_dir(env: ManagerBasedRlEnv) -> torch.Tensor:
  d = getattr(env, _TRIP_DIR_ATTR, None)
  if not isinstance(d, torch.Tensor) or d.shape != (env.num_envs,):
    d = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
    setattr(env, _TRIP_DIR_ATTR, d)
  return d


def add_trip_steps_to_spec(spec) -> None:
  """Scene ``spec_fn``: two boxes on the terrain body (counted as ground by contact
  sensors), parked below the floor until ``place_trip_step`` moves one into place."""
  import mujoco

  terrain = spec.body("terrain")
  h, L = TRIP_STEP_HALF_SIZE, TRIP_STEP_HALF_LENGTH
  for name, size in (("trip_step_x", (h, L, h)), ("trip_step_y", (L, h, h))):
    terrain.add_geom(
      name=name,
      type=mujoco.mjtGeom.mjGEOM_BOX,
      size=size,
      pos=(0.0, 0.0, TRIP_STEP_PARK_Z),
      rgba=(0.8, 0.3, 0.2, 1.0),
    )


def place_trip_step(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | None,
  field: str = "geom_pos",
) -> None:
  """Reset event: put the step where it was in ros2 for trip-state episodes.

  ``field`` must stay "geom_pos": with ``domain_randomization=True`` it makes the
  event manager expand geom_pos per env.
  """
  import mujoco

  del field
  if env_ids is None:
    env_ids = torch.arange(env.num_envs, device=env.device)
  env_ids = env_ids.to(device=env.device, dtype=torch.long)
  if len(env_ids) == 0:
    return
  mj_model = env.sim.mj_model
  gx = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_GEOM, "trip_step_x")
  gy = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_GEOM, "trip_step_y")
  d = _trip_dir(env)[env_ids]
  origin = env.scene.env_origins[env_ids]
  park = origin.clone()
  park[:, 2] = TRIP_STEP_PARK_Z
  h, D = TRIP_STEP_HALF_SIZE, TRIP_STEP_DISTANCE
  offs = torch.tensor(
    [[0, 0, 0], [D, 0, h], [-D, 0, h], [0, D, h], [0, -D, h]],
    dtype=torch.float32,
    device=env.device,
  )
  placed = origin + offs[d]
  new_x = torch.where(((d == 1) | (d == 2)).unsqueeze(-1), placed, park)
  new_y = torch.where(((d == 3) | (d == 4)).unsqueeze(-1), placed, park)
  # mujoco_warp computes geom_xpos of static (world-welded) geoms only once in
  # make_data, so write the world position into data as well as the model.
  for arr in (env.sim.model.geom_pos, env.sim.data.geom_xpos):
    arr[env_ids, gx] = new_x
    arr[env_ids, gy] = new_y


def randomize_slip_friction(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | None,
  friction_range: tuple[float, float] = (0.05, 0.2),
  other_probability: float = 0.0,
  geom_name_pattern: str = r"^(?!trip_step).*$",
) -> None:
  """Low whole-scene sliding friction for slip-reset episodes (reset event).

  Envs reset from a slip takeover state (see ``data_category_probabilities["slip"]``), plus a
  random ``other_probability`` fraction of the rest, get sliding friction ~ U(friction_range)
  on every geom matching ``geom_name_pattern`` (default: all but the trip steps) for the
  episode; all others get back the values the model had when this term first ran (i.e.
  after startup randomization). MuJoCo uses the max of the two geoms' friction, so the
  robot's own geoms must be lowered too: the ros2 slip scenario (run_sample_plan.sh
  set_friction) rewrites ground and *all* robot collision geoms to the same value, so
  hands/elbows/torso slide on the ice as well and cannot brace.
  """
  import re

  import mujoco

  if env_ids is None:
    env_ids = torch.arange(env.num_envs, device=env.device)
  env_ids = env_ids.to(device=env.device, dtype=torch.long)
  cache = getattr(env, "_fall_slip_friction_cache", None)
  if cache is None:
    mj_model = env.sim.mj_model
    names = [
      mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
      for g in range(mj_model.ngeom)
    ]
    rx = re.compile(geom_name_pattern)
    geom_ids = torch.tensor(
      [g for g, n in enumerate(names) if rx.match(n)], device=env.device
    )
    if geom_ids.numel() == 0:
      raise ValueError(f"randomize_slip_friction: no geom matches {geom_name_pattern}")
    default = env.sim.model.geom_friction[:, geom_ids, 0].clone()
    cache = (geom_ids, default)
    setattr(env, "_fall_slip_friction_cache", cache)
  geom_ids, default = cache
  if len(env_ids) == 0:
    return
  slip = _slip_reset_mask(env)[env_ids].clone()
  if other_probability > 0.0:
    slip |= torch.rand(len(env_ids), device=env.device) < float(other_probability)
  values = default[env_ids].clone()
  if slip.any():
    low = sample_uniform(
      friction_range[0], friction_range[1], (int(slip.sum().item()), 1), device=env.device
    )
    values[slip] = low.expand(-1, geom_ids.numel())
  grid_e, grid_g = torch.meshgrid(env_ids, geom_ids, indexing="ij")
  env.sim.model.geom_friction[grid_e, grid_g, 0] = values


def reset_root_state_mixed(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | None,
  stable_state_files: Sequence[str] = (),
  stable_pose_range: dict[str, tuple[float, float]] | None = None,
  stable_joint_position_std: float = 0.05,
  stable_min_root_height: float | None = None,
  stable_max_root_linear_speed: float | None = None,
  stable_max_root_angular_speed: float | None = None,
  stable_max_abs_joint_velocity: float | None = None,
  data_probability: float = 0.0,
  motion_files: Sequence[str] = (),
  data_root_body_name: str = "LINK_BASE",
  data_pose_range: dict[str, tuple[float, float]] | None = None,
  data_velocity_range: dict[str, tuple[float, float]] | None = None,
  data_joint_position_range: tuple[float, float] = (0.0, 0.0),
  data_joint_velocity_range: tuple[float, float] = (0.0, 0.0),
  data_min_root_height: float | None = None,
  data_max_abs_joint_velocity: float | None = None,
  data_low_clearance_height: float | None = None,
  use_data_reset_obs_history: bool = False,
  adaptive_sampling: bool = False,
  adaptive_buffer_size: int = 4096,
  adaptive_replay_probability: float = 0.2,
  adaptive_min_failures: int = 128,
  adaptive_neighbor_scale: float = 0.15,
  adaptive_uniform_ratio: float = 0.2,
  adaptive_priority_alpha: float = 0.05,
  adaptive_failure_term_names: Sequence[str] = ("forbidden_body_contact_force",),
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
  stable_standing_probability: float = 0.0,
  data_category_probabilities: dict[str, float] | None = None,
) -> dict[str, torch.Tensor]:
  """Reset from complete stable/data states and replay failed neighborhoods."""
  if not 0.0 <= stable_standing_probability <= 1.0:
    raise ValueError("stable_standing_probability must be between 0 and 1.")
  if env_ids is None:
    env_ids = torch.arange(env.num_envs, device=env.device, dtype=torch.int)
  else:
    env_ids = env_ids.to(device=env.device, dtype=torch.long)
  if len(env_ids) == 0:
    return {}

  asset: Entity = env.scene[asset_cfg.name]
  sampler: FallAdaptiveResetSampler | None = None
  if adaptive_sampling:
    sampler = _get_adaptive_sampler(
      env=env,
      capacity=adaptive_buffer_size,
      replay_probability=adaptive_replay_probability,
      min_failures=adaptive_min_failures,
      neighbor_scale=adaptive_neighbor_scale,
      uniform_ratio=adaptive_uniform_ratio,
      priority_alpha=adaptive_priority_alpha,
    )
    failure_mask = _adaptive_failure_mask(env, env_ids, adaptive_failure_term_names)
    # Only a target failure or a timeout is a meaningful adaptive outcome.
    # Invalid/non-target terminal states must not lower replay priority as if
    # the policy had successfully handled the sampled condition.
    outcome_mask = failure_mask | env.termination_manager.time_outs[env_ids]
    sampler.capture_failures(env_ids, failure_mask, outcome_mask)

  reset_data_mask = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
  setattr(env, _LAST_RESET_DATA_MASK_ATTR, reset_data_mask)
  reset_data_direction_w = getattr(env, _LAST_RESET_DATA_DIRECTION_ATTR, None)
  if not isinstance(
    reset_data_direction_w, torch.Tensor
  ) or reset_data_direction_w.shape != (env.num_envs, 3):
    reset_data_direction_w = torch.zeros(
      (env.num_envs, 3), dtype=torch.float32, device=env.device
    )
    setattr(env, _LAST_RESET_DATA_DIRECTION_ATTR, reset_data_direction_w)
  reset_data_direction_w[env_ids] = 0.0
  force_pulse_pending = getattr(env, _FORCE_PULSE_PENDING_ATTR, None)
  if not isinstance(force_pulse_pending, torch.Tensor) or force_pulse_pending.shape != (
    env.num_envs,
  ):
    force_pulse_pending = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    setattr(env, _FORCE_PULSE_PENDING_ATTR, force_pulse_pending)
  force_pulse_pending[env_ids] = True
  _init_data_reset_obs_history_state(env)
  pending = getattr(env, _DATA_RESET_OBS_PENDING_ATTR)
  pool_row = getattr(env, _DATA_RESET_POOL_ROW_ATTR)
  assert isinstance(pending, torch.Tensor)
  assert isinstance(pool_row, torch.Tensor)
  pending[env_ids] = False
  pool_row[env_ids] = -1
  _slip_reset_mask(env)[env_ids] = False
  _trip_dir(env)[env_ids] = 0
  _push_residual_s(env)[env_ids] = 0.0

  use_data = torch.zeros(len(env_ids), dtype=torch.bool, device=env.device)
  if motion_files and data_probability > 0.0:
    use_data = torch.rand(len(env_ids), device=env.device) < float(data_probability)

  if sampler is not None:
    replay_samples = sampler.sample_for_sources(env_ids, use_data)
  else:
    replay_samples = {
      "use_replay": torch.zeros(len(env_ids), dtype=torch.bool, device=env.device),
      "root_state_rel": torch.zeros(len(env_ids), 13, device=env.device),
      "joint_pos": torch.zeros(len(env_ids), asset.num_joints, device=env.device),
      "joint_vel": torch.zeros(len(env_ids), asset.num_joints, device=env.device),
      "data_state_id": torch.full(
        (len(env_ids),), -1, dtype=torch.long, device=env.device
      ),
      "reset_push": torch.zeros(len(env_ids), 6, device=env.device),
      "reset_wrench": torch.zeros(len(env_ids), 6, device=env.device),
      "reset_pulse_duration": torch.zeros(
        len(env_ids), 1, dtype=torch.long, device=env.device
      ),
    }

  episode_root_state = torch.zeros(len(env_ids), 13, device=env.device)
  episode_joint_pos = torch.zeros(len(env_ids), asset.num_joints, device=env.device)
  episode_joint_vel = torch.zeros_like(episode_joint_pos)
  episode_data_state_ids = torch.full(
    (len(env_ids),), -1, dtype=torch.long, device=env.device
  )

  stable_local_ids = torch.nonzero(~use_data, as_tuple=False).squeeze(-1)
  stable_env_ids = env_ids[stable_local_ids]
  if stable_env_ids.numel() > 0:
    stable_root, stable_joint_pos, stable_joint_vel = _sample_stable_states(
      env=env,
      asset=asset,
      env_ids=stable_env_ids,
      stable_state_files=stable_state_files,
      stable_pose_range=stable_pose_range,
      stable_joint_position_std=stable_joint_position_std,
      stable_min_root_height=stable_min_root_height,
      stable_max_root_linear_speed=stable_max_root_linear_speed,
      stable_max_root_angular_speed=stable_max_root_angular_speed,
      stable_max_abs_joint_velocity=stable_max_abs_joint_velocity,
      stable_standing_probability=stable_standing_probability,
    )
    stable_replay_mask = replay_samples["use_replay"][stable_local_ids]
    if stable_replay_mask.any():
      replay_local_ids = stable_local_ids[stable_replay_mask]
      replay_env_ids = env_ids[replay_local_ids]
      replay_root, replay_joint_pos, replay_joint_vel = (
        _sample_near_random_failure_states(
          env=env,
          asset=asset,
          env_ids=replay_env_ids,
          prototype_root_state_rel=replay_samples["root_state_rel"][replay_local_ids],
          prototype_joint_pos=replay_samples["joint_pos"][replay_local_ids],
          prototype_joint_vel=replay_samples["joint_vel"][replay_local_ids],
          stable_pose_range=stable_pose_range,
          stable_joint_position_std=stable_joint_position_std,
          neighbor_scale=adaptive_neighbor_scale,
        )
      )
      stable_root[stable_replay_mask] = replay_root
      stable_joint_pos[stable_replay_mask] = replay_joint_pos
      stable_joint_vel[stable_replay_mask] = replay_joint_vel
    _write_state_and_forward(
      env,
      asset,
      stable_env_ids,
      stable_root,
      stable_joint_pos,
      stable_joint_vel,
    )
    episode_root_state[stable_local_ids] = stable_root
    episode_joint_pos[stable_local_ids] = stable_joint_pos
    episode_joint_vel[stable_local_ids] = stable_joint_vel

  data_local_ids = torch.nonzero(use_data, as_tuple=False).squeeze(-1)
  data_env_ids = env_ids[data_local_ids]
  if data_env_ids.numel() > 0:
    reset_data_mask[data_env_ids] = True
    requested_state_ids = replay_samples["data_state_id"][data_local_ids]
    perturbation_scale = torch.ones(len(data_env_ids), device=env.device)
    data_replay_mask = replay_samples["use_replay"][data_local_ids]
    perturbation_scale[data_replay_mask] = float(adaptive_neighbor_scale)
    (
      data_root,
      data_joint_pos,
      data_joint_vel,
      data_direction_w,
      data_state_ids,
    ) = _sample_motion_states(
      env=env,
      asset=asset,
      env_ids=data_env_ids,
      motion_files=motion_files,
      data_root_body_name=data_root_body_name,
      data_pose_range=data_pose_range,
      data_velocity_range=data_velocity_range,
      data_joint_position_range=data_joint_position_range,
      data_joint_velocity_range=data_joint_velocity_range,
      data_min_root_height=data_min_root_height,
      data_max_abs_joint_velocity=data_max_abs_joint_velocity,
      data_low_clearance_height=data_low_clearance_height,
      asset_name=asset_cfg.name,
      use_data_reset_obs_history=use_data_reset_obs_history,
      state_ids=requested_state_ids,
      perturbation_scale=perturbation_scale,
      data_category_probabilities=data_category_probabilities,
    )
    reset_data_direction_w[data_env_ids] = data_direction_w
    _write_state_and_forward(
      env, asset, data_env_ids, data_root, data_joint_pos, data_joint_vel
    )
    episode_root_state[data_local_ids] = data_root
    episode_joint_pos[data_local_ids] = data_joint_pos
    episode_joint_vel[data_local_ids] = data_joint_vel
    episode_data_state_ids[data_local_ids] = data_state_ids

  if sampler is not None:
    sampler.begin_episodes(
      env=env,
      env_ids=env_ids,
      data_mask=use_data,
      replay_samples=replay_samples,
      root_state=episode_root_state,
      joint_pos=episode_joint_pos,
      joint_vel=episode_joint_vel,
      data_state_ids=episode_data_state_ids,
    )
    return sampler.metrics()
  return {}


def push_by_setting_velocity_preserve_data(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor,
  velocity_range: dict[str, tuple[float, float]],
  preserve_data_reset_states: bool = True,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> None:
  """Apply reset push without modifying envs initialized from motion data."""
  sampler = getattr(env, _ADAPTIVE_SAMPLER_ATTR, None)
  if preserve_data_reset_states:
    data_mask = getattr(env, _LAST_RESET_DATA_MASK_ATTR, None)
    if data_mask is not None:
      data_mask = data_mask.to(env.device).bool()
      env_ids = env_ids[~data_mask[env_ids]]
  if env_ids.numel() == 0:
    return

  asset: Entity = env.scene[asset_cfg.name]
  range_list = [
    velocity_range.get(key, (0.0, 0.0))
    for key in ["x", "y", "z", "roll", "pitch", "yaw"]
  ]
  ranges = torch.tensor(range_list, device=env.device, dtype=torch.float32)
  velocity_delta = sample_uniform(
    ranges[:, 0], ranges[:, 1], (len(env_ids), 6), device=env.device
  )
  if isinstance(sampler, FallAdaptiveResetSampler):
    replay_mask = (
      sampler.current_replayed[env_ids] & ~sampler.current_data_mask[env_ids]
    )
    if replay_mask.any():
      replay_env_ids = env_ids[replay_mask]
      replay_delta = sampler.replay_reset_push[replay_env_ids]
      local_jitter = (
        _sample_centered_range_jitter(
          ranges,
          size=(len(replay_env_ids), 6),
          device=env.device,
        )
        * sampler.neighbor_scale
      )
      velocity_delta[replay_mask] = replay_delta + local_jitter
  vel_w = asset.data.root_link_vel_w[env_ids] + velocity_delta
  asset.write_root_link_velocity_to_sim(vel_w, env_ids=env_ids)
  if isinstance(sampler, FallAdaptiveResetSampler):
    sampler.record_reset_push(env_ids, velocity_delta)


def apply_external_force_torque_axiswise(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor,
  force_axis_range: dict[str, tuple[float, float]],
  torque_axis_range: dict[str, tuple[float, float]],
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
  force_direction_choices_xy: tuple[tuple[float, float], ...] | None = None,
) -> tuple[torch.Tensor, torch.Tensor] | None:
  """Apply external wrench with per-axis ranges in world frame.

  force_axis_range keys: x, y, z
  torque_axis_range keys: roll, pitch, yaw
  """
  if env_ids.numel() == 0:
    return None
  asset: Entity = env.scene[asset_cfg.name]
  num_bodies = (
    len(asset_cfg.body_ids)
    if isinstance(asset_cfg.body_ids, list)
    else asset.num_bodies
  )
  size = (len(env_ids), num_bodies, 3)

  force_ranges = torch.tensor(
    [force_axis_range.get(k, (0.0, 0.0)) for k in ("x", "y", "z")],
    device=env.device,
    dtype=torch.float32,
  )
  torque_ranges = torch.tensor(
    [torque_axis_range.get(k, (0.0, 0.0)) for k in ("roll", "pitch", "yaw")],
    device=env.device,
    dtype=torch.float32,
  )
  forces = sample_uniform(
    force_ranges[:, 0], force_ranges[:, 1], size=size, device=env.device
  )
  if force_direction_choices_xy is not None:
    choices = torch.tensor(force_direction_choices_xy, device=env.device, dtype=forces.dtype)
    if choices.ndim != 2 or choices.shape[1] != 2 or choices.shape[0] == 0:
      raise ValueError("force_direction_choices_xy must contain nonzero XY vectors")
    lengths = choices.norm(dim=-1, keepdim=True)
    if not torch.isfinite(choices).all() or (lengths <= 0).any():
      raise ValueError("force_direction_choices_xy must contain finite nonzero XY vectors")
    directions = (choices / lengths)[torch.randint(len(choices), (len(env_ids),), device=env.device)]
    forces[:, :, :2] = directions[:, None, :] * forces[:, :, :2].norm(dim=-1, keepdim=True)
  torques = sample_uniform(
    torque_ranges[:, 0], torque_ranges[:, 1], size=size, device=env.device
  )
  asset.write_external_wrench_to_sim(
    forces, torques, env_ids=env_ids, body_ids=asset_cfg.body_ids
  )
  # PM1's reset pulse targets one torso body. Returning the applied vectors
  # lets adaptive replay retain the actual sampled disturbance.
  return forces[:, 0].clone(), torques[:, 0].clone()


def _apply_external_wrench_vectors(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor,
  force_w: torch.Tensor,
  torque_w: torch.Tensor,
  asset_cfg: SceneEntityCfg,
) -> None:
  """Apply one force/torque vector per environment to selected bodies."""
  if env_ids.numel() == 0:
    return
  asset: Entity = env.scene[asset_cfg.name]
  num_bodies = (
    len(asset_cfg.body_ids)
    if isinstance(asset_cfg.body_ids, list)
    else asset.num_bodies
  )
  forces = force_w.unsqueeze(1).expand(-1, num_bodies, -1).contiguous()
  torques = torque_w.unsqueeze(1).expand(-1, num_bodies, -1).contiguous()
  asset.write_external_wrench_to_sim(
    forces, torques, env_ids=env_ids, body_ids=asset_cfg.body_ids
  )


def apply_external_force_directional(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor,
  direction_w: torch.Tensor,
  magnitude_range: tuple[float, float],
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> None:
  """Apply a horizontal force along a per-environment world-frame direction."""
  if env_ids.numel() == 0:
    return
  asset: Entity = env.scene[asset_cfg.name]
  num_bodies = (
    len(asset_cfg.body_ids)
    if isinstance(asset_cfg.body_ids, list)
    else asset.num_bodies
  )
  magnitude_low = float(min(magnitude_range))
  magnitude_high = float(max(magnitude_range))
  magnitudes = sample_uniform(
    magnitude_low,
    magnitude_high,
    (len(env_ids), 1),
    device=env.device,
  )
  directions = direction_w.to(device=env.device, dtype=torch.float32)
  directions = directions / torch.linalg.vector_norm(
    directions, dim=-1, keepdim=True
  ).clamp_min(1e-6)
  forces = (
    (directions * magnitudes).unsqueeze(1).expand(-1, num_bodies, -1).contiguous()
  )
  torques = torch.zeros_like(forces)
  asset.write_external_wrench_to_sim(
    forces, torques, env_ids=env_ids, body_ids=asset_cfg.body_ids
  )


def _sample_pulse_duration_steps(
  device: str,
  duration_steps: int | None,
  duration_steps_range: tuple[int, int] | None,
) -> int:
  if duration_steps is not None:
    return int(duration_steps)
  if duration_steps_range is None:
    return 1
  duration_low_raw, duration_high_raw = duration_steps_range
  duration_low = int(min(duration_low_raw, duration_high_raw))
  duration_high = int(max(duration_low_raw, duration_high_raw))
  return int(
    torch.randint(
      low=duration_low,
      high=duration_high + 1,
      size=(1,),
      device=device,
    ).item()
  )


def apply_external_force_torque_axiswise_pulse(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | None = None,
  force_axis_range: dict[str, tuple[float, float]] | None = None,
  torque_axis_range: dict[str, tuple[float, float]] | None = None,
  duration_steps: int | None = None,
  duration_steps_range: tuple[int, int] | None = None,
  pulse_probability: float = 1.0,
  data_direction_force_magnitude_range: tuple[float, float] | None = None,
  data_direction_force_probability: float = 1.0,
  data_direction_duration_steps_range: tuple[int, int] | None = None,
  data_residual_force_magnitude: float | None = None,
  cooldown_steps: int = 0,
  preserve_data_reset_states: bool = True,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
  force_direction_choices_xy: tuple[tuple[float, float], ...] | None = None,
) -> None:
  """Single-event external wrench pulse manager (interval mode).

  This function is designed to be called every env step via one interval event:
  1) tick and clear expired pulses;
  2) detect envs just reset in this step and start new pulses;
  3) optionally apply a small direction-aligned pulse to CSV data resets.

  CSV directions are stored in the world frame (forward=+X, left=+Y). When
  ``data_direction_force_magnitude_range`` is set, data resets use that pulse
  instead of the random axiswise force. Missing direction metadata disables the
  data-reset pulse for the affected environment.

  ``data_residual_force_magnitude``: data resets whose row has ``push_residual_s`` > 0
  (ros2 walk-push: the 0.4 s push was still acting when AMP took over) instead get
  this force along their direction for exactly that many seconds, replaying the
  rest of the ros2 push.
  """
  steps_left = getattr(env, _FORCE_PULSE_STEPS_LEFT_ATTR, None)
  if steps_left is None or not isinstance(steps_left, torch.Tensor):
    steps_left = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
    setattr(env, _FORCE_PULSE_STEPS_LEFT_ATTR, steps_left)
  cooldown_left = getattr(env, _FORCE_PULSE_COOLDOWN_STEPS_LEFT_ATTR, None)
  if cooldown_left is None or not isinstance(cooldown_left, torch.Tensor):
    cooldown_left = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
    setattr(env, _FORCE_PULSE_COOLDOWN_STEPS_LEFT_ATTR, cooldown_left)

  # 1) Tick existing pulses for all envs.
  tick_env_ids = torch.arange(env.num_envs, dtype=torch.long, device=env.device)
  active_mask = steps_left[tick_env_ids] > 0
  if active_mask.any():
    active_env_ids = tick_env_ids[active_mask]
    steps_left[active_env_ids] -= 1

    finished_mask = steps_left[active_env_ids] <= 0
    if finished_mask.any():
      finished_env_ids = active_env_ids[finished_mask]
      asset: Entity = env.scene[asset_cfg.name]
      num_bodies = (
        len(asset_cfg.body_ids)
        if isinstance(asset_cfg.body_ids, list)
        else asset.num_bodies
      )
      zeros = torch.zeros((len(finished_env_ids), num_bodies, 3), device=env.device)
      asset.write_external_wrench_to_sim(
        zeros, zeros, env_ids=finished_env_ids, body_ids=asset_cfg.body_ids
      )

  cooldown_left = torch.clamp(cooldown_left - 1, min=0)
  setattr(env, _FORCE_PULSE_COOLDOWN_STEPS_LEFT_ATTR, cooldown_left)

  # 2) Start pulses for envs that were just reset in current env step.
  pending = getattr(env, _FORCE_PULSE_PENDING_ATTR, None)
  if isinstance(pending, torch.Tensor) and pending.shape == (env.num_envs,):
    just_reset_env_ids = torch.nonzero(pending, as_tuple=False).squeeze(-1)
    pending[just_reset_env_ids] = False
  else:
    # Compatibility fallback for callers that use this pulse manager without
    # the fall task's reset event.
    just_reset_env_ids = torch.nonzero(
      env.episode_length_buf == 0, as_tuple=False
    ).squeeze(-1)
  if just_reset_env_ids.numel() == 0:
    return
  if force_axis_range is None:
    force_axis_range = {}
  if torque_axis_range is None:
    torque_axis_range = {}
  regular_duration_steps = _sample_pulse_duration_steps(
    env.device, duration_steps, duration_steps_range
  )

  steps_left[just_reset_env_ids] = 0
  data_mask = getattr(env, _LAST_RESET_DATA_MASK_ATTR, None)
  if not isinstance(data_mask, torch.Tensor) or data_mask.shape != (env.num_envs,):
    data_mask = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
  else:
    data_mask = data_mask.to(env.device).bool()

  def _filter_targets(targets: torch.Tensor, probability: float) -> torch.Tensor:
    if targets.numel() == 0 or probability <= 0.0:
      return targets[:0]
    if probability < 1.0:
      targets = targets[
        torch.rand(len(targets), device=env.device) < float(probability)
      ]
    if cooldown_steps > 0 and targets.numel() > 0:
      targets = targets[cooldown_left[targets] <= 0]
    return targets

  separate_data_pulse = data_direction_force_magnitude_range is not None
  if preserve_data_reset_states or separate_data_pulse:
    regular_candidate_env_ids = just_reset_env_ids[~data_mask[just_reset_env_ids]]
  else:
    regular_candidate_env_ids = just_reset_env_ids
  sampler = getattr(env, _ADAPTIVE_SAMPLER_ATTR, None)
  regular_target_env_ids = _filter_targets(regular_candidate_env_ids, pulse_probability)
  # A selected replay must actually receive its stored pulse. Otherwise a
  # leftover cooldown from the failed episode would silently turn disturbance
  # replay into pose-only replay and corrupt its priority update.
  if isinstance(sampler, FallAdaptiveResetSampler):
    replay_candidate_mask = (
      sampler.current_replayed[regular_candidate_env_ids]
      & ~sampler.current_data_mask[regular_candidate_env_ids]
    )
    replay_candidate_env_ids = regular_candidate_env_ids[replay_candidate_mask]
    if replay_candidate_env_ids.numel() > 0:
      regular_target_env_ids = torch.unique(
        torch.cat((regular_target_env_ids, replay_candidate_env_ids))
      )
  if regular_target_env_ids.numel() > 0:
    durations = torch.full(
      (len(regular_target_env_ids),),
      regular_duration_steps,
      dtype=torch.long,
      device=env.device,
    )
    replay_mask = torch.zeros(
      len(regular_target_env_ids), dtype=torch.bool, device=env.device
    )
    if isinstance(sampler, FallAdaptiveResetSampler):
      replay_mask = (
        sampler.current_replayed[regular_target_env_ids]
        & ~sampler.current_data_mask[regular_target_env_ids]
      )
      if replay_mask.any():
        replay_env_ids = regular_target_env_ids[replay_mask]
        durations[replay_mask] = sampler.replay_reset_pulse_duration[replay_env_ids, 0]

    active_mask = durations > 0
    regular_target_env_ids = regular_target_env_ids[active_mask]
    durations = durations[active_mask]
    replay_mask = replay_mask[active_mask]
    if regular_target_env_ids.numel() > 0:
      fresh_mask = ~replay_mask
      if fresh_mask.any():
        fresh_env_ids = regular_target_env_ids[fresh_mask]
        applied = apply_external_force_torque_axiswise(
          env=env,
          env_ids=fresh_env_ids,
          force_axis_range=force_axis_range,
          torque_axis_range=torque_axis_range,
          asset_cfg=asset_cfg,
          force_direction_choices_xy=force_direction_choices_xy,
        )
        if isinstance(sampler, FallAdaptiveResetSampler) and applied is not None:
          force_w, torque_w = applied
          sampler.record_reset_force_pulse(
            fresh_env_ids,
            torch.cat((force_w, torque_w), dim=-1),
            durations[fresh_mask],
          )

      if replay_mask.any() and isinstance(sampler, FallAdaptiveResetSampler):
        replay_env_ids = regular_target_env_ids[replay_mask]
        replay_wrench = sampler.replay_reset_wrench[replay_env_ids].clone()
        ranges = torch.tensor(
          [force_axis_range.get(key, (0.0, 0.0)) for key in ("x", "y", "z")]
          + [
            torque_axis_range.get(key, (0.0, 0.0)) for key in ("roll", "pitch", "yaw")
          ],
          device=env.device,
          dtype=torch.float32,
        )
        replay_wrench += (
          _sample_centered_range_jitter(
            ranges,
            size=(len(replay_env_ids), 6),
            device=env.device,
          )
          * sampler.neighbor_scale
        )
        _apply_external_wrench_vectors(
          env=env,
          env_ids=replay_env_ids,
          force_w=replay_wrench[:, :3],
          torque_w=replay_wrench[:, 3:],
          asset_cfg=asset_cfg,
        )
        sampler.record_reset_force_pulse(
          replay_env_ids,
          replay_wrench,
          durations[replay_mask],
        )

      steps_left[regular_target_env_ids] = durations
      if cooldown_steps > 0:
        cooldown_left[regular_target_env_ids] = int(cooldown_steps)

  if not separate_data_pulse:
    return
  data_direction_w = getattr(env, _LAST_RESET_DATA_DIRECTION_ATTR, None)
  if not isinstance(data_direction_w, torch.Tensor) or data_direction_w.shape != (
    env.num_envs,
    3,
  ):
    return
  data_target_env_ids = just_reset_env_ids[data_mask[just_reset_env_ids]]
  if data_target_env_ids.numel() == 0:
    return
  if data_residual_force_magnitude is not None:
    residual_s = _push_residual_s(env)[data_target_env_ids]
    has_dir = (
      torch.linalg.vector_norm(data_direction_w[data_target_env_ids], dim=-1) > 1e-6
    )
    res_steps = torch.round(residual_s / env.step_dt).long()
    res_mask = has_dir & (res_steps > 0)
    res_ids = data_target_env_ids[res_mask]
    if res_ids.numel() > 0:
      mag = float(data_residual_force_magnitude)
      apply_external_force_directional(
        env=env,
        env_ids=res_ids,
        direction_w=data_direction_w[res_ids],
        magnitude_range=(mag, mag),
        asset_cfg=asset_cfg,
      )
      steps_left[res_ids] = res_steps[res_mask]
      if cooldown_steps > 0:
        cooldown_left[res_ids] = int(cooldown_steps)
    data_target_env_ids = data_target_env_ids[~res_mask]
    if data_target_env_ids.numel() == 0:
      return
  valid_direction = (
    torch.linalg.vector_norm(data_direction_w[data_target_env_ids], dim=-1) > 1e-6
  )
  data_target_env_ids = data_target_env_ids[valid_direction]
  data_target_env_ids = _filter_targets(
    data_target_env_ids, data_direction_force_probability
  )
  if data_target_env_ids.numel() == 0:
    return
  data_duration_steps = _sample_pulse_duration_steps(
    env.device,
    None,
    data_direction_duration_steps_range or duration_steps_range,
  )
  if data_duration_steps <= 0:
    return
  apply_external_force_directional(
    env=env,
    env_ids=data_target_env_ids,
    direction_w=data_direction_w[data_target_env_ids],
    magnitude_range=data_direction_force_magnitude_range,
    asset_cfg=asset_cfg,
  )
  steps_left[data_target_env_ids] = data_duration_steps
  if cooldown_steps > 0:
    cooldown_left[data_target_env_ids] = int(cooldown_steps)


def randomize_gravity(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | None,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
  nominal_gravity: tuple[float, float, float] = (0.0, 0.0, -9.81),
  roll_range: tuple[float, float] = (-0.08, 0.08),
  pitch_range: tuple[float, float] = (-0.08, 0.08),
  magnitude_range: tuple[float, float] = (0.92, 1.08),
) -> None:
  """Randomize world gravity and sync ``EntityData.gravity_vec_w`` for projected-gravity obs.

  Samples a small roll/pitch tilt and magnitude scale around ``nominal_gravity``. When the
  batched sim exposes independent rows in ``model.opt.gravity``, each env gets its own
  sample; otherwise one sample is applied to every env (shared MuJoCo option buffer).
  """
  if env_ids is None:
    env_ids = torch.arange(env.num_envs, device=env.device, dtype=torch.long)
  else:
    env_ids = env_ids.to(device=env.device, dtype=torch.long)

  asset: Entity = env.scene[asset_cfg.name]
  n = env_ids.numel()
  roll = sample_uniform(roll_range[0], roll_range[1], (n,), device=env.device)
  pitch = sample_uniform(pitch_range[0], pitch_range[1], (n,), device=env.device)
  magnitude = sample_uniform(
    magnitude_range[0], magnitude_range[1], (n,), device=env.device
  )

  g_nom = torch.tensor(nominal_gravity, device=env.device, dtype=torch.float32)
  g_scale = torch.linalg.vector_norm(g_nom).clamp_min(1e-6)
  g_unit = g_nom / g_scale

  tilt_quat = quat_from_euler_xyz(roll, pitch, torch.zeros_like(roll))
  g_tilted = quat_apply(tilt_quat, g_unit.unsqueeze(0).expand(n, -1))
  g_world = g_tilted * (magnitude * g_scale).unsqueeze(-1)
  g_dir = g_world / torch.linalg.vector_norm(g_world, dim=-1, keepdim=True).clamp_min(
    1e-6
  )

  gravity_field = env.sim.model.opt.gravity
  if gravity_field.ndim == 1 or gravity_field.shape[0] == 1:
    g_shared = g_world[0]
    gravity_field[:] = g_shared
    env.sim.mj_model.opt.gravity[:] = g_shared.detach().cpu().numpy()
    asset.data.gravity_vec_w[env_ids] = g_dir[0].unsqueeze(0).expand(n, -1)
  else:
    gravity_field[env_ids] = g_world
    asset.data.gravity_vec_w[env_ids] = g_dir
