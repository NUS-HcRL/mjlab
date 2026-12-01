"""Left/right mirror symmetry for humanoid observations and actions.

Mirror = reflection about the robot's sagittal (x-z) plane, M = diag(1, -1, 1).

* Polar vectors (projected gravity, linear velocity, base position):  v -> M v  = (x, -y, z).
* Axial vectors (angular velocity):                                  w -> -M w = (-x, y, -z).
* Joints: the left joint maps to the right one (and vice versa); pitch joints keep their sign,
  roll and yaw joints flip it.  Unpaired yaw joints (waist yaw, head yaw) flip their sign.
  The axial-vector rule applied to each joint axis gives the same result: a joint whose axis
  a_L satisfies -M a_L == a_R keeps its sign, one with -M a_L == -a_R flips it.  For PM1 this
  was verified numerically with forward kinematics (scripts_eval/sym_fk_check.py): body
  positions, orientations and velocities of the mirrored configuration equal the mirrored
  bodies of the original configuration (legs/torso/head/shoulders exact to 1e-5; elbow links
  0.8 mm / 7 mrad off because the CAD elbow-pitch axes are not exact mirrors).

A mirror is a signed permutation, so every observation group is mirrored with one gather and
one multiply: ``obs_mirrored = obs[..., perm] * sign``.  The per-group permutation is built
from the observation manager layout (term names, term dims, history length), so it follows
the env config instead of being hard-coded.  An observation term whose mirror is not known
raises an error (rather than silently producing a wrong symmetry loss).

Default joint positions and action scales must be mirror-consistent for the action mirror to
be the same signed permutation as the joint mirror (action = default + scale * a); this is
checked when the mirror is built.

Used by MjlabAmpPPO (symmetry_coef / symmetry_data_augmentation), see docs/fall_symmetry.md.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import torch
from tensordict import TensorDict

# Observation term name -> mirror kind.  "joint" terms have one entry per actuated joint.
_POLAR = "polar"  # (x, -y, z)
_AXIAL = "axial"  # (-x, y, -z)
_JOINT = "joint"
_SCALAR = "scalar"  # unchanged (e.g. heights)

DEFAULT_TERM_KINDS: dict[str, str] = {
  "base_ang_vel": _AXIAL,
  "projected_gravity": _POLAR,
  "joint_pos": _JOINT,
  "joint_vel": _JOINT,
  "actions": _JOINT,
  # Critic-only privileged terms.  base_pos is root position relative to the env origin
  # (world frame); base_lin_vel is the IMU framelinvel (world frame).  Mirroring the whole
  # world about its x-z plane mirrors body-frame quantities about the robot sagittal plane
  # (R -> M R M => R^T v_w -> M R^T v_w), so world-frame polar vectors use the same rule.
  "base_pos": _POLAR,
  "base_lin_vel": _POLAR,
}


def joint_mirror_from_names(joint_names: list[str]) -> tuple[list[int], list[float]]:
  """Signed joint permutation from PM1-style names (``J00_HIP_PITCH_L``, ``J12_WAIST_YAW``).

  Returns (perm, sign) such that ``q_mirror[i] = sign[i] * q[perm[i]]``.
  """
  def _strip(n: str) -> str:
    return re.sub(r"^J\d+_", "", n)

  by_stem = {_strip(n): i for i, n in enumerate(joint_names)}
  perm: list[int] = []
  sign: list[float] = []
  for name in joint_names:
    stem = _strip(name)
    if stem.endswith("_L"):
      other = stem[:-2] + "_R"
    elif stem.endswith("_R"):
      other = stem[:-2] + "_L"
    else:
      other = stem
    if other not in by_stem:
      raise ValueError(f"No mirror partner for joint {name} (looked for *{other})")
    perm.append(by_stem[other])
    upper = stem.upper()
    if "ROLL" in upper or "YAW" in upper:
      sign.append(-1.0)
    elif "PITCH" in upper:
      sign.append(1.0)
    else:
      raise ValueError(f"Cannot infer mirror sign of joint {name}")
  return perm, sign


def _term_mirror(kind: str, dim: int, joint_perm, joint_sign) -> tuple[list[int], list[float]]:
  if kind == _POLAR:
    assert dim == 3, dim
    return [0, 1, 2], [1.0, -1.0, 1.0]
  if kind == _AXIAL:
    assert dim == 3, dim
    return [0, 1, 2], [-1.0, 1.0, -1.0]
  if kind == _SCALAR:
    return list(range(dim)), [1.0] * dim
  if kind == _JOINT:
    assert dim == len(joint_perm), (dim, len(joint_perm))
    return list(joint_perm), list(joint_sign)
  raise ValueError(kind)


@dataclass
class SignedPermutation:
  perm: torch.Tensor  # long (D,)
  sign: torch.Tensor  # float (D,)

  def __call__(self, x: torch.Tensor) -> torch.Tensor:
    return x[..., self.perm] * self.sign


class ObsActionMirror:
  """Mirror functions for an mjlab ManagerBasedRlEnv (policy/critic groups and actions)."""

  def __init__(
    self,
    group_mirrors: dict[str, SignedPermutation],
    action_mirror: SignedPermutation,
  ) -> None:
    self.group_mirrors = group_mirrors
    self.action_mirror = action_mirror

  def mirror_actions(self, actions: torch.Tensor) -> torch.Tensor:
    return self.action_mirror(actions)

  def mirror_group(self, group: str, x: torch.Tensor) -> torch.Tensor:
    return self.group_mirrors[group](x)

  def mirror_obs(self, obs: TensorDict, groups: list[str] | tuple[str, ...]) -> TensorDict:
    """Mirror the listed groups of an observation TensorDict (other groups are dropped)."""
    return TensorDict(
      {g: self.group_mirrors[g](obs[g]) for g in groups},
      batch_size=obs.batch_size,
      device=obs.device,
    )


def build_env_mirror(
  env,
  groups: list[str] | tuple[str, ...] = ("policy", "critic"),
  term_kinds: dict[str, str] | None = None,
  asset_name: str = "robot",
  check_consistency: bool = True,
) -> ObsActionMirror:
  """Build the mirror for ``groups`` of a ManagerBasedRlEnv from its observation layout."""
  kinds = dict(DEFAULT_TERM_KINDS)
  if term_kinds:
    kinds.update(term_kinds)
  device = env.device
  robot = env.scene[asset_name]
  joint_names = list(robot.joint_names)
  jperm, jsign = joint_mirror_from_names(joint_names)
  jperm_t = torch.tensor(jperm, dtype=torch.long, device=device)
  jsign_t = torch.tensor(jsign, dtype=torch.float, device=device)

  om = env.observation_manager
  group_mirrors: dict[str, SignedPermutation] = {}
  for g in groups:
    names = om.active_terms[g]
    dims = om.group_obs_term_dim[g]
    cfgs = om._group_obs_term_cfgs[g]
    perm: list[int] = []
    sign: list[float] = []
    offset = 0
    for name, dim, tcfg in zip(names, dims, cfgs, strict=True):
      if name not in kinds:
        raise ValueError(
          f"Observation term '{name}' of group '{g}' has no mirror rule; add it to term_kinds."
        )
      total = int(dim[0]) if len(dim) == 1 else None
      if total is None:
        raise ValueError(f"Term '{name}' is not flat: {dim}")
      hist = int(tcfg.history_length) if tcfg.history_length > 0 else 1
      assert total % hist == 0, (name, total, hist)
      base = total // hist
      p, s = _term_mirror(kinds[name], base, jperm, jsign)
      # History is flattened as (H, D) -> H*D: mirror each D block in place.
      for h in range(hist):
        perm.extend(offset + h * base + i for i in p)
        sign.extend(s)
      offset += total
    group_mirrors[g] = SignedPermutation(
      torch.tensor(perm, dtype=torch.long, device=device),
      torch.tensor(sign, dtype=torch.float, device=device),
    )

  if check_consistency:
    default = robot.data.default_joint_pos[0]
    err = (default[jperm_t] * jsign_t - default).abs().max().item()
    if err > 1e-5:
      raise ValueError(f"Default joint positions are not mirror-consistent (err {err:.3g}).")
    am = env.action_manager
    for term_name in am.active_terms:
      term = am.get_term(term_name)
      jids = getattr(term, "_joint_ids", None)
      if isinstance(jids, torch.Tensor) and not torch.equal(
        jids.cpu(), torch.arange(len(jperm))
      ):
        raise ValueError(f"Action term '{term_name}' joint order differs from the robot's.")
      scale = getattr(term, "_scale", None)
      if isinstance(scale, torch.Tensor) and scale.ndim >= 1 and scale.shape[-1] == len(jperm):
        s0 = scale.reshape(-1, len(jperm))[0]
        if (s0[jperm_t] - s0).abs().max().item() > 1e-6:
          raise ValueError(f"Action scale of '{term_name}' is not mirror-consistent.")
    if am.total_action_dim != len(jperm):
      raise ValueError("Action mirror assumes one joint-position action per joint.")

  return ObsActionMirror(group_mirrors, SignedPermutation(jperm_t, jsign_t))
