"""Unitree G1 constants."""

from dataclasses import replace
from pathlib import Path
import re

import mujoco

from mjlab import MJLAB_SRC_PATH
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.utils.actuator import (
  ElectricActuator,
  reflected_inertia_from_two_stage_planetary,
)
from mjlab.utils.os import update_assets
from mjlab.actuator import BuiltinPositionActuatorCfg
from mjlab.utils.spec_config import CollisionCfg

##
# MJCF and assets.
##

PM_XML: Path = (
  MJLAB_SRC_PATH / "asset_zoo" / "robots" / "engineai_pm01" / "xmls" / "pm01.xml"
)
assert PM_XML.exists()


def get_assets(meshdir: str) -> dict[str, bytes]:
  assets: dict[str, bytes] = {}
  update_assets(assets, PM_XML.parent / "assets", meshdir)
  return assets


def get_spec(xml: Path = PM_XML) -> mujoco.MjSpec:
  spec = mujoco.MjSpec.from_file(str(xml))
  # Ensure free joint has a valid name to avoid downstream lookups failing.
  try:
    for j in spec.joints:
      if j.type == mujoco.mjtJoint.mjJNT_FREE and (j.name is None or j.name == ""):
        j.name = "FREE_BASE"
        break
  except Exception:
    pass
  spec.assets = get_assets(spec.meshdir)
  return spec




# Initial pose (matched to pm.py configuration for consistency)
PM_HOME_KEYFRAME = EntityCfg.InitialStateCfg(
  pos=(0.0, 0.0, 0.82),  # Updated base height from pm.py
  joint_pos={
    #    "J00_HIP_PITCH_L": -0.06,
    # "J01_HIP_ROLL_L": 0.15,
    # "J02_HIP_YAW_L": -0.06,
    # "J03_KNEE_PITCH_L": 0.12,
    # "J04_ANKLE_PITCH_L": -0.06,
    # "J05_ANKLE_ROLL_L": 0.15,
    # "J06_HIP_PITCH_R": -0.06,
    # "J07_HIP_ROLL_R": 0.15,
    # "J08_HIP_YAW_R": -0.06,g
    # "J09_KNEE_PITCH_R": 0.12,
    # "J10_ANKLE_PITCH_R": -0.0,
    # "J11_ANKLE_ROLL_R":  0.15,
    # "J12_WAIST_YAW": 0.0,
    # "J13_SHOULDER_PITCH_L": 0.0,
    # "J14_SHOULDER_ROLL_L": 0.15,
    # "J15_SHOULDER_YAW_L": 0.0,
    # "J16_ELBOW_PITCH_L": -0.25,
    # "J17_ELBOW_YAW_L": 0.0,
    # "J18_SHOULDER_PITCH_R": 0.0,
    # "J19_SHOULDER_ROLL_R": -0.15,
    # "J20_SHOULDER_YAW_R": 0.0,
    # "J21_ELBOW_PITCH_R": -0.25,
    # "J22_ELBOW_YAW_R": 0.0,
    # "J23_HEAD_YAW": 0.0,
    "J00_HIP_PITCH_L": -0.06,
    "J01_HIP_ROLL_L": 0.0,
    "J02_HIP_YAW_L": 0.0,
    "J03_KNEE_PITCH_L": 0.12,
    "J04_ANKLE_PITCH_L": -0.06,
    "J05_ANKLE_ROLL_L": 0.0,
    "J06_HIP_PITCH_R": -0.06,
    "J07_HIP_ROLL_R": 0.0,
    "J08_HIP_YAW_R": 0.0,
    "J09_KNEE_PITCH_R": 0.12,
    "J10_ANKLE_PITCH_R": -0.06,
    "J11_ANKLE_ROLL_R": 0.0,
    "J12_WAIST_YAW": 0.0,
    "J13_SHOULDER_PITCH_L": 0.0,
    "J14_SHOULDER_ROLL_L": 0.15,
    "J15_SHOULDER_YAW_L": 0.0,
    "J16_ELBOW_PITCH_L": -0.25,
    "J17_ELBOW_YAW_L": 0.0,
    "J18_SHOULDER_PITCH_R": 0.0,
    "J19_SHOULDER_ROLL_R": -0.15,
    "J20_SHOULDER_YAW_R": 0.0,
    "J21_ELBOW_PITCH_R": -0.25,
    "J22_ELBOW_YAW_R": 0.0,
    "J23_HEAD_YAW": 0.0,
  },
  joint_vel={".*": 0.0},
)

# Physical Parameters (based on pm.py motor specs)
# High-torque joints: Q90 motor (HIP_PITCH, HIP_ROLL, KNEE_PITCH)
ARMATURE_Q90 = 0.0453
# EFFORT_LIMIT_Q90 = 164.0
# EFFORT_LIMIT_Q90 = 147.6  # 164.0 * 0.9
# EFFORT_LIMIT_Q90 = 139.4  # 164.0 * 0.85
EFFORT_LIMIT_Q90 = 131.2  # 164.0 * 0.8
VELOCITY_LIMIT_Q90 = 26.3

# Low-torque joints: Q25 motor (HIP_YAW, ANKLE, WAIST, SHOULDER, ELBOW, HEAD)
ARMATURE_Q25 = 0.0067
EFFORT_LIMIT_Q25 = 52.0
# EFFORT_LIMIT_Q25 = 46.8 # 52.0 * 0.9
# EFFORT_LIMIT_Q25 = 44.2  # 52.0 * 0.85
# EFFORT_LIMIT_Q25 = 41.6  # 52.0 * 0.8
VELOCITY_LIMIT_Q25 = 35.2

# Control parameters: 10Hz natural frequency with critical damping
NATURAL_FREQ = 10.0 * 2.0 * 3.1415926535
DAMPING_RATIO = 2.0

# Calculate stiffness and damping based on natural frequency and damping ratio
STIFFNESS_Q90 = ARMATURE_Q90 * NATURAL_FREQ**2  # ≈ 178.5
STIFFNESS_Q25 = ARMATURE_Q25 * NATURAL_FREQ**2  # ≈ 26.4
DAMPING_Q90 = 2.0 * DAMPING_RATIO * ARMATURE_Q90 * NATURAL_FREQ  # ≈ 11.4
DAMPING_Q25 = 2.0 * DAMPING_RATIO * ARMATURE_Q25 * NATURAL_FREQ  # ≈ 1.69

# Actuator groupings: values matched to pm.py configuration
PM_ACTUATOR_HIP_PITCH_KNEE = BuiltinPositionActuatorCfg(
  joint_names_expr=(
    "J00_HIP_PITCH_L",
    "J06_HIP_PITCH_R",
    "J03_KNEE_PITCH_L",
    "J09_KNEE_PITCH_R",
  ),
  effort_limit=EFFORT_LIMIT_Q90,
  armature=ARMATURE_Q90,
  stiffness=STIFFNESS_Q90,
  damping=DAMPING_Q90,
)

PM_ACTUATOR_HIP_ROLL = BuiltinPositionActuatorCfg(
  joint_names_expr=("J01_HIP_ROLL_L", "J07_HIP_ROLL_R"),
  effort_limit=EFFORT_LIMIT_Q90,
  armature=ARMATURE_Q90,
  stiffness=STIFFNESS_Q90,
  damping=DAMPING_Q90,
)

PM_ACTUATOR_HIP_YAW = BuiltinPositionActuatorCfg(
  joint_names_expr=("J02_HIP_YAW_L", "J08_HIP_YAW_R"),
  effort_limit=EFFORT_LIMIT_Q25,
  armature=ARMATURE_Q25,
  stiffness=STIFFNESS_Q25,
  damping=DAMPING_Q25,
)

PM_ACTUATOR_ANKLES = BuiltinPositionActuatorCfg(
  joint_names_expr=(
    "J04_ANKLE_PITCH_L",
    "J05_ANKLE_ROLL_L",
    "J10_ANKLE_PITCH_R",
    "J11_ANKLE_ROLL_R",
  ),
  effort_limit=EFFORT_LIMIT_Q25,
  armature=ARMATURE_Q25,
  stiffness=STIFFNESS_Q25,
  damping=0.5,  # Lower damping for ankle compliance (from pm.py)
)

PM_ACTUATOR_WAIST_YAW = BuiltinPositionActuatorCfg(
  joint_names_expr=("J12_WAIST_YAW",),
  effort_limit=EFFORT_LIMIT_Q25,
  armature=ARMATURE_Q25,
  stiffness=STIFFNESS_Q25,
  damping=DAMPING_Q25,
)

PM_ACTUATOR_ARMS = BuiltinPositionActuatorCfg(
  joint_names_expr=(
    "J13_SHOULDER_PITCH_L",
    "J14_SHOULDER_ROLL_L",
    "J15_SHOULDER_YAW_L",
    "J16_ELBOW_PITCH_L",
    "J17_ELBOW_YAW_L",
    "J18_SHOULDER_PITCH_R",
    "J19_SHOULDER_ROLL_R",
    "J20_SHOULDER_YAW_R",
    "J21_ELBOW_PITCH_R",
    "J22_ELBOW_YAW_R",
  ),
  effort_limit=EFFORT_LIMIT_Q25,
  armature=ARMATURE_Q25,
  stiffness=STIFFNESS_Q25,
  damping=DAMPING_Q25,
)

# Head actuator to reach 24 total controls (match motion with head channel)
PM_ACTUATOR_HEAD = BuiltinPositionActuatorCfg(
  joint_names_expr=("J23_HEAD_YAW",),
  effort_limit=EFFORT_LIMIT_Q25,
  armature=ARMATURE_Q25,
  stiffness=STIFFNESS_Q25,
  damping=DAMPING_Q25,
)

# Collision: all robot collision geoms use prefix `collision_*` (serial_links + base lower in
# serial_pm_v2). `solref` lists every geom explicitly so you can override one link without a
# catch-all (e.g. add SOLREF_CONTACT_HEAD = (...) and set collision_head1 to it).
# solref = (timeconst, dampratio)  larger timeconst => softer
# solimp = (d0, dmax, width)  larger width => thicker compliant layer
SOLIMP_CONTACT_SOFT_6mm = (0.9, 0.95, 0.001)  # 6 mm compliant layer
SOLREF_CONTACT_SOFT_6mm = (0.02, 1.0)
SOLIMP_PROTECTIVE_FINETUNE = SOLIMP_CONTACT_SOFT_6mm
SOLREF_PROTECTIVE_FINETUNE = SOLREF_CONTACT_SOFT_6mm
# default solref
SOLIMP_CONTACT_DEFAULT = (0.9, 0.95, 0.001)  # MuJoCo 默认 0.9, 0.95, 0.001
SOLREF_CONTACT_DEFAULT = (0.005, 1.0) # MuJoCo 默认 0.02, 1.0
# Sole + toe contact (not ankle proxy spheres).
SOLIMP_CONTACT_FOOT = (0.9, 0.95, 0.023)
SOLREF_CONTACT_FOOT = (0.0005, 1.0)
# PM_FEET_ONLY_COLLISION = CollisionCfg(
#   geom_names_expr=[
#     r"^collision_left_foot$",
#     r"^collision_left_foot_toe$",
#     r"^collision_right_foot$",
#     r"^collision_right_foot_toe$",
#   ],
#   contype=0,
#   conaffinity=1,
#   condim=3,
#   priority=1,
#   friction=(0.6,),
#   disable_other_geoms=False,
# )

PM_NAMED_FULL_COLLISION = CollisionCfg(
  geom_names_expr=(r"^collision_",),
  condim={
    r"^collision_left_foot$": 3,
    r"^collision_left_foot_toe$": 3,
    r"^collision_right_foot$": 3,
    r"^collision_right_foot_toe$": 3,
  },
  priority={
    r"^collision_left_foot$": 1,
    r"^collision_left_foot_toe$": 1,
    r"^collision_right_foot$": 1,
    r"^collision_right_foot_toe$": 1,
  },
  friction={
    r"^collision_left_foot$": (0.6,),
    r"^collision_left_foot_toe$": (0.6,),
    r"^collision_right_foot$": (0.6,),
    r"^collision_right_foot_toe$": (0.6,),
  },
  # solimp={
  #   r"^collision_left_foot$": (0.1, 0.95, 0.00023),
  #   r"^collision_left_foot_toe$": (0.1, 0.95, 0.00023),
  #   r"^collision_right_foot$": (0.1, 0.95, 0.00023),
  #   r"^collision_right_foot_toe$": (0.1, 0.95, 0.00023),
  # },
  # solref={
  #   r"^collision_left_foot$": (0.002, 0.6),
  #   r"^collision_left_foot_toe$":  (0.002, 0.6),
  #   r"^collision_right_foot$":  (0.002, 0.6),
  #   r"^collision_right_foot_toe$":  (0.002, 0.6),
  # },
  solimp={
    # --- feet (sole + toe): wide compliant layer, matches SOLREF_CONTACT_FOOT ---
    r"^collision_left_foot$": SOLIMP_CONTACT_FOOT,
    r"^collision_left_foot_toe$": SOLIMP_CONTACT_FOOT,
    r"^collision_right_foot$": SOLIMP_CONTACT_FOOT,
    r"^collision_right_foot_toe$": SOLIMP_CONTACT_FOOT,
    # --- knee / elbow: DEFAULT at spawn; see ``pm_soft_contact`` curriculum for 6mm ---
    r"^collision_left_knee_pitch$": SOLIMP_CONTACT_DEFAULT,
    r"^collision_right_knee_pitch$": SOLIMP_CONTACT_DEFAULT,
    r"^collision_left_elbow_pitch$": SOLIMP_CONTACT_DEFAULT,
    r"^collision_left_elbow_capsule$": SOLIMP_CONTACT_DEFAULT,
    r"^collision_right_elbow_pitch$": SOLIMP_CONTACT_DEFAULT,
    r"^collision_right_elbow_capsule$": SOLIMP_CONTACT_DEFAULT,
    
    # --- SOLIMP_CONTACT_DEFAULT (everything else) ---
    r"^collision_base_lower$": SOLIMP_CONTACT_DEFAULT,
    r"^collision_head1$": SOLIMP_CONTACT_DEFAULT,
    r"^collision_left_elbow_end$": SOLIMP_CONTACT_DEFAULT,
    r"^collision_left_elbow_yaw$": SOLIMP_CONTACT_DEFAULT,
    r"^collision_left_hip$": SOLIMP_CONTACT_DEFAULT,
    r"^collision_left_hip_roll$": SOLIMP_CONTACT_DEFAULT,
    r"^collision_left_hip_yaw$": SOLIMP_CONTACT_DEFAULT,
    r"^collision_left_knee1$": SOLIMP_CONTACT_DEFAULT,
    r"^collision_left_shoulder_yaw$": SOLIMP_CONTACT_DEFAULT,
    r"^collision_left_shoulder_roll$": SOLIMP_CONTACT_DEFAULT,
    r"^collision_left_shoulder_roll1$": SOLIMP_CONTACT_DEFAULT,
    r"^collision_right_elbow_end$": SOLIMP_CONTACT_DEFAULT,
    r"^collision_right_elbow_yaw$": SOLIMP_CONTACT_DEFAULT,
    r"^collision_right_hip$": SOLIMP_CONTACT_DEFAULT,
    r"^collision_right_hip_roll$": SOLIMP_CONTACT_DEFAULT,
    r"^collision_right_hip_yaw$": SOLIMP_CONTACT_DEFAULT,
    r"^collision_right_knee1$": SOLIMP_CONTACT_DEFAULT,
    r"^collision_right_shoulder_yaw$": SOLIMP_CONTACT_DEFAULT,
    r"^collision_right_shoulder_roll$": SOLIMP_CONTACT_DEFAULT,
    r"^collision_right_shoulder_roll1$": SOLIMP_CONTACT_DEFAULT,
    r"^collision_torso_upper$": SOLIMP_CONTACT_DEFAULT,
  },
  # solimp={
  #   r"^collision_left_foot$": (0.95, 0.95, 0.01),
  #   r"^collision_left_foot_toe$": (0.95, 0.95, 0.01),
  #   r"^collision_right_foot$": (0.95, 0.95, 0.01),
  #   r"^collision_right_foot_toe$": (0.95, 0.95, 0.01),
  # },
  # solref={
  #   r"^collision_left_foot$": (0.0005, 0.9),
  #   r"^collision_left_foot_toe$": (0.0005, 0.9),
  #   r"^collision_right_foot$": (0.0005, 0.9),
  #   r"^collision_right_foot_toe$": (0.0005, 0.9),
  # },
  solref={
    # --- knee / elbow: DEFAULT at spawn; see ``pm_soft_contact`` curriculum for 6mm ---
    r"^collision_left_knee_pitch$": SOLREF_CONTACT_DEFAULT,
    r"^collision_right_knee_pitch$": SOLREF_CONTACT_DEFAULT,
    r"^collision_left_elbow_pitch$": SOLREF_CONTACT_DEFAULT,
    r"^collision_left_elbow_capsule$": SOLREF_CONTACT_DEFAULT,
    r"^collision_right_elbow_pitch$": SOLREF_CONTACT_DEFAULT,
    r"^collision_right_elbow_capsule$": SOLREF_CONTACT_DEFAULT,
    # --- feet (sole + toe) ---
    r"^collision_left_foot$": SOLREF_CONTACT_FOOT,
    r"^collision_left_foot_toe$": SOLREF_CONTACT_FOOT,
    r"^collision_right_foot$": SOLREF_CONTACT_FOOT,
    r"^collision_right_foot_toe$": SOLREF_CONTACT_FOOT,
    # --- SOLREF_CONTACT_DEFAULT (everything else; edit one line to tune a single link) ---
    r"^collision_base_lower$": SOLREF_CONTACT_DEFAULT,
    r"^collision_head1$": SOLREF_CONTACT_DEFAULT,
    r"^collision_left_elbow_end$": SOLREF_CONTACT_DEFAULT,
    r"^collision_left_elbow_yaw$": SOLREF_CONTACT_DEFAULT,
    r"^collision_left_hip$": SOLREF_CONTACT_DEFAULT,
    r"^collision_left_hip_roll$": SOLREF_CONTACT_DEFAULT,
    r"^collision_left_shoulder_roll$": SOLREF_CONTACT_DEFAULT,
    r"^collision_left_shoulder_roll1$": SOLREF_CONTACT_DEFAULT,
    r"^collision_right_elbow_end$": SOLREF_CONTACT_DEFAULT,
    r"^collision_right_elbow_yaw$": SOLREF_CONTACT_DEFAULT,
    r"^collision_right_hip$": SOLREF_CONTACT_DEFAULT,
    r"^collision_right_hip_roll$": SOLREF_CONTACT_DEFAULT,
    r"^collision_right_shoulder_roll$": SOLREF_CONTACT_DEFAULT,
    r"^collision_right_shoulder_roll1$": SOLREF_CONTACT_DEFAULT,
    r"^collision_torso_upper$": SOLREF_CONTACT_DEFAULT,
    r"^collision_left_shoulder_yaw$": SOLREF_CONTACT_DEFAULT,
    r"^collision_right_shoulder_yaw$": SOLREF_CONTACT_DEFAULT,
    r"^collision_left_hip_yaw$": SOLREF_CONTACT_DEFAULT,
    r"^collision_right_hip_yaw$": SOLREF_CONTACT_DEFAULT,
    r"^collision_left_knee1$": SOLREF_CONTACT_DEFAULT,
    r"^collision_right_knee1$": SOLREF_CONTACT_DEFAULT,
  },
  # solimp="0.9 0.95" solimp="0.0005, 1"
  disable_other_geoms=False,
)

PM_ARTICULATION = EntityArticulationInfoCfg(
  actuators=(
    PM_ACTUATOR_HIP_PITCH_KNEE,
    PM_ACTUATOR_HIP_ROLL,
    PM_ACTUATOR_HIP_YAW,
    PM_ACTUATOR_ANKLES,
    PM_ACTUATOR_WAIST_YAW,
    PM_ACTUATOR_ARMS,
    PM_ACTUATOR_HEAD,
  ),
  soft_joint_pos_limit_factor=0.9,
)

# Indices into `Entity.actuators` for actuator groups that use EFFORT_LIMIT_Q25
# (same order as PM_ARTICULATION.actuators above).
PM_Q25_ACTUATOR_INDICES: tuple[int, ...] = (2, 3, 4, 5, 6)

# Protective finetune geoms (aligned with ``PM_PROTECTIVE_BODY_NAMES``).
PM_PROTECTIVE_FINETUNE_GEOM_NAMES_EXPR: tuple[str, ...] = (
  r"^collision_(left|right)_knee_pitch$",
  r"^collision_(left|right)_elbow_(pitch|capsule)$",
  r"^collision_(left|right)_hip$",
)

PM_PROTECTIVE_BODY_NAMES: tuple[str, ...] = (
  "LINK_KNEE_PITCH_L",
  "LINK_KNEE_PITCH_R",
  "LINK_ELBOW_PITCH_L",
  "LINK_ELBOW_PITCH_R",
  "LINK_HIP_PITCH_L",
  "LINK_HIP_PITCH_R",
)

PM_PROTECTIVE_FINETUNE_COLLISION = CollisionCfg(
  geom_names_expr=PM_PROTECTIVE_FINETUNE_GEOM_NAMES_EXPR,
  priority=1,
  solimp=SOLIMP_PROTECTIVE_FINETUNE,
  solref=SOLREF_PROTECTIVE_FINETUNE,
  disable_other_geoms=False,
)

PM_ROBOT_CFG = EntityCfg(
  init_state=PM_HOME_KEYFRAME,
  collisions=(PM_NAMED_FULL_COLLISION,),
  spec_fn=get_spec,
  articulation=PM_ARTICULATION,
)

PM_PROTECTIVE_FINETUNE_ROBOT_CFG = replace(
  PM_ROBOT_CFG,
  collisions=PM_ROBOT_CFG.collisions + (PM_PROTECTIVE_FINETUNE_COLLISION,),
)

# Action scaling similar to @unitree_g1
# ros2-sim (engineai_ros2 "mesh" collision model) geometry: limb/pelvis collisions are the
# link STL meshes (convex hulls) instead of primitives; feet boxes, hand spheres, head and
# torso meshes are unchanged. Policies trained on the primitive model fail ros2 S1 pushes
# (con2: 130/392 >=400N) but pass when ros2 uses the primitive model (2/79), 2026-11-25.
PM_ROS2_MESH_BODIES: tuple[str, ...] = tuple(
  f"LINK_{n}_{s}"
  for s in ("L", "R")
  for n in ("HIP_PITCH", "HIP_ROLL", "HIP_YAW", "KNEE_PITCH", "SHOULDER_PITCH",
            "SHOULDER_ROLL", "SHOULDER_YAW", "ELBOW_PITCH", "ELBOW_YAW")
) + ("LINK_BASE",)
_KEEP_PRIMITIVES = re.compile(r"^collision_(left|right)_(foot|foot_toe|elbow_end)$")


def get_spec_ros2_geom() -> mujoco.MjSpec:
  spec = get_spec()
  for g in list(spec.geoms):
    if (g.name.startswith("collision_") and g.parent.name in PM_ROS2_MESH_BODIES
        and not _KEEP_PRIMITIVES.match(g.name)):
      spec.delete(g)
  for b in PM_ROS2_MESH_BODIES:
    body = spec.body(b)
    body.add_geom(name=f"collision_mesh_{b}", type=mujoco.mjtGeom.mjGEOM_MESH, meshname=b,
                  contype=1, conaffinity=1, group=3)
  return spec


PM_ROS2_GEOM_COLLISION = replace(
  PM_NAMED_FULL_COLLISION,
  solimp={**PM_NAMED_FULL_COLLISION.solimp, r"^collision_mesh_": SOLIMP_CONTACT_DEFAULT},
  solref={**PM_NAMED_FULL_COLLISION.solref, r"^collision_mesh_": SOLREF_CONTACT_DEFAULT},
)

PM_ROS2_GEOM_ROBOT_CFG = replace(
  PM_ROBOT_CFG, spec_fn=get_spec_ros2_geom, collisions=(PM_ROS2_GEOM_COLLISION,)
)

# Full ros2-sim contact model: mesh geometry + ros2 contact parameters
# (serial_pm_v2_mesh.xml: body condim 6, friction 1, solimp 0.9 0.95, solref 0.0005;
#  feet solimp 0.93 0.97 0.001, solref 0.001, margin 0.0015). MuJoCo clamps solref
#  timeconst to >= 2*timestep, so the stiffness only takes effect at small dt.
def get_spec_ros2_contact() -> mujoco.MjSpec:
  spec = get_spec_ros2_geom()
  for g in spec.geoms:
    if g.name.startswith("collision_") and re.search(r"_foot(_toe)?$", g.name):
      g.margin = 0.0015
  return spec


_FOOT = r"^collision_(left|right)_foot(_toe)?$"
PM_ROS2_CONTACT_COLLISION = CollisionCfg(
  geom_names_expr=(r"^collision_",),
  condim=6,
  priority={_FOOT: 1},
  friction=(1.0, 0.005, 0.0001),
  solimp={_FOOT: (0.93, 0.97, 0.001), r"^collision_(?!(left|right)_foot)": (0.9, 0.95, 0.001)},
  solref={_FOOT: (0.001, 1.0), r"^collision_(?!(left|right)_foot)": (0.0005, 1.0)},
)

PM_ROS2_CONTACT_ROBOT_CFG = replace(
  PM_ROBOT_CFG, spec_fn=get_spec_ros2_contact, collisions=(PM_ROS2_CONTACT_COLLISION,)
)

# Protector pads (user, 2026-11-27). Front fall: knee pad = lower 1/3 of the hip_yaw
# (thigh) cylinder + knee joint cylinder + upper 1/2 of the knee1 (shin) box, and the
# elbow pad = shoulder_yaw + elbow_pitch geoms. Back fall: hip pad = hip_pitch + hip_roll
# geoms, and the elbow pad. The hip_yaw / knee1 primitives are split along their axis
# into a non-pad part (keeps the name) and a "<name>_pad" part; the union is unchanged,
# so the physics is identical to PM_ROBOT_CFG.
PM_LEG_PAD_GEOMS: tuple[str, ...] = tuple(
  f"collision_{s}_{n}" for s in ("left", "right")
  for n in ("hip_yaw_pad", "knee_pitch", "knee1_pad", "hip", "hip_roll")
)
PM_ARM_PAD_GEOMS: tuple[str, ...] = tuple(
  f"collision_{s}_{n}" for s in ("left", "right")
  for n in ("shoulder_yaw", "elbow_pitch", "elbow_capsule")
)


def _split_geom(spec: mujoco.MjSpec, name: str, keep_frac: float, pad_at_low_z: bool) -> None:
  import numpy as np

  g = [x for x in spec.geoms if x.name == name][0]
  q = np.array(g.quat, float)
  q /= np.linalg.norm(q)
  R = np.zeros(9)
  mujoco.mju_quat2Mat(R, q)
  R = R.reshape(3, 3)
  k = 1 if g.type == mujoco.mjtGeom.mjGEOM_CYLINDER else 2
  h = float(g.size[k])
  h_keep, h_pad = h * keep_frac, h * (1.0 - keep_frac)
  c = np.array(g.pos, float)
  sgn = -1.0 if pad_at_low_z else 1.0
  pad = g.parent.add_geom(
    name=name + "_pad", type=g.type, quat=q, pos=c + R @ np.array([0, 0, sgn * (h - h_pad)]),
    contype=g.contype, conaffinity=g.conaffinity, group=g.group, friction=g.friction,
    condim=g.condim, solref=g.solref, solimp=g.solimp,
  )
  size = np.array(g.size, float)
  size[k] = h_pad
  pad.size = size
  size = np.array(g.size, float)
  size[k] = h_keep
  g.size = size
  g.pos = c + R @ np.array([0, 0, -sgn * (h - h_keep)])


def get_spec_pads() -> mujoco.MjSpec:
  spec = get_spec()
  for side in ("left", "right"):
    _split_geom(spec, f"collision_{side}_hip_yaw", keep_frac=2.0 / 3.0, pad_at_low_z=True)
    _split_geom(spec, f"collision_{side}_knee1", keep_frac=0.5, pad_at_low_z=False)
  return spec


def _with_pad_patterns(d: dict) -> dict:
  out = dict(d)
  for k, v in d.items():
    for n in ("hip_yaw", "knee1"):
      if k.endswith(f"_{n}$"):
        out[k[:-1] + "_pad$"] = v
  return out


PM_PAD_COLLISION = replace(
  PM_NAMED_FULL_COLLISION,
  solimp=_with_pad_patterns(PM_NAMED_FULL_COLLISION.solimp),
  solref=_with_pad_patterns(PM_NAMED_FULL_COLLISION.solref),
)
PM_PAD_ROBOT_CFG = replace(PM_ROBOT_CFG, spec_fn=get_spec_pads, collisions=(PM_PAD_COLLISION,))


def get_spec_pads_arm() -> mujoco.MjSpec:
  """Pads + an upper-arm (elbow pad) cylinder sized like the ros2 SHOULDER_YAW mesh
  (r 0.041, z -0.145..0): mjlab's own shoulder_yaw geom is a flat disc that almost never
  touches the ground, so the elbow-pad landing could not be learned (timely elbow-pad
  contact 1.9% in ft12pads)."""
  spec = get_spec_pads()
  for side in ("left", "right"):
    g = [x for x in spec.geoms if x.name == f"collision_{side}_shoulder_yaw"][0]
    g.size = [0.041, 0.072, 0.0]
    g.pos = [0.0, 0.0, -0.073]
  return spec


PM_PAD_ARM_ROBOT_CFG = replace(PM_PAD_ROBOT_CFG, spec_fn=get_spec_pads_arm)

##
# ros2 acceptance-simulator physics (engineai_ros2 src/simulation/<sim>/assets/resource/
# pm_v2_mesh.xml, collision_model_type "mesh", + sim_manager's runtime solref_6mm preset).
# See docs/fall_ros2_physics.md. Kinematics / inertias / meshes of the other links are
# identical to the mjlab model (checked by scripts_eval/ros2phys_compare_models.py).
##

# ros2 collision-geom defaults (serial_pm_v2_mesh.xml class "collision"); solref_6mm in
# pm_v2.yaml ([0.0005, 1.0]) rewrites the same value onto elbow/knee/hip-yaw/shoulder-yaw.
ROS2_CONTACT_FRICTION = (1.0, 0.005, 0.0001)
ROS2_CONTACT_SOLREF = (0.0005, 1.0)
ROS2_CONTACT_SOLIMP = (0.9, 0.95, 0.001, 0.5, 2.0)  # + MuJoCo default midpoint / power
ROS2_FOOT_SOLREF = (0.001, 1.0)
ROS2_FOOT_SOLIMP = (0.93, 0.97, 0.001, 0.5, 2.0)
ROS2_FOOT_MARGIN = 0.0015
# Floor (environment/ground.xml): plane, condim 3, friction 1 (MuJoCo defaults otherwise),
# conaffinity 15 so that the base (contype 4) and hip-pitch (contype 8) groups touch it.
ROS2_FLOOR_CONAFFINITY = 15

# Bodies whose collision geom is the link's STL (convex hull), with (contype, conaffinity).
# BASE is group 4 and HIP_PITCH group 8: they only touch the floor (and, for the hips, each
# other); every other link is group 1 (collides with the floor and with non-adjacent links).
# ANKLE_PITCH has contype 0, ANKLE_ROLL no collision geom (feet are boxes on LINK_FOOT_*).
PM_ROS2_PHYS_MESH_BODIES: dict[str, tuple[int, int]] = {
  "LINK_BASE": (4, 4),
  "LINK_HIP_PITCH_L": (8, 8), "LINK_HIP_PITCH_R": (8, 8),
  **{f"LINK_{n}_{s}": (1, 1) for s in ("L", "R") for n in (
    "HIP_ROLL", "HIP_YAW", "KNEE_PITCH", "SHOULDER_PITCH", "SHOULDER_ROLL", "SHOULDER_YAW",
    "ELBOW_PITCH", "ELBOW_YAW")},
  "LINK_TORSO_YAW": (1, 1),
  "LINK_HEAD_YAW": (1, 1),
}
# ros2 uses different (lower-resolution) STLs than mjlab for these collision meshes; the
# ros2 files are copied to xmls/assets/<name>_ROS2.STL.
PM_ROS2_PHYS_OWN_MESHES: tuple[str, ...] = (
  "LINK_KNEE_PITCH_L", "LINK_KNEE_PITCH_R", "LINK_ELBOW_YAW_L", "LINK_ELBOW_YAW_R",
)
# Primitive collision geoms of the ros2 mesh model: (body, mjlab geom name, type, size, pos, quat).
_ROS2_TOE_QUAT = (0.9741537, 0.0, -0.2258863, 0.0)
PM_ROS2_PHYS_PRIMITIVES: tuple[tuple, ...] = tuple(
  (f"LINK_FOOT_{s}", f"collision_{side}_foot", "box", (0.102292353, 0.053555, 0.01),
   (0.0170, sy * 0.00166, -0.03631), (1.0, 0.0, 0.0, 0.0))
  for s, side, sy in (("L", "left", 1.0), ("R", "right", -1.0))
) + tuple(
  (f"LINK_FOOT_{s}", f"collision_{side}_foot_toe", "box", (0.028, 0.047805, 0.01),
   (0.139, 0.0, -0.0235), _ROS2_TOE_QUAT)
  for s, side in (("L", "left"), ("R", "right"))
) + tuple(
  (f"LINK_ELBOW_END_{s}", f"collision_{side}_elbow_end", "sphere", (0.045, 0.0, 0.0),
   (0.03, sy * -0.02, -0.14), (1.0, 0.0, 0.0, 0.0))
  for s, side, sy in (("L", "left", 1.0), ("R", "right", -1.0))
)


def ros2_mesh_geom_name(body: str) -> str:
  return f"collision_mesh_{body}"


# Protector pads on the ros2 mesh model: the links listed as protected in the ros2 sim
# (pm_v2.yaml protection.protected_links / link_thickness_mm) are whole meshes, so the
# pads are whole links: leg = hip pitch / roll / yaw (thigh) + knee (shin), arm = shoulder
# yaw (upper arm) + elbow pitch. (The mjlab Pads3 split thigh/shin primitives cannot be
# reproduced on a convex hull.)
PM_ROS2_LEG_PAD_GEOMS: tuple[str, ...] = tuple(
  ros2_mesh_geom_name(f"LINK_{n}_{s}") for s in ("L", "R")
  for n in ("HIP_YAW", "KNEE_PITCH", "HIP_PITCH", "HIP_ROLL")
)
PM_ROS2_ARM_PAD_GEOMS: tuple[str, ...] = tuple(
  ros2_mesh_geom_name(f"LINK_{n}_{s}") for s in ("L", "R")
  for n in ("SHOULDER_YAW", "ELBOW_PITCH")
)


def get_spec_ros2_phys() -> mujoco.MjSpec:
  """mjlab PM1 spec with exactly the ros2 mesh-model collision geoms and contact params."""
  # pm01.xml + the *_ROS2 meshes (meshes added with spec.add_mesh are not found after the
  # scene attaches the entity, so they are declared in XML).
  spec = get_spec(PM_XML.parent / "pm01_ros2phys.xml")
  for g in list(spec.geoms):
    if g.contype != 0 or g.conaffinity != 0 or g.name.startswith("collision_"):
      spec.delete(g)
  common = dict(group=3, condim=6, friction=ROS2_CONTACT_FRICTION, solmix=1.0, priority=0)
  for b, (ct, ca) in PM_ROS2_PHYS_MESH_BODIES.items():
    spec.body(b).add_geom(
      name=ros2_mesh_geom_name(b), type=mujoco.mjtGeom.mjGEOM_MESH,
      meshname=f"{b}_ROS2" if b in PM_ROS2_PHYS_OWN_MESHES else b,
      contype=ct, conaffinity=ca, solref=ROS2_CONTACT_SOLREF, solimp=ROS2_CONTACT_SOLIMP,
      margin=0.0, **common,
    )
  for body, name, typ, size, pos, quat in PM_ROS2_PHYS_PRIMITIVES:
    foot = typ == "box"
    spec.body(body).add_geom(
      name=name,
      type=mujoco.mjtGeom.mjGEOM_BOX if foot else mujoco.mjtGeom.mjGEOM_SPHERE,
      size=size, pos=pos, quat=quat, contype=1, conaffinity=1,
      solref=ROS2_FOOT_SOLREF if foot else ROS2_CONTACT_SOLREF,
      solimp=ROS2_FOOT_SOLIMP if foot else ROS2_CONTACT_SOLIMP,
      margin=ROS2_FOOT_MARGIN if foot else 0.0, **common,
    )
  return spec


def ros2_floor_spec_fn(spec: mujoco.MjSpec) -> None:
  """Scene ``spec_fn`` part: floor plane contact params as in the ros2 ground.xml (trip
  steps on the terrain body keep MuJoCo defaults, contype/conaffinity 1, as the ros2
  pm_v2_mesh_trip_*.xml box does)."""
  for g in spec.body("terrain").geoms:
    g.condim = 3
    g.friction = ROS2_CONTACT_FRICTION
    g.solref = (0.02, 1.0)
    g.solimp = (0.9, 0.95, 0.001, 0.5, 2.0)
    g.margin = 0.0
    g.priority = 0
    g.contype = 1
    g.conaffinity = ROS2_FLOOR_CONAFFINITY if g.type == mujoco.mjtGeom.mjGEOM_PLANE else 1


# ros2 actuation (serial_pm_v2_mesh.xml + interface_example rl_basic_param_AMP.yaml):
# the sim applies tau = kp (q_des - q) - kd qd every 2 ms (motor ctrlrange 164 / 61 N m),
# joints have armature 0.045325 (Q90) / 0.039175 (Q25), damping 0.6, frictionloss 0.8.
# The controller (100 Hz) clips q_des so that |tau| <= 131.2 / 36.4 at its tick
# (ApplyTorqueLimits); that clip is the ``Ros2TorqueClipJointPositionAction`` in the fall
# task, the 164 / 61 limits are the actuator force ranges here.
ROS2_KP_Q90, ROS2_KP_Q25 = 178.8, 26.5
ROS2_KD_Q90, ROS2_KD_Q25, ROS2_KD_ANKLE = 11.4, 1.7, 0.5
ROS2_ARMATURE_Q90, ROS2_ARMATURE_Q25 = 0.045325, 0.039175
ROS2_FRICTIONLOSS = 0.8
ROS2_SIM_TORQUE_Q90, ROS2_SIM_TORQUE_Q25 = 164.0, 61.0
ROS2_CLIP_TORQUE_Q90 = 131.2  # rl_basic_param_AMP.yaml max_torque_joint (Q25: 0.7 * 52 = 36.4)


def _ros2_actuator(a: BuiltinPositionActuatorCfg) -> BuiltinPositionActuatorCfg:
  q90 = a.effort_limit is not None and a.effort_limit > 100.0
  ankle = a is PM_ACTUATOR_ANKLES
  return replace(
    a,
    stiffness=ROS2_KP_Q90 if q90 else ROS2_KP_Q25,
    damping=ROS2_KD_Q90 if q90 else (ROS2_KD_ANKLE if ankle else ROS2_KD_Q25),
    effort_limit=ROS2_SIM_TORQUE_Q90 if q90 else ROS2_SIM_TORQUE_Q25,
    armature=ROS2_ARMATURE_Q90 if q90 else ROS2_ARMATURE_Q25,
    frictionloss=ROS2_FRICTIONLOSS,
  )


# Same actuator group order as PM_ARTICULATION (PM_Q25_ACTUATOR_INDICES stay valid).
PM_ROS2_ARTICULATION = replace(
  PM_ARTICULATION, actuators=tuple(_ros2_actuator(a) for a in PM_ARTICULATION.actuators)
)

PM_ROS2_PHYS_ROBOT_CFG = EntityCfg(
  init_state=PM_HOME_KEYFRAME,
  collisions=(),
  spec_fn=get_spec_ros2_phys,
  articulation=PM_ROS2_ARTICULATION,
)

PM_ACTION_SCALE: dict[str, float] = {}
for a in PM_ARTICULATION.actuators:
  assert isinstance(a, BuiltinPositionActuatorCfg)
  e = a.effort_limit
  s = a.stiffness
  names = a.joint_names_expr
  assert e is not None
  for n in names:
    PM_ACTION_SCALE[n] = 0.25 * e / s

if __name__ == "__main__":
  import mujoco.viewer as viewer
  from mjlab.entity.entity import Entity

  robot = Entity(PM_ROBOT_CFG)
  viewer.launch(robot.spec.compile())
