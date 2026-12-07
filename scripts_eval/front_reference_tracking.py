"""Free-base PD playback in the compiled training model, without root forcing.

This is a tracking diagnostic, not an optimal-control feasibility proof. Targets
are the recorded joint positions; no reference root pose is imposed after reset.
"""

import argparse
import csv
import json
from pathlib import Path

import mujoco as mj
import numpy as np


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--output", type=Path, required=True)
  parser.add_argument('--q25-fraction', type=float, choices=(.5,.8), default=.5)
  parser.add_argument('--model', type=Path, help='Reuse a validated compiled model for a paired CPU comparison')
  args = parser.parse_args()
  import mjlab.tasks  # noqa: F401
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.tasks.fall.config.pm1.two_stage import two_stage_env_cfg
  from mjlab.utils.motion_resampling import resample_motion_arrays
  from mjlab.asset_zoo.robots.engineai_pm01.pm01_8 import (
    EFFORT_LIMIT_Q25, EFFORT_LIMIT_Q90, PM_ARTICULATION, PM_Q25_ACTUATOR_INDICES, get_spec)

  cfg = two_stage_env_cfg(1)
  cfg.scene.num_envs = 1
  env = None if args.model else ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
  m = mj.MjModel.from_binary_path(str(args.model)) if args.model else env.sim.mj_model
  args.output.mkdir(parents=True, exist_ok=True)
  # Group indices are NOT compiled control indices. Resolve each joint by name.
  q25_names = {name for group in PM_Q25_ACTUATOR_INDICES
               for name in PM_ARTICULATION.actuators[group].joint_names_expr}
  joints = m.actuator_trnid[:, 0]
  controlled_names = [m.joint(int(j)).name.split('/')[-1] for j in joints]
  q25 = np.asarray([a for a,name in enumerate(controlled_names) if name in q25_names])
  if len(q25) != 18: raise ValueError(f'Expected 18 Q25 controls, got {len(q25)}')
  q90 = sorted(set(range(m.nu))-set(q25.tolist()))
  np.testing.assert_allclose(m.actuator_forcerange[q90],np.tile([-EFFORT_LIMIT_Q90,EFFORT_LIMIT_Q90],(6,1)))
  source_model = get_spec().compile()
  reference_names = [source_model.joint(j).name for j in range(source_model.njnt)
                     if source_model.jnt_type[j] == mj.mjtJoint.mjJNT_HINGE]
  reference_indices = np.asarray([reference_names.index(name) for name in controlled_names])
  if sorted(reference_indices.tolist())!=list(range(24)):
    raise ValueError('Reference joints must map one-to-one to compiled control joints')
  limit = EFFORT_LIMIT_Q25 * args.q25_fraction
  m.actuator_forcelimited[q25] = 1
  m.actuator_forcerange[q25] = (-limit, limit)
  for a in q25:
    j = m.actuator_trnid[a, 0]
    m.jnt_actfrclimited[j] = 1
    m.jnt_actfrcrange[j] = (-limit, limit)
  qadr, vadr = m.jnt_qposadr[joints], m.jnt_dofadr[joints]
  names = ("LINK_HEAD_YAW", "LINK_TORSO_YAW", "LINK_ELBOW_END_L", "LINK_ELBOW_END_R")
  bodies = {m.body(i).name.split("/")[-1]: i for i in range(m.nbody)}
  vulnerable = {bodies[n]: k for k, n in enumerate(names)}
  root = Path(__file__).resolve().parents[1]
  summaries, traces = [], []
  for folder in ("pm_fall4:v0", "pm_fall4_handlift:v0"):
    for direction in ("Front", "LeftFront", "RightFront"):
      path = root / "motion_file" / folder / f"{direction}_3_converted.npz"
      z = resample_motion_arrays(dict(np.load(path)), .02)
      T = len(z["joint_pos"])
      heights = z["body_pos_w"][:, 0, 2]
      starts = [0]
      for drop in (.05, .20):
        ids = np.flatnonzero(heights <= heights[0] - drop)
        starts.append(int(ids[0]) if len(ids) else T // 2)
      for start_label, start in zip(("clip_start", "drop_5cm", "drop_20cm"), starts):
        d = mj.MjData(m)
        d.qpos[:3] = z["body_pos_w"][start, 0]
        d.qpos[3:7] = z["body_quat_w"][start, 0]
        d.qpos[qadr] = z["joint_pos"][start, reference_indices]
        d.qvel[:3] = z["body_lin_vel_w"][start, 0]
        rot = np.zeros(9)
        mj.mju_quat2Mat(rot, d.qpos[3:7])
        d.qvel[3:6] = rot.reshape(3, 3).T @ z["body_ang_vel_w"][start, 0]
        d.qvel[vadr] = z["joint_vel"][start, reference_indices]
        mj.mj_forward(m, d)
        peak = np.zeros(4)
        errors, root_errors, saturation = [], [], []
        valid = True
        duration = (T - 1 - start) * .02 + 1.0
        for step in range(int(round(duration / m.opt.timestep))):
          frame = min(start + int(round((step * m.opt.timestep) / .02)), T - 1)
          d.ctrl[:] = z["joint_pos"][frame, reference_indices]
          mj.mj_step(m, d)
          if not np.isfinite(d.qpos).all() or abs(d.time - (step + 1) * m.opt.timestep) > 1e-5:
            valid = False
            break
          forces = np.zeros((4, 3))
          for c in range(d.ncon):
            con = d.contact[c]
            b1, b2 = m.geom_bodyid[con.geom1], m.geom_bodyid[con.geom2]
            # Ground contacts only; self contacts are separate from acceptance.
            ground1, ground2 = m.body_weldid[b1] == 0, m.body_weldid[b2] == 0
            if not ground1 and not ground2:
              continue
            bid = int(b2 if ground1 else b1)
            if bid in vulnerable:
              wrench = np.zeros(6)
              mj.mj_contactForce(m, d, c, wrench)
              forces[vulnerable[bid]] += con.frame.reshape(3, 3)[0] * wrench[0]
          peak = np.maximum(peak, np.linalg.norm(forces, axis=1))
          error = np.sqrt(np.mean((d.qpos[qadr] - z["joint_pos"][frame, reference_indices]) ** 2))
          root_error = np.linalg.norm(d.qpos[:3] - z["body_pos_w"][frame, 0])
          sat = np.mean(np.abs(d.actuator_force[q25]) >= limit * .99)
          errors.append(error); root_errors.append(root_error); saturation.append(sat)
          if step % cfg.decimation == 0:
            traces.append(dict(folder=folder, direction=direction, start=start_label,
                               time_s=float(d.time), joint_rmse_rad=float(error),
                               root_error_m=float(root_error), q25_saturated_fraction=float(sat)))
        summary = dict(folder=folder, direction=direction, start=start_label,
                       start_frame=start, valid=valid, q25_limit_Nm=limit,
                       joint_rmse_rad=float(np.mean(errors)) if errors else None,
                       root_error_max_m=float(max(root_errors)) if root_errors else None,
                       q25_saturated_fraction=float(np.mean(saturation)) if saturation else None,
                       **{n + "_peak_N": float(f) for n, f in zip(names, peak)})
        summaries.append(summary)
        print(json.dumps(summary), flush=True)
  report = {"method": "free-base joint-position PD tracking, recorded initial velocity, no external root tracking or push; 3 start phases per clip",
            "limitation": "Tracking failure is not proof no learned policy can execute the fall. Native CPU MuJoCo uses the compiled training model; it is not the GPU solver.",
            "physics": {"dt": m.opt.timestep, "decimation": cfg.decimation,
                        "indexing_version": 2, "q25_control_indices": q25.tolist(),
                        "q25_joint_names": [controlled_names[i] for i in q25],
                        "reference_indices_in_control_order": reference_indices.tolist(),
                        "actuator_names": [m.actuator(i).name for i in range(m.nu)],
                        "gain": m.actuator_gainprm[:, 0].tolist(),
                        "force_limits": m.actuator_forcerange.tolist()}, "cases": summaries}
  (args.output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
  with (args.output / "tracking.csv").open("w") as stream:
    writer = csv.DictWriter(stream, fieldnames=traces[0].keys())
    writer.writeheader(); writer.writerows(traces)
  mj.mj_saveModel(m, str(args.output / "training_model.mjb"))
  if env is not None: env.close()


if __name__ == "__main__":
  main()
