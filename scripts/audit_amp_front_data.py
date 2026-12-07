"""Audit finite-difference conventions and freeze the front-expert input files."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil

import mujoco as mj
import numpy as np


def sha(path):
  return hashlib.sha256(path.read_bytes()).hexdigest()


def audit(path, model):
  z = dict(np.load(path))
  fps = float(np.asarray(z['fps']).reshape(-1)[0])
  if fps <= 0 or not all(np.isfinite(v).all() for v in z.values()):
    raise ValueError(f'Invalid motion: {path}')
  q, v = z['joint_pos'], z['joint_vel']
  backward = np.diff(q, axis=0) * fps
  central = np.gradient(q, 1 / fps, axis=0)
  root = np.diff(z['body_pos_w'][:, 0], axis=0) * fps
  data = mj.MjData(model)
  fk_error = 0.
  for i in range(len(q)):
    data.qpos[:3] = z['body_pos_w'][i, 0]
    data.qpos[3:7] = z['body_quat_w'][i, 0]
    data.qpos[7:] = q[i]
    mj.mj_kinematics(model, data)
    fk_error = max(fk_error, float(np.abs(data.xpos[1:] - z['body_pos_w'][i]).max()))
  angular = []
  for current, previous in zip(z['body_quat_w'][1:, 0], z['body_quat_w'][:-1, 0]):
    inverse = previous.astype(float).copy(); inverse[1:] *= -1
    delta = np.zeros(4); rate = np.zeros(3)
    mj.mju_mulQuat(delta, current.astype(float), inverse)
    mj.mju_quat2Vel(rate, delta, 1 / fps)
    angular.append(rate)
  rms = lambda value: float(np.sqrt(np.mean(np.square(value))))
  return dict(path=str(path.resolve()), sha256=sha(path), fps=fps, frames=len(q),
              shapes={k: list(a.shape) for k, a in z.items()},
              joint_backward_rmse=rms(v[1:] - backward),
              joint_backward_max=float(np.abs(v[1:] - backward).max()),
              joint_central_rmse=rms(v[1:-1] - central[1:-1]),
              root_linear_backward_rmse=rms(z['body_lin_vel_w'][1:, 0] - root),
              root_angular_world_backward_rmse=rms(z['body_ang_vel_w'][1:, 0] - angular),
              fk_body_position_max_error_m=fk_error,
              quaternion_unit_max_error=float(np.abs(np.linalg.norm(z['body_quat_w'], axis=-1) - 1).max()))


def main():
  parser = argparse.ArgumentParser()
  parser.add_argument('--output', type=Path, required=True)
  args = parser.parse_args()
  root = Path(__file__).resolve().parents[1]
  from mjlab.asset_zoo.robots.engineai_pm01.pm01_8 import get_spec
  model = get_spec().compile()
  args.output.mkdir(parents=True, exist_ok=True)
  rows, files = [], []
  for name in ('Front', 'LeftFront', 'RightFront'):
    filename = f'{name}_3_converted.npz'
    original = audit(root / 'motion_file/pm_fall4:v0' / filename, model)
    lifted_path = root / 'motion_file/pm_fall4_handlift:v0' / filename
    lifted = audit(lifted_path, model)
    if original['joint_backward_rmse'] > 1e-5:
      raise ValueError(f'Unexplained source velocity convention: {original}')
    # Handlift documents small hard-limit clipping; its velocity delta uses a
    # central derivative. Preserve that derivative, and quantify the deviation.
    if lifted['joint_backward_rmse'] > .01:
      raise ValueError(f'Unexpected handlift velocity discrepancy: {lifted}')
    for item in (original, lifted):
      if max(item['root_linear_backward_rmse'], item['root_angular_world_backward_rmse'],
             item['quaternion_unit_max_error'], item['fk_body_position_max_error_m']) > 1e-5:
        raise ValueError(f'Root convention mismatch: {item}')
    destination = args.output / filename
    if destination.exists() and sha(destination) != sha(lifted_path):
      raise RuntimeError(f'Would overwrite a different frozen expert: {destination}')
    if not destination.exists(): shutil.copy2(lifted_path, destination)
    files.append(str(destination.resolve()))
    rows.append({'original': original, 'handlift': lifted})
  report = dict(status='passed', convention='wxyz; positions m; joints rad; velocities per second; world root velocities; backward finite differences in source',
                decision='Keep original bytes. Large central-difference discrepancies do not establish damaged velocities. Small handlift derivative discrepancies arise from documented limit clipping.',
                files=files, audit=rows,
                joint_order=[model.joint(i).name for i in range(model.njnt) if model.jnt_type[i] == mj.mjtJoint.mjJNT_HINGE],
                body_order=[model.body(i).name for i in range(1, model.nbody)])
  (args.output / 'manifest.json').write_text(json.dumps(report, indent=2) + '\n')
  print(json.dumps(report), flush=True)


if __name__ == '__main__':
  main()
