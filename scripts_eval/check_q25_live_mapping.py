"""Check live group-to-control mapping, GPU torque caps and equal action scales."""

import argparse
import json
from pathlib import Path

import numpy as np


def main():
  parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True)
  args=parser.parse_args()
  import mjlab.tasks  # noqa: F401
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.tasks.fall.config.pm1.gravity_scratch import gravity_scratch_env_cfg
  from mjlab.asset_zoo.robots.engineai_pm01.pm01_8 import PM_ACTION_SCALE,PM_Q25_ACTUATOR_INDICES
  reports=[]
  for fraction in (.5,.8):
    cfg=gravity_scratch_env_cfg(q25_fraction=fraction);cfg.scene.num_envs=1
    env=ManagerBasedRlEnv(cfg=cfg,device='cuda:0');env.reset()
    entity=env.scene['robot'];m=env.sim.mj_model
    controls=sorted({int(cid) for g in PM_Q25_ACTUATOR_INDICES
                     for cid in entity.actuators[g].ctrl_ids.cpu().tolist()})
    names=[m.joint(int(m.actuator_trnid[c,0])).name.split('/')[-1] for c in controls]
    assert len(controls)==18 and len(set(names))==18
    expected=52.*fraction
    np.testing.assert_allclose(m.actuator_forcerange[controls],np.tile([-expected,expected],(18,1)))
    gpu=env.sim.model.actuator_forcerange[0,controls].detach().cpu().numpy()
    np.testing.assert_allclose(gpu,np.tile([-expected,expected],(18,1)),atol=1e-5)
    q90=sorted(set(range(m.nu))-set(controls))
    np.testing.assert_allclose(m.actuator_forcerange[q90],np.tile([-131.2,131.2],(6,1)))
    term=env.action_manager.get_term('joint_pos')
    actual=term._scale[0].detach().cpu().numpy()
    wanted=np.array([PM_ACTION_SCALE[n]*(.5 if n in names else 1.) for n in term._joint_names])
    np.testing.assert_allclose(actual,wanted,rtol=1e-6,atol=1e-7)
    reports.append(dict(fraction=fraction,q25_nm=expected,q25_controls=controls,q25_joints=names,
                        joint_order=term._joint_names,position_scales=actual.tolist(),
                        q90_controls=q90,q90_limits=m.actuator_forcerange[q90].tolist()))
    env.close()
  assert reports[0]['position_scales']==reports[1]['position_scales']
  args.output.parent.mkdir(parents=True,exist_ok=True)
  args.output.write_text(json.dumps(dict(status='passed',cases=reports),indent=2)+'\n')
  print('PASS: 18 Q25 / 6 Q90 controls; correct CPU/GPU limits; identical position-command scales')


if __name__=='__main__':
  main()
