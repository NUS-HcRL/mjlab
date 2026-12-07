# Q25 50% versus 80% controlled comparison

2026-12-07: user authorized testing 80% instead of assuming 50% is sufficient.

## Full training

Update: the user requested prioritizing80% immediately. The50% run has been
stopped, preserving its latest saved `model_11000.pt`, configs, logs and completed
5000/10000acceptance data. The80% run is now training from random initialization;
it does not load that50% checkpoint. One32GB GPU cannot hold both6144-env jobs.
The previous queued manifest is preserved as`queued_before_priority_switch.json`.

Both runs start from random initialization, seed42, with6144environments,
30steps/iteration and40000iterations, eight maximum-numbered handlift experts,
full Scenario-8, original first-stage rewards/curricula, gravity in AMP and the
same short history. Q90 remains131.2Nm.
The50%40000-iteration target was not completed. Comparisons at5000/10000have
matching budgets; there is no completed40000-iteration50%gravity control.

The isolated change is Q25 maximum torque:26Nm versus41.6Nm. Q25 position-command
scales remain the same as the50% arm (0.24574167675852352); Q90 scales remain
0.18340699909815972. The80% task disables automatic scale synchronization and
sets the same effective scales explicitly. Raising the torque ceiling therefore
does not simultaneously increase the policy's position-command range.

Live one-environment checks resolve actuator groups through actual control IDs:
18Q25controls and6Q90controls. CPU/GPU force limits are checked for both arms,
with exactly matching action scales. The80% task passed64-environment,3-iteration
random-initialization training and export. The ROS2 YAML patch is independently
parsed to verify every joint's limit and scale.

The80% checkpoint evaluations use the same105-trial plan at5000/10000/20000/39999,
with41.6Nm Q25 execution limits and the matched action scales. Raw data, validity,
four risks and videos are retained. Videos label the actual Q25 percentage.
The test scripts and training use independent run folders and preserve the50% run.

Paths:

- Training: `logs/gravity_scratch/20261207_q80/status.json`.
- Evaluation queue: same directory,`evaluation_queue.json`.
- Training service: `mjlab-gravity-scratch-q80-20261207.service`.
- Evaluation service: `mjlab-gravity-scratch-q80-eval-20261207.service`.
- Both are registered in the existing10-minute monitor.
- Before the first80% update, saved initialization hashes match the50% actor,
  critic, normalization and discriminator exactly. This verifies matching random
  initialization; it is not a warm start from the trained50% policy.
- The queued evaluator was restarted after a brief manifest rename exposed an
  overly broad missing-file timer. The timeout now counts only actual missing
  time, not all time spent waiting for a future checkpoint. Training was unaffected.

## Corrected fast dynamics comparison

During this change, two errors were found in the earlier standalone reference
PD playback: group IDs were used as control IDs, and source joint order was not
mapped to actuator control order. Those old PD results are invalidated explicitly;
actual PPO training and ROS2 acceptance do not use that script and are unaffected.

The corrected script resolves18Q25joint names and all24reference-to-control
indices, and rejects models with corrupted Q90 limits. Both arms use the same
compiled model, initial states and direct joint-position targets. The comparison
contains18paired cases: two source folders, three forward directions and three
starting phases. Only the torque ceiling changes.

Observed maximum difference in joint RMSE and fragile-body peak across the18
pairs is zero. No sampled Q25 saturation occurs. The nine handlift cases have
mean joint RMSE about5.6–7.9degrees; one starting-phase case exceeds400N.
This supports neither a benefit nor a disadvantage of80% in this simple test.
It does not establish that26Nm is sufficient during an externally pushed learned
policy, or make this a learned-policy acceptance test.

Artifacts: `logs/q25_comparison/20261207/{half,eighty}/`, `comparison.json`,
`live_mapping.json`, and logs. The original diagnostic folder contains
`INVALIDATED.json` referencing these corrected results.

No safety improvement is claimed before the controlled full-training acceptance.
