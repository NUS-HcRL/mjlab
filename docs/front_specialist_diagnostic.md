# Front-only first-stage diagnostic (2026-12-06)

Purpose: determine whether the existing PPO/AMP safety rewards can learn safe
forward falls when backward/sideways expert clips are absent. This is a diagnostic
continuation, not yet a validated replacement for the eight-direction policy.

- Branch: `train/two-stage-pad-ppo`.
- Source: two-stage stage-one `model_39999.pt`, SHA256
  `8c5634823d350c7918d4fd74ecc9cb5a5dcd01ce3b7bdb828688c49041df1b54`.
- Additional training: 6000 iterations, 768 environments, 30 steps/iteration.
  This is a smaller sample budget per iteration than the original 6144-env run.
- Learning rate: 2e-5; discriminator updated, no actor freeze; optimizer restarted
  for the changed reference/scenario distribution. Actor, discriminator, and
  normalization weights load from the stage-one checkpoint.
- Experts: `pm_fall4_handlift:v0/{Front,LeftFront,RightFront}_3_converted.npz`.
- Safety reward functions/weights and collision model: unchanged from stage one.
  No pad-specific rewards, no turning penalty, no relaxed fragile-body thresholds.
- Q25: 26 Nm (50%). Final base safety thresholds active from the beginning.
- Reset distribution: 50% stable-state resets, 50% forward walk-push takeover CSV
  rows. CSV selection is by exact direction only, never by outcome/contact force.
  Selected rows: forward 99, forward_left 98, forward_right 100.
- Stable resets: equal-probability 200 N horizontal pulses along 0/45/315 degrees,
  lasting 0.4 s. Data resets retain the recorded remaining 200 N pulse. No slip or
  trip scenario resets in this isolated experiment.

## Reference playback

**Correction, 2026-12-07:** the original PD playback results in
`logs/front_specialist/20261206/reference_tracking/` are invalidated. The script
mistook actuator-group indices for compiled control indices and omitted the
reference-joint-to-control permutation. The actual training curriculum resolves
`Entity.actuators[group].ctrl_ids`; PPO training and its acceptance results do
not use this diagnostic script and are unaffected. `INVALIDATED.json` preserves
the reason beside the old data. The corrected index-version-2 results are in
`logs/q25_comparison/20261207/`.

`scripts_eval/front_reference_tracking.py` runs native CPU MuJoCo with the compiled
training model and 26 Nm Q25 limits. The free root receives its recorded initial
pose/velocity, then moves freely; only joint position PD targets follow the clip.
Both source folders are tested, with starts at the beginning, a 5 cm root-height
drop, and a 20 cm drop. There is one second of final-pose holding.

The corrected handlift cases show average joint RMSE about 5.6–7.9 degrees.
The matched 26/41.6 Nm cases are identical, with no sampled Q25 saturation.
One of the nine handlift starting-phase cases has a fragile-body peak above
400 N. These are free-base PD playback cases without an external push, not
learned-policy success rates. Low force alone is not successful tracking.

These observations show that geometric clearance does not guarantee dynamic
tracking. Failure of this simple PD playback does not prove that the reference is
physically infeasible, or that a learned controller cannot realize a related safe
fall. CPU and GPU solver behavior can also differ.

Artifacts: `logs/front_specialist/20261206/reference_tracking/` contains the full
JSON report, tracking CSV, and compiled model. The training manifest and log are
in the parent directory.

## Queued ROS2/MuJoCo acceptance

Preselected checkpoints: 41000, 43000, final 45998 (approximately 1000, 3000, 6000
additional iterations). Every checkpoint gets 15 standing-push + 15 walking-push
trials: five repetitions per forward direction/scenario, plus one excluded warmup
per batch. The existing four-risk calculation and 400 N acceptance are reused.
No-falls and invalid recordings are reported separately, not credited as successes.

Extra orientation evidence records pelvis face-down/up at AMP switch +2.8 s, and
maximum measurable heading change while the forward axis still has horizontal
projection at least 0.5. This prevents heading measurements at near-vertical axes
from automatically counting as turns. It is a diagnostic, not the acceptance rule.
The same measurement is applied to the previous base's 30 corresponding trials.
These small samples support descriptive comparisons, not significance claims.

Engineai scripts: `queue_front_specialist.py`, `summarize_front_orientation.py`.
Reports, raw-data paths and videos: `logs/front_specialist/20261206/evaluation/`.

Persistent user units: `mjlab-front-specialist-20261206.service` and
`mjlab-front-specialist-eval-20261206.service`. The original pad training and its
10k extension remain active and unchanged.
