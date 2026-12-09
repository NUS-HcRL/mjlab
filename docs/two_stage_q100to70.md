# Stage-1 retrain with original base Q25 schedule (2026-12-08/09)

- Task `Mjlab-Falling-Flat-PM1-AMP-TwoStage-1-Q100to70`: identical to `TwoStage-1` except Q25 effort
  52 Nm until iteration 32000, then 36.4 Nm, action scales synced (0.4915 -> 0.3440).
- 40000 iterations, 6144 envs, W&B `1205492990-nus/mjlab/hkzyd09s`.
- Scaled (1/10 sample_plan, 105 trials) ros2 acceptance at deployed 70% settings:
  42/105 head/torso/hand >= 400 N (stand 18/40, walk 16/40, trip 7/20, slip 1/5).
  The 12-05 TwoStage-1 (Q25 50% throughout) scored 29/104 on the same protocol.
- Results: `logs/two_stage_q100to70/evaluation/iter_39999/eval_stage1_scaled10/`.
