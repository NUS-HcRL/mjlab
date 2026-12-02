#!/usr/bin/env bash
cd /home/romoya-1/SpringWang/mjlab
PY=/home/romoya-1/miniconda3/envs/mjlab/bin/python
T=Mjlab-Falling-Flat-PM1-AMP-Contact-Peak-Finetune-Scenario-8-Pads3
CK=logs/rsl_rl/pm1_falling_amp_contact_peak_finetune/2026-11-27_23-37-27_ft12pads3/model_93000.pt
export OMP_NUM_THREADS=4
run() { echo "=== $*"; $PY scripts_eval/ros2phys_stability.py "$@" 2>&1 | grep "steps/s\|max nacon\|terminations\|nonfinite"; nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader; }
for n in 256 1024; do
  run --task $T --num_envs $n --steps 220 --actions policy --ckpt $CK
  run --task $T-Ros2Phys --num_envs $n --steps 220 --actions policy --ckpt $CK
done
# smaller constraint buffers (max nefc/world seen ~270, contacts ~8/world)
run --task $T-Ros2Phys --num_envs 1024 --steps 220 --actions policy --ckpt $CK --njmax 500 --nconmax 40
run --task $T-Ros2Phys --num_envs 2048 --steps 220 --actions policy --ckpt $CK --njmax 500 --nconmax 40
run --task $T-Ros2Phys --num_envs 1024 --steps 220 --actions policy --ckpt $CK --njmax 500 --nconmax 40 --iters 20 --ls_iters 20
run --task $T --num_envs 256 --steps 1000 --actions random
run --task $T-Ros2Phys --num_envs 256 --steps 1000 --actions random
echo DONE
