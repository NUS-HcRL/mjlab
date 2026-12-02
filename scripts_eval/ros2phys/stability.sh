#!/usr/bin/env bash
cd /home/romoya-1/SpringWang/mjlab
PY=/home/romoya-1/miniconda3/envs/mjlab/bin/python
T=Mjlab-Falling-Flat-PM1-AMP-Contact-Peak-Finetune-Scenario-8-Pads3
CK=logs/rsl_rl/pm1_falling_amp_contact_peak_finetune/2026-11-27_23-37-27_ft12pads3/model_93000.pt
export OMP_NUM_THREADS=4
run() { echo "=== $*"; $PY scripts_eval/ros2phys_stability.py "$@" 2>&1 | grep -v "Warn\|INFO\|^|\|^+\|_tensor\|^$" | tail -5; }
run --task $T-Ros2Phys --num_envs 256 --steps 2500 --actions policy --ckpt $CK
run --task $T-Ros2Phys --num_envs 256 --steps 2500 --actions zero
run --task $T-Ros2Phys --num_envs 256 --steps 2500 --actions random
run --task $T --num_envs 256 --steps 2500 --actions policy --ckpt $CK
# ros2 contact model at the training timestep (user: "copying the ros2 solref crashed")
run --task $T-Ros2Phys --num_envs 256 --steps 1500 --actions policy --ckpt $CK --dt 0.005
run --task $T-Ros2Phys --num_envs 256 --steps 1500 --actions policy --ckpt $CK --dt 0.005 --iters 6 --ls_iters 12 --integrator implicitfast
run --task $T-Ros2Phys --num_envs 256 --steps 1500 --actions random --dt 0.005 --iters 6 --ls_iters 12 --integrator implicitfast
echo DONE
