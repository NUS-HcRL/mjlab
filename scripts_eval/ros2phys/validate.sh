#!/usr/bin/env bash
# usage: validate.sh <dir> <envs> <steps>
cd /home/romoya-1/SpringWang/mjlab
PY=/home/romoya-1/miniconda3/envs/mjlab/bin/python
D=$1; N=$2; T=$3
V="scripts_eval/ros2phys_validate.py"
P3=Mjlab-Falling-Flat-PM1-AMP-Contact-Peak-Finetune-Scenario-8-Pads3
f() { grep -v "Warn\|INFO\|^|\|^+\|_tensor\|^$\|Module \|warnings.warn" ; }
export OMP_NUM_THREADS=4
set -x
$PY $V record --dir $D --envs $N --steps $T 2>&1 | f | tail -3
OMP_NUM_THREADS=1 $PY $V cpu --dir $D --mode open --workers 4 2>&1 | f | tail -2
OMP_NUM_THREADS=1 $PY $V cpu --dir $D --mode closed --workers 4 2>&1 | f | tail -2
$PY $V gpu --dir $D --task $P3-Ros2Phys --name a_ros2phys --mode open 2>&1 | f | tail -2
$PY $V gpu --dir $D --task $P3-Ros2Phys --name a_ros2phys --mode closed 2>&1 | f | tail -2
$PY $V gpu --dir $D --task $P3 --name c_pads3 --mode open 2>&1 | f | tail -2
$PY $V gpu --dir $D --task $P3 --name c_pads3 --mode closed 2>&1 | f | tail -2
$PY $V report --dir $D --ref b_cpu_open 2>&1 | f
$PY $V report --dir $D --ref b_cpu_closed 2>&1 | f
echo DONE
