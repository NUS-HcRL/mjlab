#!/usr/bin/env bash
# Smoke test of the mirror-symmetry loss: Pads3-Sym, 256 envs, 20 iterations, from ft12pads3.
MJ=/home/romoya-1/SpringWang/mjlab; PY=/home/romoya-1/miniconda3/envs/mjlab/bin/python
COEF=${COEF:-1.0}; NAME=${NAME:-symsmoke}
cd $MJ
OMP_NUM_THREADS=4 nice -n 10 $PY -m mjlab.scripts.train Mjlab-Falling-Flat-PM1-AMP-Contact-Peak-Finetune-Scenario-8-Pads3-Sym \
  --env.scene.num-envs 256 --agent.max-iterations ${ITERS:-20} --agent.logger tensorboard \
  --agent.resume True --agent.load-run 2026-11-27_23-37-27_ft12pads3 --agent.load-checkpoint model_93000.pt \
  --agent.run-name $NAME --agent.algorithm.actor-freeze-iterations 0 \
  --agent.algorithm.symmetry-coef $COEF --agent.save-interval 1000 "$@"
