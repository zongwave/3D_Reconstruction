#!/bin/bash

export CUDA_VISIBLE_DEVICES=0
export XLA_PYTHON_CLIENT_MEM_FRACTION=.65

DATA_DIR=/mnt/ssd/alice/dataset
SCENE=cola
EXPERIMENT=intel
CHECKPOINT_DIR=/mnt/ssd/alice/multinerf/results/"$EXPERIMENT"/"$SCENE"

# If running one of the indoor scenes, add	
# --gin_bindings="Config.factor = 2"

rm "$CHECKPOINT_DIR"/*
python -m train \
  --gin_configs=configs/cola.gin \
  --gin_bindings="Config.data_dir = '${DATA_DIR}/${SCENE}'" \
  --gin_bindings="Config.checkpoint_dir = '${CHECKPOINT_DIR}'" \
  --logtostderr
