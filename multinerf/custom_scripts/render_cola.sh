#!/bin/bash

export CUDA_VISIBLE_DEVICES=0

DATA_DIR=/mnt/ssd/alice/dataset
SCENE=cola1.0
EXPERIMENT=intel
CHECKPOINT_DIR=/mnt/ssd/alice/multinerf/results/"$EXPERIMENT"/"$SCENE"

python -m render \
  --gin_configs=configs/custom_render.gin \
  --gin_bindings="Config.data_dir = '${DATA_DIR}/${SCENE}'" \
  --gin_bindings="Config.checkpoint_dir = '${CHECKPOINT_DIR}'" \
  --gin_bindings="Config.render_path = True" \
  --gin_bindings="Config.render_dir = '${CHECKPOINT_DIR}/render_s1_path120/'" \
  --logtostderr