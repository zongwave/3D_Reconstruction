#!/bin/bash

SCENE=counter

gridencoder_backend="dpcpp"

if [ "x$1" != "x" ]; then
    gridencoder_backend=$1
fi

if [ "$gridencoder_backend" = 'dpcpp' ]; then
    BACKEND="dpcpp"
else
    BACKEND="cuda"
fi
    
EXPERIMENT=360_v2/"$SCENE"/"$BACKEND"
CHECKPOINT_DIR="$EXPERIMENT"/"$SCENE"/"$BACKEND"

DATA_ROOT=data/360_v2
DATA_DIR="$DATA_ROOT"/"$SCENE"

accelerate launch train.py \
  --gin_configs=configs/360.gin \
  --gin_bindings="Config.data_dir = '${DATA_DIR}'" \
  --gin_bindings="Config.exp_name = '${EXPERIMENT}'" \
  --gin_bindings="Config.factor = 4" \
  --gin_bindings="Config.batch_size = 4096" \
  --gin_bindings="Config.render_chunk_size = 8192" \
