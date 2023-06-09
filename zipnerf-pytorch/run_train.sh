#!/bin/bash

SCENE=garden
if [ "x$1" != "x" ]; then
    SCENE=$1
fi
DATA_ROOT=data/360_v2
DATA_DIR="$DATA_ROOT"/"$SCENE"

BACKEND=cuda
if [ "x$2" != "x" ]; then
    BACKEND=$2
fi
EXPERIMENT=360_v2/"$SCENE"/"$BACKEND"

if [ "$BACKEND" == "dpcpp" ]; then
    accelerate launch train.py \
      --gin_configs=configs/360.gin \
      --gin_bindings="Config.data_dir = '${DATA_DIR}'" \
      --gin_bindings="Config.exp_name = '${EXPERIMENT}'" \
      --gin_bindings="Config.dpcpp_backend = True" \
      --gin_bindings="Config.factor = 4" \
      --gin_bindings="Config.batch_size = 4096" \
      --gin_bindings="Config.render_chunk_size = 8192"
else
    accelerate launch train.py \
      --gin_configs=configs/360.gin \
      --gin_bindings="Config.data_dir = '${DATA_DIR}'" \
      --gin_bindings="Config.exp_name = '${EXPERIMENT}'" \
      --gin_bindings="Config.dpcpp_backend = False" \
      --gin_bindings="Config.factor = 4" \
      --gin_bindings="Config.batch_size = 4096" \
      --gin_bindings="Config.render_chunk_size = 8192"
fi