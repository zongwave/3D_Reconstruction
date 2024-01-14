#!/bin/bash

BACKEND=dpcpp
SCENE=garden
IMPORTANCE_SAMPLING=False

if [ "x$1" != "x" ]; then
    BACKEND=$1
fi

if [ "x$2" != "x" ]; then
    SCENE=$2
fi

if [ "x$3" != "x" ]; then
    IMPORTANCE_SAMPLING=$3
fi

DATA_ROOT=data
DATA_DIR="$DATA_ROOT"/"$SCENE"

if [[ $IMPORTANCE_SAMPLING =~ ^True$ ]]; then
    EXPERIMENT="$SCENE"/"$BACKEND"/"importance_sampling"
else
    EXPERIMENT="$SCENE"/"$BACKEND"/"sample_intervals"
fi

rm -rf exp/${EXPERIMENT}/render/

if [ "$BACKEND" == "dpcpp" ]; then
    python render.py \
      --gin_configs=configs/360.gin \
      --gin_bindings="Config.data_dir = '${DATA_DIR}'" \
      --gin_bindings="Config.exp_name = '${EXPERIMENT}'" \
      --gin_bindings="Config.dpcpp_backend = True" \
      --gin_bindings="Config.importance_sampling = ${IMPORTANCE_SAMPLING}" \
      --gin_bindings="Config.render_path = True" \
      --gin_bindings="Config.render_path_frames = 50" \
      --gin_bindings="Config.render_video_fps = 30" \
      --gin_bindings="Config.render_chunk_size = 8192" \
      --gin_bindings="Config.factor = 4"
else
    python render.py \
      --gin_configs=configs/360.gin \
      --gin_bindings="Config.data_dir = '${DATA_DIR}'" \
      --gin_bindings="Config.exp_name = '${EXPERIMENT}'" \
      --gin_bindings="Config.dpcpp_backend = False" \
      --gin_bindings="Config.importance_sampling = ${IMPORTANCE_SAMPLING}" \
      --gin_bindings="Config.render_path = True" \
      --gin_bindings="Config.render_path_frames = 50" \
      --gin_bindings="Config.render_video_fps = 30" \
      --gin_bindings="Config.render_chunk_size = 8192" \
      --gin_bindings="Config.factor = 4"
fi

