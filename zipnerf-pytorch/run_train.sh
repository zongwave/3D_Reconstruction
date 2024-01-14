#!/bin/bash

# Function to handle the interrupt signal
cleanup() {
    echo " Stopping the training process with PID: $PID ..."
    kill $PID  # Kill the background process
    exit 0
}

trap cleanup INT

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

if [ "$BACKEND" == "dpcpp" ]; then
    python train.py \
      --gin_configs=configs/360.gin \
      --gin_bindings="Config.data_dir = '${DATA_DIR}'" \
      --gin_bindings="Config.exp_name = '${EXPERIMENT}'" \
      --gin_bindings="Config.dpcpp_backend = True" \
      --gin_bindings="Config.importance_sampling = ${IMPORTANCE_SAMPLING}" \
      --gin_bindings="Config.factor = 4" \
      --gin_bindings="Config.batch_size = 8192" \
      --gin_bindings="Config.max_steps = 25000" \
      --gin_bindings="Config.lr_delay_steps = 5000" \
      --gin_bindings="Config.print_every = 100" \
      --gin_bindings="Config.train_render_every = 0" \
      --gin_bindings="Config.render_chunk_size = 2048" &
      PID=$!
      wait $PID
else
    python train.py \
      --gin_configs=configs/360.gin \
      --gin_bindings="Config.data_dir = '${DATA_DIR}'" \
      --gin_bindings="Config.exp_name = '${EXPERIMENT}'" \
      --gin_bindings="Config.dpcpp_backend = False" \
      --gin_bindings="Config.importance_sampling = ${IMPORTANCE_SAMPLING}" \
      --gin_bindings="Config.factor = 4" \
      --gin_bindings="Config.batch_size = 8192" \
      --gin_bindings="Config.max_steps = 25000" \
      --gin_bindings="Config.lr_delay_steps = 5000" \
      --gin_bindings="Config.print_every = 100" \
      --gin_bindings="Config.train_render_every = 0" \
      --gin_bindings="Config.render_chunk_size = 2048" &
      PID=$!
      wait $PID
fi
