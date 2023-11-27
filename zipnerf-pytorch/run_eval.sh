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
NERFACC_SAMPLE=False

if [ "x$1" != "x" ]; then
    BACKEND=$1
fi

if [ "x$2" != "x" ]; then
    SCENE=$2
fi

DATA_ROOT=data/360_v2
DATA_DIR="$DATA_ROOT"/"$SCENE"
EXPERIMENT=360_v2/"$SCENE"/"$BACKEND"

if [ "$BACKEND" == "dpcpp" ]; then
    python eval.py \
    --gin_configs=configs/360.gin \
    --gin_bindings="Config.data_dir = '${DATA_DIR}'" \
    --gin_bindings="Config.exp_name = '${EXPERIMENT}'" \
    --gin_bindings="Config.dpcpp_backend = True" \
    --gin_bindings="Config.factor = 4"&
      PID=$!
      wait $PID
else
    python eval.py \
    --gin_configs=configs/360.gin \
    --gin_bindings="Config.data_dir = '${DATA_DIR}'" \
    --gin_bindings="Config.exp_name = '${EXPERIMENT}'" \
    --gin_bindings="Config.dpcpp_backend = False" \
    --gin_bindings="Config.nerfacc_sampling = ${NERFACC_SAMPLE}" \
    --gin_bindings="Config.factor = 4" &
      PID=$!
      wait $PID
fi
