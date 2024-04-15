#!/bin/bash

# usage: run_train.sh <> <scene_path>

# Extracting parameters
train_script=$1

video_clip="${2}"
video_name="${2%.*}"
scene_name="${video_name}"

model_type="${3}"

echo "scene_name: ${scene_name} "
echo "train_script: ${train_script} "

# Check if the train.py script exists
if [ ! -f "${train_script}" ]; then
    echo "Error: train.py script not found at ${train_script}"
    exit 1
fi

# Execute the Python script with the provided scene name
python "${train_script}" -s "${scene_name}"
