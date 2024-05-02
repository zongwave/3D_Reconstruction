#!/bin/bash

# usage: run_train.sh <> <scene_path>

# Extracting parameters
train_script=$1

video_clip="${2}"
video_name="${2%.*}"
scene_name="${video_name}"

iteration_count="${3}"

model_assets="public/render/files/assets/176206426/1/"
output_path="output/${scene_name}/"

#echo "scene_name: ${scene_name}"
#echo "output_path: ${output_path}"
if [ ! -d ${output_path} ]; then
  mkdir -p ${output_path}
fi
#echo "train_script: ${train_script} "

# Check if the train.py script exists
if [ ! -f "${train_script}" ]; then
    echo "Error: train.py script not found at ${train_script}"
    exit 1
fi

# Execute the Python script with the provided scene name
output_log=$(python "${train_script}" -s "${scene_name}" --iterations "${iteration_count}")

# Use grep or similar tools to extract the specific lines/values you're interested in
train_out_folder=$(echo "$output_log" | grep "Output folder" | cut -d ' ' -f 3)
working_folder=$(pwd)

model_path="${train_out_folder}/point_cloud/"
latest_model_path=$(find "${model_path}" -type d -name "iteration_*" | sort -V | tail -n 1)
echo "${latest_model_path}"

ln -sf "${working_folder}/${latest_model_path}/point_cloud.ply" "${model_assets}/point_cloud.ply"
cp -f "${working_folder}/${latest_model_path}/point_cloud.ply" "${output_path}/point_cloud.ply"
cp -f "${working_folder}/${train_out_folder}/cameras.json" "${output_path}/cameras.json"