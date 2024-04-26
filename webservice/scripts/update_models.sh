#!/bin/bash

# usage: update_models.sh <scene_path>

scene_name="${1}"

model_assets="public/render/files/assets/176206426/1/"
output_path="output/${scene_name}/"

#echo "scene_name: ${scene_name}"
#echo "output_path: ${output_path}"
if [ ! -d ${output_path} ]; then
  mkdir -p ${output_path}
fi

working_folder=$(pwd)

ln -sf "${working_folder}/${output_path}/point_cloud.ply" "${working_folder}/${model_assets}/point_cloud.ply"
