#!/bin/bash

# usage: process_images.sh <zip_file>

zip_file="${1}"
scene_name="${1%.*}"
extract_path="${scene_name}/images"

if [ ! -d ${extract_path} ]; then
  mkdir -p ${extract_path}
fi

unzip -j -o ${zip_file} -d ${extract_path}
