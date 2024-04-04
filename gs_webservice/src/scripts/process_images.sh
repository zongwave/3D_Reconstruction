#!/bin/bash

# usage: process_images.sh <zip_file>

zip_file="${1}"
scene_name="${1%.*}"
extract_path="${scene_name}/images"

if [ ! -d ${extract_path} ]; then
  mkdir -p ${extract_path}
fi

unzip -j -o ${zip_file} -d ${extract_path}

# Resize images.
cp -r "${scene_name}"/images "${scene_name}"/images_2

pushd "${scene_name}"/images_2
ls | xargs -P 8 -I {} mogrify -resize 50% {}
popd

cp -r "${scene_name}"/images "${scene_name}"/images_4

pushd "${scene_name}"/images_4
ls | xargs -P 8 -I {} mogrify -resize 25% {}
popd