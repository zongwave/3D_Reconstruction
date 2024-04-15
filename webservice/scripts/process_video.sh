#!/bin/bash

# usage: process_video.sh <video_clip> <max_frames>

video_clip="${1}"
scene_name="${1%.*}"
extract_path="${scene_name}/images"

max_frames=${2}

echo "video clip: ${video_clip}"
echo "extract path: ${extract_path}"

# Get the total number of frames in the video using ffprobe
total_frames=$(ffprobe -v error -count_frames -select_streams v:0 -show_entries stream=nb_frames -of default=nokey=1:noprint_wrappers=1 "${video_clip}")

# Calculate the downsample_rate to ensure the limit is not exceeded
downsample_rate=$((total_frames / max_frames))
downsample_rate=$((downsample_rate > 1 ? downsample_rate : 1))

if [ $((total_frames % max_frames)) -ne 0 ]; then
    downsample_rate=$((downsample_rate + 1))
fi
echo "total_frames:${total_frames}, max_frames:${max_frames}, downsample_rate:${downsample_rate}"

if [ ! -d ${extract_path} ]; then
  mkdir -p ${extract_path}
fi
ffmpeg -i ${video_clip} -vf "select=not(mod(n\, ${downsample_rate}))" -vsync vfr -q:v 2 ${extract_path}/%06d.jpg
