# NeRF: Neural Radiance Fields





# Enable DPCPP backend for Zip-NeRF
  
  ## Install Intel DPCPP Toolkit
  https://www.intel.com/content/www/us/en/developer/tools/oneapi/base-toolkit-download.html
  ```
   wget https://registrationcenter-download.intel.com/akdlm/IRC_NAS/7deeaac4-f605-4bcf-a81b-ea7531577c61/l_BaseKit_p_2023.1.0.46401_offline.sh

   sudo sh ./l_BaseKit_p_2023.1.0.46401_offline.sh
  ```
  
  ## Set DPCPP system variables
  ```
  source /opt/intel/oneapi/setvars.sh
  ```
  
  ## Enable DPCPP backend training config
  ```
  cd configs
  vim 360.gin
  
    NerfMLP.dpcpp_backend = True
    PropMLP.dpcpp_backend = True
  ```



# Parametric Hash Encoding for Pytorch-nerf
 ## integrate instant-ngp's multi-resolution hash encoding
 https://github.com/yashbhalgat/HashNeRF-pytorch

## Prepare environment
 ```
 conda env create -f environment.yml
 ```
## Train
   ### 1. Hash parametric encoding
    
    python run_nerf.py --config configs/chair.txt --finest_res 512 --log2_hashmap_size 19 --lrate 0.01 --lrate_decay 10 --i_embed 1
    
   ### 2. Default positional encoding
    
    python run_nerf.py --config configs/chair.txt --lrate 0.01 --lrate_decay 10 --i_embed 0
    

# Train instant-ngp
0. Prepare environment and dependencies as 'https://github.com/NVlabs/instant-ngp'

#### Process data
1. prepare images and sparse/0 folder with COLMAP
2. cd the SCENE folder and run the instructions to get 'transforms.json'
```
DATA_DIR=/mnt/ssd/alice/instant-ngp/data
SCENE=cola 
python ../utils/colmap2nerf.py \
--image "$DATA_DIR"/"$SCENE"/images \
--text "$DATA_DIR"/"$SCENE"/sparse/0 \
--aabb_scale 16 \
--out "$DATA_DIR"/"$SCENE"/transforms.json
```

#### Train and render
```
cd instant-ngp
```
1. copy a training script and adjust the path in it
```
bash custom_scripts/train_cola.sh 
```

For example,
```
DATA_DIR=/mnt/ssd/alice/instant-ngp/data
SCENE=cola
EXPERIMENT_DIR=$DATA_DIR/$SCENE/experiment/log23_100000
# or the experiment can be an absolute path
export CUDA_VISIBLE_DEVICES=0

python scripts/run.py \
--mode=nerf \
--scene="$DATA_DIR"/"$SCENE" \
--save_snapshot="$EXPERIMENT_DIR"/snapshot.msgpack \
--n_step=100000
```
Here, 'log23' means that the value of the parameter 'log2_hashmap_size' in instant-ngp/configs/base.json is 23.
'log2_hashmap_size' should between 19 and 24. When it increase, the quality will be better but model size will increase. 

And '100000' means training steps. When it increase, training time will also increase.

2. run get_circle_pose.py to get 'transforms_test.json' from 'transforms.json' and save it to EXPERIMENT_DIR
```
# adjust the path
python utils/get_circle_pose.py \
--train_json transforms.json  \
--render_json path/to/EXPERIMENT_DIR/transforms_test.json \
--filepath '/path/to/oneOfTheInputImageName.jpg' \
--model instant-ngp 
```
Using instruction to pass list parameter is inconvenient. So if you want to adjust view height or the loop number of rendering, please open the python file and change the value of parameter.

3. copy a rendering script and adjust the path in it
```
bash custom_scripts/render_cola.sh 
```

For example,
```
DATA_DIR=/mnt/ssd/alice/instant-ngp/data
SCENE=cola
EXPERIMENT_DIR=$DATA_DIR/$SCENE/experiment/log23_100000
export CUDA_VISIBLE_DEVICES=0

# for render
python scripts/run.py \
--mode=nerf \
--test_data_dir="$DATA_DIR"/"$SCENE" \
--test_transforms="$EXPERIMENT_DIR"/transforms_test.json \
--load_snapshot="$EXPERIMENT_DIR"/snapshot.msgpack 
```

# Train mipnerf360
0. Prepare environment and dependencies as 'https://github.com/google-research/multinerf'
#### Process data
1. prepare images and sparse/0 folder with COLMAP
2. cd the SCENE folder and run the instructions to get 'transforms.json'

Actually, mipnerf360 load data from sparse folder directly. Here step2 is just for step3. 
```
DATA_DIR=/mnt/ssd/alice/mipnerf360/data
SCENE=cola 
python ../utils/colmap2nerf.py \
--image "$DATA_DIR"/"$SCENE"/images \
--text "$DATA_DIR"/"$SCENE"/sparse/0 \
--aabb_scale 16 \
--keep_colmap_coords \
--out "$DATA_DIR"/"$SCENE"/transforms.json
```

#### Train and render
```
cd mipnerf360
```
1. copy and rename a training script
```
bash custom_scripts/train_cola.sh 
```
If OOM, adjust batchsize,learning rate and training step in internal/configs.py as 'https://github.com/google-research/multinerf'.
For example,
```
export CUDA_VISIBLE_DEVICES=0
export XLA_PYTHON_CLIENT_MEM_FRACTION=.65

DATA_DIR=/mnt/ssd/alice/mipnerf360/data
SCENE=cola
EXPERIMENT=intel
CHECKPOINT_DIR=/mnt/ssd/alice/mipnerf360/results/"$EXPERIMENT"/"$SCENE"

rm "$CHECKPOINT_DIR"/*
python -m train \
  --gin_configs=configs/custom_train.gin \
  --gin_bindings="Config.data_dir = '${DATA_DIR}/${SCENE}'" \
  --gin_bindings="Config.checkpoint_dir = '${CHECKPOINT_DIR}'" \
  --logtostderr

```

2. run get_circle_pose.py to get 'transforms_test.json' from 'transforms.json'
```
python utils/get_circle_pose.py \
--train_json transforms.json \
--render_json path/to/EXPERIMENT_DIR/transforms_test.json \
--filepath '/path/to/oneOfTheInputImageName.jpg' \
--model mipnerf360 
```
Using instruction to pass list parameter is inconvenient. So if you want to adjust view height or the loop number of rendering, please open the python file and change the value of parameter.


3. copy and rename a rendering script
```
bash custom_scripts/render_cola.sh 
```

For example,
```
export CUDA_VISIBLE_DEVICES=0

DATA_DIR=/mnt/ssd/alice/mipnerf360/data
SCENE=cola
EXPERIMENT=intel
CHECKPOINT_DIR=/mnt/ssd/alice/mipnerf360/results/"$EXPERIMENT"/"$SCENE"

python -m render \
  --gin_configs=configs/custom_render.gin \
  --gin_bindings="Config.data_dir = '${DATA_DIR}/${SCENE}'" \
  --gin_bindings="Config.checkpoint_dir = '${CHECKPOINT_DIR}'" \
  --gin_bindings="Config.render_path = True" \
  --gin_bindings="Config.render_dir = '${CHECKPOINT_DIR}/render_s1_path120/'" \
  --logtostderr
```
Ensure 'transforms_test.json' of mipnerf is in SCENE folder.

# Utils code usage
#### Only images, run COLMAP to obtain camera poses and 'transforms.json' file
```
python utils/colmap2nerf.py --colmap_matcher exhaustive --run_colmap --aabb_scale 16 --colmap_camera_model PINHOLE
```
---
#### get 'cameras.txt', 'images.txt', 'points3D.txt' from .bin files generated by local COLMAP

After sparse reconstruction, there will be a sparse folder. Three. bin files are in./sparse/0/, and the generated. txt files are also in./sparse/0/
```
python utils/colmap.py bin-to-txt --sparse-dir path/to/sparse/0
```
---
#### get 'transforms.json' from 'cameras.txt', 'images.txt', 'points3D.txt'

Need to modify the path
```
DATA_DIR=/mnt/ssd/alice/instant-ngp/data/nerf/garden
SCENE=garden
python utils/colmap2nerf.py \
--image "$DATA_DIR"/"$SCENE"/images \
--text "$DATA_DIR"/"$SCENE"/sparse/0 \
--aabb_scale 16 \
--out "$DATA_DIR"/"$SCENE"/transforms_train.json
```

or 

```
python utils/colmap2nerf.py \
--image path_to_images \
--text path_to_.txt_files \
--aabb_scale 16 \
--out path_to_save_output_file
```
---
#### add frame
```
python utils/addframe.py
```
---
#### synthesis video from images
-r: fps

-i: Match image file name. For example: out_%d.png,%3d.jpg, etc.
```
ffmpeg -r 20 -i out_%d.png -c:v libx265 -crf 26 demo.mp4
ffmpeg -r 20 -i out_%d.png -c:v libx264 -crf 20 demo.mp4
```

