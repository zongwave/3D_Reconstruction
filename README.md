[TOC]
# code usage
#### 仅有图像，运行COLMAP获取camera poses，同时处理出.json
一步到位，缺点是仅支持single-camera,另外camera_model可能要根据输入图像的特点更换
```
进入数据所在目录
python utils/colmap2nerf.py --colmap_matcher exhaustive --run_colmap --aabb_scale 16 --colmap_camera_model PINHOLE
```
---
#### 已有图像及本地COLMAP稀疏重建后的.bin文件，处理出.txt文件
cameras.bin, images.bin, points3D.bin -> cameras.txt, images.txt, points3D.txt

稀疏重建完会有sparse文件夹，三个.bin文件在./sparse/0/里，生成的.txt文件也在./sparse/0/
```
python utils/colmap.py bin-to-txt --sparse-dir path/to/sparse
```
---
#### 已有.txt文件，处理出nerf格式的.json文件用于训练或渲染
需要修改一下路径
```
DATA_DIR=/mnt/ssd/alice/instant-ngp/data/nerf/garden
SCENE=garden
python utils/colmap2nerf.py \
--image "$DATA_DIR"/"$SCENE"/images \
--text "$DATA_DIR"/"$SCENE"/sparse/0 \
--aabb_scale 16 \
--out "$DATA_DIR"/"$SCENE"/transforms_train.json
```
或者
```
python utils/colmap2nerf.py \
--image path_to_images \
--text path_to_.txt_files \
--aabb_scale 16 \
--out path_to_save_output_file
```
---
#### 插帧
还需要修改一下，实现用指令传一些参数等等
```
python utils/addframe.py
```
---
#### ffmpeg图像合成视频
-r: 指定fps

-i: 匹配图像文件名, 例子：  out_%d.png, %3d.jpg等
```
ffmpeg -r 10 -i out_%d.png -c:v libx265 -crf 26 demo.avi
ffmpeg -r 10 -i out_%d.png -c:v libx264 -crf 20 demo.avi
```

# experiment table
|  场景  | instant-ngp  | TensoRF | MipNerf 360| Plenoxel
|  ----  | ----  |  ----  | ----  |  ----  |
| Dancer | √ | √ | - | × |
| Garden | √ | × | √ | - |
| Truck | ing(Ling Jing) | √ | - | - |
| Indoor | - | - | - | - |

# Plan
Ling Jing:
1. 各模型在各场景下训练/测试流程走通
2. 增加render_path的代码
3. 调研评估指标（现已知：PSNR,SSIM,LPIPS）
4. 记录training time/rendering fps/PSNR/SSIM/LPIPS/其他可能的指标
