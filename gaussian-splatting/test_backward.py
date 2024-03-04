import torch
import time
import math
from utils.general_utils import get_default_device
get_default_device()
from diff_gaussian_rasterization import GaussianRasterizationSettings, GaussianRasterizer
import diff_gaussian_rasterization as rast

def xpu_deep_copy_tuple(input_tuple):
    copied_tensors = [item.to('xpu').clone() if isinstance(item, torch.Tensor) else item for item in input_tuple]

xpu_args = torch.load("backward.dump", map_location=torch.device('xpu'))
begin = time.time()
total_run = 1000
for i in range(total_run):
    if i % 100 == 0 and i >= 100:
        print(f"iteration {i} ...... {total_run}")
    rast._C.rasterize_gaussians_backward(*xpu_args)
end = time.time()
print(f"test: run rasterize_gaussian_backward {total_run} times. cost {end - begin} seconds.")
