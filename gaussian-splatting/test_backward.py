import torch
import math
from utils.general_utils import get_default_device
get_default_device()
from diff_gaussian_rasterization import GaussianRasterizationSettings, GaussianRasterizer
import diff_gaussian_rasterization as rast

def xpu_deep_copy_tuple(input_tuple):
    copied_tensors = [item.to('xpu').clone() if isinstance(item, torch.Tensor) else item for item in input_tuple]

xpu_args = torch.load("backward.dump", map_location=torch.device('xpu'))
#import ipdb
#ipdb.set_trace()
for i in range(10000):
    if i % 100 == 0:
        print(f"iteration {i} ......")
    rast._C.rasterize_gaussians_backward(*xpu_args)
