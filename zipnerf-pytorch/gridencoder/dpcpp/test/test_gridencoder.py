#!/usr/bin/env python

# test_gridencoder.py

import sys
import os
import gdown

import torch

import numpy as np

test_path = os.path.dirname(os.path.abspath(__file__))
sys.path.append(test_path)

sys.path.insert(0, '../')  # Add the parent directory to the module search path

import _gridencoder_dpcpp
import _gridencoder as _gridencoder_cuda


inputs_file = "inputs.pt"
if not os.path.exists(inputs_file):
    url = "https://drive.google.com/uc?id=1IJF4RCGD5Pj2VMQ70aNGG_81vtied75m"
    print("Downloading inputs.pt...")
    gdown.download(url, inputs_file)

embeddings_file = "embeddings.pt"
if not os.path.exists(embeddings_file):
    url = "https://drive.google.com/uc?id=1C7rcL1wrukDSXK1InPkRwT9Ms4ILJgR_"
    print("Downloading embeddings.pt...")
    gdown.download(url, embeddings_file)

offsets_file = "offsets.pt"
if not os.path.exists(offsets_file):
    url = "https://drive.google.com/uc?id=17UOvF99PPPufDj8BDQvvbvs4gkfGzg9_"
    print("Downloading offsets.pt...")
    gdown.download(url, offsets_file)

# Load inputs, embeddings, and offsets from files
inputs = torch.load("inputs.pt").cuda()
embeddings = torch.load("embeddings.pt").cuda()
offsets = torch.load("offsets.pt").cuda()

per_level_scale=2
base_resolution=16

dy_dx = None
gridtype=0
align_corners=False
interpolation=0

B, D = inputs.shape # batch size, coord dim
L = offsets.shape[0] - 1 # level
C = embeddings.shape[1] # embedding dim for each level
S = np.log2(per_level_scale) # resolution multiplier at each level, apply log2 for later CUDA exp2f
H = base_resolution # base resolution

print("======================= Start grid encoder test DPCPP V.S. CUDA ================================= \n")
print(f"sample batch size:{B},sample dim:{D}, embeddings level:{L}, embeddings dim:{C}, base res:{H}, log2 res multiplier:{S} \n")

# L first, optimize cache for cuda kernel, but needs an extra permute later
outputs_cuda = torch.empty(L, B, C, device=inputs.device, dtype=embeddings.dtype)
outputs_dpcpp = torch.empty(L, B, C, device=inputs.device, dtype=embeddings.dtype)

# Test grid_encode_forward
_gridencoder_cuda.grid_encode_forward(inputs, embeddings, offsets, outputs_cuda, B, D, C, L, S, H, dy_dx, gridtype, align_corners, interpolation)
_gridencoder_dpcpp.grid_encode_forward(inputs, embeddings, offsets, outputs_dpcpp, B, D, C, L, S, H, dy_dx, gridtype, align_corners, interpolation)

assert torch.allclose(outputs_cuda, outputs_dpcpp)

# Test grid_encode_backward
#grad = torch.randn_like(outputs_cuda)
#grad_embeddings_cuda = _gridencoder_cuda.grid_encode_backward(grad, inputs, embeddings, offsets)
#grad_embeddings_dpcpp = _gridencoder_dpcpp.grid_encode_backward(grad, inputs, embeddings, offsets)
#assert torch.allclose(grad_embeddings_cuda, grad_embeddings_dpcpp)

# Test grad_total_variation
#grad_tv_cuda = _gridencoder_cuda.grad_total_variation(inputs, embeddings, grad, offsets)
#grad_tv_dpcpp = _gridencoder_dpcpp.grad_total_variation(inputs, embeddings, grad, offsets)
#assert torch.allclose(grad_tv_cuda, grad_tv_dpcpp)

print("All tests passed successfully!")
