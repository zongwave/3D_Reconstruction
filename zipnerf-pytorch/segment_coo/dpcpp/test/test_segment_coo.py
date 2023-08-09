#!/usr/bin/env python

# test_segment_coo.py

import sys
import os
import gdown

import torch
import numpy as np

test_path = os.path.dirname(os.path.abspath(__file__))
# Calculate the relative path ../../
load_path = f'{test_path}/..'
# Add the load path to sys.path
sys.path.append(test_path)
sys.path.append(load_path)
sys.path.insert(0, '../')

import _gridencoder_dpcpp
#import _gridencoder as _gridencoder_cuda


def download_file(url, file_name):
    if not os.path.exists(file_name):
        print(f"Downloading {file_name}...")
        gdown.download(url, file_name)

def load_tensors(file_name, url):
    download_file(url, file_name)

    tensor = torch.load(file_name).cuda()
    print(f"file_name:{file_name} \n")
    return tensor


def test_grid_encode_forward(inputs=None, embeddings=None, offsets=None, outputs_cuda=None, outputs_dpcpp=None):

    inputs_file = "inputs.pt"
    embeddings_file = "embeddings.pt"
    offsets_file = "offsets.pt"

    if inputs is None:
        inputs = load_tensors(inputs_file, "https://drive.google.com/uc?id=1xeq4Wmt1nZsOWf4uoBS8lPpTz-jl2R03")

    if embeddings is None:
        embeddings = load_tensors(embeddings_file, "https://drive.google.com/uc?id=1m9LsTfGuHtUqdTJ89HU5Tu7HDMFGJakn")

    if offsets is None:
        offsets = load_tensors(offsets_file, "https://drive.google.com/uc?id=1gT1-wBQQhuxJUFfnva_yzUtSF4WsePS6")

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

    # L first, optimize cache for cuda kernel, but needs an extra permute later
    if outputs_cuda is None:
        outputs_cuda = torch.empty(L, B, C, device=inputs.device, dtype=embeddings.dtype)

    if outputs_dpcpp is None:
        outputs_dpcpp = torch.empty(L, B, C, device=inputs.device, dtype=embeddings.dtype)

    # Test grid_encode_forward
    _gridencoder_cuda.grid_encode_forward(inputs, embeddings, offsets, outputs_cuda, B, D, C, L, S, H, dy_dx, gridtype, align_corners, interpolation)
    _gridencoder_dpcpp.grid_encode_forward(inputs, embeddings, offsets, outputs_dpcpp, B, D, C, L, S, H, dy_dx, gridtype, align_corners, interpolation)

    #print(f"----------------- TEST GridEncoder: outputs_cuda:{outputs_cuda.shape}")
    #print(f"----------------- TEST GridEncoder: outputs_dpcpp:{outputs_dpcpp.shape}")
    assert torch.allclose(outputs_cuda, outputs_dpcpp)

    print("--------------------- TEST GridEncoder: DPCPP & CUDA backend forward successfully!")


def test_grid_encode_backward(inputs=None, embeddings=None, offsets=None, grad=None):

    inputs_file = "inputs.pt"
    embeddings_file = "embeddings.pt"
    offsets_file = "offsets.pt"
    grad_file = "grad.pt"

    if inputs is None:
        inputs = load_tensors(inputs_file, "https://drive.google.com/uc?id=1xeq4Wmt1nZsOWf4uoBS8lPpTz-jl2R03")

    if embeddings is None:
        embeddings = load_tensors(embeddings_file, "https://drive.google.com/uc?id=1m9LsTfGuHtUqdTJ89HU5Tu7HDMFGJakn")

    if offsets is None:
        offsets = load_tensors(offsets_file, "https://drive.google.com/uc?id=1gT1-wBQQhuxJUFfnva_yzUtSF4WsePS6")

    if grad is None:
        grad = load_tensors(grad_file, "https://drive.google.com/uc?id=17I7C7tjLZ01eTgJApbnxOn8b7W-KmgQY")

    B, D = inputs.shape # batch size, coord dim
    L = offsets.shape[0] - 1 # level
    C = embeddings.shape[1] # embedding dim for each level

    dy_dx = None
    S = 1.0
    H = 16
    gridtype = 0
    interpolation = 0
    align_corners = False

    # grad: [B, L * C] --> [L, B, C]
    grad = grad.view(B, L, C).permute(1, 0, 2).contiguous()

    grad_embeddings_cuda = torch.zeros_like(embeddings)
    grad_embeddings_dpcpp = torch.zeros_like(embeddings)

    #print(f"check params B:{B}, D:{D}, C:{C}, L:{L}, S:{S}, H:{H}, gridtye:{gridtype}, interpolation:{interpolation}, align_corners:{align_corners}, dy_dx:{dy_dx}")

    if dy_dx is not None:
        grad_inputs_cuda = torch.zeros_like(inputs, dtype=embeddings.dtype)
        grad_inputs_dpcpp = torch.zeros_like(inputs, dtype=embeddings.dtype)
    else:
        grad_inputs_cuda = None
        grad_inputs_dpcpp = None

    _gridencoder_cuda.grid_encode_backward(grad, inputs, embeddings, offsets, grad_embeddings_cuda, B, D, C, L, S, H, dy_dx, grad_inputs_cuda, gridtype, align_corners, interpolation)
    _gridencoder_dpcpp.grid_encode_backward(grad, inputs, embeddings, offsets, grad_embeddings_dpcpp, B, D, C, L, S, H, dy_dx, grad_inputs_dpcpp, gridtype, align_corners, interpolation)

    #print(f"----------------- TEST GridEncoder: grad_embeddings_cuda:{grad_embeddings_cuda.shape}")
    #print(f"----------------- TEST GridEncoder: grad_embeddings_dpcpp:{grad_embeddings_dpcpp.shape}")
    assert torch.allclose(grad_embeddings_cuda, grad_embeddings_dpcpp)

    print("--------------------- TEST GridEncoder: DPCPP & CUDA backend backward successfully!")


def main():

    test_grid_encode_forward(inputs=None, embeddings=None, offsets=None, outputs_cuda=None, outputs_dpcpp=None)
    test_grid_encode_backward(inputs=None, embeddings=None, offsets=None, grad=None)


if __name__ == "__main__":
    main()
