#!/usr/bin/env python

# test_gridencoder.py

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
import _gridencoder as _gridencoder_cuda


def download_file(url, file_name):
    if not os.path.exists(file_name):
        print(f"Downloading {file_name}...")
        gdown.download(url, file_name)

def load_tensors(inputs_file, embeddings_file, offsets_file):

    download_file("https://drive.google.com/uc?id=1IJF4RCGD5Pj2VMQ70aNGG_81vtied75m", inputs_file)
    download_file("https://drive.google.com/uc?id=1C7rcL1wrukDSXK1InPkRwT9Ms4ILJgR_", embeddings_file)
    download_file("https://drive.google.com/uc?id=17UOvF99PPPufDj8BDQvvbvs4gkfGzg9_", offsets_file)

    inputs = torch.load(inputs_file).cuda()
    embeddings = torch.load(embeddings_file).cuda()
    offsets = torch.load(offsets_file).cuda()
    return inputs, embeddings, offsets


def test_grid_encode_forward(inputs_file="inputs.pt", embeddings_file="embeddings.pt", offsets_file="offsets.pt"):

    inputs, embeddings, offsets = load_tensors(inputs_file, embeddings_file, offsets_file)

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

    print("Compare DPCPP & CUDA backend forward outputs passed successfully!")



def main():
    inputs_file = "inputs.pt"
    embeddings_file = "embeddings.pt"
    offsets_file = "offsets.pt"

    test_grid_encode_forward(inputs_file, embeddings_file, offsets_file)

if __name__ == "__main__":
    main()