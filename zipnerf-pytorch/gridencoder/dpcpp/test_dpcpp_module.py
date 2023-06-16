#!/usr/bin/env python

# test_dpcpp_module.py

import sys
import os
import torch

dpcpp_path = os.path.dirname(os.path.abspath(__file__))
sys.path.append(dpcpp_path)

# Check if the file exists
if os.path.exists(dpcpp_path):
    print("Module file eixists at the specified path.")
else:
    print("Module file does not eixist at the specified path.")

sys.path.append(dpcpp_path)
from build_dpcpp_backend import compile_backend

devicetype = 'cuda'
compile_backend(build_test=True, device=devicetype)

import _test_dpcpp as _dpcpp_backend


# Create input matrices A and B
# Define the dimensions of matrixA and matrixB
rows_A, cols_A = 64, 32
rows_B, cols_B = 32, 128

iterations = 10000

datatype = torch.float32


# Initialize matrixA with random values of type torch.float32
matrixA = torch.randn(rows_A, cols_A, dtype=datatype, device=devicetype)

# Initialize matrixB with random values of type torch.float32
matrixB = torch.randn(rows_B, cols_B, dtype=datatype, device=devicetype)

# Initialize matrix C
matrixC = torch.zeros((rows_A, cols_B), dtype=datatype, device=devicetype)

print(f"Randomly initialized matrixA rows:{rows_A} cols:{cols_A}")
print(matrixA)

print(f"\nRandomly initialized matrixB rows:{rows_B} cols:{cols_B}")
print(matrixB)

# Calculate matrix multiplication using torch.matmul()
result_torch = torch.matmul(matrixA.float(), matrixB.float())
print(f"\nmatrix A multiply by matrix B using torch.matmul() matrixC rows:{rows_A} cols:{cols_B}")
print(result_torch)

time = _dpcpp_backend.matrix_multiplication_dpcpp(matrixA, matrixB, matrixC, iterations)

if datatype == torch.float64:
    data_unit = 2
elif datatype == torch.float32:
    data_unit = 1

gflops = iterations * (rows_A * cols_B *  (rows_B + cols_A) / time) *  data_unit / 1e9

print(f"\nmatrix A multiply by matrix B using DPCPP kernel with iterations: {iterations}, running time: {time}, GFLOPS: {gflops}")


print("\nResult of matrix multiplication using DPCPP kernel:")
print(matrixC)
result_dpcpp = matrixC

# Define the tolerance threshold
tolerance = 1e-5

print(f"differences between the results, the error tolerance is: {tolerance}")
print(result_dpcpp - result_torch)

# Perform approximate comparison
is_close = torch.allclose(result_dpcpp.double(), result_torch.double(), rtol=tolerance, atol=tolerance)

# Check if the results are approximately equal
if is_close:
    print("The results are approximately equal.")
else:
    print("The results are not approximately equal.")
