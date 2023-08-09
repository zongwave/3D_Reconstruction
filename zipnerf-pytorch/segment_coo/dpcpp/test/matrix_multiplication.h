#ifndef _MATRIX_MULTIPLICATION_H_ENCODE_H
#define _MATRIX_MULTIPLICATION_H_ENCODE_H

#include <stdint.h>
#include <torch/torch.h>

double matrix_multiplication_dpcpp(const at::Tensor& matrixA, const at::Tensor& matrixB, at::Tensor& matrixC, const int iterations = 1000);

#endif