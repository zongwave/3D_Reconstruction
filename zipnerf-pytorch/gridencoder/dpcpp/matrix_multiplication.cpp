// Copyright (C) 2020 Intel Corporation

// SPDX-License-Identifier: MIT

#include <sycl/sycl.hpp>

#include <ATen/ATen.h>

#include <algorithm>
#include <iostream>
using namespace sycl;

template <typename T>
double sycl_matrix_multiply(const std::vector<T>& matrixA,
                          const std::vector<T>& matrixB,
                          std::vector<T>& matrixC,
                          const int M, const int N, const int K,
                          const int iterations) {
    // Create buffers for the input and output matrices
    sycl::buffer<const T, 2> bufferA(matrixA.data(), sycl::range<2>(M, K));
    sycl::buffer<const T, 2> bufferB(matrixB.data(), sycl::range<2>(K, N));
    sycl::buffer<T, 2> bufferC(matrixC.data(), sycl::range<2>(M, N));

    buffer<T> bufA{matrixA};  // M * K elements
    buffer<T> bufB{matrixB};  // K * N elements
    buffer<T> bufC{matrixC};  // M * N elements

    using ns = std::chrono::nanoseconds;
    ns::rep best_time = std::numeric_limits<ns::rep>::max();

    // Create a SYCL queue
    sycl::queue Q = sycl::queue(default_selector());
    ns::rep duration_time = 0;

    for (int i = 0; i < iterations; ++i) {
        auto start = std::chrono::steady_clock::now();

        // Submit a command group to the SYCL queue
        Q.submit([&](sycl::handler& h) {
            // Access the buffers
            accessor accessorA{bufA, h};
            accessor accessorB{bufB, h};
            accessor accessorC{bufC, h};

            sycl::stream out(1024, 256, h);

            h.parallel_for(sycl::range{static_cast<size_t>(M), static_cast<size_t>(N)}, [=](id<2> idx) {
                int m = idx[0];
                int n = idx[1];

                //out << "m :" << m << " n :" << n << sycl::endl;
                T sum = 0;
                for (int k = 0; k < K; k++) {
                    sum += accessorA[m * K + k] * accessorB[k * N + n];
                }

                accessorC[m * N + n] = sum;
            });
        });

        // Wait for the kernel to complete
        Q.wait();
        auto duration = (std::chrono::steady_clock::now() - start);
        duration_time += std::chrono::duration_cast<ns>(duration).count();
    }

    return (double)duration_time / 1e9;
}


void query_device()
{
    std::cout << std::endl;
    std::cout << std::endl;
    std::cout << "--------------------------------------------------------------------" << std::endl;
    std::cout << "@ Query Device" << std::endl;

    for (auto platform : sycl::platform::get_platforms())
    {
        std::cout << "Platform: "
                  << platform.get_info<sycl::info::platform::name>()
                  << std::endl;

        for (auto device : platform.get_devices())
        {
            std::cout << "\tDevice: "
                      << device.get_info<sycl::info::device::name>()
                      << std::endl;
        }
    }
    std::cout << "--------------------------------------------------------------------" << std::endl;
    std::cout << std::endl;
    sycl::device dev;
    try {
        dev = sycl::device(sycl::gpu_selector_v);
        std::cout << "\tGPU Device: "
                  << dev.get_info<sycl::info::device::name>()
                  << std::endl;
    }
    catch (sycl::exception const &e) {
        std::cout << "\tNO GPU Device was found!" << std::endl;
    }
    std::cout << std::endl;
    std::cout << "--------------------------------------------------------------------" << std::endl;
    std::cout << std::endl;
    std::cout << std::endl;
}

double matrix_multiplication_dpcpp(const at::Tensor& matrixA, const at::Tensor& matrixB, at::Tensor& matrixC, const int iterations) {

    query_device();

    // Get the dimensions of the input matrices
    const int M = matrixA.size(0);
    const int N = matrixB.size(1);
    const int K = matrixA.size(1);

    double time = 0.0;

#if USE_AT_DISPATH

    AT_DISPATCH_FLOATING_TYPES(matrixA.scalar_type(), "matrix_multiplication_dpcpp", [&] {
        std::vector<scalar_t> vecA(matrixA.data_ptr<scalar_t>(), matrixA.data_ptr<scalar_t>() + matrixA.numel());
        std::vector<scalar_t> vecB(matrixB.data_ptr<scalar_t>(), matrixB.data_ptr<scalar_t>() + matrixB.numel());
        std::vector<scalar_t> vecC(matrixC.data_ptr<scalar_t>(), matrixC.data_ptr<scalar_t>() + matrixC.numel());
  
        // Call the matrix multiplication function
        time = sycl_matrix_multiply<scalar_t>(vecA, vecB, vecC, M, N, K, iterations);

        // Copy the result back to the output tensor
        std::memcpy(matrixC.data_ptr<scalar_t>(), vecC.data(), vecC.size() * sizeof(scalar_t));
    });
#else

    if (matrixA.scalar_type() == at::kFloat) {

        std::cout << "Using DPC++ data type is Float" << std::endl;
        // Convert input tensors to vectors
        std::vector<float> vecA(matrixA.data_ptr<float>(), matrixA.data_ptr<float>() + matrixA.numel());
        std::vector<float> vecB(matrixB.data_ptr<float>(), matrixB.data_ptr<float>() + matrixB.numel());
        std::vector<float> vecC(matrixC.data_ptr<float>(), matrixC.data_ptr<float>() + matrixC.numel());
        time = sycl_matrix_multiply<float>(vecA, vecB, vecC, M, N, K, iterations);

        // Copy the result back to the output tensor
        std::memcpy(matrixC.data_ptr<float>(), vecC.data(), vecC.size() * sizeof(float));
    } else if (matrixA.scalar_type() == at::kDouble) {

        std::cout << "Using DPC++ data type is Double" << std::endl;
        // Convert input tensors to vectors
        std::vector<double> vecA(matrixA.data_ptr<double>(), matrixA.data_ptr<double>() + matrixA.numel());
        std::vector<double> vecB(matrixB.data_ptr<double>(), matrixB.data_ptr<double>() + matrixB.numel());
        std::vector<double> vecC(matrixC.data_ptr<double>(), matrixC.data_ptr<double>() + matrixC.numel());
        time = sycl_matrix_multiply<double>(vecA, vecB, vecC, M, N, K, iterations);

        // Copy the result back to the output tensor
        std::memcpy(matrixC.data_ptr<double>(), vecC.data(), vecC.size() * sizeof(double));
    }  else if (matrixA.scalar_type() == at::kHalf) {

        std::cout << "Using DPC++ data type is Half" << std::endl;
        // Convert input tensors to vectors
        std::vector<c10::Half> vecA(matrixA.data_ptr<c10::Half>(), matrixA.data_ptr<c10::Half>() + matrixA.numel());
        std::vector<c10::Half> vecB(matrixB.data_ptr<c10::Half>(), matrixB.data_ptr<c10::Half>() + matrixB.numel());
        std::vector<c10::Half> vecC(matrixC.data_ptr<c10::Half>(), matrixC.data_ptr<c10::Half>() + matrixC.numel());
        time = sycl_matrix_multiply<c10::Half>(vecA, vecB, vecC, M, N, K, iterations);
    }

#endif
    return time;
}
