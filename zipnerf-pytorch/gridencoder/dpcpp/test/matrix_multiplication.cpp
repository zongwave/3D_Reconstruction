// Copyright (C) 2020 Intel Corporation

// SPDX-License-Identifier: MIT

#include <sycl/sycl.hpp>
#include <dpct/dpct.hpp>

#include <ATen/ATen.h>

#include <algorithm>
#include <iostream>
using namespace sycl;


void select_custom_device() {
    std::cout << "Select_custom_device " << std::endl;

    // Figure out how many devices exist
    dpct::device_info prop;
    int dev = 0;
    int n_dev = dpct::dev_mgr::instance().device_count();
    std::cout << "query device count: " << n_dev << std::endl;

    for (int i = 0; i < n_dev; i++) {
        dpct::dev_mgr::instance().get_device(i).get_device_info(prop);
        std::string name = prop.get_name();
        bool is_gpu = dpct::dev_mgr::instance().get_device(i).is_gpu();
        bool is_cpu = dpct::dev_mgr::instance().get_device(i).is_cpu();

#if NVIDIA_GPU==1
        if (is_gpu && (name.find("NVIDIA") != std::string::npos)) {
            dev = i;
            break;
        }
#elif INTEL_GPU==1
        if (is_gpu && (name.find("Intel(R)") != std::string::npos)) {
            dev = i;
            break;
        }
#else
        if (is_cpu) {
            dev = i;
            break;
        }
#endif
    }
    dpct::dev_mgr::instance().select_device(dev);
    dpct::dev_mgr::instance().get_device(dev).get_device_info(prop);
    std::cout << "Running on " << prop.get_name() << std::endl;
}

template <typename scalar_t>
double sycl_matrix_multiply(const scalar_t *matrixA,
                          const scalar_t *matrixB,
                          scalar_t *matrixC,
                          const int M, const int N, const int K,
                          const int iterations) {
    select_custom_device();
    dpct::device_ext &dev_ct1 = dpct::get_current_device();
    sycl::queue &q_ct1 = dev_ct1.default_queue();

    std::cout << "Create a SYCL queue" <<std::endl;
    std::cout << "Device: "
          << q_ct1.get_device().get_info<sycl::info::device::name>()
          << std::endl;

    scalar_t *bufferA = sycl::malloc_device<scalar_t>(M * K, q_ct1); // M * K elements
    scalar_t *bufferB = sycl::malloc_device<scalar_t>(K * N, q_ct1); // K * N elements
    scalar_t *bufferC = sycl::malloc_device<scalar_t>(M * N, q_ct1); // M * N elements

    q_ct1.memcpy(bufferA, matrixA, sizeof(scalar_t) * M * K).wait();
    q_ct1.memcpy(bufferB, matrixB, sizeof(scalar_t) * K * N).wait();

    using ns = std::chrono::nanoseconds;
    ns::rep duration_time = 0;

    std::cout << "begin matrix multipy iterations: " << iterations << std::endl;
    for (int i = 0; i < iterations; ++i) {
        auto start = std::chrono::steady_clock::now();

        // Submit a command group to the SYCL queue
        q_ct1.submit([&](sycl::handler& h) {
            // Access the buffers
            //accessor accessorA{bufferA, h};
            //accessor accessorB{bufferB, h};
            //accessor accessorC{bufferC, h};
            scalar_t *accessorA = bufferA;
            scalar_t *accessorB = bufferB;
            scalar_t *accessorC = bufferC;

            h.parallel_for(sycl::range{static_cast<size_t>(M), static_cast<size_t>(N)}, [=](id<2> idx) {
                int m = idx[0];
                int n = idx[1];

                //out << "m :" << m << " n :" << n << sycl::endl;
                scalar_t sum = 0;
                for (int k = 0; k < K; k++) {
                    sum += accessorA[m * K + k] * accessorB[k * N + n];
                }

                accessorC[m * N + n] = sum;
            });
        });

        // Wait for the kernel to complete
        q_ct1.wait();
        auto duration = (std::chrono::steady_clock::now() - start);
        duration_time += std::chrono::duration_cast<ns>(duration).count();
    }

    q_ct1.memcpy(matrixC, bufferC, sizeof(scalar_t) * M * N).wait();

    sycl::free(bufferA, q_ct1);
    sycl::free(bufferB, q_ct1);
    sycl::free(bufferC, q_ct1);

    return (double)duration_time / 1e9;
}


double matrix_multiplication_dpcpp(const at::Tensor& matrixA, const at::Tensor& matrixB, at::Tensor& matrixC, const int iterations) {

    // Get the dimensions of the input matrices
    const int M = matrixA.size(0);
    const int N = matrixB.size(1);
    const int K = matrixA.size(1);

    double time = 0.0;

#if USE_AT_DISPATH

    AT_DISPATCH_FLOATING_TYPES(matrixA.scalar_type(), "matrix_multiplication_dpcpp", [&] {

        time = sycl_matrix_multiply<scalar_t>((matrixA.data_ptr<scalar_t>, (matrixB.data_ptr<scalar_t>, (matrixC.data_ptr<scalar_t>, M, N, K, iterations);
    });
#else

    if (matrixA.scalar_type() == at::kFloat) {

        std::cout << "DPC++ data type is Float" << std::endl;
        time = sycl_matrix_multiply<float>(matrixA.data_ptr<float>(), matrixB.data_ptr<float>(), matrixC.data_ptr<float>(), M, N, K, iterations);
    } else if (matrixA.scalar_type() == at::kDouble) {

        std::cout << "DPC++ data type is Double" << std::endl;
        time = sycl_matrix_multiply<double>(matrixA.data_ptr<double>(), matrixB.data_ptr<double>(), matrixC.data_ptr<double>(), M, N, K, iterations);
    }  else if (matrixA.scalar_type() == at::kHalf) {

        std::cout << "Using DPC++ data type is Half" << std::endl;
        time = sycl_matrix_multiply<c10::Half>(matrixA.data_ptr<c10::Half>(), matrixB.data_ptr<c10::Half>(), matrixC.data_ptr<c10::Half>(), M, N, K, iterations);
    }

#endif
    return time;
}
