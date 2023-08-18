#pragma once

#include "../extensions.h"

std::tuple<torch::Tensor, torch::optional<torch::Tensor>>
segment_coo(torch::Tensor src, torch::Tensor index,
            torch::optional<torch::Tensor> optional_out,
            torch::optional<int64_t> dim_size, std::string reduce);

torch::Tensor gather_coo(torch::Tensor src, torch::Tensor index,
                        torch::optional<torch::Tensor> optional_out);

bool is_dpcpp_backend() { return true; };

auto get_gpu_vendor()
{
#if INTEL_GPU == 1
    return std::string("intel");
#elif NVIDIA_GPU == 1
    return std::string("nvidia");
#endif
}
