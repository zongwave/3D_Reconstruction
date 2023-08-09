#include <torch/extension.h>

#include "segment_coo.h"
#include "utils.cuh"
#include "atomics.cuh"

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("segment_coo_cuda", &segment_coo_cuda, "segment_coo_cuda (CUDA)");
    m.def("is_dpcpp_backend", &is_dpcpp_backend, "is_dpcpp_backend (CUDA)");
}