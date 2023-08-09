#include <torch/extension.h>

#include "segment_coo.h"
#include "utils.dp.hpp"
#include "atomics.dp.hpp"

const char* module_name = "_segment_coo_dpcpp";

PYBIND11_MODULE(module_name, m) {
    m.def("segment_coo", &segment_coo, "segment_coo (DPCPP)");
    m.def("is_dpcpp_backend", &is_dpcpp_backend, "is_dpcpp_backend (DPCPP)");
    m.def("get_gpu_vendor", &get_gpu_vendor, "gpu_vendor (DPCPP)");
}

PyMODINIT_FUNC PyInit__segment_coo_dpcpp(void) {
    pybind11::module m("_segment_coo_dpcpp");  // Declare and initialize the module object
    m.def("segment_coo", &segment_coo, "segment_coo (DPCPP)");
    m.def("is_dpcpp_backend", &is_dpcpp_backend, "is_dpcpp_backend (DPCPP)");
    m.def("get_gpu_vendor", &get_gpu_vendor, "gpu_vendor (DPCPP)");
    return m.ptr();  // Return the module object pointer
}