#include <torch/extension.h>

#include "gridencoder.h"

const char* module_name = "_gridencoder_dpcpp";

PYBIND11_MODULE(module_name, m) {
    m.def("grid_encode_forward", &grid_encode_forward, "grid_encode_forward (DPCPP)");
    m.def("grid_encode_backward", &grid_encode_backward, "grid_encode_backward (DPCPP)");
    m.def("grad_total_variation", &grad_total_variation, "grad_total_variation (DPCPP)");
    m.def("is_dpcpp_backend", &is_dpcpp_backend, "is_dpcpp_backend (DPCPP)");
    m.def("get_gpu_vendor", &get_gpu_vendor, "gpu_vendor (DPCPP)");
}

PyMODINIT_FUNC PyInit__gridencoder_dpcpp(void) {
    pybind11::module m("_gridencoder_dpcpp");  // Declare and initialize the module object
    m.def("grid_encode_forward", &grid_encode_forward, "grid_encode_forward (DPCPP)");
    m.def("grid_encode_backward", &grid_encode_backward, "grid_encode_backward (DPCPP)");
    m.def("grad_total_variation", &grad_total_variation, "grad_total_variation (DPCPP)");
    m.def("is_dpcpp_backend", &is_dpcpp_backend, "is_dpcpp_backend (DPCPP)");
    m.def("get_gpu_vendor", &get_gpu_vendor, "gpu_vendor (DPCPP)");
    return m.ptr();  // Return the module object pointer
}

