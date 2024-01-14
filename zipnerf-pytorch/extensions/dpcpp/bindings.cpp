#include <torch/extension.h>

#include "include/gridencoder.h"
#include "include/rays.h"
#include "include/pdf.h"
//#include "include/segment_coo.h"

const char* module_name = "_dpcpp_backend";

PYBIND11_MODULE(module_name, m) {
    m.def("grid_encode_forward", &grid_encode_forward, "grid_encode_forward (DPCPP)");
    m.def("grid_encode_backward", &grid_encode_backward, "grid_encode_backward (DPCPP)");
    m.def("grad_total_variation", &grad_total_variation, "grad_total_variation (DPCPP)");
    m.def("cast_rays_dpcpp", &cast_rays_dpcpp, "cast_rays_dpcpp (DPCPP)");
    //m.def("sample_intervals", static_cast<at::Tensor (*)(const bool, const at::Tensor, const at::Tensor, const int64_t, const bool)>(&sample_intervals), "sample_intervals (DPCPP, with default parameters)");
    //m.def("sample_intervals", static_cast<at::Tensor (*)(const bool, const at::Tensor, const at::Tensor, const int64_t, const bool, at::Tensor, at::Tensor)>(&sample_intervals), "sample_intervals (DPCPP)");
    m.def("sample_intervals", &sample_intervals, "sample_intervals (DPCPP)");

    m.def("get_gpu_vendor", &get_gpu_vendor, "gpu_vendor (DPCPP)");

    // m.def("segment_coo", &segment_coo, "segment_coo (DPCPP)");
}

PyMODINIT_FUNC PyInit__dpcpp_backend(void) {
    pybind11::module m("_dpcpp_backend");  // Declare and initialize the module object
    m.def("grid_encode_forward", &grid_encode_forward, "grid_encode_forward (DPCPP)");
    m.def("grid_encode_backward", &grid_encode_backward, "grid_encode_backward (DPCPP)");
    m.def("grad_total_variation", &grad_total_variation, "grad_total_variation (DPCPP)");
    m.def("cast_rays_dpcpp", &cast_rays_dpcpp, "cast_rays_dpcpp (DPCPP)");
    //m.def("sample_intervals", static_cast<at::Tensor (*)(const bool, const at::Tensor, const at::Tensor, const int64_t, const bool)>(&sample_intervals), "sample_intervals (DPCPP, with default parameters)");
    //m.def("sample_intervals", static_cast<at::Tensor (*)(const bool, const at::Tensor, const at::Tensor, const int64_t, const bool, at::Tensor, at::Tensor)>(&sample_intervals), "sample_intervals (DPCPP)");
    m.def("sample_intervals", &sample_intervals, "sample_intervals (DPCPP)");

    m.def("get_gpu_vendor", &get_gpu_vendor, "gpu_vendor (DPCPP)");

    // m.def("segment_coo", &segment_coo, "segment_coo (DPCPP)");
    return m.ptr();  // Return the module object pointer
}

