#include <torch/extension.h>

#include "rays.h"

const char* test_module_name = "_test_speedup";

PYBIND11_MODULE(test_module_name, m) {
    m.def("cast_rays_dpcpp", &cast_rays_dpcpp, "cast_rays_dpcpp (DPCPP)");
}

PyMODINIT_FUNC PyInit__speedup_dpcpp(void) {
    pybind11::module m("_speedup_dpcpp");  // Declare and initialize the module object
    m.def("cast_rays_dpcpp", &cast_rays_dpcpp, "cast_rays_dpcpp (DPCPP)");
    return m.ptr();  // Return the module object pointer
}
