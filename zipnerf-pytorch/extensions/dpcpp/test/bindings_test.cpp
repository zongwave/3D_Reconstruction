#include <torch/extension.h>

#include "matrix_multiplication.h"

const char* test_module_name = "_test_dpcpp";

PYBIND11_MODULE(test_module_name, m) {
    m.def("matrix_multiplication_dpcpp", &matrix_multiplication_dpcpp, "matrix_multiplication_dpcpp (DPCPP)");
}

PyMODINIT_FUNC PyInit__test_dpcpp(void) {
    pybind11::module m("_test_dpcpp");  // Declare and initialize the module object
    m.def("matrix_multiplication_dpcpp", &matrix_multiplication_dpcpp, "matrix_multiplication_dpcpp (DPCPP)");
    return m.ptr();  // Return the module object pointer
}
