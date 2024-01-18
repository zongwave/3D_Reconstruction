/*
 * Copyright (C) 2023, Inria
 * GRAPHDECO research group, https://team.inria.fr/graphdeco
 * All rights reserved.
 *
 * This software is free for non-commercial, research and evaluation use 
 * under the terms of the LICENSE.md file.
 *
 * For inquiries contact  george.drettakis@inria.fr
 */

#include <torch/extension.h>
#include "spatial.h"

const char* module_name = "simple_knn";

PYBIND11_MODULE(module_name, m) {
    m.def("distCUDA2", &distCUDA2, "distCUDA2 (DPCPP)");
}

PyMODINIT_FUNC PyInit_simple_knn(void) {
    pybind11::module m("simple_knn");  // Declare and initialize the module object
    m.def("distCUDA2", &distCUDA2, "distCUDA2 (DPCPP)");
    return m.ptr();  // Return the module object pointer
}
