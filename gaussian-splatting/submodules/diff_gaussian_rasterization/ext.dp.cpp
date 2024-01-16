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
#include "rasterize_points.h"

const char* module_name = "diff_gaussian_rasterization";

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("rasterize_gaussians", &RasterizeGaussiansCUDA);
  m.def("rasterize_gaussians_backward", &RasterizeGaussiansBackwardCUDA);
  m.def("mark_visible", &markVisible);
}

PYBIND11_MODULE(module_name, m) {
    m.def("rasterize_gaussians", &RasterizeGaussiansCUDA, "rasterize_gaussians (DPCPP)");
    m.def("rasterize_gaussians_backward", &RasterizeGaussiansBackwardCUDA, "rasterize_gaussians_backward (DPCPP)");
    m.def("mark_visible", &markVisible, "mark_visible (DPCPP)");
}

PyMODINIT_FUNC PyInit_diff_gaussian_rasterization(void) {
    pybind11::module m("diff_gaussian_rasterization");  // Declare and initialize the module object
    m.def("rasterize_gaussians", &RasterizeGaussiansCUDA, "rasterize_gaussians (DPCPP)");
    m.def("rasterize_gaussians_backward", &RasterizeGaussiansBackwardCUDA, "rasterize_gaussians_backward (DPCPP)");
    m.def("mark_visible", &markVisible, "mark_visible (DPCPP)");
    return m.ptr();  // Return the module object pointer
}

