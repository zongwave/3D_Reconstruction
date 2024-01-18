#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

from setuptools import setup
import os
os.path.dirname(os.path.abspath(__file__))

try:
    import intel_extension_for_pytorch
    sycl_backend = True
except ModuleNotFoundError:
    sycl_backend = False

if not sycl_backend:
    from torch.utils.cpp_extension import CUDAExtension, BuildExtension
    setup(
        name="diff_gaussian_rasterization",
        packages=['diff_gaussian_rasterization'],
        ext_modules=[
            CUDAExtension(
                name="diff_gaussian_rasterization._C",
                sources=[
                "cuda_rasterizer/rasterizer_impl.cu",
                "cuda_rasterizer/forward.cu",
                "cuda_rasterizer/backward.cu",
                "rasterize_points.cu",
                "ext.cpp"],
                extra_compile_args={"nvcc": ["-I" + os.path.join(os.path.dirname(os.path.abspath(__file__)), "third_party/glm/")]})
            ],
        cmdclass={
            'build_ext': BuildExtension
        }
    )
else:
    from intel_extension_for_pytorch.xpu.cpp_extension import DPCPPExtension, DpcppBuildExtension
    sycl_targets = 'spir64_gen'
    sycl_device = 'dg2'
    setup(
        name="diff_gaussian_rasterization",
        packages=['diff_gaussian_rasterization'],
        ext_modules=[
            DPCPPExtension(
                name="diff_gaussian_rasterization._C",
                sources=[
                "cuda_rasterizer/rasterizer_impl.dp.cpp",
                "cuda_rasterizer/forward.dp.cpp",
                "cuda_rasterizer/backward.dp.cpp",
                "rasterize_points.dp.cpp",
                "ext.dp.cpp"],
                extra_compile_args={"cxx": ["-DINTEL_GPU=1","-fsycl-targets="+sycl_targets,"-Xclang","-fdenormal-fp-math=ieee","-Wpass-failed","-v","-Ofast","-I" + os.path.join(os.path.dirname(os.path.abspath(__file__)), "third_party/glm/")]},
                extra_link_args=["-fsycl-targets="+sycl_targets,"-Xs","\"-device "+sycl_device+"\"","-v"])
            ],
        cmdclass={
            'build_ext': DpcppBuildExtension
        }
    )
