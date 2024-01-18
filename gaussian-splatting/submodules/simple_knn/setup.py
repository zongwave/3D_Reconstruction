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

try:
    import intel_extension_for_pytorch
    sycl_backend = True
except ModuleNotFoundError:
    sycl_backend = False

if not sycl_backend:
    from torch.utils.cpp_extension import CUDAExtension, BuildExtension
    cxx_compiler_flags = []
    if os.name == 'nt':
        cxx_compiler_flags.append("/wd4624")

    abspath = os.path.dirname(os.path.abspath(__file__))
    setup(
        name="simple_knn",
        ext_modules=[
            CUDAExtension(
                name="simple_knn._C",
                sources=[
                "spatial.cu", 
                "simple_knn.cu",
                "ext.cpp"],
                extra_compile_args={"nvcc": ["-I" + os.path.join(abspath, "../common/")], "cxx": cxx_compiler_flags})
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
        name="simple_knn",
        ext_modules=[
            DPCPPExtension(
                name="simple_knn._C",
                sources=[
                "spatial.dp.cpp", 
                "simple_knn.dp.cpp",
                "ext.dp.cpp"],
                extra_compile_args={"cxx": ["-DINTEL_GPU=1","-fsycl-targets="+sycl_targets,"-Xclang","-fdenormal-fp-math=ieee","-Ofast"]},
                extra_link_args=["-fsycl-targets="+sycl_targets,"-Xs","\"-device "+sycl_device+"\"","-v"])
            ],
        cmdclass={
            'build_ext': DpcppBuildExtension
        }
    )
