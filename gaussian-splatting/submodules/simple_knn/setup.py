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

from setuptools import setup, Extension
from torch.utils.cpp_extension import CUDAExtension, BuildExtension
import os

sycl_backend = True

if not sycl_backend:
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
    from setuptools.command.build_ext import build_ext
    import sys
    import torch

    dpcpp_compiler = 'icpx'
    dpcpp_compile_options = ['-fsycl']
    torch_root = os.environ['CONDA_DEFAULT_ENV']

    class DPCPPBuildExt(build_ext):
        def build_extensions(self):
            self.compiler.set_executable("compiler_so", "icpx")
            self.compiler.set_executable("compiler_cxx", "icpx")
            self.compiler.set_executable("linker_so", "icpx")
            build_ext.build_extensions(self)

    extension_module = Extension("simple_knn._C",
                             sources=["spatial.dp.cpp", "simple_knn.dp.cpp", "ext.cpp"],
                             extra_compile_args=["-fsycl", 
                                                 "-fsycl-targets=nvptx64-nvidia-cuda"],
                             include_dirs = [path for path in torch.utils.cpp_extension.include_paths()],
                             language='c++')
    setup(name="simple_knn",
          ext_modules=[extension_module],
          cmdclass={'build_ext': DPCPPBuildExt})
    
