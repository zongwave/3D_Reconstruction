import os
import sys

from torch.utils.cpp_extension import load

_src_path = os.path.dirname(os.path.abspath(__file__))

if os.name == "posix":
    c_flags = ['-O3', '-std=c++14']
elif os.name == "nt":
    c_flags = ['/O2', '/std:c++17']

    # find cl.exe
    def find_cl_path():
        import glob
        for edition in ["Enterprise", "Professional", "BuildTools", "Community"]:
            paths = sorted(glob.glob(r"C:\\Program Files (x86)\\Microsoft Visual Studio\\*\\%s\\VC\\Tools\\MSVC\\*\\bin\\Hostx64\\x64" % edition), reverse=True)
            if paths:
                return paths[0]

    # If cl.exe is not on path, try to find it.
    if os.system("where cl.exe >nul 2>nul") != 0:
        cl_path = find_cl_path()
        if cl_path is None:
            raise RuntimeError("Could not locate a supported Microsoft Visual C++ installation")
        os.environ["PATH"] += ";" + cl_path

print("backend.py setting up dpcpp module segment_coo ......")
dpcpp_path = os.path.join(_src_path, 'dpcpp')
# Check if the file exists
if os.path.exists(dpcpp_path):
    print("Module file exists at the specified path.")
else:
    print("Module file does not exist at the specified path.")

sys.path.append(dpcpp_path)
from .dpcpp.build_dpcpp_backend import compile_backend

compile_backend(device='cuda')

import _segment_coo_dpcpp as _dpcpp_backend

__all__ = ['_dpcpp_backend']
