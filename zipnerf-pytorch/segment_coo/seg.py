import numpy as np

import os
import sys

import torch
from typing import Optional

cur_path = os.path.dirname(os.path.abspath(__file__))
sys.path.append(cur_path)

def import_segment_coo_backend():
    try:
        import _segment_coo_dpcpp as backend
        print("Import DPCPP segment_coo module as backend......")
    except ImportError:
        from .backend import _dpcpp_backend as backend
        print("Import segment_coo DPCPP backend from backend.py ......")

    return backend

class Backend:
    def __init__(self): 
        self.funcs = import_segment_coo_backend()

        self.gpu_vendor = self.funcs.get_gpu_vendor()

        if self.gpu_vendor == 'intel':
            import intel_extension_for_pytorch
            self.synchronize = torch.xpu.synchronize
            torch.set_default_tensor_type ('torch.xpu.FloatTensor')
        elif self.gpu_vendor == 'nvidia':
            self.synchronize = torch.cuda.synchronize
        else:
            print("Backend: cannot detect the GPU vendor!!!")

    def synchronize(self):
        self.synchronize()

    def get_gpu_vendor(self):
        return self.gpu_vendor

    def get_generator(self):
        if self.gpu_vendor == 'intel':
            return torch.xpu.Generator()

        return None

class Segment():
    def __init__(self):
        self.backend = Backend()
        
    def segment_coo(self, src: torch.Tensor, index: torch.Tensor,
                        out: Optional[torch.Tensor] = None,
                        dim_size: Optional[np.int64] = None,
                        reduce: str = "sum") -> torch.Tensor:
        self.backend.synchronize()
        return self.backend.funcs.segment_coo(src, index, out, dim_size, reduce)

    def segment_coo_dpcpp(self, src: torch.Tensor, index: torch.Tensor,
                    out: Optional[torch.Tensor] = None,
                    dim_size: Optional[np.int64] = None,
                    reduce: str = "sum") -> torch.Tensor:

        if reduce == 'sum' or reduce == 'add' or reduce == 'mean':
            return self.segment_coo(src, index, out, dim_size, reduce)
        else:
            raise ValueError