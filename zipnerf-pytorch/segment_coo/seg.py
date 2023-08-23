import numpy as np

import os
import sys

import torch
from typing import Optional, Tuple

cur_path = os.path.dirname(os.path.abspath(__file__))
sys.path.append(cur_path)

def import_segment_coo_backend(dpcpp_backend):
    if dpcpp_backend:
        try:
            import _segment_coo_dpcpp as backend
            print("Import DPCPP segment_coo module as backend......")
        except ImportError:
            from .backend import _dpcpp_backend as backend
            print("Import segment_coo DPCPP backend from backend.py ......")
    else:
        try:
            import _segment_coo as backend
            print("Import CUDA segment_coo module as backend......")
        except ImportError:
            from .backend import _cuda_backend as backend
            print("Import segment_coo CUDA backend from backend.py ......")

    return backend

class Backend:
    def __init__(self, dpcpp_backend):
        self.funcs = import_segment_coo_backend(dpcpp_backend)

        self.dpcpp_backend = dpcpp_backend
        if self.dpcpp_backend:
            self.gpu_vendor = self.funcs.get_gpu_vendor()

            if self.gpu_vendor == 'intel':
                import intel_extension_for_pytorch
                self.synchronize = torch.xpu.synchronize
                torch.set_default_tensor_type ('torch.xpu.FloatTensor')
            elif self.gpu_vendor == 'nvidia':
                self.synchronize = torch.cuda.synchronize
            else:
                print("Backend: cannot detect the GPU vendor!!!")
        else:
            #if dpcpp_backend is false, we'll take it as the backend is cuda
            self.gpu_vendor = 'nvidia'
        print(f"identified backend is {self.gpu_vendor} gpu")

    def synchronize(self):
        if self.dpcpp_backend:
            self.synchronize()

    def get_gpu_vendor(self):
        return self.gpu_vendor

    def get_generator(self):
        if self.gpu_vendor == 'intel':
            return torch.xpu.Generator()

        return None

class Segment():
    def __init__(self, dpcpp_backend = False):
        self.backend = Backend(dpcpp_backend)
        
    def segment_sum_coo(self, src: torch.Tensor, index: torch.Tensor,
                        out: Optional[torch.Tensor] = None,
                        dim_size: Optional[int] = None) -> torch.Tensor:
        return torch.ops.torch_scatter.segment_sum_coo(src, index, out, dim_size)

    def segment_add_coo(self, src: torch.Tensor, index: torch.Tensor,
                        out: Optional[torch.Tensor] = None,
                        dim_size: Optional[int] = None) -> torch.Tensor:
        return torch.ops.torch_scatter.segment_sum_coo(src, index, out, dim_size)

    def segment_mean_coo(self, src: torch.Tensor, index: torch.Tensor,
                         out: Optional[torch.Tensor] = None,
                         dim_size: Optional[int] = None) -> torch.Tensor:
        return torch.ops.torch_scatter.segment_mean_coo(src, index, out, dim_size)

    def segment_coo_dpcpp(self, src: torch.Tensor, index: torch.Tensor,
                    out: Optional[torch.Tensor] = None,
                    dim_size: Optional[int] = None,
                    reduce: str = "sum") -> torch.Tensor:
        r"""
        |

        .. image:: https://raw.githubusercontent.com/rusty1s/pytorch_scatter/
                master/docs/source/_figures/segment_coo.svg?sanitize=true
            :align: center
            :width: 400px

        |

        Reduces all values from the :attr:`src` tensor into :attr:`out` at the
        indices specified in the :attr:`index` tensor along the last dimension of
        :attr:`index`.
        For each value in :attr:`src`, its output index is specified by its index
        in :attr:`src` for dimensions outside of :obj:`index.dim() - 1` and by the
        corresponding value in :attr:`index` for dimension :obj:`index.dim() - 1`.
        The applied reduction is defined via the :attr:`reduce` argument.

        Formally, if :attr:`src` and :attr:`index` are :math:`n`-dimensional and
        :math:`m`-dimensional tensors with
        size :math:`(x_0, ..., x_{m-1}, x_m, x_{m+1}, ..., x_{n-1})` and
        :math:`(x_0, ..., x_{m-1}, x_m)`, respectively, then :attr:`out` must be an
        :math:`n`-dimensional tensor with size
        :math:`(x_0, ..., x_{m-1}, y, x_{m+1}, ..., x_{n-1})`.
        Moreover, the values of :attr:`index` must be between :math:`0` and
        :math:`y - 1` in ascending order.
        The :attr:`index` tensor supports broadcasting in case its dimensions do
        not match with :attr:`src`.

        For one-dimensional tensors with :obj:`reduce="sum"`, the operation
        computes

        .. math::
            \mathrm{out}_i = \mathrm{out}_i + \sum_j~\mathrm{src}_j

        where :math:`\sum_j` is over :math:`j` such that
        :math:`\mathrm{index}_j = i`.

        In contrast to :meth:`scatter`, this method expects values in :attr:`index`
        **to be sorted** along dimension :obj:`index.dim() - 1`.
        Due to the use of sorted indices, :meth:`segment_coo` is usually faster
        than the more general :meth:`scatter` operation.

        .. note::

            This operation is implemented via atomic operations on the GPU and is
            therefore **non-deterministic** since the order of parallel operations
            to the same value is undetermined.
            For floating-point variables, this results in a source of variance in
            the result.

        :param src: The source tensor.
        :param index: The sorted indices of elements to segment.
            The number of dimensions of :attr:`index` needs to be less than or
            equal to :attr:`src`.
        :param out: The destination tensor.
        :param dim_size: If :attr:`out` is not given, automatically create output
            with size :attr:`dim_size` at dimension :obj:`index.dim() - 1`.
            If :attr:`dim_size` is not given, a minimal sized output tensor
            according to :obj:`index.max() + 1` is returned.
        :param reduce: The reduce operation (:obj:`"sum"`, :obj:`"mean"`,
            :obj:`"min"` or :obj:`"max"`). (default: :obj:`"sum"`)

        :rtype: :class:`Tensor`

        .. code-block:: python

            from torch_scatter import segment_coo

            src = torch.randn(10, 6, 64)
            index = torch.tensor([0, 0, 1, 1, 1, 2])
            index = index.view(1, -1)  # Broadcasting in the first and last dim.

            out = segment_coo(src, index, reduce="sum")

            print(out.size())

        .. code-block::

            torch.Size([10, 3, 64])
        """
        if reduce == 'sum' or reduce == 'add':
            return self.segment_sum_coo(src, index, out, dim_size)
        elif reduce == 'mean':
            return self.segment_mean_coo(src, index, out, dim_size)
        else:
            raise ValueError

    def gather_coo(self, src: torch.Tensor, index: torch.Tensor,
                   out: Optional[torch.Tensor] = None) -> torch.Tensor:
        return torch.ops.torch_scatter.gather_coo(src, index, out)