#pragma once

#include <sycl/sycl.hpp>
#include <dpct/dpct.hpp>
#include "../extensions.h"

#define CHECK_INPUT(x) AT_ASSERTM(x, "Input mismatch")

__inline__ at::Half __shfl_up_sync(const unsigned mask,
                                              const at::Half var,
                                              const unsigned int delta) {
  return __shfl_up_sync(mask, var.operator sycl::half(), delta);
}

__inline__ at::Half __shfl_down_sync(const unsigned mask,
                                                const at::Half var,
                                                const unsigned int delta) {
  return __shfl_down_sync(mask, var.operator sycl::half(), delta);
}

#ifdef USE_ROCM
__device__ __inline__ at::Half __ldg(const at::Half* ptr) {
  return __ldg(reinterpret_cast<const sycl::half*>(ptr));
}
#define SHFL_UP_SYNC(mask, var, delta) __shfl_up(var, delta)
#define SHFL_DOWN_SYNC(mask, var, delta) __shfl_down(var, delta)
#else
/*
DPCT1108:0: '__shfl_up_sync' was migrated with the experimental feature masked
sub_group function which may not be supported by all compilers or runtimes. You
may need to adjust the code.
*/
#define SHFL_UP_SYNC __shfl_up_sync
/*
DPCT1108:1: '__shfl_down_sync' was migrated with the experimental feature masked
sub_group function which may not be supported by all compilers or runtimes. You
may need to adjust the code.
*/
#define SHFL_DOWN_SYNC __shfl_down_sync
#endif
