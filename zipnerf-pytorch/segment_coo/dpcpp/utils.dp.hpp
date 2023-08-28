#pragma once

#include <sycl/sycl.hpp>
#include <dpct/dpct.hpp>
#include <torch/torch.h>

#define CHECK_INPUT(x) AT_ASSERTM(x, "Input mismatch")

//inline at::Half shfl_up_sync(const at::Half var, const unsigned int delta,
template <typename scalar_t>
inline scalar_t shfl_up_sync(const scalar_t var, const unsigned int delta,
sycl::nd_item<3> item_ct1, unsigned w = 0) {
  if (!w) w = item_ct1.get_sub_group().get_local_range().get(0);
    // This call will wait for all work-items to arrive which will never happen since only work-items with tid < 8 will encounter this call.
    return sycl::shift_group_right(item_ct1.get_sub_group(), var, delta);
}

//inline at::Half shfl_down_sync(const at::Half var, const unsigned int delta,
template <typename scalar_t>
inline scalar_t shfl_down_sync(const scalar_t var, const unsigned int delta,
sycl::nd_item<3> item_ct1, unsigned w = 0) {
  if (!w) w = item_ct1.get_sub_group().get_local_range().get(0);
    // This call will wait for all work-items to arrive which will never happen since only work-items with tid < 8 will encounter this call.
    return sycl::shift_group_left(item_ct1.get_sub_group(), var, delta);
}

#ifdef USE_ROCM
inline at::Half *(const at::Half* ptr) {
  return *(reinterpret_cast<const sycl::half*>(ptr));
}
#define SHFL_UP_SYNC(var, delta) sycl::shift_group_right(var, delta)
#define SHFL_DOWN_SYNC(var, delta) sycl::shift_group_left(var, delta)
#else
#define SHFL_UP_SYNC shfl_up_sync
#define SHFL_DOWN_SYNC shfl_down_sync
#endif
