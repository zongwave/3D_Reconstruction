#include <sycl/sycl.hpp>
#include <dpct/dpct.hpp>
#include "TensorInfo.h"

#include <ATen/ATen.h>
#include "reducer.dp.hpp"
#include "utils.dp.hpp"
#include <cmath>

// #define THREADS 256
// #define THREADS 512
#define THREADS 512
#define BLOCKS(TB, N) (TB * N + THREADS - 1) / THREADS
#define SUB_GRP_SIZE 32

// CTA size
sycl::range<3> nthreads(1, 1, THREADS);

static bool select_device = false;

bool select_custom_device() {
    std::cout << "Select_custom_device " << std::endl;

    // Figure out how many devices exist
    dpct::device_info prop;
    int dev = 0;
    int n_dev = dpct::dev_mgr::instance().device_count();
    std::cout << "query device count: " << n_dev << std::endl;

    for (int i = 0; i < n_dev; i++) {
	    dpct::dev_mgr::instance().get_device(i).get_device_info(prop);
        std::string name = prop.get_name();
	    bool is_gpu = dpct::dev_mgr::instance().get_device(i).is_gpu();
	    bool is_cpu = dpct::dev_mgr::instance().get_device(i).is_cpu();

    #if INTEL_GPU == 1
        if (name.find("Intel(R)") != std::string::npos) {
            dev = i;
            break;
        }
    #elif NVIDIA_GPU == 1
        if (name.find("NVIDIA") != std::string::npos) {
	        dev = i;
	        break;
        }
    #endif
	}
    dpct::dev_mgr::instance().select_device(dev);
    dpct::dev_mgr::instance().get_device(dev).get_device_info(prop);
    std::cout << "Running on " << prop.get_name() << std::endl;

    // std::vector<size_t> sg_sizes = dpct::dev_mgr::instance().get_device(dev).get_info<sycl::info::device::sub_group_sizes>();
    // std::cout << "Supported sub-group sizes: ";
    // for (int i=0; i<sg_sizes.size(); i++) {
    //   std::cout << sg_sizes[i] << " ";
    // }
    std::cout << std::endl;
    return true;
}

template <typename scalar_t, ReductionType REDUCE, bool HAS_VAL>
void
segment_coo_kernel(const scalar_t *src_data,
                   const TensorInfo<int64_t, uint64_t> index_info,
                   scalar_t *out_data, size_t E, size_t N,
                   const sycl::nd_item<3> &item_ct1) {

  // Each thread processes exactly one entry. Within a warp, we perform a
  // parallel reduction across equal indices, and write the intermediate
  // result via atomics.

  uint64_t row_idx = item_ct1.get_group(2) * item_ct1.get_local_range(2) +
                item_ct1.get_local_id(2);
  uint64_t lane_idx = row_idx & (SUB_GRP_SIZE - 1);
  uint64_t D = index_info.sizes[index_info.dims - 1];

  if (row_idx < E) {
    uint64_t offset = IndexToOffset<int64_t, uint64_t, -1>::get(
        row_idx, index_info);
   uint64_t idx = index_info.data[offset], next_idx;
    uint64_t out_idx = (row_idx / D) * N + idx;

    scalar_t val = HAS_VAL ? src_data[row_idx] : (scalar_t)1, tmp;

#pragma unroll
    for (int i = 1; i < SUB_GRP_SIZE; i *= 2) {
      // Parallel reduction inside a single warp.
      //tmp = __devicelib_ConvertFToBF16INTEL(SHFL_UP_SYNC(__devicelib_ConvertBF16ToFINTEL(val), i, item_ct1));
      tmp = SHFL_UP_SYNC(val, i, item_ct1);
      next_idx = SHFL_UP_SYNC(idx, i, item_ct1);
      if (lane_idx >= i && row_idx / D == (row_idx - i) / D) {
        assert(idx >= next_idx);
        if (idx == next_idx)
          Reducer<scalar_t, REDUCE>::update(&val, tmp);
      }
    }

    next_idx = SHFL_DOWN_SYNC(idx, 1, item_ct1);
    if (lane_idx == SUB_GRP_SIZE - 1 || row_idx / D != (row_idx + 1) / D ||
        idx != next_idx)
      Reducer<scalar_t, REDUCE>::atomic_write(out_data + out_idx, val);
  }
}

template <typename scalar_t>
void segment_coo_arg_kernel(
    const scalar_t *src_data,
    const TensorInfo<int64_t, uint64_t> index_info,
    scalar_t *out_data, uint64_t *arg_out_data, size_t E, size_t N,
    const sycl::nd_item<3> &item_ct1) {

  uint64_t row_idx = item_ct1.get_group(2) * item_ct1.get_local_range(2) +
                item_ct1.get_local_id(2);
  uint64_t D = index_info.sizes[index_info.dims - 1];

  if (row_idx < E) {
    uint64_t offset = IndexToOffset<int64_t, uint64_t, -1>::get(
        row_idx, index_info);
   uint64_t idx = index_info.data[offset];
    uint64_t out_idx = (row_idx / D) * N + idx;

    scalar_t val = *(out_data + out_idx);
    if (src_data[row_idx] == val)
      arg_out_data[out_idx] = row_idx % D;
  }
}

template <typename scalar_t, ReductionType REDUCE, uint64_t TB>
void segment_coo_broadcast_kernel(
    const scalar_t *src_data,
    const TensorInfo<int64_t, uint64_t> index_info,
    scalar_t *out_data, size_t E, size_t K, size_t N,
    const sycl::nd_item<3> &item_ct1) {

  // Each thread processes a single column and `TB` index entries. Coalesced
  // read and write is performed in column-major order. The intermediate
  // results are written via atomics.

  uint64_t D = index_info.sizes[index_info.dims - 1];
  uint64_t E_1 = E / D;
  uint64_t E_2 = (D - 1) + TB - ((D - 1) % TB);

  uint64_t row_idx = item_ct1.get_group(2) * item_ct1.get_local_range(1) +
                item_ct1.get_local_id(1);
  uint64_t col_idx = item_ct1.get_group(1) * item_ct1.get_local_range(2) +
                item_ct1.get_local_id(2);

  uint64_t dim_start = (row_idx * TB) / E_2;
  uint64_t row_start = (row_idx * TB) % E_2;

  if (dim_start < E_1 && col_idx < K) {

    uint64_t offset = IndexToOffset<int64_t, uint64_t, -1>::get(
        dim_start * D + row_start, index_info);
    uint64_t idx1 = *(index_info.data + offset), idx2;

    scalar_t val = src_data[K * (dim_start * D + row_start) + col_idx];

#pragma unroll
    for (uint64_t i = 1; i < TB; i++) {
      if (row_start + i >= D)
        break;

      idx2 = *(index_info.data + offset +
                   i * index_info.strides[index_info.dims - 1]);
      assert(idx1 <= idx2);
      if (idx1 == idx2) {
        Reducer<scalar_t, REDUCE>::update(
            &val, src_data[K * (dim_start * D + row_start + i) + col_idx]);
      } else {
        Reducer<scalar_t, REDUCE>::atomic_write(
            out_data + (dim_start * N + idx1) * K + col_idx, val);
        val = src_data[K * (dim_start * D + row_start + i) + col_idx];
      }

      idx1 = idx2;
    }

    Reducer<scalar_t, REDUCE>::atomic_write(
        out_data + (dim_start * N + idx1) * K + col_idx, val);
  }
}

template <typename scalar_t>
void segment_coo_arg_broadcast_kernel(
    const scalar_t *src_data,
    const TensorInfo<int64_t, uint64_t> index_info,
    scalar_t *out_data,uint64_t *arg_out_data, size_t E, size_t K, size_t N,
    const sycl::nd_item<3> &item_ct1) {

  uint64_t thread_idx = item_ct1.get_group(2) * item_ct1.get_local_range(2) +
                   item_ct1.get_local_id(2);
  uint64_t row_idx = thread_idx / K;
  uint64_t col_idx = thread_idx % K;
  uint64_t D = index_info.sizes[index_info.dims - 1];

  if (row_idx < E && col_idx < K) {
    uint64_t offset = IndexToOffset<int64_t, uint64_t, -1>::get(
        row_idx, index_info);
    uint64_t idx = *(index_info.data + offset);
    uint64_t out_idx = ((row_idx / D) * N + idx) * K + col_idx;

    scalar_t val = *(out_data + out_idx);
    if (src_data[thread_idx] == val)
      arg_out_data[out_idx] = row_idx % D;
  }
}

std::tuple<torch::Tensor, torch::optional<torch::Tensor>>
segment_coo(torch::Tensor src, torch::Tensor index,
                 torch::optional<torch::Tensor> optional_out,
                 torch::optional<int64_t> dim_size, std::string reduce) {
					 
   if (!select_device) {
        printf("select device ...");
        select_device = select_custom_device();
    }

  CHECK_INPUT(src.dim() >= index.dim()); 
  auto sizes = index.sizes().vec();
  
  for (uint64_t i = 0; i < index.dim(); i++) {
    sizes[i] = src.size(i);
  }
  index = index.expand(sizes);

  auto dim = index.dim() - 1;

  src = src.contiguous();

  torch::Tensor out;
  if (optional_out.has_value()) {
    out = optional_out.value().contiguous();
    for (uint64_t i = 0; i < out.dim(); i++)
      if (i != dim)
        CHECK_INPUT(src.size(i) == out.size(i));
  } else {
    sizes = src.sizes().vec();
    if (dim_size.has_value())
      sizes[dim] = dim_size.value();
    else if (index.numel() == 0)
      sizes[dim] = 0;
    else {
      auto tmp = index.select(dim, index.size(dim) - 1);
      tmp = tmp.numel() > 1 ? tmp.max() : tmp;
      sizes[dim] = 1 + tmp.cpu().data_ptr<int64_t>()[0];
    }
    out = torch::zeros(sizes, src.options());
  }

  torch::optional<torch::Tensor> arg_out = torch::nullopt;
  uint64_t *arg_out_data = nullptr;
  if (reduce2REDUCE.at(reduce) == MEAN) {
    auto sizes = index.sizes().vec();
    sizes[dim] = out.size(dim);
    arg_out = torch::zeros(sizes, out.options());
  }

  if (index.numel() == 0)
    return std::make_tuple(out, arg_out);

  auto E = index.numel();
  auto E_2 = index.size(dim);
  auto E_1 = index.numel() / E_2;
  auto K = src.numel() / E;
  auto N = out.size(dim);
  auto avg_len = (float)E_2 / (float)N;

  auto index_info = getTensorInfo<int64_t, uint64_t>(index);

  dpct::device_ext &dev_ct1 = dpct::get_current_device();
  sycl::queue &stream = dev_ct1.default_queue();

  // Make sure the size is not too large
  // int64_t wgroup_size = fmin(dev_ct1.get_info<sycl::info::device::max_work_group_size>(), E + (E % 2)); 
  // std::cout << "wgroup_size: " << wgroup_size << " ";

  // auto part_size = wgroup_size * 2;

  // auto local_mem_size = dev_ct1.get_info<sycl::info::device::local_mem_size>();
  // if (local_mem_size < (wgroup_size * sizeof(int64_t))) {
  //   throw "Device doesn't have enough local memory!";
  // }

  AT_DISPATCH_ALL_TYPES_AND2(at::ScalarType::Half, at::ScalarType::BFloat16, src.scalar_type(), "_", [&] {
    auto src_data = src.data_ptr<scalar_t>();
    auto out_data = out.data_ptr<scalar_t>();

    AT_DISPATCH_REDUCTION_TYPES(reduce, [&] {
      if (!optional_out.has_value())
        out.fill_(Reducer<scalar_t, REDUCE>::init());

      if (K == 1){
        stream.submit([&](sycl::handler &cgh) {
          sycl::range<3> global_range(1, 1, BLOCKS(1, E) * THREADS);
          cgh.parallel_for(sycl::nd_range<3>(global_range, nthreads), [=](sycl::nd_item<3> item_ct1)[[intel::reqd_sub_group_size(SUB_GRP_SIZE)]] 
          {segment_coo_kernel<scalar_t, REDUCE, true>(src_data, index_info, out_data, E, N, item_ct1);});
        });
        stream.wait();
      }
      else if (avg_len <= 8){
        stream.submit([&](sycl::handler &cgh) {
          cgh.parallel_for(sycl::nd_range<3>(sycl::range<3>(1, (K + 31) / 32, (E_1 * ((E_2 + 3) / 4) + 7) / 8) * sycl::range<3>(1, 8, 32), 
          sycl::range<3>(1, 8, 32)),
          [=](sycl::nd_item<3> item_ct1)[[intel::reqd_sub_group_size(SUB_GRP_SIZE)]] 
          {segment_coo_broadcast_kernel<scalar_t, REDUCE, 4>(src_data, index_info, out_data, E, K, N, item_ct1);});
           });
        stream.wait();
      }
      else if (avg_len <= 16){
        stream.submit([&](sycl::handler &cgh) {
          cgh.parallel_for(sycl::nd_range<3>(sycl::range<3>(1, (K + 31) / 32, (E_1 * ((E_2 + 7) / 8) + 7) / 8) * sycl::range<3>(1, 8, 32),
          sycl::range<3>(1, 8, 32)),
          [=](sycl::nd_item<3> item_ct1)[[intel::reqd_sub_group_size(SUB_GRP_SIZE)]] 
          {segment_coo_broadcast_kernel<scalar_t, REDUCE, 8>(src_data, index_info, out_data, E, K, N, item_ct1);});
          });
        stream.wait();
       }
      else if (avg_len <= 32){
        stream.submit([&](sycl::handler &cgh) {
          cgh.parallel_for(sycl::nd_range<3>(sycl::range<3>(1, (K + 31) / 32, (E_1 * ((E_2 + 15) / 16) + 7) / 8) * sycl::range<3>(1, 8, 32),
          sycl::range<3>(1, 8, 32)), 
          [=](sycl::nd_item<3> item_ct1)[[intel::reqd_sub_group_size(SUB_GRP_SIZE)]]  
          {segment_coo_broadcast_kernel<scalar_t, REDUCE, 16>(src_data, index_info, out_data, E, K, N, item_ct1);});
          });
        stream.wait();
      }
      else{
        stream.submit([&](sycl::handler &cgh) {
          cgh.parallel_for(sycl::nd_range<3>(sycl::range<3>(1, (K + 31) / 32, (E_1 * ((E_2 + 31) / 32) + 7) / 8) * sycl::range<3>(1, 8, 32),
          sycl::range<3>(1, 8, 32)),
          [=](sycl::nd_item<3> item_ct1)[[intel::reqd_sub_group_size(SUB_GRP_SIZE)]] 
          {segment_coo_broadcast_kernel<scalar_t, REDUCE, 32>(src_data, index_info, out_data, E, K, N, item_ct1);});
          });
        stream.wait();
      }
      if (REDUCE == MEAN) {
        stream.submit([&](sycl::handler &cgh) {
          auto count_data = arg_out.value().data_ptr<scalar_t>();
          // auto global_range = BLOCKS(1, E) * nthreads;
          sycl::range<3> global_range(1, 1, BLOCKS(1, E) * THREADS);
          cgh.parallel_for(sycl::nd_range<3>(global_range, nthreads), 
          [=](sycl::nd_item<3> item_ct1)[[intel::reqd_sub_group_size(SUB_GRP_SIZE)]]  
          {segment_coo_kernel<scalar_t, SUM, false>(nullptr, index_info, count_data, E, N, item_ct1);});

          arg_out.value().masked_fill_(arg_out.value() < (scalar_t)1,
                                     (scalar_t)1);
          auto count = arg_out.value();
          for (uint64_t i = dim + 1; i < out.dim(); i++)
            count = count.unsqueeze(-1);
          if (out.is_floating_point())
            out.true_divide_(count);
          else
            out.div_(count, "floor");
        });
        stream.wait();
      }
    });
  });
  
  return std::make_tuple(out, arg_out);
}

template <typename scalar_t>
void
gather_coo_kernel(const scalar_t *src_data,
                  const TensorInfo<int64_t, uint64_t> index_info,
                  scalar_t *out_data, size_t E, size_t N,
                  const sycl::nd_item<3> &item_ct1) {

  uint64_t row_idx = item_ct1.get_group(2) * item_ct1.get_local_range(2) +
                item_ct1.get_local_id(2);

  if (row_idx < E) {
    uint64_t offset = IndexToOffset<int64_t, uint64_t, -1>::get(
        row_idx, index_info);
    uint64_t row = index_info.data[offset];

    offset = (row_idx / index_info.sizes[index_info.dims - 1]) * N;
    scalar_t val = *(src_data + offset + row);

    out_data[row_idx] = val;
  }
}

template <typename scalar_t>
void gather_coo_broadcast_kernel(
    const scalar_t *src_data,
    const TensorInfo<int64_t, uint64_t> index_info,
    scalar_t *out_data, size_t E, size_t K, size_t N,
    const sycl::nd_item<3> &item_ct1) {

  uint64_t thread_idx = item_ct1.get_group(2) * item_ct1.get_local_range(2) +
                   item_ct1.get_local_id(2);
  uint64_t row_idx = thread_idx / K;
  uint64_t col_idx = thread_idx % K;

  if (thread_idx < E * K) {
    uint64_t offset = IndexToOffset<int64_t, uint64_t, -1>::get(
        row_idx, index_info);
    uint64_t row = index_info.data[offset];

    offset = (row_idx / index_info.sizes[index_info.dims - 1]) * N * K;
    scalar_t val = *(src_data + offset + K * row + col_idx);

    out_data[thread_idx] = val;
  }
}

torch::Tensor gather_coo(torch::Tensor src, torch::Tensor index,
                              torch::optional<torch::Tensor> optional_out) {

  CHECK_INPUT(src.dim() >= index.dim());
  auto sizes = index.sizes().vec();
  
  for (auto i = 0; i < index.dim() - 1; i++)
    sizes[i] = src.size(i);
  index = index.expand(sizes);

  auto dim = index.dim() - 1;

  src = src.contiguous();

  torch::Tensor out;
  if (optional_out.has_value()) {
    out = optional_out.value().contiguous();
    for (auto i = 0; i < src.dim(); i++)
      if (i != dim)
        CHECK_INPUT(src.size(i) == out.size(i));
    CHECK_INPUT(index.size(dim) == out.size(dim));
  } else {
    auto sizes = src.sizes().vec();
    sizes[dim] = index.size(dim);
    out = torch::empty(sizes, src.options());
  }

  if (index.numel() == 0)
    return out;

  auto E = index.numel();
  auto K = out.numel() / E;
  auto N = src.size(dim);

  auto index_info = getTensorInfo<int64_t, uint64_t>(index);
  //auto stream = at::cuda::getCurrentCUDAStream();
  //sycl::queue stream = get_queue()
  dpct::device_ext &dev_ct1 = dpct::get_current_device();
  sycl::queue &stream = dev_ct1.default_queue();

  AT_DISPATCH_ALL_TYPES_AND2(at::ScalarType::Half, at::ScalarType::BFloat16, src.scalar_type(), "_", [&] {
    auto src_data = src.data_ptr<scalar_t>();
    auto out_data = out.data_ptr<scalar_t>();

    if (K == 1){
      stream.submit([&](sycl::handler &cgh) {
        //auto global_range = BLOCKS(1, E) * nthreads;
        sycl::range<3> global_range(1, 1, BLOCKS(1, E) * THREADS);
        cgh.parallel_for(sycl::nd_range<3>(global_range, nthreads), [=](sycl::nd_item<3> item_ct1)[[intel::reqd_sub_group_size(SUB_GRP_SIZE)]]  
          {gather_coo_kernel<scalar_t>(src_data, index_info, out_data, E, N, item_ct1);});
        });
      stream.wait();
      }
    else{
      stream.submit([&](sycl::handler &cgh) {
        //auto global_range = BLOCKS(1, E * K) * nthreads;
        sycl::range<3> global_range(1, 1, BLOCKS(1, E * K) * THREADS);
        cgh.parallel_for(sycl::nd_range<3>(global_range, nthreads), [=](sycl::nd_item<3> item_ct1)[[intel::reqd_sub_group_size(SUB_GRP_SIZE)]] 
          {gather_coo_broadcast_kernel<scalar_t>(src_data, index_info, out_data, E, K, N, item_ct1);});
          });
      stream.wait();
      }
  });
  
  return out;
};
