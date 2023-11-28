#pragma once

#include <torch/extension.h>

#define CHECK_CUDA(x) TORCH_CHECK(x.is_cuda(), #x " must be a CUDA tensor")
#define CHECK_CONTIGUOUS(x) \
    TORCH_CHECK(x.is_contiguous(), #x " must be contiguous")
#define CHECK_INPUT(x) \
    CHECK_CUDA(x);     \
    CHECK_CONTIGUOUS(x)
#define CUDA_GET_THREAD_ID(tid, Q)                         \
    const int tid = blockIdx.x * blockDim.x + threadIdx.x; \
    if (tid >= Q)                                          \
    return
#define CUDA_N_BLOCKS_NEEDED(Q, CUDA_N_THREADS) ((Q - 1) / CUDA_N_THREADS + 1)
#define DEVICE_GUARD(_ten) \
    const at::cuda::OptionalCUDAGuard device_guard(device_of(_ten));

template <typename scalar_t>
inline __device__ __host__ scalar_t ceil_div(scalar_t a, scalar_t b)
{
  return (a + b - 1) / b;
}

struct RaySegmentsSpec {
  torch::Tensor vals;        // [n_edges] or [n_rays, n_edges_per_ray]
  // for flattened tensor
  torch::Tensor chunk_starts; // [n_rays]
  torch::Tensor chunk_cnts;   // [n_rays]
  torch::Tensor ray_indices;      // [n_edges]
  torch::Tensor is_left;      // [n_edges] have n_bins true values
  torch::Tensor is_right;     // [n_edges] have n_bins true values
  torch::Tensor is_valid;     // [n_edges] have n_bins true values

  inline void check() {
    CHECK_INPUT(vals);
    TORCH_CHECK(vals.defined());

    // batched tensor [..., n_edges_per_ray]
    if (vals.ndimension() > 1) return;

    // flattend tensor [n_edges]
    CHECK_INPUT(chunk_starts);
    CHECK_INPUT(chunk_cnts);
    TORCH_CHECK(chunk_starts.defined());
    TORCH_CHECK(chunk_cnts.defined());
    TORCH_CHECK(chunk_starts.ndimension() == 1);
    TORCH_CHECK(chunk_cnts.ndimension() == 1);
    TORCH_CHECK(chunk_starts.numel() == chunk_cnts.numel());
    if (ray_indices.defined()) {
      CHECK_INPUT(ray_indices);
      TORCH_CHECK(ray_indices.ndimension() == 1);
      TORCH_CHECK(vals.numel() == ray_indices.numel());
    }
    if (is_left.defined()) {
      CHECK_INPUT(is_left);
      TORCH_CHECK(is_left.ndimension() == 1);
      TORCH_CHECK(vals.numel() == is_left.numel());
    }
    if (is_right.defined()) {
      CHECK_INPUT(is_right);
      TORCH_CHECK(is_right.ndimension() == 1);
      TORCH_CHECK(vals.numel() == is_right.numel());
    }
    if (is_valid.defined()) {
      CHECK_INPUT(is_valid);
      TORCH_CHECK(is_valid.ndimension() == 1);
      TORCH_CHECK(vals.numel() == is_valid.numel());
    }
  }

  inline void memalloc_cnts(int32_t n_rays, at::TensorOptions options, bool zero_init = true) {
    TORCH_CHECK(!chunk_cnts.defined());
    if (zero_init) {
      chunk_cnts = torch::zeros({n_rays}, options.dtype(torch::kLong));
    } else {
      chunk_cnts = torch::empty({n_rays}, options.dtype(torch::kLong));
    }
  }

  inline void memalloc_data(int32_t size, bool alloc_masks = true, bool zero_init = true, bool alloc_valid = false) {
    TORCH_CHECK(chunk_cnts.defined());
    TORCH_CHECK(!vals.defined());

    if (zero_init) {
      vals = torch::zeros({size}, chunk_cnts.options().dtype(torch::kFloat32));
      ray_indices = torch::zeros({size}, chunk_cnts.options().dtype(torch::kLong));
      if (alloc_masks) {
        is_left = torch::zeros({size}, chunk_cnts.options().dtype(torch::kBool));
        is_right = torch::zeros({size}, chunk_cnts.options().dtype(torch::kBool));
      }
    } else {
      vals = torch::empty({size}, chunk_cnts.options().dtype(torch::kFloat32));
      ray_indices = torch::empty({size}, chunk_cnts.options().dtype(torch::kLong));
      if (alloc_masks) {
        is_left = torch::empty({size}, chunk_cnts.options().dtype(torch::kBool));
        is_right = torch::empty({size}, chunk_cnts.options().dtype(torch::kBool));
      }
    }
    if (alloc_valid) {
      is_valid = torch::zeros({size}, chunk_cnts.options().dtype(torch::kBool));
    }
  }

  inline int64_t memalloc_data_from_chunk(bool alloc_masks = true, bool zero_init = true, bool alloc_valid = false) {
    TORCH_CHECK(chunk_cnts.defined());
    TORCH_CHECK(!chunk_starts.defined());
    
    torch::Tensor cumsum = torch::cumsum(chunk_cnts, 0, chunk_cnts.scalar_type());
    int64_t n_edges = cumsum[-1].item<int64_t>();
    
    chunk_starts = cumsum - chunk_cnts;
    memalloc_data(n_edges, alloc_masks, zero_init, alloc_valid);
    return 1;
  }

  // compute the chunk_start from chunk_cnts
  inline int64_t compute_chunk_start() {
    TORCH_CHECK(chunk_cnts.defined());
    // TORCH_CHECK(!chunk_starts.defined());
    
    torch::Tensor cumsum = torch::cumsum(chunk_cnts, 0, chunk_cnts.scalar_type());
    chunk_starts = cumsum - chunk_cnts;
    return 1;
  }
};


struct PackedRaySegmentsSpec {
    PackedRaySegmentsSpec(RaySegmentsSpec& spec) :
        vals(spec.vals.defined() ? spec.vals.data_ptr<float>() : nullptr),
        is_batched(spec.vals.defined() ? spec.vals.dim() > 1 : false),
        // for flattened tensor
        chunk_starts(spec.chunk_starts.defined() ? spec.chunk_starts.data_ptr<int64_t>() : nullptr),
        chunk_cnts(spec.chunk_cnts.defined() ? spec.chunk_cnts.data_ptr<int64_t>(): nullptr),
        ray_indices(spec.ray_indices.defined() ? spec.ray_indices.data_ptr<int64_t>() : nullptr),
        is_left(spec.is_left.defined() ? spec.is_left.data_ptr<bool>() : nullptr),
        is_right(spec.is_right.defined() ? spec.is_right.data_ptr<bool>() : nullptr),
        is_valid(spec.is_valid.defined() ? spec.is_valid.data_ptr<bool>() : nullptr),
        // for dimensions
        n_edges(spec.vals.defined() ? spec.vals.numel() : 0),
        n_rays(spec.chunk_cnts.defined() ? spec.chunk_cnts.size(0) : 0),  // for flattened tensor
        n_edges_per_ray(spec.vals.defined() ? spec.vals.size(-1) : 0)   // for batched tensor
    { }

    float* vals;
    bool is_batched;

    int64_t* chunk_starts;
    int64_t* chunk_cnts; 
    int64_t* ray_indices;
    bool* is_left;
    bool* is_right;
    bool* is_valid;

    int64_t n_edges;
    int32_t n_rays;
    int32_t n_edges_per_ray;
};


struct SingleRaySpec {
    // TODO: check inv_dir if dir is zero.
    __device__ SingleRaySpec(
        float *rays_o, float *rays_d, float tmin, float tmax) :
        origin{rays_o[0], rays_o[1], rays_o[2]},
        dir{rays_d[0], rays_d[1], rays_d[2]},
        inv_dir{1.0f/rays_d[0], 1.0f/rays_d[1], 1.0f/rays_d[2]},
        tmin{tmin},
        tmax{tmax}
    { }

    float3 origin;
    float3 dir;
    float3 inv_dir;
    float tmin;
    float tmax;
};

struct AABBSpec {
    __device__ AABBSpec(float *aabb) :
        min{aabb[0], aabb[1], aabb[2]},
        max{aabb[3], aabb[4], aabb[5]}
    { }
    __device__ AABBSpec(float3 min, float3 max) :
        min{min.x, min.y, min.z},
        max{max.x, max.y, max.z}
    { }
    float3 min;
    float3 max;
};
