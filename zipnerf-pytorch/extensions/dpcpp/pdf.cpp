#include <sycl/sycl.hpp>
#include <dpct/dpct.hpp>

#include <ATen/ATen.h>
#include <torch/torch.h>

#include <algorithm>
#include <stdexcept>

#include <stdint.h>
#include <cstdio>
#include <iostream>

using namespace sycl;

#define CHECK_CONTIGUOUS(x) TORCH_CHECK(x.is_contiguous(), #x " must be a contiguous tensor")

const float eps = 1e-8;


template <typename scalar_t>
inline scalar_t ceil_div(scalar_t a, scalar_t b)
{
  return (a + b - 1) / b;
}


struct RaySegments {
    RaySegments(const at::Tensor& t) :
        vals(t.defined() ? t.data_ptr<float>() : nullptr),
        n_edges(t.defined() ? t.numel() : 0),
        n_edges_per_ray(t.defined() ? t.size(-1) : 0)
    { }

    float* vals;

    int64_t n_edges;
    int32_t n_edges_per_ray;
};

template <typename T>
inline T div_round_up(T val, T divisor) {
    return (val + divisor - 1) / divisor;
}

// Taken from:
// https://github.com/pytorch/pytorch/blob/8f1c3c68d3aba5c8898bfb3144988aab6776d549/aten/src/ATen/native/cuda/Bucketization.cu
template<typename input_t>
int64_t lower_bound(const input_t *data_ss, int64_t start, int64_t end, const input_t val, const int64_t *data_sort) {
  // sorter gives relative ordering for ND tensors, so we need to save and add the non-updated start as an offset
  // i.e. the second row of a 3x3 tensors starts at element 3 but sorter's second row only contains 0, 1, or 2
  const int64_t orig_start = start;
  while (start < end) {
    const int64_t mid = start + ((end - start) >> 1);
    const input_t mid_val = data_sort ? data_ss[orig_start + data_sort[mid]] : data_ss[mid];
    if (!(mid_val >= val)) {
      start = mid + 1;
    }
    else {
      end = mid;
    }
  }
  return start;
}

template <typename scalar_t>
int64_t upper_bound(const scalar_t *data_ss, int64_t start, int64_t end, const scalar_t val, const int64_t *data_sort)
{
  // sorter gives relative ordering for ND tensors, so we need to save and add the non-updated start as an offset
  // i.e. the second row of a 3x3 tensors starts at element 3 but sorter's second row only contains 0, 1, or 2
  const int64_t orig_start = start;
  while (start < end)
  {
    const int64_t mid = start + ((end - start) >> 1);
    const scalar_t mid_val = data_sort ? data_ss[orig_start + data_sort[mid]] : data_ss[mid];
    if (!(mid_val > val))
    {
      start = mid + 1;
    }
    else
    {
      end = mid;
    }
  }
  return start;
}


void sample_intervals_kernel(
    const bool rand,
    const RaySegments ray_segments,
    const float *cdfs,
    const bool single_jitter,
    const bool deterministic_center,
    RaySegments samples,
    const sycl::nd_item<3> &item_ct1)
{
    // parallelize over outputs
    for (int64_t tid = item_ct1.get_group(2) * item_ct1.get_local_range(2) +
                       item_ct1.get_local_id(2);
         tid < samples.n_edges;
         tid += item_ct1.get_local_range(2) * item_ct1.get_group_range(2))
    {
        int32_t ray_id = tid / samples.n_edges_per_ray;
        int64_t n_samples = samples.n_edges_per_ray;
        int64_t sid = tid - ray_id * samples.n_edges_per_ray;

        int64_t base = ray_id * ray_segments.n_edges_per_ray;
        int64_t last = base + ray_segments.n_edges_per_ray - 1;

        float bias = 0.5f;
        float u = 0.0f;

        if (rand) {
            // Use a simple LCG to generate pseudo-random values directly in the range [0, 1)
            unsigned int seed = item_ct1.get_global_linear_id();
            seed = (seed * 0x100000 + 0x61C88647) % 0x100000000;  // Modulo 2^32 in hexadecimal
            bias = static_cast<float>(seed) / 0x100000000;  // Normalize to [0, 1)
            float u_max = eps + (1.0f - eps) / n_samples;
            float max_jitter = (1.0f - u_max) / (n_samples - 1) - 1e-8f;
            u = (1.0f - u_max) * sid / (n_samples - 1) + bias * max_jitter;
        } else {
            float pad = 1.0f / (2 * n_samples);
            float start = deterministic_center ? pad : 0.0f;
            float end = deterministic_center ? 1.0f - pad : 1.0f;
            u = start + (end - start) * sid / (n_samples - 1);
        }

        // searchsorted with "right" option:
        // i.e. cdfs[p - 1] <= u < cdfs[p]
        int64_t p = upper_bound<float>(cdfs, base, last, u, nullptr);
        int64_t p0 = sycl::max(sycl::min((long)(p - 1), last), base);
        int64_t p1 = sycl::max(sycl::min(p, last), base);

        float u_lower = cdfs[p0];
        float u_upper = cdfs[p1];
        float t_lower = ray_segments.vals[p0];
        float t_upper = ray_segments.vals[p1];

        float t;
        if (u_upper - u_lower < 1e-10f) {
            t = (t_lower + t_upper) * 0.5f;
        } else {
            float scaling = (t_upper - t_lower) / (u_upper - u_lower);
            t = (u - u_lower) * scaling + t_lower;
        }
        samples.vals[tid] = t;
    }
}


void compute_intervels_kernel(
    const RaySegments ray_segments,
    RaySegments samples,
    RaySegments intervals,    // outputs
    const sycl::nd_item<3> &item_ct1)
{
    // parallelize over samples
    for (int64_t tid = item_ct1.get_group(2) * item_ct1.get_local_range(2) +
                       item_ct1.get_local_id(2);
         tid < samples.n_edges;
         tid += item_ct1.get_local_range(2) * item_ct1.get_group_range(2))
    {
        int32_t ray_id = tid / samples.n_edges_per_ray;
        int64_t n_samples = samples.n_edges_per_ray;
        int64_t sid = tid - ray_id * samples.n_edges_per_ray;

        int64_t base = ray_id * ray_segments.n_edges_per_ray;
        int64_t last = base + ray_segments.n_edges_per_ray - 1;

        int64_t base_out = ray_id * intervals.n_edges_per_ray;

        float t_min = ray_segments.vals[base];
        float t_max = ray_segments.vals[last];

        if (sid == 0) {
            float t = samples.vals[tid];
            float t_next = samples.vals[tid + 1]; // FIXME: out of bounds?
            float half_width = (t_next - t) * 0.5f;
            intervals.vals[base_out] = sycl::fmax(t - half_width, t_min);

        } else {
            float t = samples.vals[tid];
            float t_prev = samples.vals[tid - 1];
            float t_edge = (t + t_prev) * 0.5f;
            int64_t idx = base_out + sid;
            intervals.vals[idx] = t_edge;

            if (sid == n_samples - 1) {
                float half_width = (t - t_prev) * 0.5f;
                intervals.vals[idx + 1] = sycl::fmin(t + half_width, t_max);
            }
        }
    }
}


void kernel_sample_intervals(
    const bool rand,
    const torch::Tensor sdist,   // [..., n_edges_per_ray]
    const torch::Tensor cdfs,    // [..., n_edges_per_ray]
    const int64_t num_samples,
    const bool single_jitter,
    const bool deterministic_center,
    torch::Tensor intervals,
    torch::Tensor samples
    )
{
    CHECK_CONTIGUOUS(cdfs);

    RaySegments ray_segments(sdist);
    RaySegments sample_segments(samples);
    RaySegments intervals_segments(intervals);
    float* cdfs_ptr = cdfs.data_ptr<float>();
    size_t n_samples = samples.numel();

    dpct::device_ext &dev_ct1 = dpct::get_current_device();
    sycl::queue &q_ct1 = dev_ct1.default_queue();

    //size_t max_threads = 512;
    size_t max_threads = dev_ct1.get_info<sycl::info::device::max_work_group_size>();
    size_t max_blocks = 65535;

    const sycl::range<3> threads(1, 1, std::min(max_threads, n_samples));
    const sycl::range<3> blocks(1, 1, std::min(max_blocks, ceil_div<size_t>(n_samples, threads.get(0))));

    // step 1. compute the ray_indices and samples
    q_ct1.submit([&](sycl::handler& h) {
        h.parallel_for(
                      sycl::nd_range<3>(blocks * threads, threads),
                       [=](sycl::nd_item<3> item_ct1) {
                           sample_intervals_kernel(
                               rand,
                               ray_segments,
                               cdfs_ptr,
                               single_jitter,
                               deterministic_center,
                               sample_segments,
                               item_ct1);
                       });
    }).wait(); // Wait for the kernel to finish

    // step 2. compute the intervals.
    q_ct1.submit([&](sycl::handler& h) {
        h.parallel_for(
                       sycl::nd_range<3>(blocks * threads, threads),
                       [=](sycl::nd_item<3> item_ct1) {
                           compute_intervels_kernel(
                               ray_segments,
                               sample_segments,
                               intervals_segments,
                               item_ct1);
                       });
    }).wait(); // Wait for the kernel to finish
}


at::Tensor sample_intervals(
    const bool rand,
    const at::Tensor sdist,
    const at::Tensor cdfs,
    const int64_t num_samples,
    const bool single_jitter)
{
    if (num_samples <= 1)
        return at::Tensor();

    const bool deterministic_center = true;

    auto data_size = sdist.sizes().vec();
    data_size.back() = num_samples;
    at::Tensor samples = torch::empty(data_size, cdfs.options());
    data_size.back() = num_samples + 1;
    at::Tensor intervals = torch::empty(data_size, cdfs.options());

    kernel_sample_intervals(rand, sdist, cdfs, num_samples, single_jitter, deterministic_center, intervals, samples);

    return intervals;
}

/*
at::Tensor sample_intervals(
    const bool rand,
    const at::Tensor sdist,
    const at::Tensor cdfs,
    const int64_t num_samples,
    const bool single_jitter,
    at::Tensor intervals,
    at::Tensor samples)
{
    if (num_samples <= 1)
        return at::Tensor();

    const bool deterministic_center = true;

    kernel_sample_intervals(rand, sdist, cdfs, num_samples, single_jitter, deterministic_center, intervals, samples);

    return intervals;
}
*/