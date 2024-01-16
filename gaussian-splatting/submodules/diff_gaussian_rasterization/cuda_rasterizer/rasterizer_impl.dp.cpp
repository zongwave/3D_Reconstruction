/*
 * Copyright (C) 2023, Inria
 * GRAPHDECO research group, https://team.inria.fr/graphdeco
 * All rights reserved.
 *
 * This software is free for non-commercial, research and evaluation use 
 * under the terms of the LICENSE.md file.
 *
 * For inquiries contact  george.drettakis@inria.fr
 */

//#include <oneapi/dpl/execution>
#include <oneapi/dpl/algorithm>
#include <sycl/sycl.hpp>
#include <dpct/dpct.hpp>
#include "rasterizer_impl.dp.h"
#include <iostream>
#include <fstream>
#include <algorithm>
#include <numeric>
#define GLM_FORCE_CUDA
#include <glm/glm.hpp>

#include "auxiliary.dp.h"
#include "forward.dp.h"
#include "backward.dp.h"
#include <dpct/dpl_utils.hpp>



// Helper function to find the next-highest bit of the MSB
// on the CPU.
uint32_t getHigherMsb(uint32_t n)
{
	uint32_t msb = sizeof(n) * 4;
	uint32_t step = msb;
	while (step > 1)
	{
		step /= 2;
		if (n >> msb)
			msb += step;
		else
			msb -= step;
	}
	if (n >> msb)
		msb++;
	return msb;
}

// Wrapper method to call auxiliary coarse frustum containment test.
// Mark all Gaussians that pass it.
void checkFrustum(int P,
	const float* orig_points,
	const float* viewmatrix,
	const float* projmatrix,
	bool* present,
	const sycl::stream &stream_ct1,
	sycl::nd_item<3> &item_ct1)
{
        /*
        DPCT1007:19: Migration of cooperative_groups::grid_group::thread_rank is
        not supported.
        */
        //auto idx = cg::this_grid().thread_rank();
        auto idx = item_ct1.get_global_linear_id();
        if (idx >= P)
		return;

        sycl::float3 p_view;
        present[idx] = in_frustum(idx, orig_points, viewmatrix, projmatrix,
                                  false, p_view, stream_ct1);
}

// Generates one key/value pair for all Gaussian / tile overlaps. 
// Run once per Gaussian (1:N mapping).
void duplicateWithKeys(int P, const sycl::float2 *points_xy,
                       const float *depths, const uint32_t *offsets,
                       uint64_t *gaussian_keys_unsorted,
                       uint32_t *gaussian_values_unsorted, int *radii,
                       sycl::range<3> grid, sycl::nd_item<3> &item_ct1)
{
        /*
        DPCT1007:20: Migration of cooperative_groups::grid_group::thread_rank is
        not supported.
        */
        //auto idx = cg::this_grid().thread_rank();
        auto idx = item_ct1.get_global_linear_id();
        if (idx >= P)
		return;

	// Generate no key/value pair for invisible Gaussians
	if (radii[idx] > 0)
	{
		// Find this Gaussian's offset in buffer for writing keys/values.
		uint32_t off = (idx == 0) ? 0 : offsets[idx - 1];
                sycl::uint2 rect_min, rect_max;

                getRect(points_xy[idx], radii[idx], rect_min, rect_max, grid);

		// For each tile that the bounding rect overlaps, emit a 
		// key/value pair. The key is |  tile ID  |      depth      |,
		// and the value is the ID of the Gaussian. Sorting the values 
		// with this key yields Gaussian IDs in a list, such that they
		// are first sorted by tile and then by depth.
                for (int y = rect_min.y(); y < rect_max.y(); y++)
                {
                        for (int x = rect_min.x(); x < rect_max.x(); x++)
                        {
                                uint64_t key = y * grid[2] + x;
                                key <<= 32;
				key |= *((uint32_t*)&depths[idx]);
				gaussian_keys_unsorted[off] = key;
				gaussian_values_unsorted[off] = idx;
				off++;
			}
		}
	}
}

// Check keys to see if it is at the start/end of one tile's range in 
// the full sorted list. If yes, write start/end of this tile. 
// Run once per instanced (duplicated) Gaussian ID.
void identifyTileRanges(int L, uint64_t *point_list_keys, sycl::uint2 *ranges, sycl::nd_item<3> &item_ct1)
{
        /*
        DPCT1007:21: Migration of cooperative_groups::grid_group::thread_rank is
        not supported.
        */
        //auto idx = cg::this_grid().thread_rank();
        auto idx = item_ct1.get_global_linear_id();
        if (idx >= L)
		return;

	// Read tile ID from key. Update start/end of tile range if at limit.
	uint64_t key = point_list_keys[idx];
	uint32_t currtile = key >> 32;
	if (idx == 0)
                ranges[currtile].x() = 0;
        else
	{
		uint32_t prevtile = point_list_keys[idx - 1] >> 32;
		if (currtile != prevtile)
		{
                        ranges[prevtile].y() = idx;
                        ranges[currtile].x() = idx;
                }
	}
	if (idx == L - 1)
                ranges[currtile].y() = L;
}

// Mark Gaussians as visible/invisible, based on view frustum testing
void CudaRasterizer::Rasterizer::markVisible(
	int P,
	float* means3D,
	float* viewmatrix,
	float* projmatrix,
	bool* present)
{
        dpct::get_in_order_queue().submit([&](sycl::handler &cgh) {
                sycl::stream stream_ct1(64 * 1024, 80, cgh);

                cgh.parallel_for(
                    sycl::nd_range<3>(sycl::range<3>(1, 1, (P + 255) / 256) *
                                          sycl::range<3>(1, 1, 256),
                                      sycl::range<3>(1, 1, 256)),
                    [=](sycl::nd_item<3> item_ct1) {
                            checkFrustum(P, means3D, viewmatrix, projmatrix,
                                         present, stream_ct1, item_ct1);
                    });
        });
}

CudaRasterizer::GeometryState CudaRasterizer::GeometryState::fromChunk(char*& chunk, size_t P)
{
	dpct::device_ext &dev_ct1 = dpct::get_current_device();
	sycl::queue &q_ct1 = dev_ct1.in_order_queue();

	GeometryState geom;
	obtain(chunk, geom.depths, P, 128);
	obtain(chunk, geom.clamped, P * 3, 128);
	obtain(chunk, geom.internal_radii, P, 128);
	obtain(chunk, geom.means2D, P, 128);
	obtain(chunk, geom.cov3D, P * 6, 128);
	obtain(chunk, geom.conic_opacity, P, 128);
	obtain(chunk, geom.rgb, P * 3, 128);
	obtain(chunk, geom.tiles_touched, P, 128);
        obtain(chunk, geom.point_offsets, P, 128);
	return geom;
}

CudaRasterizer::ImageState CudaRasterizer::ImageState::fromChunk(char*& chunk, size_t N)
{
	ImageState img;
	obtain(chunk, img.accum_alpha, N, 128);
	obtain(chunk, img.n_contrib, N, 128);
	obtain(chunk, img.ranges, N, 128);
	return img;
}

CudaRasterizer::BinningState CudaRasterizer::BinningState::fromChunk(char*& chunk, size_t P)
{
	dpct::device_ext &dev_ct1 = dpct::get_current_device();
	sycl::queue &q_ct1 = dev_ct1.in_order_queue();

	BinningState binning;
	obtain(chunk, binning.point_list, P, 128);
	obtain(chunk, binning.point_list_unsorted, P, 128);
	obtain(chunk, binning.point_list_keys, P, 128);
	obtain(chunk, binning.point_list_keys_unsorted, P, 128);

	//doesn't need sort_pairs in sycl version. cuda version uses sort_pairs to 
	//acquire temporary buffer size for sorting. 
        //obtain(chunk, binning.list_sorting_space, binning.sorting_size, 128);
        return binning;
}

// Forward rendering procedure for differentiable rasterization
// of Gaussians.
int CudaRasterizer::Rasterizer::forward(
    std::function<char *(size_t)> geometryBuffer,
    std::function<char *(size_t)> binningBuffer,
    std::function<char *(size_t)> imageBuffer, const int P, int D, int M,
    const float *background, const int width, int height, const float *means3D,
    const float *shs, const float *colors_precomp, const float *opacities,
    const float *scales, const float scale_modifier, const float *rotations,
    const float *cov3D_precomp, const float *viewmatrix,
    const float *projmatrix, const float *cam_pos, const float tan_fovx,
    float tan_fovy, const bool prefiltered, float *out_color, int *radii,
    bool debug) try {
 dpct::device_ext &dev_ct1 = dpct::get_current_device();
 sycl::queue &q_ct1 = dev_ct1.in_order_queue();
        const float focal_y = height / (2.0f * tan_fovy);
	const float focal_x = width / (2.0f * tan_fovx);

	size_t chunk_size = required<GeometryState>(P);
	char* chunkptr = geometryBuffer(chunk_size);
	GeometryState geomState = GeometryState::fromChunk(chunkptr, P);

	if (radii == nullptr)
	{
		radii = geomState.internal_radii;
	}

        sycl::range<3> tile_grid(1, (height + BLOCK_Y - 1) / BLOCK_Y,
                                 (width + BLOCK_X - 1) / BLOCK_X);
        sycl::range<3> block(1, BLOCK_Y, BLOCK_X);

        // Dynamically resize image-based auxiliary buffers during training
	size_t img_chunk_size = required<ImageState>(width * height);
	char* img_chunkptr = imageBuffer(img_chunk_size);
	ImageState imgState = ImageState::fromChunk(img_chunkptr, width * height);

	if (NUM_CHANNELS != 3 && colors_precomp == nullptr)
	{
		throw std::runtime_error("For non-RGB, provide precomputed Gaussian colors!");
	}

	// Run preprocessing per-Gaussian (transformation, bounding, conversion of SHs to RGB)
	CHECK_CUDA(FORWARD::preprocess(
		P, D, M,
		means3D,
		(glm::vec3*)scales,
		scale_modifier,
		(glm::vec4*)rotations,
		opacities,
		shs,
		geomState.clamped,
		cov3D_precomp,
		colors_precomp,
		viewmatrix, projmatrix,
		(glm::vec3*)cam_pos,
		width, height,
		focal_x, focal_y,
		tan_fovx, tan_fovy,
		radii,
		geomState.means2D,
		geomState.depths,
		geomState.cov3D,
		geomState.rgb,
		geomState.conic_opacity,
		tile_grid,
		geomState.tiles_touched,
		prefiltered
	), debug)

	// Compute prefix sum over full list of touched tile counts by Gaussians
	// E.g., [2, 3, 0, 2, 1] -> [2, 5, 5, 7, 8]
        CHECK_CUDA(oneapi::dpl::inclusive_scan(
                       oneapi::dpl::execution::device_policy(q_ct1),
                       geomState.tiles_touched, geomState.tiles_touched + P,
                       geomState.point_offsets),
                   debug)


        // Retrieve total number of Gaussian instances to launch and resize aux buffers
	int num_rendered;
        CHECK_CUDA(q_ct1
                       .memcpy(&num_rendered, geomState.point_offsets + P - 1,
                               sizeof(int))
                       .wait(),
                   debug);

        size_t binning_chunk_size = required<BinningState>(num_rendered);
	char* binning_chunkptr = binningBuffer(binning_chunk_size);
	BinningState binningState = BinningState::fromChunk(binning_chunkptr, num_rendered);

	//TODO: release the wait, just for debug
    	dpct::get_in_order_queue().wait();
	// For each instance to be rendered, produce adequate [ tile | depth ] key 
	// and corresponding dublicated Gaussian indices to be sorted
        q_ct1.parallel_for(
            sycl::nd_range<3>(sycl::range<3>(1, 1, (P + 255) / 256) *
                                  sycl::range<3>(1, 1, 256),
                              sycl::range<3>(1, 1, 256)),
            [=](sycl::nd_item<3> item_ct1) {
                    duplicateWithKeys(P, geomState.means2D, geomState.depths,
                                      geomState.point_offsets,
                                      binningState.point_list_keys_unsorted,
                                      binningState.point_list_unsorted, radii,
                                      tile_grid, item_ct1);
            });
        CHECK_CUDA(, debug)

	//TODO: release the wait, just for debug
    	dpct::get_in_order_queue().wait();
	
        int bit = getHigherMsb(tile_grid[2] * tile_grid[1]);

        // Sort complete list of (duplicated) Gaussian indices by keys
        CHECK_CUDA(
            dpct::sort_pairs(
                oneapi::dpl::execution::device_policy(q_ct1),
                binningState.point_list_keys_unsorted,
                binningState.point_list_keys, binningState.point_list_unsorted,
                binningState.point_list, num_rendered, false, 0, 32 + bit),
            debug)

	//TODO: release the wait, just for debug
    	dpct::get_in_order_queue().wait();

        CHECK_CUDA(
            q_ct1
                .memset(imgState.ranges, 0,
                        tile_grid[2] * tile_grid[1] * sizeof(sycl::uint2))
                .wait(),
            debug);

	//TODO: release the wait, just for debug
    	dpct::get_in_order_queue().wait();

        // Identify start and end of per-tile workloads in sorted list
	if (num_rendered > 0)
                q_ct1.parallel_for(
                    sycl::nd_range<3>(
                        sycl::range<3>(1, 1, (num_rendered + 255) / 256) *
                            sycl::range<3>(1, 1, 256),
                        sycl::range<3>(1, 1, 256)),
                    [=](sycl::nd_item<3> item_ct1) {
                            identifyTileRanges(num_rendered,
                                               binningState.point_list_keys,
                                               imgState.ranges,
					       item_ct1);
                    });
        CHECK_CUDA(, debug)

	//TODO: release the wait, just for debug
    	dpct::get_in_order_queue().wait();

	// Let each tile blend its range of Gaussians independently in parallel
	const float* feature_ptr = colors_precomp != nullptr ? colors_precomp : geomState.rgb;


	CHECK_CUDA(FORWARD::render(
		tile_grid, block,
		imgState.ranges,
		binningState.point_list,
		width, height,
		geomState.means2D,
		feature_ptr,
		geomState.conic_opacity,
		imgState.accum_alpha,
		imgState.n_contrib,
		background,
		out_color), debug)
	
	return num_rendered;
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

// Produce necessary gradients for optimization, corresponding
// to forward render pass
void CudaRasterizer::Rasterizer::backward(
    const int P, int D, int M, int R, const float *background, const int width,
    int height, const float *means3D, const float *shs,
    const float *colors_precomp, const float *scales,
    const float scale_modifier, const float *rotations,
    const float *cov3D_precomp, const float *viewmatrix,
    const float *projmatrix, const float *campos, const float tan_fovx,
    float tan_fovy, const int *radii, char *geom_buffer, char *binning_buffer,
    char *img_buffer, const float *dL_dpix, float *dL_dmean2D, float *dL_dconic,
    float *dL_dopacity, float *dL_dcolor, float *dL_dmean3D, float *dL_dcov3D,
    float *dL_dsh, float *dL_dscale, float *dL_drot, bool debug) try {
        GeometryState geomState = GeometryState::fromChunk(geom_buffer, P);
	BinningState binningState = BinningState::fromChunk(binning_buffer, R);
	ImageState imgState = ImageState::fromChunk(img_buffer, width * height);

	if (radii == nullptr)
	{
		radii = geomState.internal_radii;
	}

	const float focal_y = height / (2.0f * tan_fovy);
	const float focal_x = width / (2.0f * tan_fovx);

        const sycl::range<3> tile_grid(1, (height + BLOCK_Y - 1) / BLOCK_Y,
                                       (width + BLOCK_X - 1) / BLOCK_X);
        const sycl::range<3> block(1, BLOCK_Y, BLOCK_X);

        // Compute loss gradients w.r.t. 2D mean position, conic matrix,
	// opacity and RGB of Gaussians from per-pixel loss gradients.
	// If we were given precomputed colors and not SHs, use them.
	const float* color_ptr = (colors_precomp != nullptr) ? colors_precomp : geomState.rgb;

       dpct::device_ext &dev_ct1 = dpct::get_current_device();
       sycl::queue &q_ct1 = dev_ct1.in_order_queue();

	//finalT is accum_alpha
        CHECK_CUDA(BACKWARD::render(
                       tile_grid, block, imgState.ranges,
                       binningState.point_list, width, height, background,
                       geomState.means2D, geomState.conic_opacity, color_ptr,
                       imgState.accum_alpha, imgState.n_contrib, dL_dpix,
                       (sycl::float3 *)dL_dmean2D, (sycl::float4 *)dL_dconic,
                       dL_dopacity, dL_dcolor),
                   debug)

	// given to us or a scales/rot pair? If precomputed, pass that. If not,
	// use the one we computed ourselves.
	const float* cov3D_ptr = (cov3D_precomp != nullptr) ? cov3D_precomp : geomState.cov3D;
        CHECK_CUDA(
            BACKWARD::preprocess(
                P, D, M, (sycl::float3 *)means3D, radii, shs, geomState.clamped,
                (glm::vec3 *)scales, (glm::vec4 *)rotations, scale_modifier,
                cov3D_ptr, viewmatrix, projmatrix, focal_x, focal_y, tan_fovx,
                tan_fovy, (glm::vec3 *)campos, (sycl::float3 *)dL_dmean2D,
                dL_dconic, (glm::vec3 *)dL_dmean3D, dL_dcolor, dL_dcov3D,
                dL_dsh, (glm::vec3 *)dL_dscale, (glm::vec4 *)dL_drot),
            debug)
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}
