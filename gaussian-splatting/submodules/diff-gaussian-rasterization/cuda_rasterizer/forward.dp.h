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

#ifndef CUDA_RASTERIZER_FORWARD_H_INCLUDED
#define CUDA_RASTERIZER_FORWARD_H_INCLUDED

#include <sycl/sycl.hpp>
#include <dpct/dpct.hpp>
//#define GLM_FORCE_CUDA
//#define GLM_COMPILER_CLANG
#include <glm/glm.hpp>

namespace FORWARD
{
	// Perform initial steps for each Gaussian prior to rasterization.
	sycl::event preprocess(sycl::queue &q_ct1, int P, int D, int M, const float *orig_points,
                        const glm::vec3 *scales, const float scale_modifier,
                        const glm::vec4 *rotations, const float *opacities,
                        const float *shs, bool *clamped,
                        const float *cov3D_precomp, const float *colors_precomp,
                        const float *viewmatrix, const float *projmatrix,
                        const glm::vec3 *cam_pos, const int W, int H,
                        const float focal_x, float focal_y,
                        const float tan_fovx, float tan_fovy, int *radii,
                        sycl::float2 *points_xy_image, float *depths,
                        float *cov3Ds, float *colors,
                        sycl::float4 *conic_opacity, const sycl::range<3> grid,
                        uint32_t *tiles_touched, bool prefiltered);

        // Main rasterization method.
	sycl::event render(sycl::queue &q_ct1, const sycl::range<3> grid, sycl::range<3> block,
                    const sycl::uint2 *ranges, const uint32_t *point_list,
                    int W, int H, const sycl::float2 *points_xy_image,
                    const float *features, const sycl::float4 *conic_opacity,
                    float *final_T, uint32_t *n_contrib, const float *bg_color,
                    float *out_color);
}


#endif
