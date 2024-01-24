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

#define BOX_SIZE 1024

#include <oneapi/dpl/execution>
#include <oneapi/dpl/algorithm>
#include <sycl/sycl.hpp>
#include <dpct/dpct.hpp>
#include <vector>
#include <dpct/dpl_utils.hpp>
#include <cfloat>
#include <cmath>

using namespace sycl;
#include "simple_knn.h"

struct CustomMin
{
        __dpct_inline__ sycl::float3 operator()(const sycl::float3 &a,
                                                const sycl::float3 &b) const {
                return {sycl::min(a.x(), b.x()), sycl::min(a.y(), b.y()),
                        sycl::min(a.z(), b.z())};
        }
};

struct CustomMax
{
        __dpct_inline__ sycl::float3 operator()(const sycl::float3 &a,
                                                const sycl::float3 &b) const {
                return {sycl::max(a.x(), b.x()), sycl::max(a.y(), b.y()),
                        sycl::max(a.z(), b.z())};
        }
};

uint32_t prepMorton(uint32_t x)
{
	x = (x | (x << 16)) & 0x030000FF;
	x = (x | (x << 8)) & 0x0300F00F;
	x = (x | (x << 4)) & 0x030C30C3;
	x = (x | (x << 2)) & 0x09249249;
	return x;
}

struct Float3
{
        float val[3];

        float x() const { return val[0]; }
        float y() const { return val[1]; }
        float z() const { return val[2]; }
        float &x() { return val[0]; }
        float &y() { return val[1]; }
        float &z() { return val[2]; }
};

uint32_t coord2Morton(Float3 coord, sycl::float3 minn, sycl::float3 maxx)
{
        uint32_t x = prepMorton(
            ((coord.x() - minn.x()) / (maxx.x() - minn.x())) * ((1 << 10) - 1));
        uint32_t y = prepMorton(
            ((coord.y() - minn.y()) / (maxx.y() - minn.y())) * ((1 << 10) - 1));
        uint32_t z = prepMorton(
            ((coord.z() - minn.z()) / (maxx.z() - minn.z())) * ((1 << 10) - 1));

        return x | (y << 1) | (z << 2);
}


void coord2Morton(int P, Float3 *points, sycl::float3 minn,
                  sycl::float3 maxx, uint32_t *codes, sycl::nd_item<3> &item_ct1)
{
        /*
        DPCT1007:6: Migration of cooperative_groups::grid_group::thread_rank is
        not supported.
        */
        int idx = item_ct1.get_global_linear_id();
        if (idx >= P)
		return;

	codes[idx] = coord2Morton(points[idx], minn, maxx);
}

struct MinMax
{
        Float3 minn;
        Float3 maxx;
};

// size: the number of points
void find_min_max(const void *device_ptr, int size, const char *name, sycl::float3 &minn, sycl::float3 &maxx, sycl::queue &q_ct1)
{
    //size = 10;
    float *cpuData = malloc_shared<float>(size * 3, q_ct1);

    q_ct1.wait();
    q_ct1.submit([&](handler &h) {
	// copy deviceArray to hostArray
        h.memcpy(cpuData, device_ptr, size * sizeof(float) * 3);
    });
    q_ct1.wait();

    sycl::float3 min1, min2, min3;
    sycl::float3 max1, max2, max3;

    minn.x() = maxx.x() = cpuData[0];
    minn.y() = maxx.y() = cpuData[1];
    minn.z() = maxx.z() = cpuData[2];

    for(int i = 3; i < size * 3; i += 3)
    {
        if(cpuData[i] < minn.x()) minn.x() = cpuData[i];
        if(cpuData[i + 1] < minn.y()) minn.y() = cpuData[i + 1];
        if(cpuData[i + 2] < minn.z()) minn.z() = cpuData[i + 2];
        if(cpuData[i] > maxx.x()) maxx.x() = cpuData[i];
        if(cpuData[i + 1] > maxx.y()) maxx.y() = cpuData[i + 1];
        if(cpuData[i + 2] > maxx.z()) maxx.z() = cpuData[i + 2];
    }

    if (nullptr != name)
    {
	std::cout << name << "  min:(" << minn.x() << "," << minn.y() << "," << minn.z() << ")" << std::endl;
	std::cout << name << "  max:(" << maxx.x() << "," << maxx.y() << "," << maxx.z() << ")" << std::endl;
    }
}

void boxMinMax(uint32_t P, Float3 *points, uint32_t *indices,
               MinMax *boxes, const sycl::nd_item<3> &item_ct1,
               MinMax *redResult)
{
        /*
        DPCT1007:7: Migration of cooperative_groups::grid_group::thread_rank is
        not supported.
        */
        int idx = item_ct1.get_global_linear_id();

        MinMax me;
	if (idx < P)
	{
		me.minn = points[indices[idx]];
		me.maxx = points[indices[idx]];
	}
	else
	{
		me.minn = { FLT_MAX, FLT_MAX, FLT_MAX };
		me.maxx = { -FLT_MAX,-FLT_MAX,-FLT_MAX };
	}

        for (int off = BOX_SIZE / 2; off >= 1; off /= 2)
	{
                if (item_ct1.get_local_id(2) < 2 * off)
                        redResult[item_ct1.get_local_id(2)] = me;
                /*
                DPCT1118:0: SYCL group functions and algorithms must be
                encountered in converged control flow. You may need to adjust
                the code.
                */
                /*
                DPCT1065:8: Consider replacing sycl::nd_item::barrier() with
                sycl::nd_item::barrier(sycl::access::fence_space::local_space)
                for better performance if there is no access to global memory.
                */
                item_ct1.barrier();

                if (item_ct1.get_local_id(2) < off)
                {
                        MinMax other = redResult[item_ct1.get_local_id(2) + off];
                        me.minn.x() = sycl::min(me.minn.x(), other.minn.x());
                        me.minn.y() = sycl::min(me.minn.y(), other.minn.y());
                        me.minn.z() = sycl::min(me.minn.z(), other.minn.z());
                        me.maxx.x() = sycl::max(me.maxx.x(), other.maxx.x());
                        me.maxx.y() = sycl::max(me.maxx.y(), other.maxx.y());
                        me.maxx.z() = sycl::max(me.maxx.z(), other.maxx.z());
                }
                /*
                DPCT1118:1: SYCL group functions and algorithms must be
                encountered in converged control flow. You may need to adjust
                the code.
                */
                /*
                DPCT1065:9: Consider replacing sycl::nd_item::barrier() with
                sycl::nd_item::barrier(sycl::access::fence_space::local_space)
                for better performance if there is no access to global memory.
                */
                item_ct1.barrier();
        }

        if (item_ct1.get_local_id(2) == 0)
                boxes[item_ct1.get_group(2)] = me;
}

float distBoxPoint(const MinMax &box, const Float3 &p)
{
        sycl::float3 diff = {0, 0, 0};
        if (p.x() < box.minn.x() || p.x() > box.maxx.x())
                diff.x() = std::min(abs(p.x() - box.minn.x()), abs(p.x() - box.maxx.x()));
        if (p.y() < box.minn.y() || p.y() > box.maxx.y())
                diff.y() = std::min(abs(p.y() - box.minn.y()), abs(p.y() - box.maxx.y()));
        if (p.z() < box.minn.z() || p.z() > box.maxx.z())
                diff.z() = std::min(abs(p.z() - box.minn.z()), abs(p.z() - box.maxx.z()));
        return diff.x() * diff.x() + diff.y() * diff.y() + diff.z() * diff.z();
}

template <int K>
void updateKBest(const Float3 &ref, const Float3 &point, float *knn)
{
        sycl::float3 d = {point.x() - ref.x(), point.y() - ref.y(),
                          point.z() - ref.z()};
        float dist = d.x() * d.x() + d.y() * d.y() + d.z() * d.z();
        for (int j = 0; j < K; j++)
	{
		if (knn[j] > dist)
		{
			float t = knn[j];
			knn[j] = dist;
			dist = t;
		}
	}
}

void boxMeanDist(uint32_t P, Float3 *points, uint32_t *indices,
                 MinMax *boxes, float *dists, sycl::nd_item<3> &item_ct1)
{
        /*
        DPCT1007:10: Migration of cooperative_groups::grid_group::thread_rank is
        not supported.
        */
        int idx = item_ct1.get_global_linear_id();
        if (idx >= P)
		return;

        Float3 point = points[indices[idx]];
        float best[3] = { FLT_MAX, FLT_MAX, FLT_MAX };

        for (int i = sycl::max(0, idx - 3); i <= dpct::min(P - 1, idx + 3); i++)
        {
		if (i == idx)
			continue;
		updateKBest<3>(point, points[indices[i]], best);
	}

	float reject = best[2];
	best[0] = FLT_MAX;
	best[1] = FLT_MAX;
	best[2] = FLT_MAX;

	for (int b = 0; b < (P + BOX_SIZE - 1) / BOX_SIZE; b++)
	{
		MinMax box = boxes[b];
		float dist = distBoxPoint(box, point);
		if (dist > reject || dist > best[2])
			continue;

                for (int i = b * BOX_SIZE; i < dpct::min(P, (b + 1) * BOX_SIZE); i++)
                {
			if (i == idx)
				continue;
			updateKBest<3>(point, points[indices[i]], best);
		}
	}
	dists[indices[idx]] = (best[0] + best[1] + best[2]) / 3.0f;
}

void SimpleKNN::knn(int P, sycl::float3 *points, float *meanDists)
{
        dpct::device_ext &dev_ct1 = dpct::get_current_device();
        sycl::queue &q_ct1 = dev_ct1.in_order_queue();
        /*
        DPCT1083:11: The size of float3 in the migrated code may be different
        from the original code. Check that the allocated memory size in the
        migrated code is correct.
        */
        sycl::float3 init_minn = {FLT_MAX, FLT_MAX, FLT_MAX}, init_maxx={-FLT_MAX, -FLT_MAX, -FLT_MAX}, minn, maxx;

	buffer<sycl::float3, 1> buf_points(points, P);
	auto begin = oneapi::dpl::begin(buf_points);
	auto end = oneapi::dpl::end(buf_points);
#if 1 
	//TODO: figure out why oneapi::dpl::reduce doesn't work. WA with CPU involvement
	//but test_std_reduce.cpp is working.
        minn = oneapi::dpl::reduce(
                      oneapi::dpl::execution::device_policy(q_ct1), points,
                      points + P, init_minn, CustomMin());

        maxx = oneapi::dpl::reduce(
                      oneapi::dpl::execution::device_policy(q_ct1), points,
                      points + P, init_maxx, CustomMax());
	
	std::cout << "minn: (" << minn.x() << "," << minn.y() << "," << minn.z() << ")" << std::endl;
	std::cout << "maxx: (" << maxx.x() << "," << maxx.y() << "," << maxx.z() << ")" << std::endl;
#else
	find_min_max(points, P, "points", minn, maxx, q_ct1);
#endif

        dpct::device_vector<uint32_t> morton(P);
        dpct::device_vector<uint32_t> morton_sorted(P);
        q_ct1.submit([&](sycl::handler &cgh) {
                unsigned int *morton_data_get_ct4 = &(morton[0]);

                cgh.parallel_for(
                    sycl::nd_range<3>(sycl::range<3>(1, 1, (P + 255) / 256) *
                                          sycl::range<3>(1, 1, 256),
                                      sycl::range<3>(1, 1, 256)),
                    [=](sycl::nd_item<3> item_ct1) {
                            coord2Morton(P, (Float3 *)points, minn, maxx,
                                         morton_data_get_ct4, item_ct1);
                    });
        });

        dpct::device_vector<uint32_t> indices(P);
        dpct::iota(oneapi::dpl::execution::make_device_policy(q_ct1),
                   indices.begin(), indices.end());
        dpct::device_vector<uint32_t> indices_sorted(P);

        dpct::sort_pairs(oneapi::dpl::execution::device_policy(q_ct1),
                         &(morton[0]), &(morton_sorted[0]),
                         &(indices[0]), &(indices_sorted[0]),P,
                         false);


        uint32_t num_boxes = (P + BOX_SIZE - 1) / BOX_SIZE;
        dpct::device_vector<MinMax> boxes(num_boxes);
        /*
        DPCT1049:4: The work-group size passed to the SYCL kernel may exceed the
        limit. To get the device limit, query info::device::max_work_group_size.
        Adjust the work-group size if needed.
        */
        q_ct1.submit([&](sycl::handler &cgh) {
                /*
                DPCT1101:14: 'BOX_SIZE' expression was replaced with a value.
                Modify the code to use the original expression, provided in
                comments, if it is correct.
                */
                sycl::local_accessor<MinMax, 1> redResult_acc_ct1(
                    sycl::range<1>(1024 /*BOX_SIZE*/), cgh);

                unsigned int *indices_sorted_data_get_ct2 = &(indices_sorted[0]);
                MinMax *boxes_data_get_ct3 = &(boxes[0]);

                cgh.parallel_for(
                    sycl::nd_range<3>(sycl::range<3>(1, 1, num_boxes) *
                                          sycl::range<3>(1, 1, BOX_SIZE),
                                      sycl::range<3>(1, 1, BOX_SIZE)),
                    [=](sycl::nd_item<3> item_ct1) {
                            boxMinMax(P, (Float3 *)points, indices_sorted_data_get_ct2,
                                      boxes_data_get_ct3, item_ct1,
                                      redResult_acc_ct1.get_pointer());
                    });
        }).wait();

        /*
        DPCT1049:5: The work-group size passed to the SYCL kernel may exceed the
        limit. To get the device limit, query info::device::max_work_group_size.
        Adjust the work-group size if needed.
        */
        q_ct1.submit([&](sycl::handler &cgh) {
                unsigned int *indices_sorted_data_get_ct2 =
                    &(indices_sorted[0]);
                MinMax *boxes_data_get_ct3 = &(boxes[0]);

                cgh.parallel_for(
                    sycl::nd_range<3>(sycl::range<3>(1, 1, num_boxes) *
                                          sycl::range<3>(1, 1, BOX_SIZE),
                                      sycl::range<3>(1, 1, BOX_SIZE)),
                    [=](sycl::nd_item<3> item_ct1) {
                            boxMeanDist(P, (Float3 *)points, indices_sorted_data_get_ct2,
                                        boxes_data_get_ct3, meanDists, item_ct1);
                    });
        });
}
