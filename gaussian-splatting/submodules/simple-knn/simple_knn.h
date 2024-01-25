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

#ifndef SIMPLEKNN_H_INCLUDED
#define SIMPLEKNN_H_INCLUDED

struct __attribute__((packed)) Float3
{
        float val[3];

        float x() const { return val[0]; }
        float y() const { return val[1]; }
        float z() const { return val[2]; }
        float &x() { return val[0]; }
        float &y() { return val[1]; }
        float &z() { return val[2]; }
	operator sycl::float3() const { return { val[0], val[1], val[2] }; }
};

class SimpleKNN
{
public:
	static void knn(int P, Float3* points, float* meanDists);
};

#endif