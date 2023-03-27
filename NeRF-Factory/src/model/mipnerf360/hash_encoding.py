import torch
# torch.autograd.set_detect_anomaly(True)
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pdb

import sys
sys.path.append('.')

from src.model.mipnerf360.frustum_sampling import get_frustum_indices, frustum_axis_to_vector, linearize_index
from src.model.mipnerf360.frustum_sampling import draw_rays, load_test_set

class HashEmbedder(nn.Module):
    def __init__(self, n_levels=16, n_features_per_level=3,\
                log2_sample_size=10, base_resolution=16, finest_resolution=64):
        super(HashEmbedder, self).__init__()
        self.n_levels = n_levels
        self.n_features_per_level = n_features_per_level
        self.log2_sample_size = log2_sample_size
        self.base_resolution = torch.tensor(base_resolution, device='cuda')
        self.finest_resolution = torch.tensor(finest_resolution, device='cuda')
        self.out_dim = self.n_levels * self.n_features_per_level

        self.b = torch.exp((torch.log(self.finest_resolution)-torch.log(self.base_resolution))/(n_levels-1))
        num_embeddings = torch.pow(2**log2_sample_size, torch.tensor(3)).cuda()
        self.embeddings = nn.ModuleList([nn.Embedding(num_embeddings, self.n_features_per_level).cuda() \
                                         for i in range(n_levels)])
        # custom uniform initialization
        for i in range(n_levels):
            self.init_weight(i)


    def init_weight(self, level):
        PI = 3.1415926
        line_size = 2**(self.log2_sample_size)
        slice_size = line_size * line_size
        print(f"map line size:{line_size}, map slice size:{slice_size}")

        dists = torch.linspace(0, 1, int(line_size)).cuda()
        lats = torch.linspace(-PI / 2, PI / 2, int(line_size)).cuda()
        lons = torch.linspace(-PI, PI, int(line_size)).cuda()
        dists_grid, lats_grid, lons_grid = torch.meshgrid(dists, lats, lons)
        table_index = torch.arange(slice_size * line_size).reshape(line_size, line_size, line_size)

        self.embeddings[level].weight.data[table_index.flatten(), 0] = dists_grid.flatten()
        self.embeddings[level].weight.data[table_index.flatten(), 1] = lats_grid.flatten()
        self.embeddings[level].weight.data[table_index.flatten(), 2] = lons_grid.flatten()

        return


    def trilinear_interp(self, frustum_axis, frustum_min, frustum_max, frustum_embedds):
        '''
        frustum_axis: B x 3
        frustum_min: B x 3
        frustum_max: B x 3
        frustum_embedds: B x 8 x 3
        '''
        # source: https://en.wikipedia.org/wiki/Trilinear_interpolation
        weights = (frustum_axis - frustum_min) / (frustum_max - frustum_min) # B x 3

        # step 1
        # 0->000, 1->001, 2->010, 3->011, 4->100, 5->101, 6->110, 7->111
        c00 = frustum_embedds[:, 0] * (1 - weights[:, 0][:, None]) + frustum_embedds[:, 4] * weights[:, 0][:, None]
        c01 = frustum_embedds[:, 1] * (1 - weights[:, 0][:, None]) + frustum_embedds[:, 5] * weights[:, 0][:, None]
        c10 = frustum_embedds[:, 2] * (1 - weights[:, 0][:, None]) + frustum_embedds[:, 6] * weights[:, 0][:, None]
        c11 = frustum_embedds[:, 3] * (1 - weights[:, 0][:, None]) + frustum_embedds[:, 7] * weights[:, 0][:, None]

        # step 2
        c0 = c00 * (1 - weights[:, 1][:, None]) + c10 * weights[:, 1][:, None]
        c1 = c01 * (1 - weights[:, 1][:, None]) + c11 * weights[:, 1][:, None]

        # step 3
        c = c0 * (1 - weights[:, 2][:, None]) + c1 * weights[:, 2][:, None]

        return c


    def forward(self, sdists, dirs):

        #sdists_embedded_all = []

        for i in range(self.n_levels):
            resolution = torch.floor(self.base_resolution * self.b**i)
            print(f"========================== hash embeddings forward: index:{i}, self.b:{self.b}, resolution:{resolution}")

            frustum_axis, frustum_min, frustum_max, _, _, frustum_indices, linear_frustum_indices = get_frustum_indices(sdists, dirs, resolution, resolution, self.log2_sample_size)

            frustum_axis = torch.reshape(frustum_axis, [-1, frustum_axis.shape[-1]])
            frustum_min = torch.reshape(frustum_min, [-1, frustum_min.shape[-1]])
            frustum_max = torch.reshape(frustum_max, [-1, frustum_max.shape[-1]])

            frustum_embedds = self.embeddings[i](linear_frustum_indices)

            frustum_interp = self.trilinear_interp(frustum_axis, frustum_min, frustum_max, frustum_embedds)
            frustum_interp = torch.reshape(frustum_interp, [sdists.shape[0], sdists.shape[-1], frustum_interp.shape[-1]])

            sdists_embedded, dirs_embedded = frustum_axis_to_vector(frustum_interp)

            if i == 0:
                sdists_embedded_all = sdists_embedded.unsqueeze(0)
                dirs_embedded_all = dirs_embedded[:, -1, :].unsqueeze(0)
            else:
                sdists_embedded_all = torch.cat((sdists_embedded_all, sdists_embedded.unsqueeze(0)), dim=0)
                dirs_embedded_all = torch.cat((dirs_embedded_all, dirs_embedded[:, -1, :].unsqueeze(0)), dim=0)

        return sdists_embedded_all, dirs_embedded_all


    def total_variation_loss(self):

        tv_loss = 0
        for level in range(self.n_levels):
            # Get resolution
            b = torch.exp((torch.log(self.finest_resolution) - torch.log(self.base_resolution)) / (self.n_levels-1))
            resolution = torch.tensor(torch.floor(self.base_resolution * b**level)).int()

            # frustum size to apply TV loss
            min_frustum_size = self.base_resolution - 1
            max_frustum_size = 50 # can be tuned

            if min_frustum_size > max_frustum_size:
                print("ALERT! min frustum size greater than max!")
                pdb.set_trace()
            frustum_size = torch.floor(torch.clip(resolution/10.0, min_frustum_size, max_frustum_size)).int()

            #print(f"cube_size:{frustum_size}, resolution:{resolution}, min_cube_size:{min_frustum_size}, max_cube_size:{max_frustum_size}")

            # Sample cuboid
            min_axis = torch.randint(0, resolution-frustum_size, (3,))
            idx = min_axis + torch.stack([torch.arange(frustum_size+1) for _ in range(3)], dim=-1)
            frustum_indices = torch.stack(torch.meshgrid(idx[:,0], idx[:,1], idx[:,2]), dim=-1).to(resolution.device)

            linear_indices = linearize_index(frustum_indices, self.log2_sample_size)
            frustum_embeddings = self.embeddings[level](linear_indices)

            # Compute loss
            tv_x = torch.pow(frustum_embeddings[1:,:,:,:] - frustum_embeddings[:-1,:,:,:], 2).sum()
            tv_y = torch.pow(frustum_embeddings[:,1:,:,:] - frustum_embeddings[:,:-1,:,:], 2).sum()
            tv_z = torch.pow(frustum_embeddings[:,:,1:,:] - frustum_embeddings[:,:,:-1,:], 2).sum()

            tv_loss += (tv_x + tv_y + tv_z) / frustum_size

        return tv_loss


class SHEncoder(nn.Module):
    def __init__(self, input_dim=3, degree=4):
    
        super().__init__()

        self.input_dim = input_dim
        self.degree = degree

        assert self.input_dim == 3
        assert self.degree >= 1 and self.degree <= 5

        self.out_dim = degree ** 2

        self.C0 = 0.28209479177387814
        self.C1 = 0.4886025119029199
        self.C2 = [
            1.0925484305920792,
            -1.0925484305920792,
            0.31539156525252005,
            -1.0925484305920792,
            0.5462742152960396
        ]
        self.C3 = [
            -0.5900435899266435,
            2.890611442640554,
            -0.4570457994644658,
            0.3731763325901154,
            -0.4570457994644658,
            1.445305721320277,
            -0.5900435899266435
        ]
        self.C4 = [
            2.5033429417967046,
            -1.7701307697799304,
            0.9461746957575601,
            -0.6690465435572892,
            0.10578554691520431,
            -0.6690465435572892,
            0.47308734787878004,
            -1.7701307697799304,
            0.6258357354491761
        ]

    def forward(self, input, **kwargs):

        result = torch.empty((*input.shape[:-1], self.out_dim), dtype=input.dtype, device=input.device)
        x, y, z = input.unbind(-1)

        result[..., 0] = self.C0
        if self.degree > 1:
            result[..., 1] = -self.C1 * y
            result[..., 2] = self.C1 * z
            result[..., 3] = -self.C1 * x
            if self.degree > 2:
                xx, yy, zz = x * x, y * y, z * z
                xy, yz, xz = x * y, y * z, x * z
                result[..., 4] = self.C2[0] * xy
                result[..., 5] = self.C2[1] * yz
                result[..., 6] = self.C2[2] * (2.0 * zz - xx - yy)
                #result[..., 6] = self.C2[2] * (3.0 * zz - 1) # xx + yy + zz == 1, but this will lead to different backward gradients, interesting...
                result[..., 7] = self.C2[3] * xz
                result[..., 8] = self.C2[4] * (xx - yy)
                if self.degree > 3:
                    result[..., 9] = self.C3[0] * y * (3 * xx - yy)
                    result[..., 10] = self.C3[1] * xy * z
                    result[..., 11] = self.C3[2] * y * (4 * zz - xx - yy)
                    result[..., 12] = self.C3[3] * z * (2 * zz - 3 * xx - 3 * yy)
                    result[..., 13] = self.C3[4] * x * (4 * zz - xx - yy)
                    result[..., 14] = self.C3[5] * z * (xx - yy)
                    result[..., 15] = self.C3[6] * x * (xx - 3 * yy)
                    if self.degree > 4:
                        result[..., 16] = self.C4[0] * xy * (xx - yy)
                        result[..., 17] = self.C4[1] * yz * (3 * xx - yy)
                        result[..., 18] = self.C4[2] * xy * (7 * zz - 1)
                        result[..., 19] = self.C4[3] * yz * (7 * zz - 3)
                        result[..., 20] = self.C4[4] * (zz * (35 * zz - 30) + 3)
                        result[..., 21] = self.C4[5] * xz * (7 * zz - 3)
                        result[..., 22] = self.C4[6] * (xx - yy) * (7 * zz - 1)
                        result[..., 23] = self.C4[7] * xz * (xx - 3 * yy)
                        result[..., 24] = self.C4[8] * (xx * (xx - 3 * yy) - yy * (3 * xx - yy))

        return result

if __name__=='__main__':

    num_cuda_devices = torch.cuda.device_count()
    print(f"get cude device:{num_cuda_devices}")

    num_ray_count = 20
    num_sample_count = -1
    load_from_file = 0
    rays_sdists, rays_tdists, rays_dirs, rays_orgs = load_test_set(num_ray_count, num_sample_count, num_cuda_devices, load_from_file)
    #test_rays = test_rays_o[..., None, :] + test_rays_d[..., None, :] * test_tdists[..., None]

    levels = 8
    features_per_level = 3
    base_resolution = 8
    finest_resolution = 64
    log2_map_size = 8
    embedder = HashEmbedder(levels, features_per_level, log2_map_size, base_resolution, finest_resolution)
    sdists_embedded, rays_d_embedded = embedder(rays_sdists, rays_dirs)

    rays_sdists = rays_sdists.view(1, rays_sdists.shape[0], rays_sdists.shape[1])
    rays_dirs = rays_dirs.view(1, rays_dirs.shape[0], rays_dirs.shape[1])

    sdists = torch.cat((rays_sdists, sdists_embedded), dim=0)
    rays_d = torch.cat((rays_dirs, rays_d_embedded), dim=0)

    print(f"sdists shape:{sdists.shape}")
    draw_rays(sdists, rays_d)



