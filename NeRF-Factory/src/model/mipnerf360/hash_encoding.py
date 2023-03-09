import torch
# torch.autograd.set_detect_anomaly(True)
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pdb

from src.model.mipnerf360.frustum_sampling import get_frustum_indices
from src.model.mipnerf360.frustum_sampling import frustum_axis_to_vector
from src.model.mipnerf360.frustum_sampling import hash

class HashEmbedder(nn.Module):
    def __init__(self, n_levels=16, n_features_per_level=3,\
                log2_hashmap_size=19, base_resolution=16, finest_resolution=512):
        super(HashEmbedder, self).__init__()
        self.n_levels = n_levels
        self.n_features_per_level = n_features_per_level
        self.log2_hashmap_size = log2_hashmap_size
        self.base_resolution = torch.tensor(base_resolution, device='cuda')
        self.finest_resolution = torch.tensor(finest_resolution, device='cuda')
        self.out_dim = self.n_levels * self.n_features_per_level

        self.b = torch.exp((torch.log(self.finest_resolution)-torch.log(self.base_resolution))/(n_levels-1))

        self.embeddings = nn.ModuleList([nn.Embedding(2**self.log2_hashmap_size, \
                                        self.n_features_per_level) for i in range(n_levels)])
        # custom uniform initialization
        for i in range(n_levels):
            #nn.init.uniform_(self.embeddings[i].weight, a=-0.0001, b=0.0001)
            self.init_weight(i)


    def init_weight(self, level):

        PI = 3.1415926
        hashmap_size = 2**self.log2_hashmap_size

        self.embeddings[level].weight.data[..., 0].copy_(torch.linspace(0, 1, hashmap_size))
        self.embeddings[level].weight.data[..., 1].copy_(torch.linspace(-PI / 2, PI / 2, int(hashmap_size)))
        self.embeddings[level].weight.data[..., 2].copy_(torch.linspace(-PI, PI, int(hashmap_size)))

        return


    def trilinear_interp(self, frustum_axis, frustum_min_axis, frustum_max_axis, frustum_embedds):
        '''
        x: B x 3
        voxel_min_vertex: B x 3
        voxel_max_vertex: B x 3
        voxel_embedds: B x 8 x 2
        '''
        # source: https://en.wikipedia.org/wiki/Trilinear_interpolation
        weights = (frustum_axis - frustum_min_axis) / (frustum_max_axis - frustum_min_axis) # B x 3

        # step 1
        # 0->000, 1->001, 2->010, 3->011, 4->100, 5->101, 6->110, 7->111
        c00 = frustum_embedds[:,0]*(1-weights[:,0][:,None]) + frustum_embedds[:,4]*weights[:,0][:,None]
        c01 = frustum_embedds[:,1]*(1-weights[:,0][:,None]) + frustum_embedds[:,5]*weights[:,0][:,None]
        c10 = frustum_embedds[:,2]*(1-weights[:,0][:,None]) + frustum_embedds[:,6]*weights[:,0][:,None]
        c11 = frustum_embedds[:,3]*(1-weights[:,0][:,None]) + frustum_embedds[:,7]*weights[:,0][:,None]

        # step 2
        c0 = c00*(1-weights[:,1][:,None]) + c10*weights[:,1][:,None]
        c1 = c01*(1-weights[:,1][:,None]) + c11*weights[:,1][:,None]

        # step 3
        c = c0*(1-weights[:,2][:,None]) + c1*weights[:,2][:,None]

        return c


    def forward(self, sdists, dirs):

        sdists_embedded_all = []

        for i in range(self.n_levels):
            resolution = torch.floor(self.base_resolution * self.b**i)

            frustum_axis, frustum_min, frustum_max, _, _, hashed_frustum_indices = get_frustum_indices(sdists, dirs, resolution, resolution, self.log2_hashmap_size)
            frustum_embedds = self.embeddings[i](hashed_frustum_indices)

            frustum_axis = torch.reshape(frustum_axis, [-1, frustum_axis.shape[-1]])
            frustum_min = torch.reshape(frustum_min, [-1, frustum_min.shape[-1]])
            frustum_max = torch.reshape(frustum_max, [-1, frustum_max.shape[-1]])

            frustum_embedded = self.trilinear_interp(frustum_axis, frustum_min, frustum_max, frustum_embedds)
            frustum_embedded = torch.reshape(frustum_embedded, [sdists.shape[0], sdists.shape[-1], frustum_embedded.shape[-1]])

            sdists_embedded, dirs_embedded = frustum_axis_to_vector(frustum_embedded)
            sdists_embedded_all.append(sdists_embedded)

        return torch.cat(sdists_embedded_all, dim=-1), dirs_embedded[:, -1, :]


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

            print(f"cube_size:{frustum_size}, resolution:{resolution}, min_cube_size:{min_frustum_size}, max_cube_size:{max_frustum_size}")

            # Sample cuboid
            min_axis = torch.randint(0, resolution-frustum_size, (3,))
            idx = min_axis + torch.stack([torch.arange(frustum_size+1) for _ in range(3)], dim=-1)
            frustum_indices = torch.stack(torch.meshgrid(idx[:,0], idx[:,1], idx[:,2]), dim=-1).to(resolution.device)

            hashed_indices = hash(frustum_indices, self.log2_hashmap_size)
            print(f"hashed_indices.shape:{hashed_indices.shape}, hashed_indices:{hashed_indices}")
            frustum_embeddings = self.embeddings[level](hashed_indices)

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
