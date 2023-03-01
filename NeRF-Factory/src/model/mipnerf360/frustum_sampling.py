import torch
import numpy as np

import matplotlib.pyplot as plt

PI = 3.1415926

def hash(coords, log2_hashmap_size):
    '''
    coords: this function can process upto 7 dim coordinates
    log2T:  logarithm of T w.r.t 2
    '''
    primes = [1, 2654435761, 805459861, 3674653429, 2097192037, 1434869437, 2165219737]

    xor_result = torch.zeros_like(coords)[..., 0]
    for i in range(coords.shape[-1]):
        xor_result ^= coords[..., i]*primes[i]

    return torch.tensor((1<<log2_hashmap_size)-1).to(xor_result.device) & xor_result


def vector_to_geographic_coord(dirs):
    #print(f"dirs shape:{dirs.shape}, dirs:{dirs}")
    x = dirs[:, 0]
    y = dirs[:, 1]
    z = dirs[:, 2]

    lats = torch.arcsin(y)
    lons = torch.arctan2(z, x)
    return lats, lons


def frustum_axis_to_vector(frustum_axis):
    dists = frustum_axis[..., 0]
    latitude = frustum_axis[..., 1]
    longitude = frustum_axis[..., 2]
    dirs = torch.stack([torch.cos(latitude) * torch.cos(longitude), torch.sin(latitude), torch.cos(latitude) * torch.sin(longitude)], dim=2)

    return dists, dirs


def get_frustum_indices(dists, dirs, dist_resolution, dir_resolution, log2_hashmap_size):

    if not torch.all(dists <= 1.0) or not torch.all(dists >= 0.0):
        dists = torch.clamp(dists, min=0.0, max=1.0)

    ray_count = dists.shape[0]
    sample_count = dists.shape[1]

    dist_step = 1.0 / (dist_resolution - 1)
    dists_indices = torch.floor(dists / dist_step).int()
    frustum_min_dists = dists_indices * dist_step
    frustum_max_dists = frustum_min_dists + torch.tensor(1.0) * dist_step

    lats, lons = vector_to_geographic_coord(dirs)
    dir_step = 2 * PI / dir_resolution
    lats_indices = torch.floor((lats + PI / 2) / dir_step).int()
    lons_indices = torch.floor((lons + PI) / dir_step).int()
    lats_indices = lats_indices.expand(sample_count, ray_count).T
    lons_indices = lons_indices.expand(sample_count, ray_count).T

    frustum_min_lats = lats_indices * dir_step - PI / 2
    frustum_max_lats = frustum_min_lats + torch.tensor(1.0) * dir_step
    frustum_min_lons = lons_indices * dir_step - PI
    frustum_max_lons = frustum_min_lons + torch.tensor(1.0) * dir_step

    frustum_axis = torch.stack([dists, lats.expand(sample_count, ray_count).T, lons.expand(sample_count, ray_count).T], dim=2)

    frustum_min = torch.stack([frustum_min_dists, frustum_min_lats, frustum_min_lons], dim=2)
    frustum_max = torch.stack([frustum_max_dists, frustum_max_lats, frustum_max_lons], dim=2)
    frustum_1 = torch.stack([frustum_min_dists, frustum_min_lats, frustum_max_lons], dim=2)
    frustum_2 = torch.stack([frustum_max_dists, frustum_max_lats, frustum_min_lons], dim=2)

    frustum_indices = torch.stack([dists_indices, lats_indices, lons_indices], dim=2)

    frustum_flat = torch.reshape(frustum_indices, [-1, frustum_indices.shape[-1]])
    frustum_indices = frustum_flat.unsqueeze(1) + torch.tensor([[[i,j,k] for i in [0, 1] for j in [0, 1] for k in [0, 1]]], device=dists.device)

    hashed_frustum_indices = hash(frustum_indices, log2_hashmap_size)

    return frustum_axis, frustum_min, frustum_max, frustum_1, frustum_2, hashed_frustum_indices


def draw_frustum(frustum_axis, frustum_min, frustum_max, frustum_0, frustum_1):

    device = frustum_min.device

    print(f"frustum min shape:{frustum_min.shape}")
    print(f"frustum max shape:{frustum_max.shape}")

    frustum_dists = frustum_axis[..., 0]
    frustum_lats = frustum_axis[..., 1]
    frustum_lons = frustum_axis[..., 2]
    frustum_dirs = torch.stack([torch.cos(frustum_lats) * torch.cos(frustum_lons), torch.sin(frustum_lats), torch.cos(frustum_lats) * torch.sin(frustum_lons)], dim=2)
    frustum_axis = frustum_dirs[..., :] * frustum_dists[..., None]

    frustum_dists = frustum_0[..., 0]
    frustum_lats = frustum_0[..., 1]
    frustum_lons = frustum_0[..., 2]
    frustum_dirs = torch.stack([torch.cos(frustum_lats) * torch.cos(frustum_lons), torch.sin(frustum_lats), torch.cos(frustum_lats) * torch.sin(frustum_lons)], dim=2)
    frustum_0_axis = frustum_dirs[..., :] * frustum_dists[..., None]

    frustum_dists = frustum_1[..., 0]
    frustum_lats = frustum_1[..., 1]
    frustum_lons = frustum_1[..., 2]
    frustum_dirs = torch.stack([torch.cos(frustum_lats) * torch.cos(frustum_lons), torch.sin(frustum_lats), torch.cos(frustum_lats) * torch.sin(frustum_lons)], dim=2)
    frustum_1_axis = frustum_dirs[..., :] * frustum_dists[..., None]

    frustum_dists = frustum_min[..., 0]
    frustum_lats = frustum_min[..., 1]
    frustum_lons = frustum_min[..., 2]
    frustum_dirs = torch.stack([torch.cos(frustum_lats) * torch.cos(frustum_lons), torch.sin(frustum_lats), torch.cos(frustum_lats) * torch.sin(frustum_lons)], dim=2)
    frustum_min_axis = frustum_dirs[..., :] * frustum_dists[..., None]

    frustum_dists = frustum_max[..., 0]
    frustum_lats = frustum_max[..., 1]
    frustum_lons = frustum_max[..., 2]
    frustum_dirs = torch.stack([torch.cos(frustum_lats) * torch.cos(frustum_lons), torch.sin(frustum_lats), torch.cos(frustum_lats) * torch.sin(frustum_lons)], dim=2)
    frustum_max_axis = frustum_dirs[..., :] * frustum_dists[..., None]

    print(f"frustum lats shape:{frustum_lats.shape}")
    print(f"frustum lons shape:{frustum_lons.shape}")
    print(f"frustum dir shape:{frustum_dirs.shape}")
    print(f"frustum dists shape:{frustum_dists.shape}")

    fig1 = plt.figure()
    ax1 = plt.axes(projection='3d')
    ax1.set_title('frustum multi-scale sampling')

    ax1.scatter3D(frustum_min_axis[...,0].to('cpu'), frustum_min_axis[...,1].to('cpu'), frustum_min_axis[...,2].to('cpu'), s=2, color='lightgreen', label='frustum min')
    ax1.scatter3D(frustum_0_axis[...,0].to('cpu'), frustum_0_axis[...,1].to('cpu'), frustum_0_axis[...,2].to('cpu'), s=2, color='springgreen', label='frustum 0')
    ax1.scatter3D(frustum_1_axis[...,0].to('cpu'), frustum_1_axis[...,1].to('cpu'), frustum_1_axis[...,2].to('cpu'), s=2, color='mediumseagreen', label='frustum 1')
    ax1.scatter3D(frustum_max_axis[...,0].to('cpu'), frustum_max_axis[...,1].to('cpu'), frustum_max_axis[...,2].to('cpu'), s=2, color='darkgreen', label='frustum max')

    ax1.scatter3D(frustum_axis[...,0].to('cpu'), frustum_axis[...,1].to('cpu'), frustum_axis[...,2].to('cpu'), s=2, color='r', label='frustum axis')

    ax1.set(xlabel='x', ylabel='y', zlabel='z')

    plt.show()


def load_test_set(num_cuda_devices, file=1):

    if num_cuda_devices:
        device='cuda'
    else:
        device='cpu'

    if file:
        s_dists = torch.load("./data/test/rays_sdist.pth", map_location=torch.device(device))
        t_dists = torch.load("./data/test/rays_tdist.pth", map_location=torch.device(device))
        rays_o = torch.load("./data/test/rays_o.pth", map_location=torch.device(device))
        rays_d = torch.load("./data/test/rays_d.pth", map_location=torch.device(device))
    else:
        s_dists = torch.tensor([[0.0208, 0.0514, 0.0820, 0.1123, 0.1427, 0.1730, 0.2033, 0.2337, 0.2640,
         0.2943, 0.3245, 0.3548, 0.3851, 0.4153, 0.4455, 0.4757, 0.5059, 0.5361,
         0.5663, 0.5964, 0.6266, 0.6571, 0.6876, 0.7182, 0.7487, 0.7793, 0.8098,
         0.8403, 0.8707, 0.9011, 0.9314, 0.9631, 0.9960],
        [0.0036, 0.0361, 0.0676, 0.0981, 0.1286, 0.1591, 0.1897, 0.2205, 0.2514,
         0.2822, 0.3131, 0.3439, 0.3747, 0.4055, 0.4363, 0.4672, 0.4979, 0.5287,
         0.5595, 0.5903, 0.6210, 0.6518, 0.6825, 0.7132, 0.7440, 0.7747, 0.8053,
         0.8360, 0.8665, 0.8970, 0.9275, 0.9581, 0.9886],
        [0.0130, 0.0444, 0.0754, 0.1059, 0.1364, 0.1669, 0.1974, 0.2279, 0.2584,
         0.2889, 0.3193, 0.3498, 0.3805, 0.4113, 0.4421, 0.4730, 0.5038, 0.5346,
         0.5654, 0.5962, 0.6269, 0.6577, 0.6884, 0.7192, 0.7499, 0.7806, 0.8112,
         0.8418, 0.8724, 0.9030, 0.9335, 0.9643, 0.9955],
        [0.0073, 0.0394, 0.0708, 0.1013, 0.1318, 0.1623, 0.1928, 0.2233, 0.2538,
         0.2845, 0.3153, 0.3462, 0.3770, 0.4078, 0.4386, 0.4694, 0.5002, 0.5309,
         0.5617, 0.5925, 0.6232, 0.6540, 0.6847, 0.7154, 0.7461, 0.7768, 0.8075,
         0.8381, 0.8687, 0.8993, 0.9298, 0.9603, 0.9908],
        [0.0000, 0.0308, 0.0624, 0.0933, 0.1242, 0.1550, 0.1859, 0.2167, 0.2476,
         0.2784, 0.3090, 0.3394, 0.3698, 0.4002, 0.4306, 0.4610, 0.4914, 0.5217,
         0.5521, 0.5824, 0.6127, 0.6430, 0.6733, 0.7035, 0.7338, 0.7639, 0.7943,
         0.8248, 0.8554, 0.8860, 0.9165, 0.9470, 0.9776],
        [0.0156, 0.0465, 0.0773, 0.1082, 0.1391, 0.1700, 0.2008, 0.2317, 0.2625,
         0.2934, 0.3242, 0.3550, 0.3858, 0.4167, 0.4475, 0.4783, 0.5091, 0.5399,
         0.5705, 0.6009, 0.6312, 0.6614, 0.6917, 0.7219, 0.7521, 0.7822, 0.8123,
         0.8423, 0.8723, 0.9022, 0.9319, 0.9619, 0.9919],
        [0.0000, 0.0316, 0.0638, 0.0947, 0.1256, 0.1565, 0.1874, 0.2183, 0.2492,
         0.2800, 0.3108, 0.3417, 0.3725, 0.4033, 0.4339, 0.4642, 0.4946, 0.5249,
         0.5552, 0.5856, 0.6159, 0.6462, 0.6764, 0.7066, 0.7368, 0.7670, 0.7971,
         0.8271, 0.8571, 0.8873, 0.9178, 0.9483, 0.9788],
        [0.0180, 0.0488, 0.0797, 0.1106, 0.1414, 0.1723, 0.2032, 0.2340, 0.2649,
         0.2957, 0.3266, 0.3574, 0.3882, 0.4190, 0.4498, 0.4807, 0.5115, 0.5423,
         0.5731, 0.6038, 0.6343, 0.6646, 0.6949, 0.7251, 0.7552, 0.7854, 0.8155,
         0.8454, 0.8753, 0.9051, 0.9350, 0.9660, 0.9980],
        [0.0030, 0.0364, 0.0684, 0.0992, 0.1299, 0.1606, 0.1913, 0.2220, 0.2527,
         0.2834, 0.3140, 0.3447, 0.3754, 0.4060, 0.4366, 0.4673, 0.4979, 0.5285,
         0.5591, 0.5897, 0.6203, 0.6509, 0.6813, 0.7114, 0.7415, 0.7715, 0.8015,
         0.8314, 0.8613, 0.8910, 0.9206, 0.9503, 0.9800],
        [0.0077, 0.0386, 0.0695, 0.1004, 0.1313, 0.1622, 0.1930, 0.2239, 0.2547,
         0.2856, 0.3163, 0.3468, 0.3772, 0.4076, 0.4380, 0.4684, 0.4987, 0.5290,
         0.5593, 0.5896, 0.6199, 0.6502, 0.6805, 0.7107, 0.7409, 0.7711, 0.8013,
         0.8317, 0.8622, 0.8927, 0.9232, 0.9537, 0.9843],
        [0.0142, 0.0451, 0.0760, 0.1069, 0.1378, 0.1686, 0.1995, 0.2304, 0.2612,
         0.2921, 0.3229, 0.3538, 0.3846, 0.4154, 0.4462, 0.4771, 0.5079, 0.5387,
         0.5694, 0.6002, 0.6309, 0.6616, 0.6923, 0.7230, 0.7537, 0.7844, 0.8150,
         0.8457, 0.8762, 0.9065, 0.9365, 0.9673, 0.9990],
        [0.0224, 0.0533, 0.0842, 0.1151, 0.1459, 0.1768, 0.2077, 0.2385, 0.2694,
         0.3002, 0.3311, 0.3619, 0.3927, 0.4236, 0.4544, 0.4852, 0.5158, 0.5463,
         0.5766, 0.6069, 0.6372, 0.6675, 0.6977, 0.7279, 0.7581, 0.7882, 0.8182,
         0.8481, 0.8779, 0.9078, 0.9379, 0.9694, 1.0000],
        [0.0109, 0.0422, 0.0732, 0.1036, 0.1341, 0.1646, 0.1951, 0.2256, 0.2560,
         0.2865, 0.3169, 0.3473, 0.3778, 0.4082, 0.4387, 0.4695, 0.5003, 0.5311,
         0.5619, 0.5926, 0.6234, 0.6541, 0.6849, 0.7156, 0.7463, 0.7769, 0.8076,
         0.8382, 0.8688, 0.8993, 0.9298, 0.9604, 0.9910],
        [0.0000, 0.0289, 0.0607, 0.0912, 0.1217, 0.1522, 0.1827, 0.2131, 0.2436,
         0.2740, 0.3045, 0.3349, 0.3653, 0.3957, 0.4261, 0.4567, 0.4874, 0.5183,
         0.5490, 0.5798, 0.6106, 0.6414, 0.6721, 0.7029, 0.7336, 0.7643, 0.7950,
         0.8257, 0.8564, 0.8870, 0.9175, 0.9481, 0.9785],
        [0.0186, 0.0493, 0.0800, 0.1107, 0.1415, 0.1722, 0.2029, 0.2336, 0.2643,
         0.2948, 0.3251, 0.3553, 0.3856, 0.4158, 0.4460, 0.4762, 0.5064, 0.5366,
         0.5667, 0.5969, 0.6270, 0.6570, 0.6871, 0.7171, 0.7472, 0.7773, 0.8076,
         0.8381, 0.8686, 0.8990, 0.9294, 0.9608, 0.9934],
        [0.0252, 0.0559, 0.0866, 0.1173, 0.1480, 0.1787, 0.2094, 0.2401, 0.2708,
         0.3015, 0.3321, 0.3628, 0.3934, 0.4241, 0.4547, 0.4854, 0.5160, 0.5466,
         0.5772, 0.6078, 0.6384, 0.6689, 0.6995, 0.7301, 0.7606, 0.7911, 0.8216,
         0.8521, 0.8825, 0.9129, 0.9431, 0.9774, 1.0000]])

        t_dists = torch.tensor([[1.0212e-01, 1.0542e-01, 1.0893e-01, 1.1265e-01, 1.1664e-01, 1.2092e-01,
         1.2552e-01, 1.3049e-01, 1.3586e-01, 1.4170e-01, 1.4805e-01, 1.5499e-01,
         1.6262e-01, 1.7103e-01, 1.8035e-01, 1.9075e-01, 2.0241e-01, 2.1557e-01,
         2.3055e-01, 2.4777e-01, 2.6783e-01, 2.9160e-01, 3.2014e-01, 3.5486e-01,
         3.9800e-01, 4.5308e-01, 5.2581e-01, 6.2616e-01, 7.7350e-01, 1.0110e+00,
         1.4586e+00, 2.7094e+00, 2.5135e+01],
        [1.0036e-01, 1.0374e-01, 1.0724e-01, 1.1087e-01, 1.1475e-01, 1.1892e-01,
         1.2341e-01, 1.2829e-01, 1.3358e-01, 1.3932e-01, 1.4557e-01, 1.5241e-01,
         1.5993e-01, 1.6822e-01, 1.7741e-01, 1.8767e-01, 1.9918e-01, 2.1219e-01,
         2.2702e-01, 2.4407e-01, 2.6388e-01, 2.8718e-01, 3.1498e-01, 3.4873e-01,
         3.9056e-01, 4.4376e-01, 5.1368e-01, 6.0964e-01, 7.4928e-01, 9.7119e-01,
         1.3796e+00, 2.3843e+00, 8.8081e+00],
        [1.0132e-01, 1.0465e-01, 1.0816e-01, 1.1185e-01, 1.1580e-01, 1.2004e-01,
         1.2460e-01, 1.2952e-01, 1.3484e-01, 1.4062e-01, 1.4691e-01, 1.5380e-01,
         1.6142e-01, 1.6987e-01, 1.7926e-01, 1.8974e-01, 2.0152e-01, 2.1486e-01,
         2.3008e-01, 2.4762e-01, 2.6805e-01, 2.9214e-01, 3.2097e-01, 3.5609e-01,
         3.9980e-01, 4.5569e-01, 5.2967e-01, 6.3220e-01, 7.8372e-01, 1.0304e+00,
         1.5032e+00, 2.8033e+00, 2.2330e+01],
        [1.0073e-01, 1.0410e-01, 1.0762e-01, 1.1127e-01, 1.1518e-01, 1.1938e-01,
         1.2389e-01, 1.2875e-01, 1.3402e-01, 1.3976e-01, 1.4606e-01, 1.5295e-01,
         1.6052e-01, 1.6887e-01, 1.7813e-01, 1.8846e-01, 2.0007e-01, 2.1320e-01,
         2.2816e-01, 2.4538e-01, 2.6542e-01, 2.8901e-01, 3.1718e-01, 3.5142e-01,
         3.9392e-01, 4.4807e-01, 5.1943e-01, 6.1771e-01, 7.6170e-01, 9.9297e-01,
         1.4251e+00, 2.5210e+00, 1.0891e+01],
        [1.0000e-01, 1.0318e-01, 1.0666e-01, 1.1029e-01, 1.1418e-01, 1.1835e-01,
         1.2283e-01, 1.2767e-01, 1.3290e-01, 1.3858e-01, 1.4472e-01, 1.5138e-01,
         1.5869e-01, 1.6673e-01, 1.7563e-01, 1.8553e-01, 1.9661e-01, 2.0909e-01,
         2.2326e-01, 2.3948e-01, 2.5822e-01, 2.8013e-01, 3.0609e-01, 3.3732e-01,
         3.7560e-01, 4.2362e-01, 4.8605e-01, 5.7081e-01, 6.9158e-01, 8.7688e-01,
         1.1974e+00, 1.8872e+00, 4.4543e+00],
        [1.0158e-01, 1.0487e-01, 1.0838e-01, 1.1214e-01, 1.1616e-01, 1.2048e-01,
         1.2513e-01, 1.3015e-01, 1.3560e-01, 1.4151e-01, 1.4797e-01, 1.5504e-01,
         1.6282e-01, 1.7143e-01, 1.8099e-01, 1.9168e-01, 2.0370e-01, 2.1733e-01,
         2.3282e-01, 2.5055e-01, 2.7112e-01, 2.9536e-01, 3.2432e-01, 3.5956e-01,
         4.0331e-01, 4.5910e-01, 5.3269e-01, 6.3418e-01, 7.8301e-01, 1.0220e+00,
         1.4692e+00, 2.6217e+00, 1.2401e+01],
        [1.0000e-01, 1.0327e-01, 1.0682e-01, 1.1046e-01, 1.1437e-01, 1.1856e-01,
         1.2306e-01, 1.2792e-01, 1.3318e-01, 1.3889e-01, 1.4510e-01, 1.5190e-01,
         1.5936e-01, 1.6759e-01, 1.7664e-01, 1.8665e-01, 1.9786e-01, 2.1049e-01,
         2.2484e-01, 2.4129e-01, 2.6033e-01, 2.8262e-01, 3.0905e-01, 3.4089e-01,
         3.7999e-01, 4.2916e-01, 4.9284e-01, 5.7852e-01, 6.9981e-01, 8.8728e-01,
         1.2163e+00, 1.9337e+00, 4.7164e+00],
        [1.0183e-01, 1.0513e-01, 1.0866e-01, 1.1243e-01, 1.1648e-01, 1.2082e-01,
         1.2550e-01, 1.3055e-01, 1.3603e-01, 1.4199e-01, 1.4849e-01, 1.5561e-01,
         1.6345e-01, 1.7213e-01, 1.8177e-01, 1.9256e-01, 2.0470e-01, 2.1848e-01,
         2.3425e-01, 2.5243e-01, 2.7348e-01, 2.9816e-01, 3.2771e-01, 3.6372e-01,
         4.0857e-01, 4.6598e-01, 5.4191e-01, 6.4698e-01, 8.0206e-01, 1.0543e+00,
         1.5382e+00, 2.9380e+00, 5.1169e+01],
        [1.0030e-01, 1.0377e-01, 1.0734e-01, 1.1101e-01, 1.1493e-01, 1.1914e-01,
         1.2366e-01, 1.2854e-01, 1.3382e-01, 1.3954e-01, 1.4578e-01, 1.5260e-01,
         1.6009e-01, 1.6835e-01, 1.7751e-01, 1.8771e-01, 1.9917e-01, 2.1210e-01,
         2.2683e-01, 2.4375e-01, 2.6338e-01, 2.8645e-01, 3.1379e-01, 3.4656e-01,
         3.8681e-01, 4.3760e-01, 5.0367e-01, 5.9310e-01, 7.2086e-01, 9.1761e-01,
         1.2602e+00, 2.0116e+00, 4.9950e+00],
        [1.0078e-01, 1.0402e-01, 1.0747e-01, 1.1116e-01, 1.1511e-01, 1.1935e-01,
         1.2392e-01, 1.2885e-01, 1.3418e-01, 1.3997e-01, 1.4626e-01, 1.5309e-01,
         1.6056e-01, 1.6880e-01, 1.7793e-01, 1.8810e-01, 1.9949e-01, 2.1233e-01,
         2.2694e-01, 2.4369e-01, 2.6311e-01, 2.8588e-01, 3.1294e-01, 3.4564e-01,
         3.8592e-01, 4.3678e-01, 5.0318e-01, 5.9415e-01, 7.2584e-01, 9.3208e-01,
         1.3021e+00, 2.1607e+00, 6.3512e+00],
        [1.0144e-01, 1.0472e-01, 1.0822e-01, 1.1196e-01, 1.1598e-01, 1.2028e-01,
         1.2492e-01, 1.2993e-01, 1.3536e-01, 1.4126e-01, 1.4769e-01, 1.5474e-01,
         1.6249e-01, 1.7106e-01, 1.8059e-01, 1.9123e-01, 2.0319e-01, 2.1676e-01,
         2.3224e-01, 2.5010e-01, 2.7093e-01, 2.9553e-01, 3.2503e-01, 3.6105e-01,
         4.0602e-01, 4.6376e-01, 5.4060e-01, 6.4788e-01, 8.0803e-01, 1.0699e+00,
         1.5744e+00, 3.0568e+00, 1.0306e+02],
        [1.0229e-01, 1.0563e-01, 1.0919e-01, 1.1300e-01, 1.1709e-01, 1.2148e-01,
         1.2621e-01, 1.3132e-01, 1.3687e-01, 1.4290e-01, 1.4949e-01, 1.5672e-01,
         1.6467e-01, 1.7348e-01, 1.8327e-01, 1.9424e-01, 2.0654e-01, 2.2040e-01,
         2.3619e-01, 2.5441e-01, 2.7565e-01, 3.0074e-01, 3.3082e-01, 3.6754e-01,
         4.1336e-01, 4.7209e-01, 5.5000e-01, 6.5833e-01, 8.1931e-01, 1.0841e+00,
         1.6113e+00, 3.2690e+00, 1.0000e+06],
        [1.0110e-01, 1.0441e-01, 1.0789e-01, 1.1156e-01, 1.1549e-01, 1.1971e-01,
         1.2424e-01, 1.2913e-01, 1.3441e-01, 1.4014e-01, 1.4639e-01, 1.5321e-01,
         1.6071e-01, 1.6897e-01, 1.7817e-01, 1.8850e-01, 2.0012e-01, 2.1326e-01,
         2.2825e-01, 2.4549e-01, 2.6553e-01, 2.8914e-01, 3.1733e-01, 3.5160e-01,
         3.9414e-01, 4.4833e-01, 5.1972e-01, 6.1806e-01, 7.6202e-01, 9.9304e-01,
         1.4253e+00, 2.5250e+00, 1.1060e+01],
        [1.0000e-01, 1.0298e-01, 1.0646e-01, 1.1003e-01, 1.1385e-01, 1.1795e-01,
         1.2235e-01, 1.2709e-01, 1.3220e-01, 1.3775e-01, 1.4378e-01, 1.5036e-01,
         1.5756e-01, 1.6549e-01, 1.7426e-01, 1.8406e-01, 1.9510e-01, 2.0758e-01,
         2.2175e-01, 2.3800e-01, 2.5682e-01, 2.7885e-01, 3.0501e-01, 3.3657e-01,
         3.7539e-01, 4.2432e-01, 4.8788e-01, 5.7377e-01, 6.9620e-01, 8.8476e-01,
         1.2128e+00, 1.9252e+00, 4.6585e+00],
        [1.0189e-01, 1.0519e-01, 1.0870e-01, 1.1245e-01, 1.1648e-01, 1.2080e-01,
         1.2545e-01, 1.3048e-01, 1.3592e-01, 1.4180e-01, 1.4817e-01, 1.5512e-01,
         1.6276e-01, 1.7118e-01, 1.8051e-01, 1.9091e-01, 2.0258e-01, 2.1577e-01,
         2.3079e-01, 2.4805e-01, 2.6806e-01, 2.9156e-01, 3.1957e-01, 3.5354e-01,
         3.9554e-01, 4.4901e-01, 5.1983e-01, 6.1772e-01, 7.6086e-01, 9.8997e-01,
         1.4159e+00, 2.5532e+00, 1.5095e+01],
        [1.0258e-01, 1.0592e-01, 1.0948e-01, 1.1329e-01, 1.1737e-01, 1.2176e-01,
         1.2649e-01, 1.3160e-01, 1.3713e-01, 1.4316e-01, 1.4973e-01, 1.5694e-01,
         1.6487e-01, 1.7364e-01, 1.8339e-01, 1.9431e-01, 2.0660e-01, 2.2055e-01,
         2.3651e-01, 2.5495e-01, 2.7651e-01, 3.0205e-01, 3.3278e-01, 3.7045e-01,
         4.1770e-01, 4.7871e-01, 5.6052e-01, 6.7595e-01, 8.5110e-01, 1.1484e+00,
         1.7574e+00, 4.4205e+00, 1.0000e+06]])

        rays_o = torch.tensor([[-0.8137, -0.4249,  0.4107],
        [-0.6810, -0.4987,  0.4471],
        [-0.5762, -0.5004,  0.5808],
        [ 0.5348, -0.6106,  0.5878],
        [ 0.5338, -0.4123,  0.7067],
        [-0.0716, -0.6143, -0.9345],
        [-0.6692, -0.5009, -0.4795],
        [ 0.6248, -0.3105, -0.5423],
        [-0.6186, -0.6252,  0.5783],
        [-0.8365, -0.3161,  0.2379],
        [-0.6364, -0.1041, -0.7597],
        [ 0.1697, -0.2995, -0.8253],
        [-0.5183, -0.2229, -0.8659],
        [ 0.3999, -0.6175,  0.7596],
        [ 0.7906, -0.2366,  0.3202],
        [ 0.8184, -0.2605,  0.1703]])

        rays_d = torch.tensor([[ 0.3568,  0.6985, -0.6203],
        [ 0.3502,  0.6733, -0.6511],
        [ 0.8715,  0.3923, -0.2943],
        [ 0.0133,  0.6482, -0.7614],
        [-0.5513,  0.6908, -0.4679],
        [-0.2985,  0.6492,  0.6996],
        [ 0.7875,  0.5471,  0.2838],
        [-0.7457,  0.3681,  0.5553],
        [ 0.5044,  0.6271, -0.5936],
        [ 0.7943,  0.4650, -0.3910],
        [ 0.7647, -0.0405,  0.6431],
        [-0.5228,  0.6188,  0.5863],
        [ 0.6160,  0.3220,  0.7189],
        [ 0.0134,  0.2822, -0.9593],
        [-0.5827,  0.4992, -0.6413],
        [-0.7172,  0.6172,  0.3237]])

    print(f"load_sdists shape:{s_dists.shape}")
    print(f"load_tdists shape:{t_dists.shape}")
    print(f"load_rays_o shape:{rays_o.shape}")
    print(f"load_rays_dirs shape:{rays_d.shape}")

    return s_dists, t_dists, rays_o, rays_d


if __name__=='__main__':

    num_cuda_devices = torch.cuda.device_count()
    print(f"get cude device:{num_cuda_devices}")

    load_from_file = 1
    rays_sdists, rays_tdists, rays_orgs, rays_dirs = load_test_set(num_cuda_devices, load_from_file)
    rays = rays_dirs[..., None, :] * rays_tdists[..., None]
    #test_rays = test_rays_o[..., None, :] + test_rays_d[..., None, :] * test_tdists[..., None]

    n_ray_count = 10
    n_ray_start = 0
    n_ray_step = 2
    dist_resolution = 310
    dir_resolution = 180
    log2_hashmap_size = 19
    
    n_ray_end = n_ray_start + n_ray_count * n_ray_step

    test_sdists = rays_sdists[n_ray_start:n_ray_end:n_ray_step,...]
    test_rays_d = rays_dirs[n_ray_start:n_ray_end:n_ray_step,...]
    test_rays_o = rays_orgs[n_ray_start:n_ray_end:n_ray_step,...]
    test_rays = rays[n_ray_start:n_ray_end:n_ray_step,...]

    print(f"test_sdists shape:{test_sdists.shape}")
    print(f"test_rays_o shape:{test_rays_o.shape}")
    print(f"test_rays_dirs shape:{test_rays_d.shape}")
    print(f"test_rays shape:{test_rays.shape}")


    frustum_axis, frustum_min, frustum_max, frustum_0, frustum_1, hashed_frustum_indices = get_frustum_indices(test_sdists, test_rays_d, dist_resolution, dir_resolution, log2_hashmap_size)
    draw_frustum(frustum_axis, frustum_min, frustum_max, frustum_0, frustum_1)

    print(f"frustum_axis.shape:{frustum_axis.shape}")
    print(f"frustum_0.shape:{frustum_0.shape}")
    print(f"frustum_1.shape:{frustum_1.shape}")
    print(f"frustum_min.shape:{frustum_min.shape}")
    print(f"frustum_max.shape:{frustum_max.shape}")

