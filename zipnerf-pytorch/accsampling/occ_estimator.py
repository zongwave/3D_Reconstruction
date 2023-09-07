"""Occupancy grid transmittance estimator for spatial skipping.
"""
from typing import Optional
import torch
import torch.nn.functional as F

from nerfacc.estimators.occ_grid import OccGridEstimator
from nerfacc.grid import ray_aabb_intersect, traverse_grids
from nerfacc.volrend import (
    accumulate_along_rays_,
    render_weight_from_density,
    rendering,
)

from accsampling.ngp import NGPRadianceField

from internal import stepfun

class OccEstimator():
    """Occupancy grid transmittance estimator for spatial skipping."""
    grid_resolution: int = 128
    grid_num_levels: int = 4
    render_step_size: float = 1e-3
    alpha_thre: float = 1e-2
    cone_angle: float = 0.004
    device = 'cuda'
    aabb = torch.tensor([-1.0, -1.0, -1.0, 1.0, 1.0, 1.0], device=device)

    def __init__(self,
                 grid_res=grid_resolution,
                 grid_levels=grid_num_levels,
                 aabb=aabb,
                 alpha_thre=alpha_thre,
                 cone_angle=cone_angle,
                 unbounded=True,
                 device=device):

        self.estimator = OccGridEstimator(roi_aabb=aabb, resolution=grid_res, levels=grid_levels).to(device)
        self.radiance_field = NGPRadianceField(aabb=self.estimator.aabbs[-1], unbounded=unbounded).to(device)
        self.alpha_thre = alpha_thre
        self.cone_angle = cone_angle
        self.optimizer = torch.optim.Adam(self.radiance_field.parameters(), lr=1e-2, eps=1e-15, weight_decay=1e-6)
        self.grad_scaler = torch.cuda.amp.GradScaler(2**10)

    def update_esitmator(self, step):
        """ update occupancy grid """

        def occ_eval_fn(x):
            density = self.radiance_field.query_density(x)
            return density * self.render_step_size

        self.estimator.update_every_n_steps(
            step=step,
            occ_eval_fn=occ_eval_fn,
            occ_thre=1e-2,
        )


    def acc_sampling(
        self,
        rays_o,
        rays_d,
        near_plane: float = 0.0,
        far_plane: float = 1e10,
        num_samples = 32
    ):
        """Sampling with spatial skipping."""

        def sigma_fn(t_starts, t_ends, ray_indices):
            t_origins = rays_o[ray_indices]
            t_dirs = rays_d[ray_indices]
            positions = t_origins + t_dirs * (t_starts + t_ends)[:, None] / 2.0

            sigmas = self.radiance_field.query_density(positions)
            return sigmas.squeeze(-1)

        #print(f"acc_sampling rays_o shape:{rays_o.shape}, {rays_o}")
        #print(f"acc_sampling rays_d shape:{rays_d.shape}, {rays_d}")
        ray_indices, t_starts, t_ends = self.estimator.sampling(
            rays_o,
            rays_d,
            sigma_fn=sigma_fn,
            near_plane=near_plane,
            far_plane=far_plane,
            render_step_size=self.render_step_size,
            stratified=self.radiance_field.training,
            cone_angle=self.cone_angle,
            alpha_thre=self.alpha_thre
        )

        ray_indices, t_starts, t_ends, weights, _ = self.compute_alpha_weights(rays_o,
                                       rays_d,
                                       t_starts,
                                       t_ends,
                                       ray_indices)

        s_starts, s_ends = self.sample_intervals(
                            ray_indices,
                            t_starts,
                            t_ends,
                            weights,
                            num_samples,
                            batch_size=rays_o.shape[0])

        return s_starts, s_ends, weights, ray_indices, t_starts, t_ends


    def sample_intervals(self, ray_indices, t_starts, t_ends, weights, num_samples, batch_size):

        num_dim=3
        aabb = self.estimator.aabbs[-1]
        aabb_min, aabb_max = torch.split(aabb, num_dim, dim=-1)

        t_starts = torch.clamp((t_starts - aabb_min[-1]) / (aabb_max[-1] - aabb_min[-1]), min=0.0, max=1.0)
        t_ends = torch.clamp((t_ends - aabb_min[-1]) / (aabb_max[-1] - aabb_min[-1]), min=0.0, max=1.0)

        batch_rays = torch.arange(batch_size, device=t_starts.device)
        sample_rays, sample_counts = torch.unique(ray_indices, return_counts=True)
        sample_masks = torch.zeros_like(batch_rays, dtype=torch.bool, device=t_starts.device)
        sample_masks[sample_rays] = True

        rand = False
        single_jitter=False
        init_s_near = 0.
        init_s_far = 1.

        init_s_value = torch.linspace(0, 1.0, num_samples, device=t_starts.device)
        s_starts = init_s_value.repeat(batch_size, 1)
        s_ends = init_s_value.repeat(batch_size, 1)

        start_idx = 0
        assert len(sample_rays) == len(sample_counts)
        for mask, ray, count in zip(sample_masks, sample_rays, sample_counts):
            if mask:
                end_idx = start_idx + count
                s_start = t_starts[start_idx:end_idx]
                s_end = t_ends[start_idx:end_idx]
                weight = weights[start_idx:end_idx]
                start_idx = end_idx

                logits_resample = torch.where(
                    s_end[..., :] > s_start[..., :],
                    torch.log(weight),
                    torch.full_like(s_start[..., :], -torch.inf))

                logits_resample = logits_resample[..., :-1]
                s_start = stepfun.sample(
                    rand,
                    s_start,
                    logits_resample,
                    num_samples,
                    single_jitter)
                s_starts[ray, ...] = s_start

                s_end = stepfun.sample(
                    rand,
                    s_end,
                    logits_resample,
                    num_samples,
                    single_jitter)
                s_ends[ray, ...] = s_end

        return s_starts, s_ends


    def compute_alpha_weights(self,
                              rays_o,
                              rays_d,
                              t_starts,
                              t_ends,
                              ray_indices):
        """Compute rendering weights """

        num_rays, _ = rays_o.shape

        def rgb_sigma_fn(t_starts, t_ends, ray_indices):
            t_origins = rays_o[ray_indices]
            t_dirs = rays_d[ray_indices]
            positions = t_origins + t_dirs * (t_starts + t_ends)[:, None] / 2.0

            rgbs, sigmas = self.radiance_field(positions, t_dirs)
            return rgbs, sigmas.squeeze(-1)

        # get rgb and sigma from radiance field
        rgbs, sigmas = rgb_sigma_fn(t_starts, t_ends, ray_indices)

        weights, _, alphas = render_weight_from_density(
            t_starts,
            t_ends,
            sigmas,
            ray_indices=ray_indices,
            n_rays=num_rays,
        )

        if self.alpha_thre > 0:
            vis_mask = alphas >= self.alpha_thre
            ray_indices, rgbs, weights, t_starts, t_ends = (
                ray_indices[vis_mask],
                rgbs[vis_mask],
                weights[vis_mask],
                t_starts[vis_mask],
                t_ends[vis_mask],
            )

        return ray_indices, t_starts, t_ends, weights, alphas


    def acc_rendering(
        self,
        rays_o,
        rays_d,
        t_starts,
        t_ends,
        ray_indices,
        bg_rgbs: Optional[torch.Tensor] = None
    ):
        """Render the rays through the radience field defined by `rgb_sigma_fn`. """

        def rgb_sigma_fn(t_starts, t_ends, ray_indices):
            t_origins = rays_o[ray_indices]
            t_dirs = rays_d[ray_indices]
            positions = t_origins + t_dirs * (t_starts + t_ends)[:, None] / 2.0

            rgbs, sigmas = self.radiance_field(positions, t_dirs)
            return rgbs, sigmas.squeeze(-1)

        color, opacity, depth, extras = rendering(
            t_starts,
            t_ends,
            ray_indices,
            rays_o.shape[0],
            rgb_sigma_fn=rgb_sigma_fn,
            render_bkgd=bg_rgbs
        )

        return color, opacity, depth, extras



    def compute_data_loss(
            self,
            gt_rgb,
            rays_o,
            rays_d,
            t_starts,
            t_ends,
            ray_indices,
            train_step):

        rgb, _, _, _ = self.acc_rendering(
                            rays_o=rays_o,
                            rays_d=rays_d,
                            t_starts=t_starts,
                            t_ends=t_ends,
                            ray_indices=ray_indices)

        # compute loss
        loss = F.smooth_l1_loss(rgb, gt_rgb)
        self.optimizer.zero_grad()
        self.grad_scaler.scale(loss).backward()
        self.optimizer.step()

        print(f"OccEstimator train step:{train_step}")
        if train_step % 100 == 0:
            psnr = -10.0 * torch.log10(loss)
            print(f"OccEstimator step:{train_step}, psnr:{psnr}")


@torch.no_grad()
def render_image_with_occgrid(
    max_samples: int,
    # scene
    radiance_field: torch.nn.Module,
    estimator: OccGridEstimator,
    test_batch,
    # rendering options
    near_plane: float = 0.0,
    far_plane: float = 1e10,
    render_step_size: float = 1e-3,
    cone_angle: float = 0.0,
    alpha_thre: float = 0.0,
    early_stop_eps: float = 1e-4,
):
    """Render the pixels of an image."""

    height, width = test_batch['origins'].shape[:2]
    num_rays = height * width

    rays_o = test_batch['origins'].view(-1, 3)
    rays_d = test_batch['directions'].view(-1, 3)
    near_plane = test_batch['near'].view(-1)[0].item()
    far_plane = test_batch['far'].view(-1)[0].item()

    def rgb_sigma_fn(t_starts, t_ends, ray_indices):
        t_origins = rays_o[ray_indices]
        t_dirs = rays_d[ray_indices]
        positions = (
            t_origins + t_dirs * (t_starts[:, None] + t_ends[:, None]) / 2.0
        )

        rgbs, sigmas = radiance_field(positions, t_dirs)
        return rgbs, sigmas.squeeze(-1)

    device = rays_o.device
    opacity = torch.zeros(num_rays, 1, device=device)
    depth = torch.zeros(num_rays, 1, device=device)
    rgb = torch.zeros(num_rays, 3, device=device)

    ray_mask = torch.ones(num_rays, device=device).bool()

    # 1 for synthetic scenes, 4 for real scenes
    min_samples = 1 if cone_angle == 0 else 4

    iter_samples = total_samples = 0

    near_planes = torch.full_like(rays_o[..., 0], fill_value=near_plane)
    far_planes = torch.full_like(rays_o[..., 0], fill_value=far_plane)

    t_mins, t_maxs, hits = ray_aabb_intersect(rays_o, rays_d, estimator.aabbs)

    n_grids = estimator.binaries.size(0)

    if n_grids > 1:
        t_sorted, t_indices = torch.sort(torch.cat([t_mins, t_maxs], -1), -1)
    else:
        t_sorted = torch.cat([t_mins, t_maxs], -1)
        t_indices = torch.arange(
            0, n_grids * 2, device=t_mins.device, dtype=torch.int64
        ).expand(num_rays, n_grids * 2)

    opc_thre = 1 - early_stop_eps

    while iter_samples < max_samples:

        n_alive = ray_mask.sum().item()
        if n_alive == 0:
            break

        # the number of samples to add on each ray
        n_samples = max(min(num_rays // n_alive, 64), min_samples)
        iter_samples += n_samples

        # ray marching
        (intervals, samples, termination_planes) = traverse_grids(
            # rays
            rays_o,  # [n_rays, 3]
            rays_d,  # [n_rays, 3]
            # grids
            estimator.binaries,  # [m, resx, resy, resz]
            estimator.aabbs,  # [m, 6]
            # options
            near_planes,  # [n_rays]
            far_planes,  # [n_rays]
            render_step_size,
            cone_angle,
            n_samples,
            True,
            ray_mask,
            # pre-compute intersections
            t_sorted,  # [n_rays, m*2]
            t_indices,  # [n_rays, m*2]
            hits,  # [n_rays, m]
        )
        t_starts = intervals.vals[intervals.is_left]
        t_ends = intervals.vals[intervals.is_right]
        ray_indices = samples.ray_indices[samples.is_valid]
        packed_info = samples.packed_info

        # get rgb and sigma from radiance field
        rgbs, sigmas = rgb_sigma_fn(t_starts, t_ends, ray_indices)

        weights, _, alphas = render_weight_from_density(
            t_starts,
            t_ends,
            sigmas,
            ray_indices=ray_indices,
            n_rays=num_rays,
            prefix_trans=1 - opacity[ray_indices].squeeze(-1),
        )
        if alpha_thre > 0:
            vis_mask = alphas >= alpha_thre
            ray_indices, rgbs, weights, t_starts, t_ends = (
                ray_indices[vis_mask],
                rgbs[vis_mask],
                weights[vis_mask],
                t_starts[vis_mask],
                t_ends[vis_mask],
            )

        accumulate_along_rays_(
            weights,
            values=rgbs,
            ray_indices=ray_indices,
            outputs=rgb,
        )
        accumulate_along_rays_(
            weights,
            values=None,
            ray_indices=ray_indices,
            outputs=opacity,
        )
        accumulate_along_rays_(
            weights,
            values=(t_starts + t_ends)[..., None] / 2.0,
            ray_indices=ray_indices,
            outputs=depth,
        )
        # update near_planes using termination planes
        near_planes = termination_planes
        # update rays status
        ray_mask = torch.logical_and(
            # early stopping
            opacity.view(-1) <= opc_thre,
            # remove rays that have reached the far plane
            packed_info[:, 1] == n_samples,
        )
        total_samples += ray_indices.shape[0]

    depth = depth / opacity.clamp_min(torch.finfo(rgbs.dtype).eps)

    return (
        rgb.view((*test_batch['origins'].shape[:-1], -1)),
        opacity.view((*test_batch['origins'].shape[:-1], -1)),
        depth.view((*test_batch['origins'].shape[:-1], -1)),
        total_samples,
    )
