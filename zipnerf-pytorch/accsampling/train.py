import os
import sys
import time
import gin
import torch
import imageio

import tqdm
from tqdm.contrib.logging import logging_redirect_tqdm
import numpy as np

from absl import app
import torch.nn.functional as F

cur_path = os.path.dirname(os.path.abspath(__file__))
parent_path = os.path.dirname(cur_path)
sys.path.append(parent_path)
sys.path.insert(0, '../internal/pycolmap')
sys.path.insert(0, '../internal/pycolmap/pycolmap')

from internal import configs
from internal import datasets
from internal import utils
from internal import coord

import occ_estimator
from occ_estimator import render_image_with_occgrid


configs.define_common_flags()

def construct_ray_warps(t_near, t_far):
    """Construct a bijection between metric distances and normalized distances.

    See the text around Equation 11 in https://arxiv.org/abs/2111.12077 for a
    detailed explanation.

    Args:
      t_near: a tensor of near-plane distances.
      t_far: a tensor of far-plane distances.

    Returns:
      t_to_s: a function that maps distances to normalized distances in [0, 1].
      s_to_t: the inverse of t_to_s.
    """
    s_near, s_far = 1 / t_near, 1 / t_far
    t_to_s = lambda t: (1 / t - s_near) / (s_far - s_near)
    s_to_t = lambda s: 1 / (s * s_far + (1 - s) * s_near)
    return t_to_s, s_to_t


def main(unused_argv):
    config = configs.load_config()

    config.exp_path = os.path.join("exp", config.exp_name)
    utils.makedirs(config.exp_path)
    with utils.open_file(os.path.join(config.exp_path, 'config.gin'), 'w') as f:
        f.write(gin.config_str())

    estimator = occ_estimator.OccEstimator()
    optimizer = torch.optim.Adam(estimator.radiance_field.parameters(), lr=1e-2, eps=1e-15, weight_decay=1e-6)
    grad_scaler = torch.cuda.amp.GradScaler(2**10)
    sys.excepthook = utils.handle_exception

    config.world_size = 1
    config.global_rank = 0

    # load dataset
    dataset = datasets.load_dataset('train', config.data_dir, config)
    test_dataset = datasets.load_dataset('test', config.data_dir, config)

    dataloader = torch.utils.data.DataLoader(np.arange(len(dataset)),
                                                num_workers=8,
                                                shuffle=True,
                                                batch_size=1,
                                                collate_fn=dataset.collate_fn,
                                                persistent_workers=True)

    test_dataloader = torch.utils.data.DataLoader(np.arange(len(test_dataset)),
                                                    num_workers=4,
                                                    shuffle=False,
                                                    batch_size=1,
                                                    persistent_workers=True,
                                                    collate_fn=test_dataset.collate_fn)

    dataiter = iter(dataloader)
    test_dataiter = iter(test_dataloader)

    ray_sample_list = []

    init_step = 0
    psnr = 0.
    loss = 0.
    num_steps = config.max_steps

    print("Begin training...")

    with logging_redirect_tqdm():
        tbar = tqdm.tqdm(range(init_step + 1, num_steps + 1),
                    desc='Training', initial=init_step, total=num_steps)
        tic = time.time()

        estimator.radiance_field.train()
        estimator.estimator.train()

        for train_step in tbar:
            try:
                batch = next(dataiter)
            except StopIteration:
                dataiter = iter(dataloader)
                batch = next(dataiter)

            rays_o = batch['origins'].view(-1, 3).to("cuda:0")
            rays_d = batch['directions'].view(-1, 3).to("cuda:0")
            near_plane = batch['near'].view(-1)[0].item()
            far_plane = batch['far'].view(-1)[0].item()

            pixels = batch['rgb'].view(-1, 3).to("cuda:0")

            #_, s_to_t = construct_ray_warps(batch['near'].to("cuda:0"), batch['far'].to("cuda:0"))


            num_samples = 32

            estimator.update_esitmator(train_step-1)
            s_starts, s_ends, weights, t_starts, t_ends, ray_indices = estimator.acc_sampling(rays_o=rays_o,
                                             rays_d=rays_d,
                                             near_plane=near_plane,
                                             far_plane=far_plane,
                                             num_samples=num_samples)

            valide_ray_counts = s_starts.shape[0]
            near = batch['near'][:valide_ray_counts, ...].to("cuda:0")
            far = batch['far'][:valide_ray_counts, ...].to("cuda:0")

            _, s_to_t = coord.construct_ray_warps(None, near, far, -1.5)
            tdist = s_to_t(s_ends) - s_to_t(s_starts)

            #print(f"rays_o:{rays_o.shape}")
            #print(f"acc_sampling: s_starts shape:{s_starts.shape}, {s_starts}")

            unique_values = torch.unique(ray_indices)
            value_counts = torch.bincount(ray_indices)
            ray_sample_dict = {value.item(): count.item() for value, count in zip(unique_values, value_counts)}

            print(f"ray_sample_dict: value_counts:{value_counts}, sum:{torch.sum(value_counts)}")
            print(f"s_starts:{s_starts.shape}, tdist:{tdist.shape}")


            rgb, _, _, _ = estimator.acc_rendering(
                                       rays_o=rays_o,
                                       rays_d=rays_d,
                                       t_starts=t_starts,
                                       t_ends=t_ends,
                                       ray_indices=ray_indices)

            # compute loss
            loss = F.smooth_l1_loss(rgb, pixels)
            optimizer.zero_grad()
            grad_scaler.scale(loss).backward()
            optimizer.step()

            if train_step == init_step + 1 or train_step % config.print_every == 0:
                elapsed_time = time.time() - tic

                ray_sample_list.append(ray_sample_dict)

                loss = F.mse_loss(rgb, pixels)
                psnr = -10.0 * torch.log10(loss)
                print(f'elapsed_time={elapsed_time:.2f}s, ' +
                            f'train_step={train_step}/' + f'{config.max_steps:d}, ' +
                            f'loss={loss:0.5f}, ' + f'psnr={psnr:.3f}')

            # Test-set evaluation.
            if train_step > 0 and train_step % num_steps == 0:
                print('Finish training.')
                torch.save(ray_sample_list, f'{config.exp_path}' + '/ray_sample_' + f'{config.max_steps:d}' + '_' + f'{config.print_every:d}' + '_counts.pt')


    estimator.radiance_field.eval()
    estimator.estimator.eval()

    with torch.no_grad():
        print("Begin evaluating...")

        for i in tqdm.tqdm(range(len(test_dataiter))):
            eval_start_time = time.time()
            try:
                test_batch = next(test_dataiter)
            except StopIteration:
                test_dataiter = iter(test_dataloader)
                test_batch = next(test_dataiter)

            pixels = test_batch['rgb'].to("cuda:0")

            # rendering
            rgb, _, _, _ = render_image_with_occgrid(
                1024,
                estimator.radiance_field,
                estimator.estimator,
                test_batch,
                near_plane=near_plane,
                far_plane=far_plane)

            eval_time = time.time() - eval_start_time
            mse = F.mse_loss(rgb, pixels)
            psnr = -10.0 * torch.log10(mse)
            print(f"evaluation: time={eval_time}, psnr={psnr}")

            filename = os.path.join(config.exp_path, 'eval_{:03d}.png'.format(i))
            imageio.imwrite(filename, (rgb.cpu().numpy() * 255).astype(np.uint8))


if __name__ == '__main__':
    with gin.config_scope('train'):
        app.run(main)
