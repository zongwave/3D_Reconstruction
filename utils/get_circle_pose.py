import json
import math
import numpy as np
from pprint import pprint
import enum
import argparse
import types
import jax
import jax.numpy as jnp
from typing import List, Mapping, Optional, Text, Tuple, Union

def focus_point_fn(poses: np.ndarray) -> np.ndarray:
  """Calculate nearest point to all focal axes in poses."""
  print(type(poses))
  directions, origins = poses[:, :3, 2:3], poses[:, :3, 3:4]
  m = np.eye(3) - directions * np.transpose(directions, [0, 2, 1])
  mt_m = np.transpose(m, [0, 2, 1]) @ m
  focus_pt = np.linalg.inv(mt_m.mean(0)) @ (mt_m @ origins).mean(0)[:, 0]
  return focus_pt

def pad_poses(p: np.ndarray) -> np.ndarray:
  """Pad [..., 3, 4] pose matrices with a homogeneous bottom row [0,0,0,1]."""
  bottom = np.broadcast_to([0, 0, 0, 1.], p[..., :1, :4].shape)
  return np.concatenate([p[..., :3, :4], bottom], axis=-2)

def unpad_poses(p: np.ndarray) -> np.ndarray:
  """Remove the homogeneous bottom row from [..., 4, 4] pose matrices."""
  return p[..., :3, :4]

def transform_poses_pca(poses: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
  """Transforms poses so principal components lie on XYZ axes.

  Args:
    poses: a (N, 3, 4) array containing the cameras' camera to world transforms.

  Returns:
    A tuple (poses, transform), with the transformed poses and the applied
    camera_to_world transforms.
  """
  t = poses[:, :3, 3]
  t_mean = t.mean(axis=0)
  t = t - t_mean

  eigval, eigvec = np.linalg.eig(t.T @ t)
  # Sort eigenvectors in order of largest to smallest eigenvalue.
  inds = np.argsort(eigval)[::-1]
  eigvec = eigvec[:, inds]
  rot = eigvec.T
  if np.linalg.det(rot) < 0:
    rot = np.diag(np.array([1, 1, -1])) @ rot

  transform = np.concatenate([rot, rot @ -t_mean[:, None]], -1)
  poses_recentered = unpad_poses(transform @ pad_poses(poses))
  transform = np.concatenate([transform, np.eye(4)[3:]], axis=0)

  # Flip coordinate system if z component of y-axis is negative
  if poses_recentered.mean(axis=0)[2, 1] < 0:
    poses_recentered = np.diag(np.array([1, -1, -1])) @ poses_recentered
    transform = np.diag(np.array([1, -1, -1, 1])) @ transform

  # Just make sure it's it in the [-1, 1]^3 cube
  scale_factor = 1. / np.max(np.abs(poses_recentered[:, :3, 3]))
  poses_recentered[:, :3, 3] *= scale_factor
  transform = np.diag(np.array([scale_factor] * 3 + [1])) @ transform

  return poses_recentered, transform


def interp(*args):
  """A gather-based (GPU-friendly) vectorized replacement for jnp.interp()."""
  args_flat = [x.reshape([-1, x.shape[-1]]) for x in args]
  ret = jax.vmap(jnp.interp)(*args_flat).reshape(args[0].shape)
  return ret

def sorted_interp(x, xp, fp):
  """A TPU-friendly version of interp(), where xp and fp must be sorted."""

  # Identify the location in `xp` that corresponds to each `x`.
  # The final `True` index in `mask` is the start of the matching interval.
  mask = x[..., None, :] >= xp[..., :, None]

  def find_interval(x):
    # Grab the value where `mask` switches from True to False, and vice versa.
    # This approach takes advantage of the fact that `x` is sorted.
    x0 = jnp.max(jnp.where(mask, x[..., None], x[..., :1, None]), -2)
    x1 = jnp.min(jnp.where(~mask, x[..., None], x[..., -1:, None]), -2)
    return x0, x1

  fp0, fp1 = find_interval(fp)
  xp0, xp1 = find_interval(xp)

  offset = jnp.clip(jnp.nan_to_num((x - xp0) / (xp1 - xp0), 0), 0, 1)
  ret = fp0 + offset * (fp1 - fp0)
  return ret

def integrate_weights(w):
  """Compute the cumulative sum of w, assuming all weight vectors sum to 1.

  The output's size on the last dimension is one greater than that of the input,
  because we're computing the integral corresponding to the endpoints of a step
  function, not the integral of the interior/bin values.

  Args:
    w: Tensor, which will be integrated along the last axis. This is assumed to
      sum to 1 along the last axis, and this function will (silently) break if
      that is not the case.

  Returns:
    cw0: Tensor, the integral of w, where cw0[..., 0] = 0 and cw0[..., -1] = 1
  """
  cw = jnp.minimum(1, jnp.cumsum(w[..., :-1], axis=-1))
  shape = cw.shape[:-1] + (1,)
  # Ensure that the CDF starts with exactly 0 and ends with exactly 1.
  cw0 = jnp.concatenate([jnp.zeros(shape), cw, jnp.ones(shape)], axis=-1)
  return cw0

def invert_cdf(u, t, w_logits, use_gpu_resampling=False):
  """Invert the CDF defined by (t, w) at the points specified by u in [0, 1)."""
  # Compute the PDF and CDF for each weight vector.
  w = jax.nn.softmax(w_logits, axis=-1)
  cw = integrate_weights(w)
  # Interpolate into the inverse CDF.
  interp_fn = interp if use_gpu_resampling else sorted_interp
  t_new = interp_fn(u, cw, t)
  return t_new

def sample(rng,
           t,
           w_logits,
           num_samples,
           single_jitter=False,
           deterministic_center=False,
           use_gpu_resampling=False):
  """Piecewise-Constant PDF sampling from a step function.

  Args:
    rng: random number generator (or None for `linspace` sampling).
    t: [..., num_bins + 1], bin endpoint coordinates (must be sorted)
    w_logits: [..., num_bins], logits corresponding to bin weights
    num_samples: int, the number of samples.
    single_jitter: bool, if True, jitter every sample along each ray by the same
      amount in the inverse CDF. Otherwise, jitter each sample independently.
    deterministic_center: bool, if False, when `rng` is None return samples that
      linspace the entire PDF. If True, skip the front and back of the linspace
      so that the centers of each PDF interval are returned.
    use_gpu_resampling: bool, If True this resamples the rays based on a
      "gather" instruction, which is fast on GPUs but slow on TPUs. If False,
      this resamples the rays based on brute-force searches, which is fast on
      TPUs, but slow on GPUs.

  Returns:
    t_samples: jnp.ndarray(float32), [batch_size, num_samples].
  """
  eps = jnp.finfo(jnp.float32).eps

  # Draw uniform samples.
  if rng is None:
    # Match the behavior of jax.random.uniform() by spanning [0, 1-eps].
    if deterministic_center:
      pad = 1 / (2 * num_samples)
      u = jnp.linspace(pad, 1. - pad - eps, num_samples)
    else:
      u = jnp.linspace(0, 1. - eps, num_samples)
    u = jnp.broadcast_to(u, t.shape[:-1] + (num_samples,))
  else:
    # `u` is in [0, 1) --- it can be zero, but it can never be 1.
    u_max = eps + (1 - eps) / num_samples
    max_jitter = (1 - u_max) / (num_samples - 1) - eps
    d = 1 if single_jitter else num_samples
    u = (
        jnp.linspace(0, 1 - u_max, num_samples) +
        jax.random.uniform(rng, t.shape[:-1] + (d,), maxval=max_jitter))

  return invert_cdf(u, t, w_logits, use_gpu_resampling=use_gpu_resampling)

def normalize(x: np.ndarray) -> np.ndarray:
  """Normalization helper function."""
  return x / np.linalg.norm(x)

def viewmatrix(lookdir: np.ndarray, up: np.ndarray,
               position: np.ndarray) -> np.ndarray:
  """Construct lookat view matrix."""
  vec2 = normalize(lookdir)
  vec0 = normalize(np.cross(up, vec2))
  vec1 = normalize(np.cross(vec2, vec0))
  m = np.stack([vec0, vec1, vec2, position], axis=1)
  return m

def generate_ellipse_path(poses: np.ndarray,
                          n_frames: int = 120,
                          const_speed: bool = True,
                          z_height: float = 0.75,
                          z_variation: float = 0.,
                          z_phase: float = 0.) -> np.ndarray:
  """Generate an elliptical render path based on the given poses."""
  # Calculate the focal point for the path (cameras point toward this).
  """with open('center.json') as ijson:
      f = json.load(ijson)
  frames = f["frames"]
  poses = []
  for frame in frames:
      pose = frame["transform_matrix"]
      poses.append(pose)
  poses = np.array(poses)
  print('############')"""
  print('center pose from:',poses.shape, type(poses))
  center = focus_point_fn(poses)
  print(center)
  # Path height sits at z=0 (in middle of zero-mean capture pattern).
  offset = np.array([center[0], center[1], 0])

  # Calculate scaling for ellipse axes based on input camera positions.
  sc = np.percentile(np.abs(poses[:, :3, 3] - offset), 90, axis=0)
  # Use ellipse that is symmetric about the focal point in xy.
  low = -sc + offset
  high = sc + offset
  # Optional height variation need not be symmetric
  pprint(poses[:,:3,3])
  z_low = np.percentile((poses[:, :3, 3]), 10, axis=0)
  z_low = z_low-z_low
  z_high = np.percentile((poses[:, :3, 3]), 90, axis=0)-z_low
  print('===',z_low,z_high,'===')
  def get_positions(theta):
    # Interpolate between bounds with trig functions to get ellipse in x-y.
    # Optionally also interpolate in z to change camera height along path.
    # print((low[0] + (high - low)[0] * (np.cos(theta) * .5 + .5)).shape)
    # print((len(theta)*np.array([1.0])).shape)
    return np.stack([
        low[0] + (high - low)[0] * (np.cos(theta) * .5 + .5),
        low[1] + (high - low)[1] * (np.sin(theta) * .5 + .5),
        np.array(len(theta)*[z_height])
        # z_variation * (z_low[2] + (z_high - z_low)[2] *
        #                (np.cos(theta + 2 * np.pi * z_phase) * .5 + .5)),
    ], -1)

  theta = np.linspace(0, 2. * np.pi, n_frames + 1, endpoint=True)
  positions = get_positions(theta)
  pprint(positions)
  if const_speed:
    # Resample theta angles so that the velocity is closer to constant.
    lengths = np.linalg.norm(positions[1:] - positions[:-1], axis=-1)
    theta = sample(None, theta, np.log(lengths), n_frames + 1)
    positions = get_positions(theta)

  # Throw away duplicated last position.
  positions = positions[:-1]

  # Set path's up vector to axis closest to average of input pose up vectors.
  avg_up = poses[:, :3, 1].mean(0)
  print('avg up:',avg_up)
  avg_up = avg_up / np.linalg.norm(avg_up)
  ind_up = np.argmax(np.abs(avg_up))
  up = np.eye(3)[ind_up] * np.sign(avg_up[ind_up])
  print(up)

  return np.stack([viewmatrix(p - center, up, p) for p in positions])

def solve_jsonfile(jsonfile,outpath,refer_image_path,loop=1,height_list=[1.0],n_frames=120,pca=False):
    """
    指定z_height改变高度
    """
    assert len(height_list)==loop
    with open(jsonfile) as ijson:
        f = json.load(ijson)
    frames = f["frames"]
    poses = []
    for frame in frames:
        pose = frame["transform_matrix"]
        poses.append(pose)
    poses = np.array(poses)
    print(poses.shape, type(poses))
    if pca:
        print('use pca:', jsonfile, outpath)
        poses, _ = transform_poses_pca(poses)

    print(poses.shape, type(poses))
    loop_list=[]
    for i in range(loop):
        loop_list.append(generate_ellipse_path(poses, n_frames=n_frames, z_height=height_list[i],))
    render_poses = np.concatenate(loop_list, axis=0)
    print(render_poses.shape, type(render_poses))
    new_frames = []
    for render_pose in render_poses:
        render_pose = np.concatenate([render_pose, np.array([[0.0, 0.0, 0.0, 1.0]])], axis=0)
        # print(render_pose.shape)
        new_frames.append({
            'file_path': refer_image_path,
            'transform_matrix': render_pose.tolist()
        })
    out = f
    out["frames"] = new_frames
    print(f"writing {outpath}...")
    pprint(new_frames[0]["transform_matrix"])
    with open(outpath, 'w') as outfile:
        json.dump(out, outfile, indent=2)

def solve_instantNGP(jsonfile_nokeep,outpath,scene_image_path,loop=3,height_list=[1.2,1.0,0.8],n_frames=120):
    # jsonfile: don't use keep_colmap_coords
    solve_jsonfile(jsonfile_nokeep,outpath,refer_image_path=scene_image_path,
                   loop=loop,height_list=height_list,n_frames=n_frames,pca=False)

def solve_mipnerf360(jsonfile_keep,outpath,scene_image_path,loop=3,height_list=[0.4,0.2,0.0],n_frames=120):
    # jsonfile：--keep_colmap_coords
    solve_jsonfile(jsonfile_keep,outpath,refer_image_path=scene_image_path,
                   loop=loop,height_list=height_list,n_frames=n_frames,pca=True)



if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_json", required=True, help="path to transforms_train.json")
    parser.add_argument("--render_json", required=True, help="path and filename for output file")
    parser.add_argument("--model", default="", const="instant-ngp", nargs="?", choices=["instant-ngp", "mipnerf360"])
    parser.add_argument("--filepath",required=True, help="just for filling the file_path which is required by transforms file for evaluation. It won't be use by custom.")
    parser.add_argument("--frames", type=int, default=120, help="frame num of a loop")
    args=parser.parse_args()
    if args.model == 'instant-ngp':
        # './images/IMG_20221026_001915.jpg'
        solve_instantNGP(args.train_json, args.render_json, args.filepath,loop=3,height_list=[1.6,1.4,1.2],n_frames=args.frames)
    else:
        assert  ars.model == "mipnerf360"
        solve_mipnerf360(args.train_json, args.render_json, args.filepath,loop=3,height_list=[1.6,1.4,1.2],n_frames=args.frames)

    # poses = np.load('poses.npy')

