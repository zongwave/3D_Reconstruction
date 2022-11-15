import numpy as np
import matplotlib.pyplot as plt
import argparse
import pickle

def plt_loss_psnr(hash_log, pos_log, result, iteration):
    plt.close('all')

    if hash_log is not None:
        hash_data = open(hash_log, "rb")
        hash_results = pickle.load(hash_data)

        hash_losses = hash_results['losses']
        hash_times = hash_results['time']
        hash_psnr = hash_results['psnr']

    if pos_log is not None:
        pos_data = open(pos_log, "rb")
        pos_results = pickle.load(pos_data)

        pos_losses = pos_results['losses']
        pos_times = pos_results['time']
        pos_psnr = pos_results['psnr']
    '''
    print('POS PSNR: ', pos_psnr[:iteration])
    print('POS LOSSES: ', pos_losses[:iteration])

    print('HASH PSNR: ', hash_psnr[:iteration])
    print('HASH LOSSES: ', hash_losses[:iteration])

    print('POS TIMES: ', pos_times[:iteration])
    print('HASH TIMES: ', hash_times[:iteration])
    '''

    if result == 'psnr':
        fig = plt.plot(pos_times[:iteration], pos_psnr[:iteration])
        plt.plot(hash_times[:iteration], hash_psnr[:iteration])
    elif result == 'losses':
        fig = plt.plot(pos_times[:iteration], pos_losses[:iteration])
        plt.plot(hash_times[:iteration], hash_losses[:iteration])

    plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pkl_hash", type=str, default='/home/wzong/Workspace/nerf/intel-sandbox/3D_Reconstruction/nerf-pytorch/logs/blender_paper_chair_hashXYZ_lr0.01_decay10_fine512_log2T19_RAdam_TV1e-06_sparse1e-10/loss_vs_time.pkl', help="path to Hash log pickle file")
    parser.add_argument("--pkl_positional", type=str, default='/home/wzong/Workspace/nerf/intel-sandbox/3D_Reconstruction/nerf-pytorch/logs/blender_paper_chair_posXYZ_lr0.01_decay10/loss_vs_time.pkl', help="path to Positional log pickle file")

    parser.add_argument("--result", type=str, default='psnr', help="show result")
    parser.add_argument("--iteration", type=int, default=200, help="plot iteration number")

    args=parser.parse_args()

    plt_loss_psnr(args.pkl_hash, args.pkl_positional, args.result, args.iteration)
