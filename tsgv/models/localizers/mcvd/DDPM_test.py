from .losses.dsm import anneal_dsm_score_estimation
from .models.better.ncsnpp_more import UNetMore_DDPM
import argparse
import logging
import numpy as np
import os
import shutil
import sys
import torch
import yaml
from functools import partial
from torch.distributions.gamma import Gamma
from .models import ddpm_sampler

def dict2namespace(config):
    namespace = argparse.Namespace()
    for key, value in config.items():
        if isinstance(value, dict):
            new_value = dict2namespace(value)
        else:
            new_value = value
        setattr(namespace, key, new_value)
    return namespace

def parse_args_and_config():
    parser = argparse.ArgumentParser(description=globals()['__doc__'])

    parser.add_argument('--config', type=str, default=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'configs/smmnist_DDPM_big5.yml'), help='Path to the config file')
    parser.add_argument('--seed', type=int, default=1234, help='Random seed')
    parser.add_argument('--exp', type=str, default='exp', help='Path for saving running related data.')
    parser.add_argument('--comment', type=str, default='', help='A string for experiment comment')
    parser.add_argument('--verbose', type=str, default='info', help='Verbose level: info | debug | warning | critical')
    parser.add_argument('--resume_training', action='store_true', help='Whether to resume training')

    parser.add_argument('--test', action='store_true', help='Whether to test the model')

    parser.add_argument('--feats_dir', type=str, default=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'datasets'),
                            help='Path to directory containing InceptionV3 feats pt files')
    parser.add_argument('--stats_dir', type=str, default=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'datasets'),
                            help='Path to directory containing fid_stats npz files')
    parser.add_argument('--stats_download', action='store_true', help='Whether to download fid stats')

    parser.add_argument('--fast_fid', action='store_true', help='Whether to do fast fid test')
    parser.add_argument('--fid_batch_size', type=int, default=1000, help='Batch size in InceptionNetV3 for FID calc')
    parser.add_argument('--no_pr', action='store_true', help="No PR calc, only FID calc. Generally unnecessary.")
    parser.add_argument('--fid_num_samples', type=int, default=None, help='# of samples for FID, to override config.fast_fid.num_samples, when using sample/test/fast_fid')
    parser.add_argument('--pr_nn_k', type=int, default=None, help='# of nearest neighbours for Precision/Recall, to override config.fast_fid.pr_nn_k, when using sample/test/fast_fid')

    parser.add_argument('--sample', action='store_true', help='Whether to produce samples from the model')
    parser.add_argument('-i', '--image_folder', type=str, default='images', help="The folder name of samples")
    parser.add_argument('--final_only', type=eval, default=None, choices=[True, False], help='Whether to save ONLY final image or all sampling steps, when using sample/test/fast_fid')

    parser.add_argument('--end_ckpt', type=int, default=None, help='Model checkpoint # to load until, when using test/fast_fid')
    parser.add_argument('--freq', type=int, default=None, help='Model checkpoint freq to load, when using test/fast_fid')

    parser.add_argument('--no_ema', action='store_true', help="Don't use Exponential Moving Average")

    parser.add_argument('--ni', action='store_true', help="No interaction. Suitable for Slurm Job launcher")
    parser.add_argument('--interact', action='store_true', help='Whether to interact') # basically do nothing

    ### Above are options are from the original code, below are new options for videos

    parser.add_argument('--video_gen', action='store_true', help='Whether to produce video samples from the conditional model')
    parser.add_argument('-v', '--video_folder', type=str, default='videos', help="The folder name of video samples")

    parser.add_argument('--subsample', type=int, default=None, help='# of samples in path, to override config.sampling.subsample, when using sample/test/fast_fid')
    parser.add_argument('--ckpt', type=int, default=None, help='Model checkpoint # to load from, when using sample/video_gen/test/fast_fid')

    parser.add_argument('--config_mod', nargs='*', type=str, default=[], help='Overrid config options, e.g., model.ngf=64 model.spade=True training.batch_size=32')

    parser.add_argument('--start_at', type=int, default=0, help="For KTH, can start at Kth frame in test and ignore the rest")

    '''args = parser.parse_args()'''
    args, unknown = parser.parse_known_args()
    args.command = 'python ' + ' '.join(sys.argv)
    # args.log_path = os.path.join(args.exp, 'logs', args.doc)
    args.log_path = os.path.join(args.exp, 'logs')

    # parse config file
    with open(args.config, 'r') as f:
        config = yaml.load(f, Loader=yaml.FullLoader)

    # Override with config_mod
    for val in args.config_mod:
        val, config_val = val.split('=')
        config_type, config_name = val.split('.')
        try:
            totest = config[config_type][config_name][0]
        except:
            totest = config[config_type][config_name]

        if isinstance(totest, str):
            config[config_type][config_name] = config_val
        else:
            config[config_type][config_name] = eval(config_val)

    # Override
    if config['data']['dataset'].upper() == "IMAGENET":
        if config['data']['classes'] is None:
            config['data']['classes'] = []
        elif config['data']['classes'] == 'dogs':
            config['data']['classes'] = list(range(151, 269))
        assert isinstance(config['data']['classes'], list), "config['data']['classes'] must be a list!"
    config['sampling']['subsample'] = args.subsample or config['sampling'].get('subsample')
    config['fast_fid']['batch_size'] = args.fid_batch_size or config['fast_fid']['batch_size']
    config['fast_fid']['num_samples'] = args.fid_num_samples or config['fast_fid']['num_samples']
    config['fast_fid']['pr_nn_k'] = args.pr_nn_k or config['fast_fid'].get('pr_nn_k', 3)
    if args.no_ema:
        config['model']['ema'] = False

    if config['sampling'].get('fvd', False) and config['sampling'].get('num_frames_pred', 10) < 10:
        print(" <<<<<<<<<<<<<<<<<<<<<<<<<<<<<< WARNING: Cannot test FVD when sampling.num_frames_pred < 10 >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>")
        config['sampling']['fvd'] =  False
    #if config['sampling'].get('fvd', False) and config['data']['channels'] != 3:
    #    print(" <<<<<<<<<<<<<<<<<<<<<<<<<<<<<< WARNING: Cannot test FVD when image is greyscale >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>")
    #    config['sampling']['fvd'] =  False

    if config['model'].get('output_all_frames', False):
        noise_in_cond = True # if False, then wed predict the input-cond frames z, but the z is zero everywhere which is weird and seems irrelevant to predict. So we stick to the noise_in_cond case.

    assert not config['model'].get('cond_emb', False) or (config['model'].get('cond_emb', False) and config['data'].get('prob_mask_cond',0.0) > 0)

    if config['data'].get('prob_mask_sync', False):
        assert config['data'].get('prob_mask_cond', 0.0) > 0 and config['data'].get('prob_mask_cond', 0.0) == config['data'].get('prob_mask_future', 0.0)

    # if config['sampling'].get('preds_per_test', 1) > 1:
    #     assert config['sampling'].get('preds_per_test', 1) >= 5, f"preds_per_test can be either 1, or >=5. Got {config['sampling'].get('preds_per_test', 1)}"

    # # Override if interpolation
    # if config['data'].get('num_frames_future', 0) > 0:
    #     config['sampling']['num_frames_pred'] = config['data']['num_frames']

    new_config = dict2namespace(config)

    # tb_path = os.path.join(args.exp, 'tensorboard', args.doc)

    # add device
    device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
    logging.info("Using device: {}".format(device))
    new_config.device = device

    config_uncond = new_config

    # set random seed
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    torch.backends.cudnn.benchmark = True

    return args, new_config, config_uncond

if __name__ == "__main__":
    # Set the device to GPU if available, else CPU
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    args, config, config_uncond = parse_args_and_config()
    scorenet = UNetMore_DDPM(config).to(config.device)
    scorenet.train()

    # Initial samples
    init_samples_shape = (64, 64, 500)
    init_samples = torch.randn(init_samples_shape, device=config.device)

    # Create a random input tensor matching the expected input shape of the Mid_Xnet model
    # Example shape: batch size of 1, 4 time steps, 3 channels, 128x128 pixels
    long_memories = torch.randn(64, 64, 500).to(device)
    #long_memories_expanded = torch.unsqueeze(torch.unsqueeze(long_memories, -1), -1)

    short_memories = torch.randn(64, 8, 500).to(device)
    #short_memories_expanded = torch.unsqueeze(torch.unsqueeze(short_memories, -1), -1)
    future_memories = torch.randn(64, 64, 500).to(device)

    long_short_memories = torch.cat((short_memories, long_memories), dim=1)

    loss = anneal_dsm_score_estimation(scorenet, future_memories, labels=None, cond=long_short_memories, cond_mask=None,
                                       loss_type=getattr(config.training, 'loss_type', 'a'),
                                       gamma=getattr(config.model, 'gamma', False),
                                       L1=getattr(config.training, 'L1', False), hook=None,
                                       all_frames=getattr(config.model, 'output_all_frames', False))
    print(loss)
    print('loss compute finish!')

    sampler = partial(ddpm_sampler, config=config)
    test_scorenet = scorenet
    test_scorenet.eval()
    all_samples = sampler(init_samples, test_scorenet, cond=long_short_memories, cond_mask=None,
                          n_steps_each=config.sampling.n_steps_each,
                          step_lr=config.sampling.step_lr, just_beta=False,
                          final_only=True, denoise=config.sampling.denoise,
                          subsample_steps=getattr(config.sampling, 'subsample', None),
                          clip_before=getattr(config.sampling, 'clip_before', True),
                          verbose=False, log=False, gamma=getattr(config.model, 'gamma', False)).to('cpu')
    print(all_samples.shape)