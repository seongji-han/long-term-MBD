import os
import random
import sys
import numpy as np
import torch

from config import set_config
from data_loader import DataLoader_custom
from methods import get_trainer


def set_random_fixed(seed = 42):
    torch.manual_seed(seed)               # PyTorch CPU
    torch.cuda.manual_seed(seed)          # PyTorch GPU
    torch.cuda.manual_seed_all(seed)      # Multi-GPU
    np.random.seed(seed)                  # NumPy
    random.seed(seed)                     # Python random
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
    return 


def get_paths(config, makedirs=True, folders=['data', 'fig', 'model', 'pred']):
    paths = {}
    example = config['example']
    
    paths['data_creation'] = './data/data_creation/'
    for k in folders:
        paths[k] = './%s/%s/' % (k, example)
        if 'single_pendulum' in example:
            A = ('damped%.1f' % config['damping_coef']) if config['damping_coef'] > 0. else "undamped"
            paths[k] += '%s_%s/' % (A, config['noise_level'])

        if 'double_pendulum' in example:
            paths[k] += '%s/%s/' % (config['chaotic_existence'], config['noise_level'])

        if 'VT' in example: 
            paths[k] += '%s/' % config['noise_level']

    if makedirs: 
        for k in list(paths.keys()):
            if not os.path.exists(paths[k]): os.makedirs(paths[k])
    return paths



sys.dont_write_bytecode = True

Example = {
    0: 'single_pendulum_clean',
    1: 'single_pendulum_noise10%',
    2: 'single_pendulum_noise20%',
    3: 'single_pendulum_noise30%',
    4: 'single_pendulum_noise40%',
    5: 'double_pendulum_clean_weak',
    6: 'double_pendulum_clean_moderate',
    7: 'double_pendulum_clean_strong',
    8: 'VT_clean',
}[0]

Method = {
    0: 'MLP',
    1: 'LSTM',
    2: 'PINN',
    3: 'SINDy',
    4: 'NeuralODE',
}[0]


config = set_config(Example, Method)
set_random_fixed(seed=config.get('seed', 42))
paths = get_paths(config)


data_loader = DataLoader_custom(paths['data'])
datasets = data_loader.load_data(paths, config)

Input, Output, Time = data_loader.preprocess_data(
    datasets,
    config,
)

Trainer = get_trainer(Method, config['example'])

train_losses, valid_losses, model = Trainer(
    Input,
    Output,
    Time,
    config,
    paths,
)






