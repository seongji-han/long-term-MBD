import argparse
import os
import random
from pathlib import Path

import numpy as np
import torch

from config import set_config
from data_loader import DataLoader_custom
from methods import get_trainer

ROOT = Path(__file__).resolve().parent
EXAMPLES = (
    'single_pendulum_clean',
    'single_pendulum_noise10%',
    'single_pendulum_noise20%',
    'single_pendulum_noise30%',
    'single_pendulum_noise40%',
    'double_pendulum_clean_weak',
    'double_pendulum_clean_moderate',
    'double_pendulum_clean_strong',
    'VT_clean',
)
METHODS = ('MLP', 'LSTM', 'PINN', 'SINDy', 'NeuralODE')


def set_random_fixed(seed=42):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)


def get_paths(config, makedirs=True, folders=('data', 'fig', 'model', 'pred'), output_root=None):
    example = config['example']
    relative = Path(example)
    if example == 'single_pendulum':
        damping = f"damped{config['damping_coef']:.1f}" if config['damping_coef'] > 0 else 'undamped'
        relative /= f"{damping}_{config['noise_level']}"
    elif example == 'double_pendulum':
        relative /= Path(config['chaotic_existence']) / config['noise_level']
    elif example == 'VT':
        relative /= config['noise_level']
    output_root = Path(output_root).resolve() if output_root else ROOT / 'results'
    paths = {'data_creation': str(ROOT / 'data' / 'data_creation') + os.sep}
    for folder in folders:
        base = ROOT if folder == 'data' else output_root
        path = base / folder / relative
        if makedirs and folder != 'data':
            path.mkdir(parents=True, exist_ok=True)
        paths[folder] = str(path) + os.sep
    return paths


def check_data():
    for example in EXAMPLES:
        config = set_config(example, 'MLP')
        paths = get_paths(config, makedirs=False)
        data = DataLoader_custom(paths['data']).load_data(paths, config)
        shapes = {split: list(value.shape) for split, value in data['dynamics'].items()}
        print(example, shapes)


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--task', default='check', choices=(
        'check', 'train', 'figures', 'metrics', 'learning-history', 'timings',
        'lstm-autonomous', 'sindy-autonomous', 'sindy-refit', 'lyapunov',
    ))
    parser.add_argument('--example', choices=EXAMPLES, default=EXAMPLES[0])
    parser.add_argument('--method', choices=METHODS, default=METHODS[0])
    parser.add_argument('--output', type=Path)
    parser.add_argument('--epochs', type=int)
    parser.add_argument('--sindy-coefficients', type=Path)
    args, extra = parser.parse_known_args(argv)

    experiments = {
        'lstm-autonomous': 'experiments.lstm_autonomous',
        'sindy-autonomous': 'experiments.sindy_autonomous',
        'sindy-refit': 'experiments.sindy_refit',
        'lyapunov': 'experiments.lyapunov',
    }
    if args.task in experiments:
        import importlib
        if args.output is not None:
            extra += ['--output', str(args.output)]
        return importlib.import_module(experiments[args.task]).main(extra)
    if extra:
        parser.error('unrecognized arguments: ' + ' '.join(extra))
    if args.task == 'check':
        return check_data()
    if args.task in {'figures', 'metrics', 'learning-history', 'timings'}:
        import importlib
        module = importlib.import_module('evaluation.' + args.task.replace('-', '_'))
        return module.main(output_dir=args.output)

    config = set_config(args.example, args.method)
    if args.epochs is not None:
        if args.epochs < 1:
            parser.error('--epochs must be positive')
        for key in ('num_epochs', 'n_iterations', 'num_epochs_adam'):
            if key in config:
                config[key] = args.epochs
    if args.sindy_coefficients is not None:
        if args.method != 'SINDy':
            parser.error('--sindy-coefficients requires --method SINDy')
        config['sindy_coefficients'] = str(args.sindy_coefficients.resolve())
    config['evaluation_start_index'] = 20
    set_random_fixed(config.get('seed', 42))
    paths = get_paths(config, output_root=args.output)
    loader = DataLoader_custom(paths['data'])
    datasets = loader.load_data(paths, config)
    inputs, outputs, times = loader.preprocess_data(datasets, config)
    trainer = get_trainer(args.method, config['example'])
    return trainer(inputs, outputs, times, config, paths)


if __name__ == '__main__':
    main()
