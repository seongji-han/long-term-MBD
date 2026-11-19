import argparse
import copy
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import random
import tempfile
import time

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]


class MLP(nn.Module):
    def __init__(self, input_size, hidden_sizes, output_size, dropout_rate=0.1):
        super().__init__()
        layers = []
        previous = input_size
        for size in hidden_sizes:
            layers.extend([nn.Linear(previous, size), nn.ELU(), nn.BatchNorm1d(size), nn.Dropout(dropout_rate)])
            previous = size
        layers.append(nn.Linear(previous, output_size))
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)


class LSTM(nn.Module):
    def __init__(self, input_size, hidden_size, output_size, num_layers=2):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers=num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        states, _ = self.lstm(x)
        return self.fc(states[:, -1, :])


def write_json(path, record):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(record, indent=2) + '\n')
    temporary.replace(path)


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)


def windows(values, length=20):
    values = np.asarray(values)
    result = np.lib.stride_tricks.sliding_window_view(values, length, axis=0)[:-1].transpose(0, 2, 1).copy()
    if len(result):
        np.testing.assert_array_equal(result[0], values[:length])
        np.testing.assert_array_equal(result[-1], values[-length-1:-1])
    return result


def load_development(n, method, sequence_length=20):
    source = ROOT / 'data' / f'chain_N{n}.npz'
    with np.load(source, allow_pickle=False) as archive:
        train = np.asarray(archive['a_train'], dtype=np.float64)
        valid = np.asarray(archive['a_valid'], dtype=np.float64)
        t_train = np.asarray(archive['t_train'], dtype=np.float64)
        t_valid = np.asarray(archive['t_valid'], dtype=np.float64)
    if np.intersect1d(t_train, t_valid).size:
        raise ValueError('Training and validation timestamps overlap.')
    if t_train.max() > 5. + 1e-12 or t_valid.max() > 5. + 1e-12:
        raise ValueError('Development data exceeds the training interval.')
    mean = train.mean(axis=0)
    scale = train.std(axis=0)
    if np.any(scale <= 0):
        raise ValueError('Acceleration normalization has a zero scale.')
    train_norm, valid_norm = (train - mean) / scale, (valid - mean) / scale
    if method == 'MLP':
        x_train, x_valid = (t_train / 5.)[:, None], (t_valid / 5.)[:, None]
        y_train, y_valid = train_norm, valid_norm
        train_reference, valid_reference = train, valid
    else:
        x_train, x_valid = windows(train_norm, sequence_length), windows(valid_norm, sequence_length)
        y_train, y_valid = train_norm[sequence_length:], valid_norm[sequence_length:]
        train_reference, valid_reference = train[sequence_length:], valid[sequence_length:]
    values = dict(x_train=x_train, x_valid=x_valid, y_train=y_train, y_valid=y_valid)
    tensors = {key: torch.tensor(value, dtype=torch.float32) for key, value in values.items()}
    return {'tensors': tensors, 'mean': mean, 'scale': scale,
            'train_reference': train_reference, 'valid_reference': valid_reference,
            'source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
            'train_samples': len(train), 'validation_samples': len(valid),
            'train_time_range': [float(t_train[0]), float(t_train[-1])],
            'validation_time_range': [float(t_valid[0]), float(t_valid[-1])]}


def make_model(method, n, config):
    if method == 'MLP':
        return MLP(1, [config['width']] * config['depth'], n)
    return LSTM(n, config['width'], n, config['depth'])


def predict_tensor(model, inputs, chunk_size=512):
    model.eval()
    with torch.no_grad():
        return torch.cat([model(inputs[i:i+chunk_size]) for i in range(0, len(inputs), chunk_size)])


def physical_error(normalized_prediction, reference, mean, scale):
    prediction = normalized_prediction.detach().cpu().numpy().astype(np.float64) * scale + mean
    error = prediction - reference
    return float(np.linalg.norm(error) / np.linalg.norm(reference))


def trial_name(config, seed):
    return f"d{config['depth']}_w{config['width']}_lr{config['lr']:.0e}_s{seed}"


def train_trial(method, n, config, seed, data, directory, epochs=2000):
    directory.mkdir(parents=True, exist_ok=True)
    complete = directory / 'summary.json'
    if complete.exists():
        record = json.loads(complete.read_text())
        if record.get('status') == 'complete':
            if record['config'] != config or record['seed'] != seed or record['epochs_completed'] != epochs:
                raise ValueError(f'Completed trial settings differ: {directory}')
            return record
    seed_all(seed)
    model = make_model(method, n, config)
    tensors = data['tensors']
    optimizer = torch.optim.Adam(model.parameters(), lr=config['lr'])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=20)
    loss_function = nn.MSELoss()
    batch_size = len(tensors['x_train']) if method == 'MLP' else 32
    history = {'epoch': [], 'train_normalized_mse': [], 'valid_normalized_mse': [], 'valid_acceleration_nrmse': [], 'learning_rate': []}
    best_error, best_epoch, best_state = math.inf, None, None
    start = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.
        batch_count = 0
        for i in range(0, len(tensors['x_train']), batch_size):
            x = tensors['x_train'][i:i+batch_size]
            y = tensors['y_train'][i:i+batch_size]
            optimizer.zero_grad(set_to_none=True)
            loss = loss_function(model(x), y)
            if not torch.isfinite(loss):
                raise FloatingPointError(f'Nonfinite training loss: {directory}, epoch {epoch}')
            loss.backward()
            optimizer.step()
            total_loss += float(loss.detach())
            batch_count += 1
        validation_prediction = predict_tensor(model, tensors['x_valid'])
        valid_mse = float(loss_function(validation_prediction, tensors['y_valid']))
        valid_error = physical_error(validation_prediction, data['valid_reference'], data['mean'], data['scale'])
        if valid_error < best_error:
            best_error, best_epoch = valid_error, epoch
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        scheduler.step(valid_mse)
        history['epoch'].append(epoch)
        history['train_normalized_mse'].append(total_loss / batch_count)
        history['valid_normalized_mse'].append(valid_mse)
        history['valid_acceleration_nrmse'].append(valid_error)
        history['learning_rate'].append(optimizer.param_groups[0]['lr'])
        if epoch % 100 == 0 or epoch == epochs:
            torch.save({'model_state': best_state, 'config': config, 'method': method, 'n': n,
                        'seed': seed, 'best_epoch': best_epoch, 'normalization_mean': data['mean'],
                        'normalization_scale': data['scale']}, directory / 'checkpoint.pt')
            np.savez_compressed(directory / 'history.npz', **history)
            progress = {'method': method, 'n': n, 'config': config, 'seed': seed,
                        'epoch': epoch, 'max_epochs': epochs, 'best_validation_nrmse': best_error,
                        'elapsed_seconds': time.perf_counter() - start}
            write_json(directory / 'progress.json', progress)
            print(json.dumps(progress), flush=True)
    training_seconds = time.perf_counter() - start
    if best_state is None:
        raise RuntimeError('No finite validation checkpoint was obtained.')
    model.load_state_dict(best_state)
    train_prediction = predict_tensor(model, tensors['x_train'])
    train_error = physical_error(train_prediction, data['train_reference'], data['mean'], data['scale'])
    record = {'status': 'complete', 'method': method, 'n': n, 'config': config, 'seed': seed,
              'epochs_completed': epochs, 'best_epoch': best_epoch, 'parameter_count': sum(p.numel() for p in model.parameters()),
              'best_validation_nrmse': best_error, 'selected_checkpoint_training_nrmse': train_error,
              'training_seconds': training_seconds, 'normalization_mean': data['mean'].tolist(),
              'normalization_scale': data['scale'].tolist(), 'data_sha256': data['source_sha256'],
              'train_time_range': data['train_time_range'], 'validation_time_range': data['validation_time_range'],
              'training_loss': 'mean squared standardized acceleration error',
              'scheduler_metric': 'validation standardized acceleration MSE',
              'checkpoint_metric': 'validation physical joint acceleration NRMSE',
              'batch_size': batch_size, 'train_samples': data['train_samples'], 'validation_samples': data['validation_samples'],
              'prediction_protocol': 'direct_time_to_acceleration' if method == 'MLP' else '20_previous_observed_accelerations',
              'history_last_200_mean_training_loss': float(np.mean(history['train_normalized_mse'][-200:])),
              'history_last_200_mean_validation_nrmse': float(np.mean(history['valid_acceleration_nrmse'][-200:]))}
    write_json(complete, record)
    return record


def evaluate_selected(method, n, record, trial_directory, destination):
    destination.mkdir(parents=True, exist_ok=True)
    checkpoint = torch.load(trial_directory / 'checkpoint.pt', map_location='cpu', weights_only=False)
    model = make_model(method, n, record['config'])
    model.load_state_dict(checkpoint['model_state'])
    with np.load(ROOT / 'data' / f'chain_N{n}.npz', allow_pickle=False) as archive:
        times = np.array(archive['t_test'])
        reference_full = np.array(archive['a_test'])
    indices = np.arange(20, len(times))
    if method == 'MLP':
        inputs = (times[indices] / 5.)[:, None]
    else:
        normalized = (reference_full - data_mean(record)) / data_scale(record)
        inputs = windows(normalized, 20)
        sample = min(100, len(indices)-1)
        altered = normalized.copy()
        altered[indices[sample]:] += 100.
        np.testing.assert_array_equal(windows(normalized, 20)[:sample+1], windows(altered, 20)[:sample+1])
    tensor = torch.tensor(inputs, dtype=torch.float32)
    start = time.perf_counter()
    pred_norm = predict_tensor(model, tensor)
    inference_seconds = time.perf_counter() - start
    prediction = pred_norm.numpy().astype(np.float64) * data_scale(record) + data_mean(record)
    np.savez_compressed(destination / 'prediction.npz', time=times[indices], reference=reference_full[indices],
                        prediction=prediction, target_indices=indices,
                        observation_indices=indices-1 if method=='LSTM' else np.array([],dtype=int))
    metadata = dict(record)
    metadata.update(inference_seconds=inference_seconds, evaluated_samples=len(indices), test_interval=[float(times[indices[0]]),float(times[-1])],
                    extrapolation_criterion='t > 5.0', test_used_for_model_selection=False,
                    checkpoint_sha256=hashlib.sha256((trial_directory/'checkpoint.pt').read_bytes()).hexdigest())
    write_json(destination / 'metadata.json', metadata)


def data_mean(record):
    return np.asarray(record['normalization_mean'])


def data_scale(record):
    return np.asarray(record['normalization_scale'])


def run_study(method, n, protocol):
    grid = protocol['grids'][method]
    directory = ROOT / 'results' / method / f'N{n}'
    directory.mkdir(parents=True, exist_ok=True)
    data = load_development(n, method)
    records = []
    for depth, width, lr in itertools.product(grid['depths'], grid['widths'], grid['learning_rates']):
        config = {'depth': depth, 'width': width, 'lr': lr}
        trial_directory = directory / 'trials' / trial_name(config, 42)
        record = train_trial(method, n, config, 42, data, trial_directory, grid['epochs'])
        records.append(record)
    best = min(record['best_validation_nrmse'] for record in records)
    eligible = [record for record in records if record['best_validation_nrmse'] <= best * 1.01]
    selected = min(eligible, key=lambda record: (record['parameter_count'], record['best_validation_nrmse']))
    selection = {'method': method, 'n': n, 'grid': grid, 'grid_seed': 42,
                 'selection_rule': protocol['selection'], 'minimum_validation_nrmse': best,
                 'selected': selected, 'trials': records,
                 'selection_completed_before_test_evaluation': True}
    write_json(directory / 'selection.json', selection)
    repeat_records = [selected]
    for seed in protocol['seeds']['selected_repeats']:
        trial_directory = directory / 'trials' / trial_name(selected['config'], seed)
        repeat_records.append(train_trial(method, n, selected['config'], seed, data, trial_directory, grid['epochs']))
    write_json(directory / 'selected_training_completed.json', {'seeds':[r['seed'] for r in repeat_records], 'all_training_completed_before_test_evaluation': True})
    for record in repeat_records:
        evaluate_selected(method, n, record, directory/'trials'/trial_name(record['config'],record['seed']), directory/f"seed_{record['seed']}")
    print(json.dumps({'status':'case_complete','method':method,'n':n,'trials':len(records),'selected_seeds':len(repeat_records)}),flush=True)


def main(argv=None):
    parser=argparse.ArgumentParser()
    parser.add_argument('--methods',nargs='+',choices=['MLP','LSTM'],default=['MLP','LSTM'])
    parser.add_argument('--dofs',nargs='+',type=int,choices=[2,4,8],default=[2,4,8])
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--threads',type=int,choices=[1,2],default=2)
    args=parser.parse_args(argv)
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    protocol=json.loads((ROOT/'protocol.json').read_text())
    amendment_path=ROOT/'amendments/001_mlp_width_validation_extension.json'
    if amendment_path.exists():
        amendment=json.loads(amendment_path.read_text())
        protocol['grids']['MLP']['widths']=sorted(set(protocol['grids']['MLP']['widths']+amendment['additional_widths']))
    if args.smoke:
        output=Path(tempfile.mkdtemp(prefix='msd_mlp_lstm_timing_'))
        for method in args.methods:
            n=args.dofs[-1]
            data=load_development(n,method)
            config={'depth':4,'width':64,'lr':.001}
            result=train_trial(method,n,config,42,data,output/method,10)
            print(json.dumps({'smoke':method,'directory':str(output),'seconds_per_epoch':result['training_seconds']/10}),flush=True)
        return
    for method in args.methods:
        for n in args.dofs:
            run_study(method,n,protocol)


if __name__=='__main__':
    main()
