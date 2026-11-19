import argparse
import hashlib
import itertools
import json
import os
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
VALIDATION_PERIOD = 200


def save_json(path, record):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(record, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)


class ODEFunc(nn.Module):
    def __init__(self, dimension, depth, width):
        super().__init__()
        layers = [nn.Linear(dimension, width), nn.Tanh()]
        for _ in range(depth - 1):
            layers.extend([nn.Linear(width, width), nn.Tanh()])
        layers.append(nn.Linear(width, dimension))
        self.net = nn.Sequential(*layers)
        for layer in self.net:
            if isinstance(layer, nn.Linear):
                nn.init.normal_(layer.weight, mean=0.0, std=0.1)
                nn.init.zeros_(layer.bias)

    def forward(self, state):
        return self.net(state)


def rk4(model, state, dt):
    k1 = model(state)
    k2 = model(state + 0.5 * dt * k1)
    k3 = model(state + 0.5 * dt * k2)
    k4 = model(state + dt * k3)
    return state + dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6


def integrate(model, initial, count, dt):
    state = initial
    states = [state]
    for _ in range(1, count):
        state = rk4(model, state, dt)
        states.append(state)
    return torch.stack(states)


def load_data(n):
    with np.load(ROOT / 'data' / f'chain_N{n}.npz', allow_pickle=False) as archive:
        data = {key: archive[key] for key in archive.files}
    for split in ('train', 'valid', 'test'):
        data['state_' + split] = np.concatenate([
            data['q_' + split], data['v_' + split], data['a_' + split]
        ], axis=1)
    data['mean'] = data['state_train'].mean(axis=0)
    data['scale'] = data['state_train'].std(axis=0)
    if np.any(data['scale'] <= 1e-12):
        raise ValueError('A training state component is constant.')
    return data


def score(prediction, reference):
    if not np.isfinite(prediction).all():
        return None
    return float(np.linalg.norm(prediction-reference) / np.linalg.norm(reference))


def trial_name(config):
    return f"d{config['depth']}_w{config['width']}_lr{config['lr']:.0e}_s{config['seed']}"


def train_one(n, config, destination, data, iterations=3000):
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    done_path = destination / 'metadata.json'
    if done_path.exists():
        previous = json.loads(done_path.read_text())
        if previous.get('status') == 'complete' and previous['iterations'] == iterations:
            return previous
        raise RuntimeError(f'Incomplete existing trial requires inspection: {destination}')
    seed_all(config['seed'])
    model = ODEFunc(3*n, config['depth'], config['width'])
    parameters = sum(p.numel() for p in model.parameters())
    optimizer = torch.optim.Adam(model.parameters(), lr=config['lr'], weight_decay=1e-5)
    train = torch.tensor((data['state_train']-data['mean'])/data['scale'], dtype=torch.float32)
    valid_initial = torch.tensor((data['state_valid'][0]-data['mean'])/data['scale'], dtype=torch.float32)
    dt = float(np.diff(data['t_train']).mean())
    valid_dt = float(np.diff(data['t_valid']).mean())
    scale = data['scale']
    mean = data['mean']
    train_losses = []
    validation_steps = []
    validation_scores = []
    best_validation = float('inf')
    best_step = None
    checkpoint = destination / 'best.pt'
    started = time.perf_counter()
    metadata = {'status': 'running', 'method': 'NeuralODE', 'dof': n, **config,
                'iterations': iterations, 'validation_period': VALIDATION_PERIOD,
                'parameter_count': parameters, 'batch_size': 32, 'window_length': 20,
                'gradient_clip': 1.0, 'weight_decay': 1e-5, 'dtype': 'float32',
                'state_representation': '[q(all),v(all),a(all)]',
                'state_channels': 3*n, 'integration': 'RK4, dt=0.005 s',
                'training_loss': 'MSE of all normalized augmented-state channels',
                'validation_metric': 'joint acceleration NRMSE over full midpoint validation trajectory',
                'normalization': 'per-channel training mean and standard deviation',
                'normalization_mean': mean.tolist(), 'normalization_std': scale.tolist(),
                'data_sha256': digest(ROOT/'data'/f'chain_N{n}.npz'),
                'source_sha256': digest(__file__),
                'time_train': [float(data['t_train'][0]),float(data['t_train'][-1])],
                'time_validation': [float(data['t_valid'][0]),float(data['t_valid'][-1])]}
    save_json(done_path, metadata)
    for iteration in range(iterations + 1):
        if iteration:
            model.train()
            starts = np.random.choice(len(train)-20, 32, replace=False)
            index = torch.as_tensor(starts[:,None] + np.arange(20)[None,:])
            target = train[index].transpose(0,1)
            optimizer.zero_grad()
            predicted = integrate(model, target[0], 20, dt)
            loss = torch.mean((predicted-target)**2)
            if not torch.isfinite(loss):
                raise FloatingPointError(f'Nonfinite training objective: {destination}, step {iteration}')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_losses.append(float(loss.detach()))
        if iteration % VALIDATION_PERIOD == 0 or iteration == iterations:
            model.eval()
            with torch.no_grad():
                prediction = integrate(model, valid_initial, len(data['t_valid']), valid_dt).numpy()
            physical = prediction*scale + mean
            metric = score(physical[:,2*n:],data['a_valid'])
            validation_steps.append(iteration)
            validation_scores.append(float('nan') if metric is None else metric)
            if metric is not None and metric < best_validation:
                best_validation = metric
                best_step = iteration
                torch.save(model.state_dict(), checkpoint)
            np.savez_compressed(destination/'history.npz', train_step=np.arange(1,len(train_losses)+1),
                                train_loss=train_losses, validation_step=validation_steps,
                                validation_nrmse=validation_scores)
            progress = {**metadata, 'last_iteration': iteration, 'best_iteration': best_step,
                        'best_validation_nrmse': None if best_step is None else best_validation,
                        'elapsed_seconds': time.perf_counter()-started}
            save_json(done_path, progress)
    if best_step is None:
        raise RuntimeError(f'No finite validation checkpoint: {destination}')
    model.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=True))
    model.eval()
    with torch.no_grad():
        ptrain = integrate(model,train[0],len(train),dt).numpy()*scale + mean
    metadata.update(status='complete', best_iteration=best_step,
                    best_validation_nrmse=best_validation,
                    train_acceleration_nrmse=score(ptrain[:,2*n:],data['a_train']),
                    training_seconds=time.perf_counter()-started,
                    checkpoint_sha256=digest(checkpoint),
                    last_train_loss=train_losses[-1])
    save_json(done_path,metadata)
    print(json.dumps({'dof':n,'trial':trial_name(config),'status':'complete',
                      'validation_nrmse':best_validation,'seconds':metadata['training_seconds']}),flush=True)
    return metadata


def test_one(n, metadata, checkpoint, destination, data):
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    seed_all(metadata['seed'])
    model=ODEFunc(3*n,metadata['depth'],metadata['width'])
    model.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=True))
    model.eval()
    initial=torch.tensor((data['state_test'][0]-data['mean'])/data['scale'],dtype=torch.float32)
    dt=float(np.diff(data['t_test']).mean())
    started=time.perf_counter()
    with torch.no_grad():
        prediction=integrate(model,initial,len(data['t_test']),dt).numpy()*data['scale']+data['mean']
    inference_seconds=time.perf_counter()-started
    np.savez_compressed(destination/'prediction.npz',time=data['t_test'][20:],
                        reference=data['a_test'][20:],prediction=prediction[20:,2*n:],
                        full_time=data['t_test'],full_state_prediction=prediction,
                        normalization_mean=data['mean'],normalization_std=data['scale'])
    test_metadata={**metadata,'inference_seconds':inference_seconds,
                   'prediction_protocol':'full augmented state initialized at t=0, autonomous integration thereafter',
                   'observation_updates':False,'prediction_start_index':20,
                   'test_score_computed_by':'separate evaluation after selection',
                   'prediction_all_finite':bool(np.isfinite(prediction).all())}
    save_json(destination/'metadata.json',test_metadata)


def run_case(n, output, iterations=3000, smoke=False):
    data=load_data(n)
    destination=Path(output)/f'N{n}'
    destination.mkdir(parents=True,exist_ok=True)
    configs=[dict(depth=depth,width=width,lr=lr,seed=42)
             for depth,width,lr in itertools.product((2,4),(64,128),(1e-3,5e-4))]
    if smoke:
        configs=configs[:1]
    trials=[]
    for config in configs:
        path=destination/'trials'/trial_name(config)
        record=train_one(n,config,path,data,iterations)
        trials.append({**record,'trial_directory':str(path.relative_to(destination))})
    lowest=min(record['best_validation_nrmse'] for record in trials)
    eligible=[record for record in trials if record['best_validation_nrmse'] <= 1.01*lowest]
    selected=min(eligible,key=lambda record:(record['parameter_count'],record['best_validation_nrmse']))
    selection={'method':'NeuralODE','dof':n,'grid':trials,
               'best_grid_validation_nrmse':lowest,
               'relative_tie_tolerance':0.01,
               'selection_rule':'smallest parameter count within 1% of best validation, then smallest validation error',
               'selected':selected,'selected_before_test':True,'smoke':smoke}
    save_json(destination/'selection.json',selection)
    if smoke:
        return selection
    records=[(selected,destination/selected['trial_directory']/'best.pt')]
    for seed in (123,2026):
        config={key:selected[key] for key in ('depth','width','lr')}
        config['seed']=seed
        path=destination/'repeats'/trial_name(config)
        record=train_one(n,config,path,data,iterations)
        records.append((record,path/'best.pt'))
    for record,checkpoint in records:
        test_one(n,record,checkpoint,destination/f"seed_{record['seed']}",data)
    return selection


def main(argv=None):
    parser=argparse.ArgumentParser()
    parser.add_argument('--dofs',nargs='+',type=int,choices=(2,4,8),default=(2,4,8))
    parser.add_argument('--output',type=Path,default=ROOT/'results'/'NeuralODE')
    parser.add_argument('--smoke',action='store_true')
    args=parser.parse_args(argv)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    iterations=20 if args.smoke else 3000
    for n in args.dofs:
        run_case(n,args.output,iterations,args.smoke)


if __name__=='__main__':
    main()
