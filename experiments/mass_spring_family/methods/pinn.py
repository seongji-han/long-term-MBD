import argparse
import hashlib
import itertools
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = json.loads((ROOT / 'protocol.json').read_text())
GRID = PROTOCOL['grids']['PINN']
PHYSICS = PROTOCOL['physics']
DTYPE = torch.float64


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def save_torch(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    torch.save(value, temporary)
    temporary.replace(path)


def scalar(value):
    result = float(value)
    return result if np.isfinite(result) else None


class PINN(nn.Module):
    def __init__(self, n, depth, width):
        super().__init__()
        sizes = [1] + [width] * depth + [n]
        self.layers = nn.ModuleList([nn.Linear(a, b, dtype=DTYPE) for a, b in zip(sizes[:-1], sizes[1:])])
        for layer in self.layers:
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, t):
        q = t
        for layer in self.layers[:-1]:
            q = torch.tanh(layer(q))
        return self.layers[-1](q)

    def derivatives(self, t):
        q = t
        v = torch.ones_like(t)
        a = torch.zeros_like(t)
        for layer in self.layers[:-1]:
            q = layer(q)
            v = torch.nn.functional.linear(v, layer.weight)
            a = torch.nn.functional.linear(a, layer.weight)
            q = torch.tanh(q)
            slope = 1 - q.square()
            a = slope * a - 2 * q * slope * v.square()
            v = slope * v
        layer = self.layers[-1]
        return layer(q), torch.nn.functional.linear(v, layer.weight), torch.nn.functional.linear(a, layer.weight)


def loss_components(model, times, q0, v0, laplacian):
    q, v, a = model.derivatives(times)
    residual = (PHYSICS['mass'] * a + PHYSICS['damping'] * v
                + PHYSICS['linear_stiffness'] * q + PHYSICS['cubic_stiffness'] * q.pow(3)
                + PHYSICS['coupling_stiffness'] * q @ laplacian.T)
    qi, vi, _ = model.derivatives(torch.zeros((1, 1), dtype=DTYPE))
    omega = np.sqrt(PHYSICS['linear_stiffness'] / PHYSICS['mass'])
    residual_loss = (residual / PHYSICS['linear_stiffness']).square().mean()
    initial_q_loss = (qi - q0).square().mean()
    initial_v_loss = ((vi - v0) / omega).square().mean()
    return residual_loss + initial_q_loss + initial_v_loss, residual_loss, initial_q_loss, initial_v_loss


def load_data(n):
    path = ROOT / 'data' / f'chain_N{n}.npz'
    with np.load(path, allow_pickle=False) as archive:
        keys = ['t_train', 'q_train', 'v_train', 'a_train', 't_valid', 'q_valid', 'v_valid', 'a_valid', 'q0', 'v0', 'laplacian']
        data = {key: archive[key].copy() for key in keys}
    data['sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
    return data


def trial_id(config, seed):
    return f"d{config['depth']}_w{config['width']}_lr{config['lr']:.0e}_s{seed}"


def fit(n, config, seed, destination, data, adam_steps=None, lbfgs_steps=None):
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    summary_path = destination / 'summary.json'
    if summary_path.exists():
        previous = json.loads(summary_path.read_text())
        if previous['status'] == 'completed':
            return previous
    torch.manual_seed(seed)
    model = PINN(n, config['depth'], config['width'])
    parameter_count = sum(p.numel() for p in model.parameters())
    adam_steps = GRID['adam_iterations'] if adam_steps is None else adam_steps
    lbfgs_steps = GRID['lbfgs_iterations'] if lbfgs_steps is None else lbfgs_steps
    times = torch.linspace(0., PROTOCOL['time']['train_end'], GRID['collocation_points'], dtype=DTYPE).reshape(-1, 1)
    t_valid = torch.tensor(data['t_valid'], dtype=DTYPE).reshape(-1, 1)
    reference_valid = np.asarray(data['a_valid'])
    q0 = torch.tensor(data['q0'], dtype=DTYPE).reshape(1, -1)
    v0 = torch.tensor(data['v0'], dtype=DTYPE).reshape(1, -1)
    laplacian = torch.tensor(data['laplacian'], dtype=DTYPE)
    optimizer = torch.optim.Adam(model.parameters(), lr=config['lr'])
    history = []
    validation = []
    best_validation = float('inf')
    best_label = None
    stage = 'adam'
    adam_completed = 0
    lbfgs_completed = 0
    prior_seconds = 0.
    lbfgs_state = None
    resume_path = destination / 'resume.pt'
    if resume_path.exists():
        saved = torch.load(resume_path, map_location='cpu', weights_only=False)
        if saved['data_sha256'] != data['sha256'] or saved['config'] != config or saved['seed'] != seed:
            raise ValueError('Resume inputs do not match')
        model.load_state_dict(saved['model'])
        history, validation = saved['history'], saved['validation']
        best_validation, best_label = saved['best_validation'], saved['best_label']
        stage, adam_completed, lbfgs_completed = saved['stage'], saved['adam_completed'], saved['lbfgs_completed']
        prior_seconds = saved['elapsed_seconds']
        if stage == 'adam':
            optimizer.load_state_dict(saved['optimizer'])
        else:
            lbfgs_state = saved['optimizer']
    start = time.perf_counter()

    def elapsed():
        return prior_seconds + time.perf_counter() - start

    def validate(label, iteration):
        nonlocal best_validation, best_label
        model.eval()
        with torch.no_grad():
            _, _, pred = model.derivatives(t_valid)
        pred = pred.numpy()
        score = float(np.linalg.norm(pred - reference_valid) / np.linalg.norm(reference_valid))
        row = {'stage': label, 'iteration': iteration, 'nrmse': scalar(score), 'elapsed_seconds': elapsed()}
        validation.append(row)
        if np.isfinite(score) and score < best_validation:
            best_validation, best_label = score, [label, iteration]
            save_torch(destination / 'best.pt', {'state_dict': model.state_dict(), 'config': config, 'seed': seed, 'n': n, 'validation_nrmse': score, 'selected_at': best_label})
        model.train()
        return score

    def checkpoint(current_optimizer):
        save_torch(resume_path, {
            'model': model.state_dict(), 'optimizer': current_optimizer.state_dict(),
            'config': config, 'seed': seed, 'data_sha256': data['sha256'],
            'history': history, 'validation': validation, 'best_validation': best_validation,
            'best_label': best_label, 'stage': stage, 'adam_completed': adam_completed,
            'lbfgs_completed': lbfgs_completed, 'elapsed_seconds': elapsed(),
        })
        write_json(destination / 'progress.json', {
            'n': n, 'config': config, 'seed': seed, 'stage': stage,
            'adam_completed': adam_completed, 'lbfgs_completed': lbfgs_completed,
            'best_validation_nrmse': scalar(best_validation), 'elapsed_seconds': elapsed(),
        })

    if not validation:
        validate('initial', 0)
    if stage == 'adam':
        for iteration in range(adam_completed + 1, adam_steps + 1):
            optimizer.zero_grad(set_to_none=True)
            losses = loss_components(model, times, q0, v0, laplacian)
            if not torch.isfinite(losses[0]):
                raise FloatingPointError('Non-finite PINN loss')
            losses[0].backward()
            optimizer.step()
            history.append(['adam', iteration, *[float(value.detach()) for value in losses]])
            adam_completed = iteration
            if iteration % 200 == 0 or iteration == adam_steps:
                validate('adam', iteration)
                checkpoint(optimizer)
        stage = 'lbfgs'
    optimizer = torch.optim.LBFGS(model.parameters(), lr=1., max_iter=25, max_eval=35,
                                  tolerance_grad=1e-9, tolerance_change=1e-12,
                                  history_size=50, line_search_fn='strong_wolfe')
    if lbfgs_state is not None:
        optimizer.load_state_dict(lbfgs_state)
    closure_count = 0
    previous_iterations = lbfgs_completed
    terminated = 'iteration_budget'
    while lbfgs_completed < lbfgs_steps:
        optimizer.param_groups[0]['max_iter'] = min(25, lbfgs_steps - lbfgs_completed)
        def closure():
            nonlocal closure_count
            optimizer.zero_grad(set_to_none=True)
            loss = loss_components(model, times, q0, v0, laplacian)[0]
            if not torch.isfinite(loss):
                raise FloatingPointError('Non-finite PINN L-BFGS loss')
            loss.backward()
            closure_count += 1
            return loss
        optimizer.step(closure)
        current_iterations = int(optimizer.state[next(iter(model.parameters()))].get('n_iter', 0))
        lbfgs_completed = current_iterations
        with torch.no_grad():
            losses = loss_components(model, times, q0, v0, laplacian)
        history.append(['lbfgs', lbfgs_completed, *[float(value) for value in losses]])
        validate('lbfgs', lbfgs_completed)
        checkpoint(optimizer)
        if lbfgs_completed <= previous_iterations:
            terminated = 'optimizer_convergence'
            break
        previous_iterations = lbfgs_completed
    train_seconds = elapsed()
    final_losses = [float(value.detach()) for value in loss_components(model, times, q0, v0, laplacian)]
    best = torch.load(destination / 'best.pt', map_location='cpu', weights_only=True)
    model.load_state_dict(best['state_dict'])
    with torch.no_grad():
        selected_losses = [float(value) for value in loss_components(model, times, q0, v0, laplacian)]
        t_train = torch.tensor(data['t_train'], dtype=DTYPE).reshape(-1, 1)
        q, v, a = model.derivatives(t_train)
    training_response_nrmse = float(np.linalg.norm(a.numpy() - data['a_train']) / np.linalg.norm(data['a_train']))
    summary = {
        'status': 'completed', 'method': 'PINN', 'n': n, 'config': config, 'seed': seed,
        'parameter_count': parameter_count, 'data_sha256': data['sha256'],
        'training_seconds': train_seconds, 'best_validation_nrmse': best_validation,
        'selected_at': best_label, 'training_response_nrmse': training_response_nrmse,
        'adam_completed': adam_completed, 'lbfgs_completed': lbfgs_completed,
        'lbfgs_termination': terminated, 'lbfgs_closure_count_this_invocation': closure_count,
        'last_loss_components': final_losses, 'selected_loss_components': selected_losses,
        'loss_component_order': ['total', 'equation_residual', 'initial_displacement', 'initial_velocity'],
        'loss_definition': 'mean((residual/4)^2)+mean((q(0)-q0)^2)+mean(((v(0)-v0)/2)^2)',
        'labeled_response_training_loss': False,
        'validation_role': 'checkpoint and configuration selection only',
        'collocation_points': GRID['collocation_points'], 'collocation_domain': [0., 5.],
        'validation_interval_adam': 200, 'validation_interval_lbfgs': 25,
        'acceleration_evaluation': 'exact Tanh chain rule; independently checked against torch.autograd',
        'dtype': 'float64', 'torch_threads': torch.get_num_threads(),
        'history_file': 'history.json', 'checkpoint': 'best.pt',
    }
    write_json(destination / 'history.json', {'training': history, 'validation': validation})
    write_json(summary_path, summary)
    resume_path.unlink(missing_ok=True)
    return summary


def train_all(ns):
    for n in ns:
        data = load_data(n)
        destination = ROOT / 'results' / 'PINN' / f'N{n}'
        records = []
        for depth, width, lr in itertools.product(GRID['depths'], GRID['widths'], GRID['learning_rates']):
            config = {'depth': depth, 'width': width, 'lr': lr}
            path = destination / 'trials' / trial_id(config, 42)
            row = fit(n, config, 42, path, data)
            row['relative_trial_path'] = str(path.relative_to(ROOT))
            records.append(row)
            print(json.dumps({'event': 'trial_complete', 'n': n, 'config': config,
                              'validation_nrmse': row['best_validation_nrmse'],
                              'seconds': row['training_seconds']}), flush=True)
        best = min(row['best_validation_nrmse'] for row in records)
        eligible = [row for row in records if row['best_validation_nrmse'] <= 1.01 * best]
        selected = min(eligible, key=lambda row: (row['parameter_count'], row['best_validation_nrmse']))
        write_json(destination / 'selection.json', {
            'n': n, 'method': 'PINN', 'criterion': PROTOCOL['selection'],
            'grid': records, 'selected_config': selected['config'],
            'selected_trial': selected['relative_trial_path'],
            'selected_parameter_count': selected['parameter_count'],
            'selected_validation_nrmse': selected['best_validation_nrmse'],
        })
        for seed in PROTOCOL['seeds']['selected_repeats']:
            path = destination / f'seed_{seed}'
            row = fit(n, selected['config'], seed, path, data)
            print(json.dumps({'event': 'repeat_complete', 'n': n, 'seed': seed,
                              'validation_nrmse': row['best_validation_nrmse'],
                              'seconds': row['training_seconds']}), flush=True)
    print(json.dumps({'event': 'training_complete', 'test_evaluation_performed': False}), flush=True)


def evaluate(ns):
    for n in ns:
        destination = ROOT / 'results' / 'PINN' / f'N{n}'
        selection = json.loads((destination / 'selection.json').read_text())
        sources = [ROOT / selection['selected_trial']] + [destination / f'seed_{seed}' for seed in PROTOCOL['seeds']['selected_repeats']]
        for source in sources:
            if json.loads((source / 'summary.json').read_text())['status'] != 'completed':
                raise RuntimeError('Requested PINN training runs must finish before test evaluation.')
    for n in ns:
        destination = ROOT / 'results' / 'PINN' / f'N{n}'
        selection = json.loads((destination / 'selection.json').read_text())
        with np.load(ROOT / 'data' / f'chain_N{n}.npz', allow_pickle=False) as archive:
            time_values = archive['t_test'][20:]
            reference = archive['a_test'][20:]
        for seed in [42] + PROTOCOL['seeds']['selected_repeats']:
            source = ROOT / selection['selected_trial'] if seed == 42 else destination / f'seed_{seed}'
            target = destination / f'seed_{seed}'
            target.mkdir(parents=True, exist_ok=True)
            saved = torch.load(source / 'best.pt', map_location='cpu', weights_only=True)
            model = PINN(n, saved['config']['depth'], saved['config']['width'])
            model.load_state_dict(saved['state_dict'])
            model.eval()
            infer_start = time.perf_counter()
            with torch.no_grad():
                q, v, a = model.derivatives(torch.tensor(time_values, dtype=DTYPE).reshape(-1, 1))
            infer_seconds = time.perf_counter() - infer_start
            prediction = a.numpy()
            if not np.isfinite(prediction).all():
                raise FloatingPointError('Non-finite PINN prediction')
            np.savez_compressed(target / 'prediction.npz', time=time_values, reference=reference,
                                prediction=prediction, displacement=q.numpy(), velocity=v.numpy())
            summary = json.loads((source / 'summary.json').read_text())
            summary.update(inference_seconds=infer_seconds, evaluation_start_index=20,
                           prediction_protocol='direct time evaluation; no response updates',
                           prediction_samples=len(time_values), extrapolation_definition='t > 5',
                           acceleration_unit='m/s^2', time_unit='s',
                           source_trial=str(source.relative_to(ROOT)),
                           checkpoint=str((source / 'best.pt').relative_to(ROOT)),
                           history_file=str((source / 'history.json').relative_to(ROOT)))
            write_json(target / 'metadata.json', summary)
    print(json.dumps({'event': 'test_predictions_saved', 'degrees_of_freedom': list(ns)}), flush=True)


def smoke():
    torch.manual_seed(42)
    checks = []
    for n in (2, 4, 8):
        model = PINN(n, 3, 32)
        t = torch.linspace(0., 5., 23, dtype=DTYPE).reshape(-1, 1).requires_grad_(True)
        q = model(t)
        velocities, accelerations = [], []
        for i in range(n):
            vi = torch.autograd.grad(q[:, i].sum(), t, create_graph=True, retain_graph=True)[0]
            ai = torch.autograd.grad(vi.sum(), t, create_graph=True, retain_graph=True)[0]
            velocities.append(vi); accelerations.append(ai)
        v, a = torch.cat(velocities, dim=1), torch.cat(accelerations, dim=1)
        qq, vv, aa = model.derivatives(t)
        np.testing.assert_allclose(q.detach(), qq.detach(), rtol=2e-12, atol=2e-12)
        np.testing.assert_allclose(v.detach(), vv.detach(), rtol=2e-12, atol=2e-12)
        np.testing.assert_allclose(a.detach(), aa.detach(), rtol=2e-12, atol=2e-12)
        w = torch.randn_like(q)
        g1 = torch.autograd.grad((a*w).sum(), tuple(model.parameters()), retain_graph=True, allow_unused=True)
        g2 = torch.autograd.grad((aa*w).sum(), tuple(model.parameters()), retain_graph=True, allow_unused=True)
        for first, second in zip(g1, g2):
            if first is None or second is None:
                assert first is None and second is None
            else:
                torch.testing.assert_close(first, second, rtol=1e-10, atol=1e-10)
        data = load_data(n)
        times = torch.linspace(0, 5, 1000, dtype=DTYPE).reshape(-1, 1)
        q0 = torch.tensor(data['q0'], dtype=DTYPE).reshape(1, -1)
        v0 = torch.tensor(data['v0'], dtype=DTYPE).reshape(1, -1)
        lap = torch.tensor(data['laplacian'], dtype=DTYPE)
        opt = torch.optim.Adam(model.parameters(), lr=.001)
        start = time.perf_counter()
        for _ in range(20):
            opt.zero_grad(set_to_none=True)
            loss_components(model, times, q0, v0, lap)[0].backward()
            opt.step()
        checks.append({'n': n, 'derivative_check': 'passed', 'parameter_gradient_check': 'passed',
                       'seconds_per_adam_step_3x32': (time.perf_counter()-start)/20})
    out = ROOT / 'results' / 'PINN'
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / 'smoke.json', checks)
    print(json.dumps(checks, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=['smoke', 'train', 'evaluate'], required=True)
    parser.add_argument('--n', nargs='+', type=int, choices=[2,4,8], default=[2,4,8])
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    if args.mode == 'smoke':
        smoke()
    elif args.mode == 'train':
        train_all(args.n)
    else:
        evaluate(args.n)


if __name__ == '__main__':
    main()
