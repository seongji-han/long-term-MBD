import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import fcntl
import itertools
import json
import multiprocessing
from pathlib import Path
import time

import torch
import mlp_lstm as implementation

ROOT = implementation.ROOT


def protocol():
    result = json.loads((ROOT / 'protocol.json').read_text())
    amendment = ROOT / 'amendments' / '001_mlp_width_validation_extension.json'
    if amendment.exists():
        values = json.loads(amendment.read_text())
        result['grids']['MLP']['widths'] = sorted(set(result['grids']['MLP']['widths'] + values['additional_widths']))
    return result


def train_job(job):
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    method, n, config, seed, epochs = job
    destination = ROOT / 'results' / method / f'N{n}' / 'trials' / implementation.trial_name(config, seed)
    destination.parent.mkdir(parents=True, exist_ok=True)
    lock_path = destination.parent / (destination.name + '.lock')
    with lock_path.open('a') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        data = implementation.load_development(n, method)
        result = implementation.train_trial(method, n, config, seed, data, destination, epochs)
    return result


def completed(job):
    method, n, config, seed, epochs = job
    destination = ROOT / 'results' / method / f'N{n}' / 'trials' / implementation.trial_name(config, seed)
    path = destination / 'summary.json'
    if not path.exists():
        return False
    value = json.loads(path.read_text())
    return value.get('status') == 'complete' and value['config'] == config and value['seed'] == seed and value['epochs_completed'] == epochs


def run_pool(jobs, workers, phase):
    pending = [job for job in jobs if not completed(job)]
    pending.sort(key=lambda job: (job[0] == 'LSTM', job[2]['depth'] * job[2]['width'] ** 2), reverse=True)
    progress = {'phase': phase, 'workers': workers, 'threads_per_worker': 1,
                'total_jobs': len(jobs), 'reused_completed_jobs': len(jobs)-len(pending),
                'new_jobs': len(pending), 'completed_new_jobs': 0, 'started_unix': time.time()}
    progress_path = ROOT / 'results' / 'mlp_lstm_pool_progress.json'
    implementation.write_json(progress_path, progress)
    print(json.dumps(progress), flush=True)
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('spawn')) as executor:
        futures = {executor.submit(train_job, job): job for job in pending}
        for future in as_completed(futures):
            value = future.result()
            progress['completed_new_jobs'] += 1
            progress['last_completed'] = {'method': value['method'], 'n': value['n'], 'config': value['config'], 'seed': value['seed']}
            progress['updated_unix'] = time.time()
            implementation.write_json(progress_path, progress)
            print(json.dumps({'event': 'job_completed', **progress['last_completed'], 'phase': phase,
                              'completed': progress['completed_new_jobs'], 'total': len(pending)}), flush=True)


def selected_jobs(settings, methods, ns):
    jobs = []
    for method in methods:
        grid = settings['grids'][method]
        for n in ns:
            directory = ROOT / 'results' / method / f'N{n}'
            records = []
            for depth, width, lr in itertools.product(grid['depths'], grid['widths'], grid['learning_rates']):
                config = {'depth': depth, 'width': width, 'lr': lr}
                path = directory / 'trials' / implementation.trial_name(config, 42) / 'summary.json'
                records.append(json.loads(path.read_text()))
            best = min(record['best_validation_nrmse'] for record in records)
            eligible = [record for record in records if record['best_validation_nrmse'] <= best * 1.01]
            selected = min(eligible, key=lambda record: (record['parameter_count'], record['best_validation_nrmse']))
            selection = {'method': method, 'n': n, 'grid': grid, 'grid_seed': 42,
                         'selection_rule': settings['selection'], 'minimum_validation_nrmse': best,
                         'selected': selected, 'trials': records,
                         'selection_completed_before_test_evaluation': True}
            implementation.write_json(directory / 'selection.json', selection)
            for seed in settings['seeds']['selected_repeats']:
                jobs.append((method, n, selected['config'], seed, grid['epochs']))
    return jobs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--methods', nargs='+', choices=['MLP', 'LSTM'], default=['MLP', 'LSTM'])
    parser.add_argument('--dofs', nargs='+', type=int, choices=[2,4,8], default=[2,4,8])
    args = parser.parse_args()
    if not 1 <= args.workers <= 8:
        parser.error('workers must be between 1 and 8')
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    settings = protocol()
    jobs = []
    for method in args.methods:
        grid = settings['grids'][method]
        for n in args.dofs:
            for depth, width, lr in itertools.product(grid['depths'], grid['widths'], grid['learning_rates']):
                jobs.append((method, n, {'depth': depth, 'width': width, 'lr': lr}, 42, grid['epochs']))
    run_pool(jobs, args.workers, 'grid')
    repeat_jobs = selected_jobs(settings, args.methods, args.dofs)
    run_pool(repeat_jobs, args.workers, 'selected_seed_repeats')
    for method in args.methods:
        for n in args.dofs:
            implementation.run_study(method, n, settings)
    implementation.write_json(ROOT / 'results' / 'mlp_lstm_pool_complete.json',
                              {'methods': args.methods, 'degrees_of_freedom': args.dofs,
                               'all_selected_predictions_saved': True, 'finished_unix': time.time()})


if __name__ == '__main__':
    main()
