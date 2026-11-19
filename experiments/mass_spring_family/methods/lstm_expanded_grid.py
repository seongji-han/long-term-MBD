import argparse
import fcntl
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import random
import shutil
import signal
import socket
import tempfile
import time
import traceback

import numpy as np
import torch
from torch import nn

from mlp_lstm import ROOT, load_development, make_model, physical_error, predict_tensor, seed_all, trial_name, windows


AMENDMENT = ROOT / 'amendments' / '003_full_appendix_lstm_grid_and_windows.json'
STAGING = ROOT / 'amendments' / '003b_lstm_staged_window_expansion.json'
BASE = ROOT / 'results' / 'LSTM_expanded'
COMMON_START = 80
STOP = False


def json_read(path):
    return json.loads(Path(path).read_text())


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f'.{os.getpid()}.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def atomic_torch(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + f'.{os.getpid()}.tmp')
    torch.save(value, temporary)
    temporary.replace(path)


def atomic_history(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + f'.{os.getpid()}.tmp')
    with temporary.open('wb') as stream:
        np.savez_compressed(stream, **value)
    temporary.replace(path)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def job_id(job):
    return f"N{job['n']}_l{job['window']}_" + trial_name(job['config'], job['seed'])


def job_directory(job):
    return BASE / 'trials' / job_id(job)


def protocol():
    document = json_read(AMENDMENT)
    scope = document['scope']
    expected = {'dofs': [2, 4], 'depths': [2, 3, 4, 5], 'widths': [32, 50, 64, 128, 256],
                'initial_learning_rates': [.005, .001, .0005, .0001], 'window_samples': [20, 40, 80],
                'epochs': 2000, 'batch_size': 32, 'grid_seed': 42, 'selected_repeat_seeds': [123, 2026]}
    for key, value in expected.items():
        if scope[key] != value:
            raise ValueError(f'Unexpected registered setting: {key}')
    return document


def grid_jobs(document):
    scope = document['scope']
    jobs = []
    for length, depth, lr, width, n in itertools.product([20], scope['depths'],
            scope['initial_learning_rates'], scope['widths'], scope['dofs']):
        jobs.append({'n': n, 'window': length, 'config': {'depth': depth, 'width': width, 'lr': lr},
                     'seed': scope['grid_seed'], 'epochs': scope['epochs'], 'phase': 'grid'})
    return jobs


def record_settings(job):
    return {key: job[key] for key in ('n', 'window', 'config', 'seed', 'epochs')}


def verify_record(record, job, data):
    if record['config'] != job['config'] or record['seed'] != job['seed'] or record['n'] != job['n']:
        raise ValueError('Trial identity mismatch.')
    if record['epochs_completed'] != job['epochs'] or record.get('window_samples', 20) != job['window']:
        raise ValueError('Trial budget or observation window mismatch.')
    if record['data_sha256'] != data['source_sha256']:
        raise ValueError('Training data hash mismatch.')
    np.testing.assert_array_equal(record['normalization_mean'], data['mean'])
    np.testing.assert_array_equal(record['normalization_scale'], data['scale'])


def rescore_checkpoint(directory, job, data):
    checkpoint = torch.load(directory / 'checkpoint.pt', map_location='cpu', weights_only=False)
    model = make_model('LSTM', job['n'], job['config'])
    model.load_state_dict(checkpoint['model_state'])
    offset = COMMON_START - job['window']
    if offset < 0:
        raise ValueError('Common validation target index precedes a candidate history.')
    prediction = predict_tensor(model, data['tensors']['x_valid'][offset:])
    score = physical_error(prediction, data['valid_reference'][offset:], data['mean'], data['scale'])
    if not math.isfinite(score):
        raise FloatingPointError('Nonfinite common validation score.')
    return score


def reuse_original(job, data):
    if job['window'] != 20:
        return False
    source = ROOT / 'results' / 'LSTM' / f"N{job['n']}" / 'trials' / trial_name(job['config'], job['seed'])
    if not (source / 'summary.json').exists():
        return False
    old = json_read(source / 'summary.json')
    if old.get('status') != 'complete':
        return False
    verify_record(old, job, data)
    directory = job_directory(job)
    directory.mkdir(parents=True, exist_ok=True)
    for name in ('checkpoint.pt', 'history.npz'):
        shutil.copy2(source / name, directory / name)
    record = dict(old)
    record.update(window_samples=20, common_validation_start_index=COMMON_START,
                  common_validation_nrmse=rescore_checkpoint(directory, job, data),
                  reused_original_trial=str(source.relative_to(ROOT)),
                  original_summary_sha256=digest(source / 'summary.json'),
                  checkpoint_sha256=digest(directory / 'checkpoint.pt'), phase=job['phase'])
    atomic_json(directory / 'summary.json', record)
    return True


def prepare():
    document = protocol()
    BASE.mkdir(parents=True, exist_ok=True)
    path = BASE / 'manifest.json'
    staging = json_read(STAGING)
    if staging['stage1']['grid_trials'] != 160 or staging['stage2']['additional_trials'] != 12:
        raise ValueError('Unexpected staged execution scope.')
    manifest = {'amendment_sha256': digest(AMENDMENT), 'staging_amendment_sha256': digest(STAGING), 'jobs': grid_jobs(document),
                'common_validation_start_index': COMMON_START, 'test_access_before_freeze': False}
    if path.exists():
        if json_read(path) != manifest:
            raise ValueError('Existing manifest differs from the registered grid.')
    else:
        atomic_json(path, manifest)
    reused = 0
    development = {}
    for job in manifest['jobs']:
        if job['window'] != 20 or (job_directory(job) / 'summary.json').exists():
            continue
        if job['n'] not in development:
            development[job['n']] = load_development(job['n'], 'LSTM', 20)
        reused += reuse_original(job, development[job['n']])
    print(json.dumps({'status': 'prepared', 'grid_candidates': len(manifest['jobs']), 'newly_reused': reused}), flush=True)


def queue():
    jobs = json_read(BASE / 'manifest.json')['jobs']
    extended = BASE / 'window_expansion_frozen.json'
    if extended.exists():
        jobs += json_read(extended)['jobs']
    repeats = BASE / 'repeat_jobs.json'
    if repeats.exists():
        jobs += json_read(repeats)['jobs']
    return jobs


def alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def acquire(job):
    directory = job_directory(job)
    directory.mkdir(parents=True, exist_ok=True)
    lock = directory / 'lock'
    descriptor = os.open(directory / 'worker.lock', os.O_CREAT | os.O_RDWR, 0o600)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        os.close(descriptor)
        return None
    lock.mkdir(exist_ok=True)
    atomic_json(lock / 'owner.json', {'pid': os.getpid(), 'host': socket.gethostname(), 'started_unix': time.time()})
    return descriptor, lock


def release(handle):
    descriptor, lock = handle
    try:
        (lock / 'owner.json').unlink()
        lock.rmdir()
    except FileNotFoundError:
        pass
    finally:
        fcntl.flock(descriptor, fcntl.LOCK_UN)
        os.close(descriptor)


def active_owner(directory):
    try:
        owner = json_read(directory / 'lock' / 'owner.json')
    except FileNotFoundError:
        return False
    return alive(owner['pid'])


def train(job, directory=None, stop_after=None, save_every=50):
    directory = job_directory(job) if directory is None else Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    data = load_development(job['n'], 'LSTM', job['window'])
    summary_path = directory / 'summary.json'
    if summary_path.exists():
        record = json_read(summary_path)
        verify_record(record, job, data)
        return record
    seed_all(job['seed'])
    model = make_model('LSTM', job['n'], job['config'])
    optimizer = torch.optim.Adam(model.parameters(), lr=job['config']['lr'])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=.5, patience=20)
    loss_function = nn.MSELoss()
    tensors = data['tensors']
    history = {key: [] for key in ('epoch', 'train_normalized_mse', 'valid_normalized_mse',
                                  'valid_acceleration_nrmse', 'learning_rate')}
    first_epoch, elapsed_before = 1, 0.
    best_error, best_epoch, best_state = math.inf, None, None
    resume_path = directory / 'resume.pt'
    if resume_path.exists():
        saved = torch.load(resume_path, map_location='cpu', weights_only=False)
        if saved['settings'] != record_settings(job) or saved['data_sha256'] != data['source_sha256']:
            raise ValueError('Resume checkpoint does not match requested trial.')
        model.load_state_dict(saved['model_state'])
        optimizer.load_state_dict(saved['optimizer_state'])
        scheduler.load_state_dict(saved['scheduler_state'])
        torch.set_rng_state(saved['torch_rng'])
        np.random.set_state(saved['numpy_rng'])
        random.setstate(saved['python_rng'])
        first_epoch = saved['epoch'] + 1
        elapsed_before = saved['elapsed_seconds']
        best_error, best_epoch, best_state = saved['best_error'], saved['best_epoch'], saved['best_state']
        history = saved['history']
    start = time.perf_counter()
    for epoch in range(first_epoch, job['epochs'] + 1):
        model.train()
        total_loss, batches = 0., 0
        for i in range(0, len(tensors['x_train']), 32):
            x, y = tensors['x_train'][i:i+32], tensors['y_train'][i:i+32]
            optimizer.zero_grad(set_to_none=True)
            loss = loss_function(model(x), y)
            if not torch.isfinite(loss):
                raise FloatingPointError(f'Nonfinite training loss at epoch {epoch}.')
            loss.backward()
            optimizer.step()
            total_loss += float(loss.detach())
            batches += 1
        prediction = predict_tensor(model, tensors['x_valid'])
        valid_mse = float(loss_function(prediction, tensors['y_valid']))
        valid_error = physical_error(prediction, data['valid_reference'], data['mean'], data['scale'])
        if not math.isfinite(valid_error) or not math.isfinite(valid_mse):
            raise FloatingPointError(f'Nonfinite validation score at epoch {epoch}.')
        if valid_error < best_error:
            best_error, best_epoch = valid_error, epoch
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        scheduler.step(valid_mse)
        history['epoch'].append(epoch)
        history['train_normalized_mse'].append(total_loss / batches)
        history['valid_normalized_mse'].append(valid_mse)
        history['valid_acceleration_nrmse'].append(valid_error)
        history['learning_rate'].append(optimizer.param_groups[0]['lr'])
        should_stop = STOP or (stop_after is not None and epoch >= stop_after)
        if epoch % save_every == 0 or epoch == job['epochs'] or should_stop:
            elapsed = elapsed_before + time.perf_counter() - start
            atomic_torch(resume_path, {'settings': record_settings(job), 'data_sha256': data['source_sha256'],
                         'epoch': epoch, 'model_state': model.state_dict(), 'optimizer_state': optimizer.state_dict(),
                         'scheduler_state': scheduler.state_dict(), 'torch_rng': torch.get_rng_state(),
                         'numpy_rng': np.random.get_state(), 'python_rng': random.getstate(), 'history': history,
                         'best_error': best_error, 'best_epoch': best_epoch, 'best_state': best_state,
                         'elapsed_seconds': elapsed})
            atomic_torch(directory / 'checkpoint.pt', {'model_state': best_state, 'config': job['config'],
                         'method': 'LSTM', 'n': job['n'], 'seed': job['seed'], 'best_epoch': best_epoch,
                         'window_samples': job['window'], 'normalization_mean': data['mean'],
                         'normalization_scale': data['scale']})
            atomic_history(directory / 'history.npz', history)
            progress = {'job': job_id(job), 'epoch': epoch, 'max_epochs': job['epochs'], 'pid': os.getpid(),
                        'best_validation_nrmse': best_error, 'elapsed_seconds': elapsed, 'updated_unix': time.time()}
            atomic_json(directory / 'progress.json', progress)
            print(json.dumps(progress), flush=True)
        if should_stop and epoch < job['epochs']:
            return {'status': 'paused', 'job': job_id(job), 'epoch': epoch}
    if best_state is None:
        raise RuntimeError('No finite checkpoint was saved.')
    atomic_torch(directory / 'checkpoint.pt', {'model_state': best_state, 'config': job['config'],
                 'method': 'LSTM', 'n': job['n'], 'seed': job['seed'], 'best_epoch': best_epoch,
                 'window_samples': job['window'], 'normalization_mean': data['mean'],
                 'normalization_scale': data['scale']})
    atomic_history(directory / 'history.npz', history)
    model.load_state_dict(best_state)
    train_error = physical_error(predict_tensor(model, tensors['x_train']), data['train_reference'], data['mean'], data['scale'])
    record = {'status': 'complete', 'method': 'LSTM', 'n': job['n'], 'config': job['config'], 'seed': job['seed'],
              'window_samples': job['window'], 'epochs_completed': job['epochs'], 'best_epoch': best_epoch,
              'parameter_count': sum(p.numel() for p in model.parameters()), 'phase': job['phase'],
              'best_validation_nrmse': best_error, 'selected_checkpoint_training_nrmse': train_error,
              'common_validation_start_index': COMMON_START,
              'common_validation_nrmse': rescore_checkpoint(directory, job, data),
              'training_seconds': elapsed_before + time.perf_counter() - start,
              'normalization_mean': data['mean'].tolist(), 'normalization_scale': data['scale'].tolist(),
              'data_sha256': data['source_sha256'], 'train_time_range': data['train_time_range'],
              'validation_time_range': data['validation_time_range'], 'train_samples': data['train_samples'],
              'validation_samples': data['validation_samples'], 'batch_size': 32,
              'training_loss': 'mean squared standardized acceleration error',
              'scheduler_metric': 'validation standardized acceleration MSE over window-supported targets',
              'checkpoint_metric': 'validation physical joint acceleration NRMSE over window-supported targets',
              'configuration_selection_metric': 'physical joint validation NRMSE on common targets index80 onward',
              'prediction_protocol': f"{job['window']}_previous_observed_accelerations",
              'checkpoint_sha256': digest(directory / 'checkpoint.pt'),
              'history_last_200_mean_training_loss': float(np.mean(history['train_normalized_mse'][-200:])),
              'history_last_200_mean_validation_nrmse': float(np.mean(history['valid_acceleration_nrmse'][-200:]))}
    atomic_json(summary_path, record)
    return record


def worker(args):
    count = 0
    for job in queue():
        if STOP or (args.max_jobs and count >= args.max_jobs):
            break
        if job['n'] not in args.dofs or job['window'] not in args.windows:
            continue
        directory = job_directory(job)
        if (directory / 'summary.json').exists() or (directory / 'failure.json').exists():
            continue
        lock = acquire(job)
        if lock is None:
            continue
        try:
            if (directory / 'summary.json').exists():
                continue
            print(json.dumps({'status': 'started', 'job': job_id(job), 'pid': os.getpid()}), flush=True)
            result = train(job)
            print(json.dumps({'status': result['status'], 'job': job_id(job)}), flush=True)
            count += result['status'] == 'complete'
        except FloatingPointError as error:
            atomic_json(directory / 'failure.json', {'status': 'failed', 'job': job,
                        'error': str(error), 'error_type': type(error).__name__, 'classification': 'numerical_failure',
                        'traceback': traceback.format_exc(), 'recorded_unix': time.time()})
            print(json.dumps({'status': 'failed', 'job': job_id(job), 'error': str(error)}), flush=True)
        except Exception as error:
            atomic_json(directory / 'blocked.json', {'status': 'blocked', 'job': job,
                        'error': str(error), 'error_type': type(error).__name__, 'classification': 'execution_error',
                        'traceback': traceback.format_exc(), 'recorded_unix': time.time()})
            raise
        finally:
            release(lock)
    print(json.dumps({'status': 'worker_finished', 'completed_this_worker': count, 'pid': os.getpid()}), flush=True)


def status():
    jobs = queue()
    counts = {'complete': 0, 'failed': 0, 'blocked': 0, 'active': 0, 'paused': 0, 'pending': 0}
    details = []
    groups = {}
    for job in jobs:
        directory = job_directory(job)
        progress = json_read(directory / 'progress.json') if (directory / 'progress.json').exists() else None
        if (directory / 'summary.json').exists():
            state = 'complete'
        elif (directory / 'failure.json').exists():
            state = 'failed'
        elif (directory / 'blocked.json').exists():
            state = 'blocked'
        elif active_owner(directory):
            state = 'active'
        elif progress:
            state = 'paused'
        else:
            state = 'pending'
        counts[state] += 1
        key = f"N{job['n']}_window{job['window']}_{job['phase']}"
        groups.setdefault(key, {name: 0 for name in counts})[state] += 1
        if state in ('active', 'failed', 'blocked', 'paused'):
            details.append({'job': job_id(job), 'status': state, 'progress': progress})
    result = {'total_jobs': len(jobs), 'counts': counts, 'groups': groups, 'details': details,
              'selection_frozen': (BASE / 'selection_frozen.json').exists(),
              'evaluation_completed': (BASE / 'evaluation_summary.json').exists()}
    atomic_json(BASE / 'status.json', result)
    print(json.dumps(result), flush=True)
    return result


def select(records):
    best = min(record['common_validation_nrmse'] for record in records)
    eligible = [record for record in records if record['common_validation_nrmse'] <= best * 1.01]
    return min(eligible, key=lambda record: (record['parameter_count'], record['common_validation_nrmse'], record['window_samples']))


def chosen_job(record, seed=42, phase='grid'):
    return {'n': record['n'], 'window': record['window_samples'], 'config': record['config'],
            'seed': seed, 'epochs': 2000, 'phase': phase}


def collect_grid(jobs):
    missing = [job_id(job) for job in jobs if not (job_directory(job) / 'summary.json').exists()
               and not (job_directory(job) / 'failure.json').exists()]
    if missing:
        raise RuntimeError(f'Grid remains unfinished: {len(missing)} candidates.')
    records, failures = [], []
    for job in jobs:
        path = job_directory(job)
        if (path / 'summary.json').exists():
            record = json_read(path / 'summary.json')
            if record['status'] != 'complete' or record['epochs_completed'] != 2000:
                raise RuntimeError(f'Incomplete trial summary: {job_id(job)}')
            records.append(record)
        else:
            failure = json_read(path / 'failure.json')
            if failure.get('classification') != 'numerical_failure' or failure.get('error_type') != 'FloatingPointError':
                raise RuntimeError(f'Execution failure cannot be excluded from scientific selection: {job_id(job)}')
            failures.append(failure)
    return records, failures


def extend_windows():
    jobs = json_read(BASE / 'manifest.json')['jobs']
    records, failures = collect_grid(jobs)
    additional, selections = [], []
    for n in (2, 4):
        ranked = sorted([record for record in records if record['n'] == n],
                        key=lambda record: (record['common_validation_nrmse'], record['parameter_count'], record['window_samples']))
        if len(ranked) < 3:
            raise RuntimeError(f'Fewer than three successful stage1 configurations for N{n}.')
        chosen = ranked[:3]
        selections.append({'n': n, 'top_three': chosen})
        for length, record in itertools.product((40, 80), chosen):
            job = chosen_job(record, phase='grid_window')
            job['window'] = length
            additional.append(job)
    frozen = {'staging_amendment_sha256': digest(STAGING), 'stage1_outcomes': len(jobs),
              'successful_stage1_candidates': len(records), 'stage1_failures': failures,
              'selections': selections, 'jobs': additional, 'new_test_data_accessed': False,
              'selection_metric': 'common validation NRMSE, parameter count as exact tie breaker',
              'stage1_summary_hashes': {job_id(job): digest(job_directory(job) / 'summary.json')
                                      for job in jobs if (job_directory(job) / 'summary.json').exists()}}
    destination = BASE / 'window_expansion_frozen.json'
    if destination.exists() and json_read(destination) != frozen:
        raise RuntimeError('Existing longer-window selection differs.')
    atomic_json(destination, frozen)
    print(json.dumps({'status': 'window_expansion_frozen', 'additional_trials': len(additional),
                      'stage1_successful': len(records), 'stage1_failed': len(failures)}), flush=True)
    return frozen


def freeze_selection():
    document = protocol()
    jobs = json_read(BASE / 'manifest.json')['jobs']
    expansion = BASE / 'window_expansion_frozen.json'
    if not expansion.exists():
        raise RuntimeError('Run extend-windows after completing the stage1 grid.')
    jobs += json_read(expansion)['jobs']
    records, failures = collect_grid(jobs)
    selections = []
    repeats = []
    for n in document['scope']['dofs']:
        subset = [record for record in records if record['n'] == n]
        overall = select(subset)
        by_window = {str(length): select([record for record in subset if record['window_samples'] == length])
                     for length in document['scope']['window_samples']}
        selections.append({'n': n, 'overall': overall, 'per_window': by_window})
        repeats.extend(chosen_job(overall, seed, 'selected_repeat') for seed in document['scope']['selected_repeat_seeds'])
    frozen = {'amendment_sha256': digest(AMENDMENT), 'staging_amendment_sha256': digest(STAGING),
              'grid_candidates': len(jobs), 'successful_grid_candidates': len(records), 'failed_candidates': failures,
              'selections': selections,
              'selection_metric': 'common validation physical joint acceleration NRMSE',
              'common_validation_start_index': COMMON_START, 'new_test_evaluation_started': False,
              'provenance': 'Extension requested after initial smaller-grid test results were known.',
              'trial_summary_hashes': {job_id(job): digest(job_directory(job) / 'summary.json')
                                      for job in jobs if (job_directory(job) / 'summary.json').exists()}}
    destination = BASE / 'selection_frozen.json'
    if destination.exists() and json_read(destination) != frozen:
        raise RuntimeError('Selection freeze content differs from existing record.')
    atomic_json(destination, frozen)
    atomic_json(BASE / 'repeat_jobs.json', {'jobs': repeats})
    for job in repeats:
        if not (job_directory(job) / 'summary.json').exists():
            reuse_original(job, load_development(job['n'], 'LSTM', job['window']))
    return frozen, repeats


def evaluate(record, label):
    job = chosen_job(record, record['seed'])
    directory = job_directory(job)
    checkpoint = torch.load(directory / 'checkpoint.pt', map_location='cpu', weights_only=False)
    model = make_model('LSTM', job['n'], job['config'])
    model.load_state_dict(checkpoint['model_state'])
    with np.load(ROOT / 'data' / f"chain_N{job['n']}.npz", allow_pickle=False) as archive:
        times = np.asarray(archive['t_test'])
        acceleration = np.asarray(archive['a_test'])
    mean, scale = np.asarray(record['normalization_mean']), np.asarray(record['normalization_scale'])
    normalized = (acceleration - mean) / scale
    indices = np.arange(COMMON_START, len(times))
    offset = COMMON_START - job['window']
    inputs = windows(normalized, job['window'])[offset:]
    np.testing.assert_array_equal(inputs[0], normalized[COMMON_START-job['window']:COMMON_START])
    np.testing.assert_array_equal(inputs[-1], normalized[-job['window']-1:-1])
    target = 100
    changed = normalized.copy()
    changed[indices[target]:] += 100
    np.testing.assert_array_equal(inputs[:target+1], windows(changed, job['window'])[offset:offset+target+1])
    start = time.perf_counter()
    prediction = predict_tensor(model, torch.tensor(inputs, dtype=torch.float32)).numpy().astype(np.float64) * scale + mean
    seconds = time.perf_counter() - start
    reference = acceleration[indices]
    external = times[indices] > 5.
    if not np.isfinite(prediction).all() or external.sum() != 3000:
        raise ValueError('Nonfinite prediction or incorrect primary target interval.')
    score = float(np.linalg.norm(prediction[external] - reference[external]) / np.linalg.norm(reference[external]))
    destination = BASE / 'evaluation' / f"N{job['n']}" / label
    destination.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(destination / 'prediction.npz', time=times[indices], reference=reference,
                        prediction=prediction, target_indices=indices,
                        observation_first_indices=indices-job['window'], observation_last_indices=indices-1)
    metadata = dict(record)
    metadata.update(extrapolation_nrmse=score, extrapolation_criterion='t > 5.0', primary_target_samples=3000,
                    full_trace_start_index=COMMON_START, inference_seconds=seconds, label=label,
                    selection_freeze_sha256=digest(BASE / 'selection_frozen.json'),
                    current_checkpoint_sha256=digest(directory / 'checkpoint.pt'),
                    new_test_used_for_model_selection=False, causality_check='passed')
    atomic_json(destination / 'metadata.json', metadata)
    return metadata


def finalize():
    frozen, repeats = freeze_selection()
    missing = [job_id(job) for job in repeats if not (job_directory(job) / 'summary.json').exists()]
    if missing:
        print(json.dumps({'status': 'selection_frozen_repeats_queued', 'unfinished_repeats': missing}), flush=True)
        return
    evaluations = []
    for selection in frozen['selections']:
        for length, record in selection['per_window'].items():
            evaluations.append(evaluate(record, f'window_{length}_seed_42'))
        overall = selection['overall']
        evaluations.append(evaluate(overall, 'overall_seed_42'))
        for seed in (123, 2026):
            job = chosen_job(overall, seed, 'selected_repeat')
            record = json_read(job_directory(job) / 'summary.json')
            evaluations.append(evaluate(record, f'overall_seed_{seed}'))
    summaries = []
    for n in (2, 4):
        scores = [record['extrapolation_nrmse'] for record in evaluations if record['n'] == n and record['label'].startswith('overall_')]
        summaries.append({'n': n, 'seeds': 3, 'mean_nrmse': float(np.mean(scores)),
                          'sample_std_nrmse': float(np.std(scores, ddof=1)), 'all_seed_nrmse': scores})
    atomic_json(BASE / 'evaluation_summary.json', {'status': 'complete', 'overall': summaries,
                'evaluations': evaluations, 'selection_freeze_sha256': digest(BASE / 'selection_frozen.json')})
    print(json.dumps({'status': 'evaluation_complete', 'overall': summaries}), flush=True)


def smoke():
    directory = Path(tempfile.mkdtemp(prefix='msd_lstm_expanded_smoke_'))
    job = {'n': 2, 'window': 40, 'config': {'depth': 2, 'width': 32, 'lr': .001}, 'seed': 42, 'epochs': 2, 'phase': 'smoke'}
    uninterrupted = train(job, directory / 'uninterrupted', save_every=1)
    paused = train(job, directory / 'resumed', stop_after=1, save_every=1)
    if paused['status'] != 'paused':
        raise AssertionError('Smoke interruption did not pause.')
    resumed = train(job, directory / 'resumed', save_every=1)
    for name in ('checkpoint.pt', 'resume.pt'):
        first = torch.load(directory / 'uninterrupted' / name, map_location='cpu', weights_only=False)
        second = torch.load(directory / 'resumed' / name, map_location='cpu', weights_only=False)
        for key in first['model_state']:
            torch.testing.assert_close(first['model_state'][key], second['model_state'][key], rtol=0, atol=0)
    for name in ('best_validation_nrmse', 'common_validation_nrmse', 'selected_checkpoint_training_nrmse'):
        if uninterrupted[name] != resumed[name]:
            raise AssertionError(f'Resume mismatch: {name}')
    result = {'status': 'passed', 'resume_parameter_difference': 0, 'directory': str(directory),
              'window_samples': 40, 'epochs': 2, 'test_data_accessed': False}
    atomic_json(directory / 'smoke_result.json', result)
    print(json.dumps(result), flush=True)


def handle_signal(signum, frame):
    global STOP
    STOP = True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=['prepare', 'status', 'worker', 'extend-windows', 'finalize', 'smoke'])
    parser.add_argument('--dofs', nargs='+', type=int, choices=[2, 4], default=[2, 4])
    parser.add_argument('--windows', nargs='+', type=int, choices=[20, 40, 80], default=[20, 40, 80])
    parser.add_argument('--max-jobs', type=int, default=0)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    signal.signal(signal.SIGTERM, handle_signal)
    signal.signal(signal.SIGINT, handle_signal)
    {'prepare': prepare, 'status': status, 'worker': lambda: worker(args), 'extend-windows': extend_windows,
     'finalize': finalize, 'smoke': smoke}[args.command]()


if __name__ == '__main__':
    main()
