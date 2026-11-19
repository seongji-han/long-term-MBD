import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import traceback

import numpy as np
import torch

import lstm_expanded_grid as core
from mlp_lstm import ROOT, load_development


BASE = ROOT / 'results' / 'LSTM_family_246'
SOURCE = ROOT / 'results' / 'LSTM_expanded'
PARTIAL = ROOT / 'results' / 'LSTM_partial_20261119' / 'selection_frozen.json'
core.BASE = BASE
CHILDREN = []
STOP = False


def job(n, config, seed=42, phase='family_grid'):
    return {'n': n, 'window': 20, 'config': config, 'seed': seed,
            'epochs': 2000, 'phase': phase}


def prepare():
    amendments = sorted((ROOT / 'amendments').glob('004*.json'))
    if len(amendments) != 1:
        raise RuntimeError('Exactly one registered amendment 004 is required.')
    if not (ROOT / 'data' / 'chain_N6.npz').exists():
        raise RuntimeError('The registered 6-DOF data must exist before training.')
    partial = core.json_read(PARTIAL)
    pools = {}
    for n in (2, 4):
        records = []
        for identity, hashes in partial['trial_hashes'].items():
            if not identity.startswith(f'N{n}_'):
                continue
            source = SOURCE / 'trials' / identity
            assert core.digest(source / 'summary.json') == hashes['summary_sha256']
            record = core.json_read(source / 'summary.json')
            assert record['status'] == 'complete' and record['epochs_completed'] == 2000
            records.append(record)
        pools[n] = sorted((r['config']['depth'], r['config']['width'], r['config']['lr']) for r in records)
    if pools[2] != pools[4] or len(pools[2]) != 13:
        raise RuntimeError('Completed 2/4-DOF candidate pools must be the same 13 configurations.')
    configs = [dict(depth=d, width=w, lr=lr) for d, w, lr in pools[2]]
    jobs = [job(6, config) for config in configs]
    anchors = []
    for selection in partial['selections']:
        record = selection['overall']
        n = record['n']
        seed42 = job(n, record['config'], phase='fixed_existing_selection')
        source = SOURCE / 'trials' / core.job_id(seed42)
        destination = core.job_directory(seed42)
        destination.mkdir(parents=True, exist_ok=True)
        core.verify_record(record, seed42, load_development(n, 'LSTM', 20))
        assert core.digest(source / 'checkpoint.pt') == record['checkpoint_sha256']
        for name in ('checkpoint.pt', 'summary.json', 'history.npz'):
            if (destination / name).exists():
                assert core.digest(destination / name) == core.digest(source / name)
            else:
                shutil.copy2(source / name, destination / name)
        anchors.append(record)
        jobs += [job(n, record['config'], seed, 'fixed_structure_repeat') for seed in (123, 2026)]
    manifest = {'amendment_path': str(amendments[0].relative_to(ROOT)),
                'amendment_sha256': core.digest(amendments[0]),
                'source_partial_selection_sha256': core.digest(PARTIAL),
                'candidate_configs': configs, 'jobs': jobs, 'fixed_existing_selections': anchors,
                'data_sha256': {str(n): core.digest(ROOT / 'data' / f'chain_N{n}.npz') for n in (2, 4, 6)},
                'common_validation_start_index': 80, 'window_samples': 20,
                'selection_rule': 'Smallest parameter count within 1% relative of minimum common validation NRMSE.',
                'provenance': 'The 13-candidate pool and 2/4-DOF selections were fixed before generating or evaluating the 6-DOF experiment. Original 2/4-DOF seed42 test scores were already known.'}
    path = BASE / 'manifest.json'
    if path.exists() and core.json_read(path) != manifest:
        raise RuntimeError('Existing family manifest differs from the requested settings.')
    core.atomic_json(path, manifest)
    return manifest


def queue():
    jobs = core.json_read(BASE / 'manifest.json')['jobs']
    repeat_path = BASE / 'n6_repeat_jobs.json'
    if repeat_path.exists():
        jobs += core.json_read(repeat_path)['jobs']
    return jobs


def stop(signum, frame):
    global STOP
    STOP = True
    core.STOP = True
    for process in CHILDREN:
        if process.poll() is None:
            process.terminate()


def worker():
    for current in queue():
        if STOP:
            return
        directory = core.job_directory(current)
        if (directory / 'summary.json').exists():
            continue
        handle = core.acquire(current)
        if handle is None:
            continue
        try:
            if (directory / 'summary.json').exists():
                continue
            print(json.dumps({'status': 'started', 'job': core.job_id(current), 'pid': os.getpid()}), flush=True)
            result = core.train(current)
            print(json.dumps({'status': result['status'], 'job': core.job_id(current)}), flush=True)
        except Exception as error:
            core.atomic_json(directory / 'failure.json', {'job': current, 'error': str(error),
                             'error_type': type(error).__name__, 'traceback': traceback.format_exc()})
            raise
        finally:
            core.release(handle)


def freeze():
    manifest = core.json_read(BASE / 'manifest.json')
    grid = [j for j in manifest['jobs'] if j['n'] == 6]
    missing = [core.job_id(j) for j in grid if not (core.job_directory(j) / 'summary.json').exists()]
    if missing:
        raise RuntimeError(f'N6 grid unfinished: {missing}')
    records = [core.json_read(core.job_directory(j) / 'summary.json') for j in grid]
    for r in records:
        assert r['status'] == 'complete' and r['epochs_completed'] == 2000
    selected = core.select(records)
    selections = [{'n': r['n'], 'overall': r} for r in manifest['fixed_existing_selections']]
    selections.append({'n': 6, 'overall': selected})
    frozen = {'status': 'frozen_before_n6_test_evaluation', 'selections': selections,
              'n6_completed_candidates': 13, 'n6_grid_records': records,
              'manifest_sha256': core.digest(BASE / 'manifest.json'),
              'selection_rule': manifest['selection_rule'],
              'new_test_used_for_model_selection': False,
              'prior_2_4_test_results_known_before_this_followup': True}
    destination = BASE / 'selection_frozen.json'
    if destination.exists() and core.json_read(destination) != frozen:
        raise RuntimeError('Frozen family selection differs from the existing record.')
    core.atomic_json(destination, frozen)
    core.atomic_json(BASE / 'n6_repeat_jobs.json', {'jobs': [job(6, selected['config'], s, 'selected_repeat') for s in (123, 2026)]})
    print(json.dumps({'status': 'selection_frozen', 'n6_config': selected['config'],
                      'n6_common_validation_nrmse': selected['common_validation_nrmse']}), flush=True)
    return frozen


def finalize():
    frozen = freeze()
    missing = [core.job_id(j) for j in queue() if not (core.job_directory(j) / 'summary.json').exists()]
    if missing:
        raise RuntimeError(f'Family training unfinished: {missing}')
    evaluations, overall = [], []
    for selection in frozen['selections']:
        scores = []
        for seed in (42, 123, 2026):
            current = job(selection['n'], selection['overall']['config'], seed)
            record = core.json_read(core.job_directory(current) / 'summary.json')
            assert core.digest(core.job_directory(current) / 'checkpoint.pt') == record['checkpoint_sha256']
            evaluation = core.evaluate(record, f'overall_seed_{seed}')
            evaluations.append(evaluation)
            scores.append(evaluation['extrapolation_nrmse'])
        overall.append({'n': selection['n'], 'seeds': 3, 'mean_nrmse': float(np.mean(scores)),
                        'sample_std_nrmse': float(np.std(scores, ddof=1)), 'all_seed_nrmse': scores,
                        'config': selection['overall']['config'], 'window_samples': 20})
    summary = {'status': 'complete', 'study': 'author-approved 2/4/6-DOF family follow-up',
               'full_80_candidate_expansion_complete': False, 'candidate_pool_size': 13,
               'overall': overall, 'evaluations': evaluations,
               'selection_freeze_sha256': core.digest(BASE / 'selection_frozen.json')}
    core.atomic_json(BASE / 'evaluation_summary.json', summary)
    print(json.dumps({'status': 'complete', 'overall': overall}), flush=True)


def status():
    counts = {'complete': 0, 'active': 0, 'paused': 0, 'pending': 0, 'failed': 0}
    details = []
    for current in queue():
        directory = core.job_directory(current)
        if (directory / 'summary.json').exists():
            state = 'complete'
        elif (directory / 'failure.json').exists():
            state = 'failed'
        elif core.active_owner(directory):
            state = 'active'
        elif (directory / 'progress.json').exists():
            state = 'paused'
        else:
            state = 'pending'
        counts[state] += 1
        if state in ('active', 'paused'):
            f = directory / 'progress.json'
            details.append({'job': core.job_id(current), 'state': state,
                            'progress': core.json_read(f) if f.exists() else None})
    value = {'counts': counts, 'details': details,
             'evaluation_complete': (BASE / 'evaluation_summary.json').exists()}
    print(json.dumps(value), flush=True)
    return value


def pool(stage):
    logs = BASE / 'logs'
    logs.mkdir(exist_ok=True)
    streams = []
    CHILDREN.clear()
    for index in range(4):
        stream = (logs / f'{stage}_worker{index}.log').open('a', buffering=1)
        streams.append(stream)
        CHILDREN.append(subprocess.Popen([sys.executable, '-u', __file__, 'worker'],
                                        stdout=stream, stderr=subprocess.STDOUT))
    print(json.dumps({'stage': stage, 'worker_pids': [p.pid for p in CHILDREN]}), flush=True)
    try:
        while any(p.poll() is None for p in CHILDREN):
            if STOP:
                for p in CHILDREN:
                    p.wait()
                raise KeyboardInterrupt
            time.sleep(1)
        codes = [p.returncode for p in CHILDREN]
        if any(codes):
            raise RuntimeError(f'Family worker exits: {codes}')
    finally:
        for stream in streams:
            stream.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=('prepare', 'train', 'worker', 'finalize', 'status'))
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    BASE.mkdir(parents=True, exist_ok=True)
    if args.command == 'prepare':
        prepare()
    elif args.command == 'worker':
        worker()
    elif args.command == 'finalize':
        finalize()
    elif args.command == 'status':
        status()
    else:
        with (BASE / 'orchestrator.lock').open('a+') as handle:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            handle.seek(0)
            handle.truncate()
            json.dump({'pid': os.getpid(), 'started_unix': time.time()}, handle)
            handle.flush()
            prepare()
            pool('grid_and_existing_repeats')
            freeze()
            pool('n6_selected_repeats')
            finalize()


if __name__ == '__main__':
    main()
