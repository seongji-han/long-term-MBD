import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import time
import traceback

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_json(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--method', choices=['PINN', 'NeuralODE'], required=True)
    parser.add_argument('--amendment', type=Path, required=True)
    args = parser.parse_args()
    amendment = args.amendment.resolve()
    if amendment.parent != ROOT / 'amendments' or not amendment.name.startswith('004'):
        raise ValueError('The registered N6 amendment must be supplied.')
    json.loads(amendment.read_text())
    data_file = ROOT / 'data' / 'chain_N6.npz'
    data_meta = json.loads((ROOT / 'data' / 'chain_N6_metadata.json').read_text())
    validation = json.loads((ROOT / 'data' / 'chain_N6_validation.json').read_text())
    if data_meta['dof'] != 6 or validation['dof'] != 6 or validation['status'] != 'passed':
        raise ValueError('Validated N6 reference data is required.')
    if data_meta['file_sha256'] != digest(data_file):
        raise ValueError('N6 reference data hash mismatch.')
    destination = ROOT / 'results' / args.method / 'N6'
    destination.mkdir(parents=True, exist_ok=True)
    lock = (destination / 'execution.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    status_file = destination / 'run_status.json'
    status = {'status': 'running', 'method': args.method, 'dof': 6,
              'pid': os.getpid(), 'started_unix': time.time(),
              'amendment': str(amendment.relative_to(ROOT)),
              'amendment_sha256': digest(amendment),
              'data_sha256': digest(data_file), 'training_threads': 2,
              'evaluation_seeds': [42, 123, 2026]}
    save_json(status_file, status)
    print(json.dumps(status), flush=True)
    try:
        if args.method == 'PINN':
            import pinn
            pinn.train_all([6])
            pinn.evaluate([6])
        else:
            import neural_ode
            neural_ode.run_case(6, ROOT / 'results' / 'NeuralODE', iterations=3000, smoke=False)
        scores = []
        for seed in (42, 123, 2026):
            folder = destination / f'seed_{seed}'
            prediction_file = folder / 'prediction.npz'
            metadata_file = folder / 'metadata.json'
            metadata = json.loads(metadata_file.read_text())
            with np.load(prediction_file, allow_pickle=False) as saved:
                times = saved['time']
                reference = saved['reference']
                prediction = saved['prediction']
            external = times > 5.
            if external.sum() != 3000 or reference.shape != prediction.shape or prediction.shape[1] != 6:
                raise ValueError('Unexpected N6 prediction shape or target interval.')
            if not np.isfinite(prediction).all():
                raise ValueError('Nonfinite N6 predictions.')
            score = float(np.linalg.norm(prediction[external] - reference[external]) /
                          np.linalg.norm(reference[external]))
            scores.append({'seed': seed, 'extrapolation_nrmse': score,
                           'primary_target_samples': int(external.sum()),
                           'prediction_sha256': digest(prediction_file),
                           'metadata_sha256': digest(metadata_file)})
        values = [row['extrapolation_nrmse'] for row in scores]
        status.update(status='complete', completed_unix=time.time(), evaluations=scores,
                      mean_nrmse=float(np.mean(values)), sample_std_nrmse=float(np.std(values, ddof=1)))
        save_json(status_file, status)
        print(json.dumps(status), flush=True)
    except BaseException as error:
        status.update(status='interrupted' if isinstance(error, KeyboardInterrupt) else 'failed',
                      error_type=type(error).__name__, error=str(error), traceback=traceback.format_exc())
        save_json(status_file, status)
        raise
    finally:
        fcntl.flock(lock, fcntl.LOCK_UN)
        lock.close()


if __name__ == '__main__':
    main()
