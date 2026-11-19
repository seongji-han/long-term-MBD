import argparse
import contextlib
import hashlib
import json
import signal
import sys
import time
import warnings
from importlib.metadata import version
from pathlib import Path

import cvxpy as cp
import numpy as np
import pysindy as ps

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from methods.sindy import (
    Custom_A, Custom_A_VT, Custom_vel, Custom_vel_VT,
    SINDyPI_library, SINDyPI_library_single, SINDyPI_library_VT,
)
from methods.sindy_rollout import candidate_features, target_rows

CASES = {
    'sp_clean': ('single_pendulum/damped0.3_clean', 'single_pendulum'),
    'dp_weak': ('double_pendulum/weak/clean', 'double_pendulum'),
    'dp_moderate': ('double_pendulum/moderate/clean', 'double_pendulum'),
    'dp_strong': ('double_pendulum/strong/clean', 'double_pendulum'),
    'vt': ('VT/clean', 'VT'),
    **{f'noise{n}': (f'single_pendulum/damped0.3_noise{n}%', 'single_pendulum')
       for n in (10, 20, 30, 40)},
}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def prepare(case):
    relative, system = CASES[case]
    path = ROOT / 'data' / relative
    t = np.loadtxt(path / 'input_train.txt', skiprows=1).reshape(-1)
    y = np.loadtxt(path / 'output_train.txt', skiprows=1)
    columns, derivatives = {
        'single_pendulum': ([0, 1], [1, 2]),
        'double_pendulum': ([0, 3, 1, 4], [1, 4, 2, 5]),
        'VT': ([0, 3, 6, 1, 4, 7], [1, 4, 7, 2, 5, 8]),
    }[system]
    x, dx_argument = y[:, columns], y[:, derivatives]
    if system == 'single_pendulum':
        d = SINDyPI_library_single(t)
        library = d + ps.FourierLibrary(n_frequencies=4) * d
    else:
        a = Custom_A_VT() if system == 'VT' else Custom_A()
        v = Custom_vel_VT() if system == 'VT' else Custom_vel()
        d = SINDyPI_library_VT(t) if system == 'VT' else SINDyPI_library(t)
        library = d + a * v + a * d
    library.fit(x)
    theta = np.asarray(library.transform(x))
    derivative = np.asarray(ps.FiniteDifference(drop_endpoints=False)._differentiate(x, t))
    if system == 'VT':
        derivative = derivative[:, 3:]
    manual = candidate_features(x, derivative, system, 4)
    np.testing.assert_allclose(theta, manual, rtol=1e-13, atol=2e-12)
    expected_count = {'single_pendulum': 34, 'double_pendulum': 154, 'VT': 363}[system]
    if theta.shape != (len(t), expected_count) or not np.isfinite(theta).all():
        raise ValueError(f'Invalid training candidate matrix for {case}')
    record = {
        'case': case,
        'data_directory': 'data/' + relative,
        'training_input_sha256': sha(path / 'input_train.txt'),
        'training_output_sha256': sha(path / 'output_train.txt'),
        'training_samples': len(t),
        'training_interval': [float(t[0]), float(t[-1])],
        'candidate_count': expected_count,
        'target_rows': target_rows(system),
        'candidate_matrix_max_abs_difference': float(np.max(np.abs(theta - manual))),
        'optimizer': {'threshold': 1e-4, 'tol': 1e-5, 'thresholder': 'l1',
                      'max_iter': 6000, 'normalize_columns': False},
        'training_derivative': 'Original SINDyPILibrary finite differences',
        'fitting_performed': False,
        'pysindy_version': version('pysindy'),
        'cvxpy_version': version('cvxpy'),
    }
    return t, x, dx_argument, library, theta, record


def fit_noise_row(theta):
    xi = cp.Variable(34)
    problem = cp.Problem(
        cp.Minimize(cp.sum_squares(theta[:, 1] - theta @ xi) + 1e-4 * cp.norm1(xi)),
        [xi[1] == 0.],
    )
    attempts = []
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter('always')
        try:
            problem.solve(max_iter=6000, eps_abs=1e-5, eps_rel=1e-5)
            attempts.append({'solver': problem.solver_stats.solver_name,
                             'status': problem.status,
                             'iterations': problem.solver_stats.num_iters})
        except Exception as exc:
            attempts.append({'solver': 'CVXPY original default',
                             'status': 'numerical_failure', 'error': str(exc)})
        if problem.status != cp.OPTIMAL or xi.value is None or not np.isfinite(xi.value).all():
            try:
                problem.solve(solver=cp.ECOS, max_iters=6000,
                              abstol=1e-5, reltol=1e-5, feastol=1e-5)
                attempts.append({'solver': 'ECOS', 'status': problem.status,
                                 'iterations': problem.solver_stats.num_iters,
                                 'reason': 'Numerical recovery of the unchanged convex objective'})
            except Exception as exc:
                attempts.append({'solver': 'ECOS', 'status': 'numerical_failure',
                                 'error': str(exc)})
    record = {'solver_attempts': attempts, 'solver_status': problem.status,
              'fit_warnings': [str(w.message) for w in captured]}
    if problem.status != cp.OPTIMAL or xi.value is None or not np.isfinite(xi.value).all():
        return None, record
    return np.asarray(xi.value).reshape(1, -1).copy(), record


def _timeout(signum, frame):
    raise TimeoutError('Prespecified 600-second fitting limit reached')


@contextlib.contextmanager
def fit_deadline(enabled):
    enabled = enabled and hasattr(signal, 'SIGALRM')
    if not enabled:
        yield
        return
    previous_handler = signal.signal(signal.SIGALRM, _timeout)
    signal.alarm(600)
    try:
        yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous_handler)


def run_case(case, output, check_only=False):
    destination = Path(output) / case
    destination.mkdir(parents=True, exist_ok=True)
    summary_path = destination / ('check.json' if check_only else 'summary.json')
    coefficient_path = destination / 'coefficients.npz'
    if not check_only and coefficient_path.exists():
        raise FileExistsError(f'Refusing to overwrite fitted coefficients: {coefficient_path}')
    t, x, dx_argument, library, theta, record = prepare(case)
    if check_only:
        record['status'] = 'candidate_matrix_verified_without_fitting'
        summary_path.write_text(json.dumps(record, indent=2) + '\n')
        return record
    rows = record['target_rows']
    record['fitting_performed'] = True
    record['fit_target_rows'] = [1] if case.startswith('noise') else (
        list(range(34)) if case == 'sp_clean' else rows
    )
    start = time.perf_counter()
    coefficients = None
    try:
        if case.startswith('noise'):
            coefficients, solve_record = fit_noise_row(theta)
            record.update(solve_record)
            record['optimizer']['intercept'] = False
            record['objective'] = 'sum_squares(Theta[:,1]-Theta@xi)+1e-4*norm1(xi), xi[1]=0'
        else:
            settings = dict(record['optimizer'])
            if case != 'sp_clean':
                settings['model_subset'] = rows
            record['optimizer'] = settings
            if case == 'sp_clean':
                np.random.seed(42)
            model = ps.SINDy(optimizer=ps.SINDyPI(**settings), feature_library=library)
            log_path = destination / 'training_log.txt'
            with log_path.open('w') as log, contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
                with warnings.catch_warnings(record=True) as captured, fit_deadline(case.startswith('dp_')):
                    warnings.simplefilter('always')
                    model.fit(x, t=t, x_dot=dx_argument, quiet=False)
                record['fit_warnings'] = [str(w.message) for w in captured]
            coefficients = np.asarray(model.coefficients())
            if case == 'vt':
                coefficients = coefficients[rows]
            log_text = log_path.read_text()
            record['solver_failed_log_present'] = 'Solver failed' in log_text or 'Infeasible solve' in log_text
        record['fit_seconds'] = time.perf_counter() - start
        if coefficients is None or not np.isfinite(coefficients).all():
            record['status'] = 'fit_failed'
        else:
            selected = coefficients if coefficients.shape[0] == len(rows) else coefficients[rows]
            record['selected_row_l1_norms'] = np.sum(np.abs(selected), axis=1).tolist()
            record['training_relation_nrmse'] = (
                np.linalg.norm(theta @ selected.T - theta[:, rows], axis=0)
                / np.linalg.norm(theta[:, rows], axis=0)
            ).tolist()
            record['status'] = 'fit_completed' if np.all(np.max(np.abs(selected), axis=1) > 0) else 'fit_failed_zero_target_row'
            if case == 'vt' and record.get('solver_failed_log_present'):
                record['status'] = 'fit_failed'
            np.savez_compressed(coefficient_path, coefficients=coefficients,
                                target_rows=rows,
                                original_displayed_feature_names=library.get_feature_names())
            record['coefficient_sha256'] = sha(coefficient_path)
            record['coefficient_shape'] = list(coefficients.shape)
    except Exception as exc:
        record.update(status='fit_failed', error=str(exc), fit_seconds=time.perf_counter() - start)
    summary_path.write_text(json.dumps(record, indent=2) + '\n')
    return record


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--cases', nargs='+', choices=tuple(CASES), default=list(CASES))
    parser.add_argument('--output', '--output-dir', type=Path, default=ROOT / 'results' / 'sindy_refit')
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args(argv)
    records = [run_case(case, args.output, args.check_only) for case in args.cases]
    for record in records:
        print(json.dumps({'case': record['case'], 'status': record['status']}, indent=2))
    if any(record['status'].startswith('fit_failed') for record in records):
        raise RuntimeError('One or more SINDy refits failed; see per-case summary.json.')
    return records


if __name__ == '__main__':
    main()
