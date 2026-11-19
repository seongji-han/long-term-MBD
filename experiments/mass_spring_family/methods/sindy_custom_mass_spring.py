import os
for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[name] = '2'

import contextlib
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import time
import warnings

import cvxpy as cp
import numpy as np
import pysindy as ps
from importlib.metadata import version

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / 'results' / 'SINDy_PI_custom'
DOFS = (2, 4)
SETTINGS = {'threshold': 1e-4, 'tol': 1e-5, 'thresholder': 'l1', 'max_iter': 6000,
            'normalize_columns': False, 'model_subset': [0]}


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def neighbors(n, i):
    return [j for j in (i-1, i+1) if 0 <= j < n]


def feature_names(n, i):
    result = ['1', f'q{i+1}', f'q{i+1}^3', f'v{i+1}']
    for j in neighbors(n, i):
        result.extend([f'(q{j+1}-q{i+1})', f'(q{j+1}-q{i+1})^3', f'(v{j+1}-v{i+1})'])
    return result


def features(q, v, i):
    q, v = np.asarray(q), np.asarray(v)
    if q.shape != v.shape or q.ndim != 2:
        raise ValueError('q and v must be equal two-dimensional arrays.')
    columns = [np.ones(len(q)), q[:, i], q[:, i]**3, v[:, i]]
    for j in neighbors(q.shape[1], i):
        delta = q[:, j]-q[:, i]
        columns.extend([delta, delta**3, v[:, j]-v[:, i]])
    return np.column_stack(columns)


def scalar_features(q, v, i):
    values = []
    for position, velocity in zip(q, v):
        row = [1., position[i], position[i]*position[i]*position[i], velocity[i]]
        for j in neighbors(len(position), i):
            displacement = position[j]-position[i]
            row.extend([displacement, displacement*displacement*displacement, velocity[j]-velocity[i]])
        values.append(row)
    return np.asarray(values)


def load_data(n):
    with np.load(ROOT/'data'/f'chain_N{n}.npz', allow_pickle=False) as source:
        return {key: source[key] for key in source.files}


def register():
    path = ROOT/'amendments'/'002_custom_physical_library.json'
    record = {
        'recorded_at': datetime.now(timezone.utc).isoformat(),
        'method': 'SINDy-PI with locally customized mechanical candidate libraries',
        'degrees_of_freedom': list(DOFS),
        'author_authorization': 'Use customized candidates similar in physical-prior principle to the existing dynamical examples and the original SINDy-PI implementation; follow-up restricted to 2 and 4 DOF.',
        'provenance': 'This is an author-approved follow-up after the original global-polynomial results were known. This complete candidate rule is frozen before any follow-up fitting or scoring.',
        'original_results_preserved': True,
        'original_protocol_unchanged': True,
        'optimizer': 'pysindy.SINDyPI', 'optimizer_settings': SETTINGS,
        'library_input': 'Explicit, independently checked custom design matrices passed to the actual SINDyPI optimizer.',
        'lhs': 'One acceleration derivative a_i, estimated from training v_i using the same second-order finite-difference operator as the initial run.',
        'rhs': ['1', 'q_i', 'q_i^3', 'v_i', '(q_j-q_i) for neighboring j', '(q_j-q_i)^3 for neighboring j', '(v_j-v_i) for neighboring j'],
        'physical_prior': 'Known local chain connectivity; on-site and connecting linear/cubic spring-force candidates; on-site and relative linear damping candidates; constant diagonal masses. Coefficients are learned, not supplied.',
        'unused_possible_terms': 'A constant force, nonlinear connecting springs, and relative damping are allowed even though absent from the generated reference system.',
        'implicit_representation': 'Affine in each acceleration, with that acceleration as the implicit LHS and its fitted RHS coefficient constrained to zero.',
        'prediction': 'Causal one-step hold from previous measured positions and velocities. No acceleration or derivative estimates are RHS inputs for this mass-spring candidate set.',
        'common_start_index': 20, 'training_end': 5., 'evaluation_end': 20.,
        'hyperparameter_search': False, 'threshold_tuning': False,
        'test_use': 'Fit all N=2 and N=4 rows before test evaluation. No follow-up configuration selection by test error.',
        'source_sha256': digest(Path(__file__)),
        'data_sha256': {str(n): digest(ROOT/'data'/f'chain_N{n}.npz') for n in DOFS},
        'candidate_names': {str(n): {str(i): feature_names(n, i) for i in range(n)} for n in DOFS},
    }
    if path.exists():
        old = json.loads(path.read_text())
        for key in record:
            if key not in ('recorded_at', 'source_sha256') and old[key] != record[key]:
                raise RuntimeError('Registered follow-up settings differ from the current source.')
        registered_sources = [old['source_sha256']] + [item['source_sha256'] for item in old.get('implementation_revisions', [])]
        if record['source_sha256'] not in registered_sources:
            raise RuntimeError('The current source revision is not registered.')
        return old
    write_json(path, record)
    return record


def fit_one(n, i, data):
    directory = OUTPUT/f'N{n}'/f'row_{i}'
    directory.mkdir(parents=True, exist_ok=True)
    coefficient_path = directory/'coefficients.npz'
    if coefficient_path.exists():
        record = json.loads((directory/'fit.json').read_text())
        if record['optimizer_settings'] != SETTINGS or record['coefficient_sha256'] != digest(coefficient_path):
            raise RuntimeError('Existing row settings or coefficient hash differ.')
        return record
    q, v, t = data['q_train'], data['v_train'], data['t_train']
    rhs = features(q, v, i)
    independent = scalar_features(q, v, i)
    np.testing.assert_allclose(rhs, independent, rtol=2e-14, atol=2e-14)
    x = np.concatenate([q, v], axis=1)
    derivatives = np.asarray(ps.FiniteDifference(order=2, drop_endpoints=False)._differentiate(x, t))
    theta = np.column_stack([derivatives[:, n+i], rhs])
    optimizer = ps.SINDyPI(**SETTINGS)
    solve_records = []
    solve = cp.Problem.solve
    def record_solve(problem, *args, **kwargs):
        try:
            value = solve(problem, *args, **kwargs)
        except Exception as exc:
            solve_records.append({'status': 'error', 'error': str(exc)})
            raise
        solve_records.append({'status': problem.status, 'solver': problem.solver_stats.solver_name,
                              'iterations': problem.solver_stats.num_iters, 'objective_value': float(problem.value)})
        return value
    started = time.perf_counter()
    try:
        cp.Problem.solve = record_solve
        with warnings.catch_warnings(record=True) as caught, contextlib.redirect_stdout(io.StringIO()) as captured:
            warnings.simplefilter('always')
            optimizer.fit(theta, theta)
    finally:
        cp.Problem.solve = solve
    elapsed = time.perf_counter()-started
    coefficients = np.asarray(optimizer.coef_[0])
    if not solve_records or solve_records[-1]['status'] != cp.OPTIMAL:
        raise RuntimeError(f'Unsuccessful original SINDyPI solve: N={n}, row={i}, {solve_records}')
    if not np.isfinite(coefficients).all() or abs(coefficients[0]) > SETTINGS['tol']:
        raise RuntimeError('Invalid fitted coefficients or nonzero constrained self coefficient.')
    np.savez_compressed(coefficient_path, coefficients=coefficients,
                        feature_names=np.asarray([f'a{i+1}']+feature_names(n, i)))
    residual = theta[:, 0]-rhs @ coefficients[1:]
    singular = np.linalg.svd(rhs, compute_uv=False)
    record = {'dof': n, 'mass_index': i, 'rhs_candidate_count': rhs.shape[1],
              'total_candidate_count': theta.shape[1], 'feature_names': [f'a{i+1}']+feature_names(n, i),
              'optimizer_class': type(optimizer).__module__+'.'+type(optimizer).__name__,
              'optimizer_settings': SETTINGS, 'self_coefficient': float(coefficients[0]),
              'training_relation_nrmse': float(np.linalg.norm(residual)/np.linalg.norm(theta[:, 0])),
              'feature_independent_check_max_abs_difference': float(np.max(np.abs(rhs-independent))),
              'rhs_rank': int(np.linalg.matrix_rank(rhs)), 'rhs_singular_values': singular.tolist(),
              'training_seconds': elapsed, 'solver_calls': solve_records,
              'warnings': [str(item.message) for item in caught], 'optimizer_stdout': captured.getvalue(),
              'coefficient_sha256': digest(coefficient_path), 'normalization': 'none',
              'data_sha256': digest(ROOT/'data'/f'chain_N{n}.npz')}
    write_json(directory/'fit.json', record)
    return record


def load_coefficients(n):
    result = []
    for i in range(n):
        with np.load(OUTPUT/f'N{n}'/f'row_{i}'/'coefficients.npz', allow_pickle=False) as source:
            result.append(source['coefficients'])
    return result


def predict(q, v, coefficients):
    index = np.arange(20, len(q))
    prediction = np.column_stack([features(q[index-1], v[index-1], i) @ coefficient[1:]
                                  for i, coefficient in enumerate(coefficients)])
    return index, prediction


def metric(prediction, reference):
    if not np.isfinite(prediction).all():
        raise ValueError('Nonfinite prediction.')
    return {'joint_nrmse': float(np.linalg.norm(prediction-reference)/np.linalg.norm(reference)),
            'component_nrmse': (np.linalg.norm(prediction-reference, axis=0)/np.linalg.norm(reference, axis=0)).tolist(),
            'samples': len(reference), 'full_horizon_finite': True}


def audit_case(n, data, coefficients):
    q, v = data['q_valid'].copy(), data['v_valid'].copy()
    index, base = predict(q, v, coefficients)
    cut = 450
    q[cut:] += np.random.default_rng(712).normal(size=q[cut:].shape)
    v[cut:] += np.random.default_rng(713).normal(size=v[cut:].shape)
    _, altered = predict(q, v, coefficients)
    np.testing.assert_array_equal(base[index <= cut], altered[index <= cut])
    independent = np.column_stack([scalar_features(data['q_test'][:-1], data['v_test'][:-1], i)[19:] @ coefficient[1:]
                                   for i, coefficient in enumerate(coefficients)])
    _, predicted = predict(data['q_test'], data['v_test'], coefficients)
    np.testing.assert_allclose(independent, predicted, rtol=2e-13, atol=2e-13)
    known_rows, errors = [], []
    for i, coefficient in enumerate(coefficients):
        known = [0., 0., -4., -1., -.05]
        for _ in neighbors(n, i):
            known.extend([1., 0., 0.])
        known = np.asarray(known)
        known_rows.append(known.tolist())
        errors.append({'mass_index': i, 'maximum_absolute_coefficient_error': float(np.max(np.abs(coefficient-known))),
                       'relative_l2_coefficient_error': float(np.linalg.norm(coefficient-known)/np.linalg.norm(known))})
    return {'causality_check': 'passed', 'perturbation_cut_index': cut,
            'independent_prediction_max_abs_difference': float(np.max(np.abs(independent-predicted))),
            'coefficients_reloaded_from_saved_files': True,
            'known_coefficient_diagnostic_after_all_fits': True,
            'known_coefficients_used_for_prediction': False,
            'known_coefficients_in_candidate_order': known_rows, 'coefficient_diagnostics': errors}


def evaluate_case(n):
    data, coefficients = load_data(n), load_coefficients(n)
    records = {}
    directory = OUTPUT/f'N{n}'
    for split in ('train', 'valid', 'test'):
        started = time.perf_counter()
        indices, prediction = predict(data[f'q_{split}'], data[f'v_{split}'], coefficients)
        elapsed = time.perf_counter()-started
        t, reference = data[f't_{split}'][indices], data[f'a_{split}'][indices]
        records[split] = metric(prediction, reference)
        if split == 'test':
            records['extrapolation'] = metric(prediction[t > 5.], reference[t > 5.])
            records['interpolation'] = metric(prediction[t <= 5.], reference[t <= 5.])
            records['inference_seconds'] = elapsed
            target = directory/'seed_42'
            target.mkdir(exist_ok=True)
            np.savez_compressed(target/'prediction.npz', time=t, reference=reference, prediction=prediction,
                                target_indices=indices, observation_indices=indices-1)
            old_path = ROOT/'results'/'SINDy_PI'/f'N{n}'/'seed_42'/'prediction.npz'
            with np.load(old_path, allow_pickle=False) as old:
                np.testing.assert_array_equal(t, old['time'])
                np.testing.assert_array_equal(reference, old['reference'])
                records['original_global_library_extrapolation'] = metric(old['prediction'][t > 5.], reference[t > 5.])
            records['acceleration_persistence_extrapolation'] = metric(data['a_test'][indices-1][t > 5.], reference[t > 5.])
        else:
            np.savez_compressed(directory/f'{split}_prediction.npz', time=t, reference=reference, prediction=prediction)
    audit = audit_case(n, data, coefficients)
    write_json(directory/'completion_audit.json', audit)
    metadata = {'method': 'SINDy_PI_custom', 'dof': n, 'deterministic': True, 'seed': 42,
                'candidate_rule': 'Local mechanical candidates fixed by amendment 002_custom_physical_library.json',
                'prediction_protocol': 'Previous observed q and v; one-step hold, no autonomous rollout.',
                'test_evaluated_after_all_fits': True, 'scores': records, 'audit': audit}
    write_json(directory/'seed_42'/'metadata.json', metadata)
    return metadata


def main():
    if version('pysindy') != '1.7.2':
        raise RuntimeError('The original implementation requires pysindy==1.7.2.')
    registration = register()
    fit_records = {}
    for n in DOFS:
        data = load_data(n)
        fit_records[str(n)] = [fit_one(n, i, data) for i in range(n)]
        print(json.dumps({'dof': n, 'rows_fitted': n, 'fit_complete': True}), flush=True)
    write_json(OUTPUT/'all_fits_complete.json', {'degrees_of_freedom': list(DOFS),
               'all_fits_completed_before_test': True, 'completed_at': datetime.now(timezone.utc).isoformat(),
               'amendment_sha256': digest(ROOT/'amendments'/'002_custom_physical_library.json')})
    evaluations = [evaluate_case(n) for n in DOFS]
    summary = {'registration': registration, 'fits': fit_records, 'evaluations': evaluations,
               'versions': {name: version(name) for name in ('numpy', 'pysindy', 'cvxpy', 'osqp')},
               'previous_experiment_outputs_modified': False}
    write_json(ROOT/'analysis'/'custom_sindy_summary.json', summary)
    write_json(OUTPUT/'evaluation_summary.json', evaluations)
    print(json.dumps({str(item['dof']): item['scores']['extrapolation'] for item in evaluations}), flush=True)


if __name__ == '__main__':
    main()
