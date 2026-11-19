import os
for _name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_name] = '2'

import argparse
import hashlib
import json
import time
import warnings
from importlib.metadata import version
from pathlib import Path

import cvxpy as cp
import numpy as np
import pysindy as ps

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = json.loads((ROOT / 'protocol.json').read_text())
SETTINGS = PROTOCOL['grids']['SINDy_PI']


def clean_json(value):
    if isinstance(value, (np.floating, float)):
        return float(value) if np.isfinite(value) else str(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.ndarray):
        return clean_json(value.tolist())
    if isinstance(value, dict):
        return {str(k): clean_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean_json(v) for v in value]
    return value


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(clean_json(value), indent=2) + '\n')
    temporary.replace(path)


def nrms(prediction, reference):
    return {
        'joint_nrmse': float(np.linalg.norm(prediction-reference)/np.linalg.norm(reference)),
        'component_nrmse': np.linalg.norm(prediction-reference, axis=0)/np.linalg.norm(reference, axis=0),
        'samples': len(reference),
    }


def load_case(n):
    path = ROOT / 'data' / f'chain_N{n}.npz'
    with np.load(path, allow_pickle=False) as values:
        return {k: values[k] for k in values.files}


def state(data, split):
    return np.concatenate([data[f'q_{split}'], data[f'v_{split}']], axis=1)


def manual_polynomial(x, powers):
    out = np.ones((len(x), len(powers)), dtype=float)
    for column, power in enumerate(powers):
        for index in np.flatnonzero(power):
            out[:, column] *= x[:, index] ** int(power[index])
    return out


def prepare(n):
    data = load_case(n)
    x = state(data, 'train')
    t = data['t_train']
    polynomial = ps.PolynomialLibrary(degree=SETTINGS['polynomial_degree'], include_bias=True)
    polynomial.fit(x)
    poly = np.asarray(polynomial.transform(x))
    manual = manual_polynomial(x, polynomial.powers_)
    np.testing.assert_allclose(poly, manual, rtol=1e-14, atol=1e-14)
    derivative = np.asarray(ps.FiniteDifference(order=2, drop_endpoints=False)._differentiate(x, t))
    theta = np.concatenate([derivative, poly], axis=1)
    expected_derivative = np.concatenate([data['v_train'], data['a_train']], axis=1)
    singular = np.linalg.svd(theta, compute_uv=False)
    tolerance = singular[0] * max(theta.shape) * np.finfo(float).eps
    effective_rank = int(np.sum(singular > tolerance))
    positive = singular[singular > tolerance]
    names = [f'dq{i+1}/dt' for i in range(n)] + [f'dv{i+1}/dt' for i in range(n)]
    names += polynomial.get_feature_names([f'q{i+1}' for i in range(n)] + [f'v{i+1}' for i in range(n)])
    report = {
        'dof': n,
        'data_sha256': hashlib.sha256((ROOT/'data'/f'chain_N{n}.npz').read_bytes()).hexdigest(),
        'protocol_sha256': hashlib.sha256((ROOT/'protocol.json').read_bytes()).hexdigest(),
        'candidate_count': theta.shape[1],
        'training_samples': len(theta),
        'derivative_channels': 2*n,
        'target_rows': list(range(n, 2*n)),
        'candidate_polynomial_max_abs_difference': float(np.max(np.abs(poly-manual))),
        'training_derivative_relative_error': float(np.linalg.norm(derivative-expected_derivative)/np.linalg.norm(expected_derivative)),
        'singular_values': singular,
        'effective_rank': effective_rank,
        'rank_tolerance': tolerance,
        'condition_number': singular[0]/singular[-1],
        'effective_condition_number': positive[0]/positive[-1],
        'settings': SETTINGS,
        'library_generation_rule': 'All polynomial monomials of [q,v] up to total degree three, including a bias, preceded by all state derivative channels.',
        'prior_information': 'A polynomial mechanical-force prior is used for this known synthetic system. The same degree and generation rule are fixed for all system sizes.',
        'versions': {name: version(name) for name in ('numpy','scipy','pysindy','cvxpy','osqp','ecos')},
    }
    return data, polynomial, theta, names, report


def solve_row(theta, target):
    p = theta.shape[1]
    xi = cp.Variable(p)
    residual = theta[:, target] - theta @ xi
    problem = cp.Problem(cp.Minimize(cp.sum_squares(residual) + SETTINGS['threshold']*cp.norm1(xi)), [xi[target] == 0.])
    attempts = []
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter('always')
        start = time.perf_counter()
        try:
            problem.solve(max_iter=SETTINGS['max_iter'], eps_abs=SETTINGS['tol'], eps_rel=SETTINGS['tol'])
            attempts.append({'solver': problem.solver_stats.solver_name, 'status': problem.status, 'iterations': problem.solver_stats.num_iters, 'seconds': time.perf_counter()-start})
        except Exception as exc:
            attempts.append({'solver': 'CVXPY default OSQP', 'status': 'numerical_failure', 'error': str(exc), 'seconds': time.perf_counter()-start})
        if problem.status != cp.OPTIMAL or xi.value is None or not np.isfinite(xi.value).all():
            start = time.perf_counter()
            try:
                problem.solve(solver=cp.ECOS, max_iters=SETTINGS['max_iter'], abstol=SETTINGS['tol'], reltol=SETTINGS['tol'], feastol=SETTINGS['tol'])
                attempts.append({'solver': 'ECOS', 'status': problem.status, 'iterations': problem.solver_stats.num_iters, 'seconds': time.perf_counter()-start, 'reason': 'Numerical recovery of unchanged convex objective'})
            except Exception as exc:
                attempts.append({'solver': 'ECOS', 'status': 'numerical_failure', 'error': str(exc), 'seconds': time.perf_counter()-start})
    record = {'target_row': target, 'solver_attempts': attempts, 'warnings': [str(w.message) for w in captured]}
    if problem.status != cp.OPTIMAL or xi.value is None or not np.isfinite(xi.value).all():
        record['status'] = 'failed'
        return None, record
    coefficient = np.asarray(xi.value).copy()
    prediction = theta @ coefficient
    record.update(status='optimal', objective_value=float(problem.value), training_relation_nrmse=float(np.linalg.norm(prediction-theta[:, target])/np.linalg.norm(theta[:, target])), coefficient_l1_norm=float(np.sum(np.abs(coefficient))), coefficients_above_1e_6=int(np.sum(np.abs(coefficient)>1e-6)), self_coefficient=float(coefficient[target]))
    return coefficient, record


def causal_predict(x, t, coefficients, powers):
    t = np.asarray(t).reshape(-1)
    dt = np.median(np.diff(t))
    np.testing.assert_allclose(np.diff(t), dt, rtol=1e-10, atol=1e-14)
    target = np.arange(PROTOCOL['time']['common_start_index'], len(t))
    previous = target-1
    derivative = (3*x[previous]-4*x[previous-1]+x[previous-2])/(2*dt)
    theta = np.concatenate([derivative, manual_polynomial(x[previous], powers)], axis=1)
    return t[target], theta @ coefficients.T, target, derivative[:, x.shape[1]//2:]


def causality_check(data, coefficients, powers):
    x = state(data, 'valid')
    t = data['t_valid']
    cut = 450
    time1, pred1, target, _ = causal_predict(x, t, coefficients, powers)
    changed = x.copy()
    changed[cut:] += np.random.default_rng(775).normal(size=changed[cut:].shape)
    time2, pred2, target2, _ = causal_predict(changed, t, coefficients, powers)
    np.testing.assert_array_equal(time1, time2)
    np.testing.assert_array_equal(target, target2)
    np.testing.assert_array_equal(pred1[target<=cut], pred2[target<=cut])
    return {'future_perturbation_cut_index': cut, 'unchanged_prediction_targets_through_index': cut, 'status': 'passed'}


def train_case(n, output, reuse=False):
    destination = Path(output)/f'N{n}'
    destination.mkdir(parents=True, exist_ok=True)
    path = destination/'coefficients.npz'
    if path.exists():
        if not reuse:
            raise FileExistsError(path)
        return json.loads((destination/'selection.json').read_text())
    started = time.perf_counter()
    data, polynomial, theta, names, report = prepare(n)
    preparation_seconds = time.perf_counter()-started
    write_json(destination/'candidate_check.json', report)
    np.savez_compressed(destination/'feature_definition.npz', powers=polynomial.powers_, names=np.asarray(names), target_rows=np.arange(n, 2*n))
    coefficient_rows = []
    row_records = []
    fit_started = time.perf_counter()
    for target in range(n, 2*n):
        print(json.dumps({'dof': n, 'fit_target_row': target, 'candidate_count': theta.shape[1]}), flush=True)
        coefficient, row_record = solve_row(theta, target)
        row_records.append(row_record)
        write_json(destination/'fit_progress.json', {'dof': n, 'rows': row_records})
        if coefficient is None:
            raise RuntimeError(f'SINDy-PI fit failed at N={n}, row={target}')
        coefficient_rows.append(coefficient)
    training_seconds = time.perf_counter()-fit_started
    coefficients = np.asarray(coefficient_rows)
    np.savez_compressed(path, coefficients=coefficients, powers=polynomial.powers_, target_rows=np.arange(n, 2*n), feature_names=np.asarray(names))
    scores = {}
    for split in ('train','valid'):
        t, prediction, target, fd = causal_predict(state(data, split), data[f't_{split}'], coefficients, polynomial.powers_)
        reference = data[f'a_{split}'][target]
        scores[split] = nrms(prediction, reference)
        np.savez_compressed(destination/f'{split}_prediction.npz', time=t, reference=reference, prediction=prediction, baseline_backward_difference_hold=fd)
    causality = causality_check(data, coefficients, polynomial.powers_)
    selection = {'method':'SINDy_PI','dof':n,'selected_seed':42,'deterministic':True,'hyperparameter_search':False,'threshold_tuning':False,'candidate_count':theta.shape[1],'training_seconds':training_seconds,'preparation_seconds':preparation_seconds,'validation':scores['valid'],'training':scores['train'],'row_fits':row_records,'causality_check':causality,'protocol':'Continuing past state observations with second-order backward-difference derivative inputs and one-step hold.','test_evaluated':False,'coefficient_sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
    write_json(destination/'selection.json', selection)
    print(json.dumps({'dof':n,'fit_completed':True,'training_seconds':training_seconds,'validation_joint_nrmse':scores['valid']['joint_nrmse']}),flush=True)
    return selection


def evaluate_case(n, output):
    destination=Path(output)/f'N{n}'
    selection=json.loads((destination/'selection.json').read_text())
    data=load_case(n)
    with np.load(destination/'coefficients.npz',allow_pickle=False) as z:
        coefficients=z['coefficients'];powers=z['powers']
    start=time.perf_counter()
    t,prediction,target,fd=causal_predict(state(data,'test'),data['t_test'],coefficients,powers)
    inference_seconds=time.perf_counter()-start
    reference=data['a_test'][target]
    saved=destination/'seed_42';saved.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(saved/'prediction.npz',time=t,reference=reference,prediction=prediction,baseline_previous_observation=data['a_test'][target-1],baseline_backward_difference_hold=fd,target_indices=target)
    metadata={'method':'SINDy_PI','dof':n,'seed':42,'deterministic':True,'training_seconds':selection['training_seconds'],'inference_seconds':inference_seconds,'validation':selection['validation'],'extrapolation':nrms(prediction[t>5],reference[t>5]),'interpolation':nrms(prediction[t<=5],reference[t<=5]),'protocol':selection['protocol'],'test_accessed_after_all_dof_fits':True}
    write_json(saved/'metadata.json',metadata)
    selection['test_evaluated']=True
    write_json(destination/'selection.json',selection)
    return metadata


def check_only(n, output):
    data,poly,theta,names,report=prepare(n)
    write_json(Path(output)/f'N{n}'/'candidate_check.json',report)
    return {'dof':n,'candidate_count':theta.shape[1],'effective_rank':report['effective_rank'],'status':'candidate_check_passed'}


def main(argv=None):
    parser=argparse.ArgumentParser()
    parser.add_argument('--dofs',type=int,nargs='+',choices=(2,4,8),default=[2,4,8])
    parser.add_argument('--output',type=Path,default=ROOT/'results'/'SINDy_PI')
    parser.add_argument('--check-only',action='store_true')
    parser.add_argument('--reuse',action='store_true')
    parser.add_argument('--fit-only',action='store_true')
    args=parser.parse_args(argv)
    if args.check_only:
        for n in args.dofs:
            print(json.dumps(check_only(n,args.output)),flush=True)
        return
    for n in args.dofs:
        train_case(n,args.output,args.reuse)
    write_json(args.output/'all_fits_complete.json',{'dofs':args.dofs,'all_selected_before_test':True})
    if not args.fit_only:
        records=[evaluate_case(n,args.output) for n in args.dofs]
        write_json(args.output/'evaluation_summary.json',records)
    print(json.dumps({'completed_dofs':args.dofs,'output':str(args.output)}),flush=True)


if __name__=='__main__':
    main()
