from pathlib import Path
import argparse
import hashlib
import importlib.util
import json
import time
import numpy as np
from scipy.integrate import solve_ivp
ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'data' / 'data_creation' / 'create_data_double_pendulum.py'
CASES = {'weak': {'folder': 'moremoderate', 'parameters': {'m1': 2.0, 'm2': 0.5, 'L1': 1.0, 'L2': 2.0, 'g': 9.81, 'c': 0.0}, 'y0': [0.1, 0.0, 0.05, 0.0]}, 'moderate': {'folder': 'moderate', 'parameters': {'m1': 2.0, 'm2': 0.5, 'L1': 1.0, 'L2': 2.0, 'g': 9.81, 'c': 0.0}, 'y0': [1.0, 0.0, 0.5, 0.3]}, 'strong': {'folder': 'chaotic', 'parameters': {'m1': 1.0, 'm2': 2.0, 'L1': 2.0, 'L2': 1.0, 'g': 9.81, 'c': 0.0}, 'y0': [np.pi, 0.0, np.pi / 2, 0.0]}}

def original_system(parameters):
    spec = importlib.util.spec_from_file_location('original_dp_generator', SOURCE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.DoublePendulum(**parameters)

def rhs_and_jacobian(system, y, t=0.0):
    f = np.asarray(system.ode(y, t), dtype=float)
    h = 1e-30
    perturb = y[:, None].astype(complex) + 1j * h * np.eye(4)
    jac = np.imag(np.asarray(system.ode(perturb, t))) / h
    return (f, jac)

def energy(y, p):
    q1, v1, q2, v2 = np.asarray(y)
    m1, m2, L1, L2, g = (p[k] for k in ('m1', 'm2', 'L1', 'L2', 'g'))
    kinetic = 0.5 * (m1 + m2) * L1 ** 2 * v1 ** 2 + 0.5 * m2 * L2 ** 2 * v2 ** 2 + m2 * L1 * L2 * v1 * v2 * np.cos(q1 - q2)
    potential = -(m1 + m2) * g * L1 * np.cos(q1) - m2 * g * L2 * np.cos(q2)
    return kinetic + potential

def check_jacobian(system, p):
    rng = np.random.default_rng(137)
    maxdiff = 0.0
    maxedot = 0.0
    for y in rng.uniform(-2.0, 2.0, size=(12, 4)):
        f, j = rhs_and_jacobian(system, y)
        h = 2e-05
        fd = np.column_stack([(np.asarray(system.ode(y + h * np.eye(4)[i], 0.0)) - np.asarray(system.ode(y - h * np.eye(4)[i], 0.0))) / (2 * h) for i in range(4)])
        maxdiff = max(maxdiff, float(np.max(np.abs(j - fd))))
        grad = np.array([np.imag(energy(y.astype(complex) + 1j * 1e-30 * np.eye(4)[i], p)) / 1e-30 for i in range(4)])
        maxedot = max(maxedot, float(abs(grad @ f)))
    if maxdiff > 2e-06 or maxedot > 2e-10:
        raise RuntimeError(f'Jacobian or energy identity check failed: {maxdiff}, {maxedot}')
    return {'max_jacobian_absolute_difference_vs_central_difference': maxdiff, 'max_abs_dE_dt_random_states': maxedot}

def augmented_rhs(system):

    def fun(t, z):
        f, j = rhs_and_jacobian(system, z[:4], t)
        return np.concatenate((f, (j @ z[4:].reshape(4, 4)).reshape(-1)))
    return fun

def run_case(name, settings):
    start = time.perf_counter()
    case = CASES[name]
    p = case['parameters']
    y0 = np.array(case['y0'])
    system = original_system(p)
    fun = augmented_rhs(system)
    checks = check_jacobian(system, p)
    source_data = ROOT / 'data' / 'double_pendulum' / case['folder'] / 'clean' / 'output_train.txt'
    if not source_data.is_file():
        source_data = ROOT / 'data' / 'double_pendulum' / name / 'clean' / 'output_train.txt'
    stored = np.loadtxt(source_data, delimiter='\t', skiprows=1, max_rows=1)[[0, 1, 3, 4]]
    if not np.array_equal(stored, y0):
        raise RuntimeError('Initial conditions do not match stored data')
    checks['stored_initial_state_exact_match'] = True
    folder = Path(settings['output_dir']) / settings['tag']
    folder.mkdir(parents=True, exist_ok=True)
    rtol, atol = (settings['rtol'], settings['atol'])
    finite_horizon = settings.get('finite_time', 20.0)
    finite = solve_ivp(fun, (0.0, finite_horizon), np.r_[y0, np.eye(4).ravel()], method='DOP853', rtol=rtol, atol=atol, max_step=settings['max_step'])
    if not finite.success:
        raise RuntimeError(finite.message)
    phi = finite.y[4:, -1].reshape(4, 4)
    smax = float(np.linalg.svd(phi, compute_uv=False)[0])
    ftle = float(np.log(smax) / finite_horizon)
    q = np.eye(4)
    if settings['orientation_seed'] is not None:
        q, _ = np.linalg.qr(np.random.default_rng(settings['orientation_seed']).normal(size=(4, 4)))
    y = y0.copy()
    accum = np.zeros(4)
    rows = []
    blocklogs = []
    e0 = energy(y0, p)
    escale = (p['m1'] + p['m2']) * p['g'] * p['L1'] + p['m2'] * p['g'] * p['L2']
    max_energy_error = 0.0
    total_nfev = 0
    t = 0.0
    dt = settings['qr_interval']
    end = settings['duration']
    checkpoints = {20.0, 100.0, 200.0, 500.0, 1000.0, 2000.0, 5000.0, 10000.0}
    while t < end - 1e-12:
        tn = min(t + dt, end)
        sol = solve_ivp(fun, (t, tn), np.r_[y, q.ravel()], method='DOP853', rtol=rtol, atol=atol, max_step=settings['max_step'])
        if not sol.success:
            raise RuntimeError(sol.message)
        total_nfev += sol.nfev
        y = sol.y[:4, -1]
        q, r = np.linalg.qr(sol.y[4:, -1].reshape(4, 4))
        diag = np.diag(r)
        logdiag = np.log(np.abs(diag))
        q = q * np.where(diag >= 0.0, 1.0, -1.0)[None, :]
        accum += logdiag
        blocklogs.append(logdiag)
        edrift = float(np.max(np.abs(energy(sol.y[:4], p) - e0)) / escale)
        max_energy_error = max(max_energy_error, edrift)
        t = tn
        rows.append(np.r_[t, accum / t, accum, y, (energy(y, p) - e0) / escale])
        if t in checkpoints:
            print(json.dumps({'case': name, 'tag': settings['tag'], 't': t, 'QR_lambda1_s_inv': float(accum[0] / t), 'spectrum_s_inv': (accum / t).tolist(), 'max_energy_drift_normalized': max_energy_error}), flush=True)
    rows = np.array(rows)
    logs = np.array(blocklogs)
    np.savetxt(folder / f'{name}_running.csv', rows, delimiter=',', header='time_s,lambda1,lambda2,lambda3,lambda4,sumlog1,sumlog2,sumlog3,sumlog4,theta1,omega1,theta2,omega2,energy_drift_scaled', comments='')
    np.savez_compressed(folder / f'{name}_checkpoint.npz', state=y, basis=q, sumlog=accum, time=t, block_log_stretch=logs)
    half = len(logs) // 2
    tail = (logs[half:].sum(axis=0) / (end - half * dt)).tolist()
    summary = {'case': name, 'parameters': p, 'initial_state': y0.tolist(), 'coordinate_order': ['theta1', 'omega1', 'theta2', 'omega2'], 'state_norm': 'Euclidean norm of [theta1, omega1 * 1 s, theta2, omega2 * 1 s]', 'settings': settings, 'checks': checks, 'qr_spectrum_s_inv': (accum / t).tolist(), 'lambda1_estimate_s_inv': float(accum[0] / t), 'second_half_spectrum_s_inv': tail, 'finite_time_horizon_s': finite_horizon, 'ftle_s_inv': ftle, 'max_tangent_amplification': smax, 'max_energy_drift_over_gravitational_energy_scale': max_energy_error, 'gravitational_energy_scale_J': escale, 'initial_energy_J': float(e0), 'initial_energy_above_bottom_J': float(e0 + escale), 'nfev': total_nfev, 'elapsed_wall_seconds': time.perf_counter() - start, 'original_ode_source_sha256': hashlib.sha256(SOURCE.read_bytes()).hexdigest(), 'meaning': 'Finite-duration numerical Lyapunov estimates of the reference ODE. Positive short-time FTLE alone does not establish chaos; no universal weak/moderate/strong thresholds applied.'}
    if finite_horizon == 20.0:
        summary.update(ftle_20_s_s_inv=ftle, max_tangent_amplification_20_s=smax)
    (folder / f'{name}_summary.json').write_text(json.dumps(summary, indent=2))
    return summary

def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--duration', type=float, default=2000.0)
    parser.add_argument('--tag', default='base')
    parser.add_argument('--rtol', type=float, default=1e-10)
    parser.add_argument('--atol', type=float, default=1e-12)
    parser.add_argument('--qr-interval', type=float, default=1.0)
    parser.add_argument('--max-step', type=float, default=0.1)
    parser.add_argument('--finite-time', type=float, default=20.0)
    parser.add_argument('--orientation-seed', type=int, default=None)
    parser.add_argument('--cases', nargs='+', choices=list(CASES), default=list(CASES))
    parser.add_argument('--output-dir', '--output', type=Path, default=ROOT / 'results' / 'lyapunov')
    namespace = argv if isinstance(argv, argparse.Namespace) else parser.parse_args(argv)
    args = vars(namespace).copy()
    names = args.pop('cases')
    for key in ('duration', 'rtol', 'atol', 'qr_interval', 'max_step', 'finite_time'):
        if args[key] <= 0.0:
            parser.error(key.replace('_', '-') + ' must be positive')
    args['output_dir'] = str(Path(args['output_dir']).resolve())
    summaries = []
    for name in names:
        result = run_case(name, args)
        summaries.append(result)
        print('FINISHED ' + json.dumps(result), flush=True)
    folder = Path(args['output_dir']) / args['tag']
    (folder / 'all_summaries.json').write_text(json.dumps(summaries, indent=2))
    return summaries
if __name__ == '__main__':
    main()
