import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

PARAMETERS = {
    'mass': 1.0,
    'damping': 0.05,
    'linear_stiffness': 4.0,
    'cubic_stiffness': 1.0,
    'coupling_stiffness': 1.0,
    'energy_per_dof': 1.0,
    'initial_seed': 20261119,
    'dt': 0.005,
    'training_end': 5.0,
    'evaluation_end': 20.0,
}
ROOT = Path(__file__).resolve().parent


def laplacian(n):
    if n < 1:
        raise ValueError('The number of degrees of freedom must be positive.')
    result = np.zeros((n, n))
    for index in range(n - 1):
        result[index, index] += 1.0
        result[index + 1, index + 1] += 1.0
        result[index, index + 1] -= 1.0
        result[index + 1, index] -= 1.0
    return result


def initial_state(n):
    if n not in (2, 4, 6, 8):
        raise ValueError('The registered experiment and amendment 004 allow 2, 4, 6, or 8 degrees of freedom.')
    p = PARAMETERS
    generator = np.random.default_rng(p['initial_seed'])
    raw_q = generator.uniform(-1.0, 1.0, 8)[:n]
    raw_v = generator.uniform(-1.0, 1.0, 8)[:n] * np.sqrt(p['linear_stiffness'] / p['mass'])
    quadratic = (0.5 * p['mass'] * np.sum(raw_v ** 2)
                 + 0.5 * p['linear_stiffness'] * np.sum(raw_q ** 2)
                 + 0.5 * p['coupling_stiffness'] * np.sum(np.diff(raw_q) ** 2))
    quartic = 0.25 * p['cubic_stiffness'] * np.sum(raw_q ** 4)
    target = n * p['energy_per_dof']
    squared_scale = 2.0 * target / (quadratic + np.sqrt(quadratic ** 2 + 4.0 * quartic * target))
    scale = np.sqrt(squared_scale)
    return scale * raw_q, scale * raw_v


def acceleration(q, v):
    q, v = np.asarray(q), np.asarray(v)
    if q.shape != v.shape:
        raise ValueError('Position and velocity must have equal shapes.')
    p = PARAMETERS
    return -(p['damping'] * v + p['linear_stiffness'] * q
             + p['cubic_stiffness'] * q ** 3
             + p['coupling_stiffness'] * (q @ laplacian(q.shape[-1]).T)) / p['mass']


def rhs(t, state):
    state = np.asarray(state)
    n = len(state) // 2
    q, v = state[:n], state[n:]
    return np.concatenate((v, acceleration(q, v)))


def jacobian(state):
    state = np.asarray(state)
    n = len(state) // 2
    q = state[:n]
    p = PARAMETERS
    stiffness = (np.diag(p['linear_stiffness'] + 3.0 * p['cubic_stiffness'] * q ** 2)
                 + p['coupling_stiffness'] * laplacian(n))
    return np.block([[np.zeros((n, n)), np.eye(n)],
                     [-stiffness / p['mass'], -p['damping'] / p['mass'] * np.eye(n)]])


def energy(q, v):
    q, v = np.asarray(q), np.asarray(v)
    p = PARAMETERS
    return (0.5 * p['mass'] * np.sum(v ** 2, axis=-1)
            + 0.5 * p['linear_stiffness'] * np.sum(q ** 2, axis=-1)
            + 0.25 * p['cubic_stiffness'] * np.sum(q ** 4, axis=-1)
            + 0.5 * p['coupling_stiffness'] * np.sum(np.diff(q, axis=-1) ** 2, axis=-1))


def _solve_reference(n, times, method, rtol, atol, max_step):
    q0, v0 = initial_state(n)
    initial = np.concatenate((q0, v0, [0.0]))
    def augmented(t, state):
        base = state[:2 * n]
        return np.concatenate((rhs(t, base), [PARAMETERS['damping'] * np.sum(base[n:] ** 2)]))
    solution = solve_ivp(augmented, (0.0, PARAMETERS['evaluation_end']), initial,
                         method=method, t_eval=times, rtol=rtol, atol=atol, max_step=max_step)
    if not solution.success or len(solution.t) != len(times):
        raise RuntimeError(solution.message)
    q, v = solution.y[:n].T, solution.y[n:2 * n].T
    return q, v, acceleration(q, v), solution.y[-1], solution.nfev


def generate_case(n, destination):
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    p = PARAMETERS
    t_test = np.arange(round(p['evaluation_end'] / p['dt']) + 1, dtype=float) * p['dt']
    t_train = t_test[:round(p['training_end'] / p['dt']) + 1]
    t_valid = (np.arange(round(p['training_end'] / p['dt']), dtype=float) + 0.5) * p['dt']
    times = np.unique(np.concatenate((t_test, t_valid)))
    q, v, a, dissipated, nfev = _solve_reference(n, times, 'DOP853', 1e-11, 1e-13, 0.02)
    q0, v0 = initial_state(n)
    arrays = {'q0': q0, 'v0': v0, 'laplacian': laplacian(n)}
    for split, t in [('train', t_train), ('valid', t_valid), ('test', t_test)]:
        indices = np.searchsorted(times, t)
        np.testing.assert_array_equal(times[indices], t)
        arrays.update({f't_{split}': t, f'q_{split}': q[indices],
                       f'v_{split}': v[indices], f'a_{split}': a[indices]})
    test_indices = np.searchsorted(times, t_test)
    arrays['energy_test'] = energy(q[test_indices], v[test_indices])
    arrays['dissipated_energy_test'] = dissipated[test_indices]
    initial_energy = float(energy(q0, v0))
    conservation = energy(q, v) + dissipated - initial_energy
    np.testing.assert_allclose(initial_energy / n, p['energy_per_dof'], rtol=1e-14, atol=1e-14)
    assert not np.intersect1d(t_train, t_valid).size
    assert max(t_valid) < p['training_end']
    assert max(np.abs(conservation)) / initial_energy < 2e-9
    target = destination / f'chain_N{n}.npz'
    np.savez_compressed(target, **arrays)
    record = {
        'dof': n,
        'parameters': p,
        'boundary_condition': 'Path-graph nearest-neighbor coupling with free ends and on-site restoring springs',
        'initial_condition_rule': 'Prefixes of fixed length-8 random vectors, rescaled jointly to fixed energy per degree of freedom',
        'q0': q0.tolist(), 'v0': v0.tolist(),
        'initial_energy': initial_energy,
        'energy_per_dof': initial_energy / n,
        'solver': {'method': 'DOP853', 'rtol': 1e-11, 'atol': 1e-13, 'max_step': 0.02, 'nfev': nfev},
        'train_samples': len(t_train), 'valid_samples': len(t_valid), 'test_samples': len(t_test),
        'train_time_range': [float(t_train[0]), float(t_train[-1])],
        'valid_time_range': [float(t_valid[0]), float(t_valid[-1])],
        'test_time_range': [float(t_test[0]), float(t_test[-1])],
        'maximum_relative_energy_balance_error': float(max(np.abs(conservation)) / initial_energy),
        'file_sha256': hashlib.sha256(target.read_bytes()).hexdigest(),
        'units': {'time': 's', 'position': 'm', 'velocity': 'm/s', 'acceleration': 'm/s^2', 'energy': 'J'},
    }
    (destination / f'chain_N{n}_metadata.json').write_text(json.dumps(record, indent=2) + '\n')
    return record


def finite_time_exponent(n, rtol=1e-10, atol=1e-12, max_step=0.02):
    q0, v0 = initial_state(n)
    dimension = 2 * n
    omega = np.sqrt(PARAMETERS['linear_stiffness'] / PARAMETERS['mass'])
    scaling = np.concatenate((np.ones(n), omega * np.ones(n)))
    initial = np.concatenate((q0, v0, np.eye(dimension).reshape(-1)))
    def augmented(t, value):
        state = value[:dimension]
        propagator = value[dimension:].reshape(dimension, dimension)
        scaled_jacobian = jacobian(state) * scaling[None, :] / scaling[:, None]
        return np.concatenate((rhs(t, state), (scaled_jacobian @ propagator).reshape(-1)))
    duration = PARAMETERS['evaluation_end']
    solution = solve_ivp(augmented, (0.0, duration), initial, method='DOP853',
                         rtol=rtol, atol=atol, max_step=max_step, t_eval=[duration])
    if not solution.success:
        raise RuntimeError(solution.message)
    propagator = solution.y[dimension:, -1].reshape(dimension, dimension)
    singular_values = np.linalg.svd(propagator, compute_uv=False)
    return {
        'duration': duration,
        'state_scaling': scaling.tolist(),
        'scaled_coordinates': 'q and v/omega0; omega0=sqrt(k0/m)',
        'omega0': float(omega),
        'maximum_singular_value': float(singular_values[0]),
        'maximum_finite_time_exponent': float(np.log(singular_values[0]) / duration),
        'singular_values': singular_values.tolist(),
        'rtol': rtol, 'atol': atol, 'max_step': max_step,
        'interpretation': 'Finite-time sensitivity over the 20-second comparison interval; not an asymptotic chaos classification',
    }


def validate_case(n, destination):
    destination = Path(destination)
    with np.load(destination / f'chain_N{n}.npz', allow_pickle=False) as archive:
        stored = {key: archive[key] for key in archive.files}
    q, v, a, dissipated, nfev = _solve_reference(n, stored['t_test'], 'RK45', 2e-12, 2e-14, 0.01)
    errors = {key: float(np.max(np.abs(value - stored[f'{key}_test'])))
              for key, value in [('q', q), ('v', v), ('a', a)]}
    relative = {key: float(np.linalg.norm(value - stored[f'{key}_test']) / np.linalg.norm(stored[f'{key}_test']))
                for key, value in [('q', q), ('v', v), ('a', a)]}
    if max(relative.values()) > 2e-8:
        raise RuntimeError(f'Reference solver disagreement: {relative}')
    generator = np.random.default_rng(20261119 + n)
    jacobian_error = 0.0
    for _ in range(5):
        state = generator.normal(size=2 * n)
        numerical = np.column_stack([
            np.imag(rhs(0.0, state.astype(complex) + 1j * 1e-30 * np.eye(2 * n)[column])) / 1e-30
            for column in range(2 * n)
        ])
        jacobian_error = max(jacobian_error, float(np.max(np.abs(jacobian(state) - numerical))))
    if jacobian_error > 1e-10:
        raise RuntimeError(f'Jacobian check failed: {jacobian_error}')
    exponent = finite_time_exponent(n)
    tighter = finite_time_exponent(n, 2e-12, 2e-14, 0.01)
    exponent_difference = abs(exponent['maximum_finite_time_exponent'] - tighter['maximum_finite_time_exponent'])
    if exponent_difference > 1e-7:
        raise RuntimeError(f'Finite-time exponent convergence check failed: {exponent_difference}')
    initial_energy = float(energy(stored['q0'], stored['v0']))
    independent_energy_error = float(np.max(np.abs(energy(q, v) + dissipated - initial_energy)) / initial_energy)
    report = {
        'dof': n, 'reference_check': {'method': 'RK45', 'rtol': 2e-12, 'atol': 2e-14,
                                     'max_step': 0.01, 'nfev': nfev,
                                     'max_abs_difference': errors, 'relative_l2_difference': relative,
                                     'maximum_relative_energy_balance_error': independent_energy_error},
        'complex_step_jacobian_max_abs_difference': jacobian_error,
        'finite_time_sensitivity': exponent,
        'tighter_finite_time_sensitivity': tighter,
        'finite_time_exponent_absolute_difference': exponent_difference,
        'status': 'passed',
    }
    (destination / f'chain_N{n}_validation.json').write_text(json.dumps(report, indent=2) + '\n')
    return report


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=ROOT / 'data')
    parser.add_argument('--cases', type=int, nargs='+', choices=(2, 4, 6, 8), default=[2, 4, 8])
    parser.add_argument('--validate-only', action='store_true')
    parser.add_argument('--generate-only', action='store_true')
    args = parser.parse_args(argv)
    if args.validate_only and args.generate_only:
        parser.error('Choose only one of --validate-only and --generate-only.')
    for n in args.cases:
        if not args.validate_only:
            generated = generate_case(n, args.output)
            print(json.dumps({'dof': n, 'generated': True, 'sha256': generated['file_sha256']}), flush=True)
    if not args.generate_only:
        for n in args.cases:
            checked = validate_case(n, args.output)
            print(json.dumps({'dof': n, 'validation': checked['status'],
                              'ftle': checked['finite_time_sensitivity']['maximum_finite_time_exponent']}), flush=True)


if __name__ == '__main__':
    main()
