import argparse
from pathlib import Path
import time

import numpy as np
from scipy.integrate import DOP853, solve_ivp
from scipy.optimize import brentq

from methods.sindy_rollout import load_coefficients
from .common import CASES, ROOT, case_path, digest, load_split, nrms, read_anchor, scaler, write_json


def single_basis(state):
    q, v = state
    return np.array([1.] + [value for k in range(1, 5) for value in
                           (np.sin(k*q), np.cos(k*q), np.sin(k*v), np.cos(k*v))])


def single_factors(state, row):
    basis = single_basis(state)
    return float(basis @ row[::2]), float(1. - basis @ row[1::2])


def denominator_gradient(state, row):
    q, v = state
    dq = np.array([0.] + [value for k in range(1, 5) for value in
                          (k*np.cos(k*q), -k*np.sin(k*q), 0., 0.)])
    dv = np.array([0.] + [value for k in range(1, 5) for value in
                          (0., 0., k*np.cos(k*v), -k*np.sin(k*v))])
    return -np.array([dq @ row[1::2], dv @ row[1::2]])


def double_blocks(state):
    q1, q2, w1, w2 = state
    g1 = np.array([np.cos(q1), np.sin(q1), np.cos(q1)*np.sin(q1)])
    g2 = np.array([np.cos(q2), np.sin(q2), np.cos(q2)*np.sin(q2)])
    coordinates = np.r_[np.outer(g1, g2).ravel(), g1, g2]
    velocity = np.array([1., w1, w2, w1*w1, w2*w2, w1*w2])
    return coordinates, velocity


def double_factors(state, rows):
    coordinates, velocity = double_blocks(state)
    derivatives = rows[:, :4] + np.einsum('ijk,j->ik', rows[:, 94:].reshape(2, 15, 4), coordinates)
    forcing = rows[:, 4:94] @ np.outer(coordinates, velocity).ravel() + derivatives[:, :2] @ state[2:]
    matrix = np.eye(2) - derivatives[:, 2:]
    return matrix, forcing


def transmission_terms(state):
    q, v = state[:3], state[3:]
    blocks = [np.array([np.cos(qi), np.sin(qi), np.cos(qi)*np.sin(qi)]) for qi in q]
    coordinates = np.concatenate([np.outer(blocks[1], blocks[2]).ravel(),
                                  np.outer(blocks[0], blocks[2]).ravel(),
                                  np.outer(blocks[0], blocks[1]).ravel(),
                                  blocks[2], blocks[0], blocks[1]])
    velocity = np.r_[1., v, v*v]
    return coordinates, velocity


def transmission_factors(state, rows):
    coordinates, velocity = transmission_terms(state)
    matrix = np.eye(3) - rows[:, :3] - np.einsum('kij,i->kj', rows[:, 255:].reshape(3, 36, 3), coordinates)
    forcing = rows[:, 3:255] @ np.outer(coordinates, velocity).ravel()
    return matrix, forcing


def transmission_metrics(prediction, reference):
    if not len(prediction):
        return None
    square = (prediction - reference)**2
    component = np.sqrt(np.sum(square, axis=0) / (np.sum(reference**2, axis=0) + 1e-15))
    vector = np.sqrt(np.sum(square) / (np.sum(reference**2) + 1e-15))
    return {'n': len(prediction), 'component_reference_RMS_NRMSE_xyz': component.tolist(),
            'vector_reference_RMS_NRMSE': float(vector)}


def setup(case, output_dir, smoke):
    directory = Path(output_dir) / case
    directory.mkdir(parents=True, exist_ok=True)
    train_time, train_state = load_split(case, 'train')
    test_time = np.loadtxt(case_path(case) / 'input_test.txt', skiprows=1).reshape(-1)
    coefficient_path = ROOT / 'data' / 'revision' / 'sindy' / f'{case}.npz'
    system = 'single_pendulum' if case == 'sp_clean' else ('VT' if case == 'vt' else 'double_pendulum')
    rows = load_coefficients(coefficient_path, system)
    record = {'case': case, 'smoke_test': bool(smoke), 'refitting_performed': False,
              'coefficient_origin': 'same-configuration refit used for the revision',
              'coefficient_sha256': digest(coefficient_path),
              'training_input_sha256': digest(case_path(case) / 'input_train.txt'),
              'training_output_sha256': digest(case_path(case) / 'output_train.txt'),
              'cutoff_last_training_time': float(train_time[-1]),
              'requested_final_time': float(test_time[-1]),
              'primary_nominal_cutoff': CASES[case][2]}
    return directory, train_time, train_state, test_time, rows, record


def run_single(output_dir, smoke=False):
    case = 'sp_clean'
    directory, train_time, _, test_time, rows, record = setup(case, output_dir, smoke)
    row = rows[0]
    anchor = int(np.searchsorted(test_time, train_time[-1], side='right') - 1)
    anchor_time = float(test_time[anchor])
    initial = read_anchor(case, anchor)[:2].copy()
    requested = test_time[anchor:anchor+3] if smoke else test_time[anchor:]
    final_time = float(requested[-1])
    initial_a, initial_d = single_factors(initial, row)
    if abs(initial_d) <= 1e-13:
        raise ArithmeticError('Initial implicit acceleration denominator is singular')
    orientation = float(np.sign(initial_d))
    scale = float(abs(initial_d))
    calls = 0

    def rhs(parameter, state):
        nonlocal calls
        calls += 1
        if calls > 100000:
            raise RuntimeError('Fixed 100000 RHS evaluation cap reached')
        q, v, physical_time = state
        a, d = single_factors([q, v], row)
        return orientation/scale * np.array([d*v, a*v, d])

    def singular_event(parameter, state):
        return orientation * single_factors(state[:2], row)[1]

    singular_event.direction = -1
    singular_event.terminal = True

    def horizon_event(parameter, state):
        return state[2] - final_time

    horizon_event.direction = 1
    horizon_event.terminal = True
    started = time.perf_counter()
    solution = solve_ivp(rhs, (0., 1000.), np.r_[initial, anchor_time], method='DOP853',
                         rtol=1e-11, atol=1e-13, max_step=.02, dense_output=True,
                         events=[singular_event, horizon_event])
    elapsed = time.perf_counter() - started
    endpoint = solution.y[:, -1]
    singular = len(solution.t_events[0]) > 0
    reached_end = len(solution.t_events[1]) > 0
    saved_time = requested[requested <= endpoint[2] + 1e-12]
    if not np.all(np.diff(solution.y[2]) >= -1e-11):
        raise ArithmeticError('Physical time ceased to be monotonic before the stopping event')
    parameters = np.array([0. if abs(value-anchor_time) < 1e-12 else
                           brentq(lambda parameter: float(solution.sol(parameter)[2]-value),
                                  0., float(solution.t[-1]), xtol=1e-13, rtol=1e-13)
                           for value in saved_time])
    states = solution.sol(parameters)[:2].T
    factors = np.array([single_factors(state, row) for state in states])
    acceleration = states[:, 1] * factors[:, 0] / factors[:, 1]
    reference = np.loadtxt(case_path(case) / 'output_test.txt', skiprows=1)[anchor:anchor+len(saved_time)]
    primary = saved_time >= 5.
    secondary = saved_time > anchor_time

    def score(mask):
        return float(np.linalg.norm(acceleration[mask]-reference[mask, 2]) / np.linalg.norm(reference[mask, 2])) if mask.any() else None

    a_end, d_end = single_factors(endpoint[:2], row)
    numerator = a_end * endpoint[1]
    gradient = denominator_gradient(endpoint[:2], row)
    endpoint_ds = orientation/scale * np.array([d_end*endpoint[1], numerator, d_end])
    complete = bool(reached_end and not smoke)
    record.update(anchor_test_index=anchor, anchor_time=anchor_time, initial_state=initial.tolist(),
                  state_order=['theta', 'omega'], selected_rows=[1],
                  solver={'method': 'DOP853 in equivalent auxiliary parameter', 'rtol': 1e-11,
                          'atol': 1e-13, 'auxiliary_max_step': .02, 'auxiliary_end_cap': 1000., 'rhs_cap': 100000},
                  parameter_solver_success=bool(solution.success), parameter_solver_message=solution.message,
                  completed_requested_interval=bool(reached_end), completed_full_horizon=complete,
                  singular_event_detected=bool(singular), physical_endpoint_time=float(endpoint[2]),
                  endpoint_state=endpoint[:2].tolist(), endpoint_denominator_D=float(d_end),
                  endpoint_numerator_Aomega=float(numerator),
                  endpoint_d2physical_time_ds2=float(orientation/scale*(gradient @ endpoint_ds[:2])),
                  endpoint_denominator_gradient=gradient.tolist(),
                  primary_nrmse_full_horizon=score(primary) if complete else None,
                  secondary_nrmse_full_horizon=score(secondary) if complete else None,
                  primary_nrmse_completed_prefix_only=score(primary),
                  secondary_nrmse_completed_prefix_only=score(secondary),
                  passes=bool(complete and score(primary) is not None and score(primary) <= .10),
                  last_saved_output_time=float(saved_time[-1]), rhs_calls=calls,
                  integration_seconds=elapsed, required_samples=len(test_time)-anchor,
                  completed_samples=len(saved_time), acceleration_units='rad/s^2')
    np.savez_compressed(directory / 'autonomous_prefix.npz', time=saved_time, state=states,
                        acceleration=acceleration, reference=reference, auxiliary_parameter=parameters)
    np.savez_compressed(directory / 'parameterized_path.npz', parameter=solution.t,
                        state=solution.y[:2].T, physical_time=solution.y[2])
    write_json(directory / 'summary.json', record)
    return record


def run_double(case, output_dir, smoke=False):
    directory, train_time, _, test_time, rows, record = setup(case, output_dir, smoke)
    anchor = int(np.flatnonzero(test_time <= train_time[-1])[-1])
    initial = read_anchor(case, anchor)[[0, 3, 1, 4]]
    requested = test_time[anchor:anchor+3] if smoke else test_time[anchor:]
    matrix, forcing = double_factors(initial, rows)
    record.update(anchor_test_index=anchor, anchor_time=float(test_time[anchor]),
                  initial_state=initial.tolist(), state_order=['theta1', 'theta2', 'omega1', 'omega2'],
                  selected_rows=[2, 3], initial_mass_matrix=matrix.tolist(),
                  initial_mass_condition=float(np.linalg.cond(matrix)), acceleration_units='rad/s^2',
                  integration={'method': 'DOP853', 'rtol': 1e-9, 'atol': 1e-11, 'max_step': .02,
                               'condition_cap': 1e12, 'rhs_cap': 200000, 'wall_seconds': 120})
    calls, maximum_condition, minimum_det = 0, 0., np.inf
    last_rhs_time = last_rhs_state = None
    started = time.monotonic()

    def rhs(value, state):
        nonlocal calls, maximum_condition, minimum_det, last_rhs_time, last_rhs_state
        calls += 1
        last_rhs_time, last_rhs_state = float(value), state.tolist()
        if calls > 200000:
            raise RuntimeError('Prespecified RHS evaluation cap reached')
        if time.monotonic() - started > 120.:
            raise TimeoutError('Prespecified wall-clock limit reached')
        mass, force = double_factors(state, rows)
        condition = float(np.linalg.cond(mass))
        determinant = float(np.linalg.det(mass))
        maximum_condition = max(maximum_condition, condition)
        minimum_det = min(minimum_det, abs(determinant))
        if not np.isfinite(condition) or condition > 1e12:
            raise ArithmeticError('Implicit acceleration matrix is singular or beyond fixed condition cap')
        acceleration = np.linalg.solve(mass, force)
        return np.r_[state[2:], acceleration]

    try:
        solution = solve_ivp(rhs, (requested[0], requested[-1]), initial, t_eval=requested,
                             method='DOP853', rtol=1e-9, atol=1e-11, max_step=.02)
        states = solution.y.T
        prediction = np.array([rhs(value, state)[2:] for value, state in zip(solution.t, states)])
        reference = np.loadtxt(case_path(case) / 'output_test.txt', skiprows=1)[anchor:anchor+len(solution.t)]
        primary = solution.t >= 5.
        secondary = solution.t > test_time[anchor]
        primary_score = nrms(prediction[primary], reference[primary][:, [2, 5]]) if primary.any() else None
        secondary_score = nrms(prediction[secondary], reference[secondary][:, [2, 5]]) if secondary.any() else None
        reached_end = bool(solution.success and len(solution.t) == len(requested))
        complete = reached_end and not smoke
        record.update(integration_success=bool(solution.success), integration_message=solution.message,
                      end_time=float(solution.t[-1]), samples=len(solution.t), nfev=solution.nfev,
                      completed_requested_interval=reached_end, completed_full_horizon=complete,
                      primary_acceleration_NRMSE=primary_score if complete else None,
                      secondary_acceleration_NRMSE=secondary_score if complete else None,
                      primary_acceleration_NRMSE_completed_prefix_only=primary_score,
                      secondary_acceleration_NRMSE_completed_prefix_only=secondary_score,
                      primary_state_NRMSE=nrms(states[primary], reference[primary][:, [0, 3, 1, 4]]) if complete and primary.any() else None,
                      passes_joint_0_10=bool(complete and primary_score is not None and primary_score['joint'] <= .10))
        np.savez_compressed(directory / 'rollout.npz', time=solution.t, state=states,
                            acceleration=prediction, reference=reference, initial_state=initial)
    except Exception as error:
        record.update(integration_success=False, error=str(error), completed_full_horizon=False,
                      passes_joint_0_10=False, last_rhs_time=last_rhs_time, last_rhs_state=last_rhs_state)
    record.update(rhs_calls=calls, integration_seconds=time.monotonic()-started,
                  max_mass_condition=maximum_condition, minimum_abs_mass_det=minimum_det)
    write_json(directory / 'summary.json', record)
    return record


def run_transmission(output_dir, smoke=False):
    case = 'vt'
    directory, train_time, train_state, test_time, rows, record = setup(case, output_dir, smoke)
    scale = scaler(case)
    sigma_q = np.asarray(scale['Pos']['std']) + 1e-8
    sigma_v = np.asarray(scale['Vel']['std']) + 1e-8
    sigma_a = np.asarray(scale['Acc']['std']) + 1e-8
    mean_v, mean_a = np.asarray(scale['Vel']['mean']), np.asarray(scale['Acc']['mean'])
    anchor = float(train_time[-1])
    initial = train_state[-1, [0, 3, 6, 1, 4, 7]].copy()
    future_time = test_time[test_time > anchor + 1e-14]
    requested = future_time[:2] if smoke else future_time
    np.testing.assert_allclose(anchor, .04998, atol=1e-12)
    maximum_condition, calls = 0., 0
    started = time.perf_counter()

    def acceleration(state):
        nonlocal maximum_condition
        matrix, forcing = transmission_factors(state, rows)
        condition = float(np.linalg.cond(matrix))
        maximum_condition = max(maximum_condition, condition)
        if not np.isfinite(condition) or condition > 1e12:
            raise ArithmeticError(f'Implicit derivative system ill-conditioned: {condition}')
        return np.linalg.solve(matrix, forcing)

    def rhs(value, state):
        nonlocal calls
        calls += 1
        if time.perf_counter() - started > 240.:
            raise TimeoutError('Rollout diagnostic exceeded 240 seconds')
        if not np.isfinite(state).all() or np.max(abs(state)) > 1e6:
            raise ArithmeticError('Nonfinite or unbounded scaled state')
        dv = acceleration(state)
        dq = (mean_v + sigma_v * state[3:]) / sigma_q
        return np.r_[dq, dv]

    times, states = [], []
    error = None
    last_accepted_time = anchor
    try:
        solver = DOP853(rhs, anchor, initial, float(requested[-1]),
                        rtol=1e-8, atol=1e-10, max_step=2e-5)
        index = 0
        while solver.status == 'running':
            message = solver.step()
            last_accepted_time = float(solver.t)
            if solver.status == 'failed':
                error = str(message)
                break
            dense = solver.dense_output()
            while index < len(requested) and requested[index] <= solver.t + 1e-15:
                value = requested[index]
                times.append(float(value))
                states.append(np.asarray(dense(value)))
                index += 1
    except Exception as exception:
        error = f'{type(exception).__name__}: {exception}'
    state_values = np.asarray(states).reshape(-1, 6)
    prediction = np.empty((len(state_values), 3))
    for index, state in enumerate(state_values):
        prediction[index] = acceleration(state) * sigma_v * 1e-3
    all_test = np.loadtxt(case_path(case) / 'output_test.txt', skiprows=1)
    reference_acceleration = (all_test[:, [2, 5, 8]] * sigma_a + mean_a) * 1e-3
    indices = np.searchsorted(test_time, np.asarray(times))
    reference = reference_acceleration[indices]
    nominal = np.asarray(times) >= .05 - 1e-14
    reached_end = len(times) == len(requested) and error is None
    complete = reached_end and not smoke
    primary = transmission_metrics(prediction[nominal], reference[nominal])
    secondary = transmission_metrics(prediction, reference)
    record.update(anchor=anchor, initial_state_from_last_training_row=initial.tolist(),
                  state_order=['qx', 'qy', 'qz', 'vx', 'vy', 'vz'], selected_rows=[0, 1, 2],
                  acceleration_units='m/s^2', normalization='original full-record scaler retained',
                  integrator={'method': 'DOP853', 'rtol': 1e-8, 'atol': 1e-10, 'max_step': 2e-5},
                  rollout_wall_seconds=time.perf_counter()-started, rhs_calls=calls,
                  maximum_implicit_matrix_condition=maximum_condition,
                  last_accepted_time=last_accepted_time, failure=error,
                  completed_requested_interval=bool(reached_end), completed_full_horizon=bool(complete),
                  n_predicted=len(times), n_required=len(future_time),
                  primary_nominal_extrapolation=primary if complete else None,
                  secondary_all_after_anchor=secondary if complete else None,
                  primary_completed_prefix_only=primary, secondary_completed_prefix_only=secondary,
                  passes_0p10_criterion=bool(complete and primary is not None and
                      primary['vector_reference_RMS_NRMSE'] <= .10 and
                      max(primary['component_reference_RMS_NRMSE_xyz']) <= .10),
                  status='smoke_completed' if smoke and reached_end else ('completed' if complete else 'failed_incomplete_horizon'))
    np.savez_compressed(directory / 'autonomous_rollout.npz', time=np.asarray(times),
                        state=state_values, acceleration_m_s2=prediction,
                        reference_acceleration_m_s2=reference, initial_state=initial,
                        anchor=np.asarray(anchor), nominal_mask=nominal)
    write_json(directory / 'summary.json', record)
    return record


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--cases', nargs='+', choices=CASES, default=list(CASES))
    parser.add_argument('--output', '--output-dir', dest='output_dir', type=Path,
                        default=ROOT / 'results' / 'sindy_autonomous')
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args(argv)
    output = args.output_dir / 'smoke' if args.smoke else args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    records = []
    for case in args.cases:
        if case == 'sp_clean':
            record = run_single(output, args.smoke)
        elif case == 'vt':
            record = run_transmission(output, args.smoke)
        else:
            record = run_double(case, output, args.smoke)
        records.append(record)
        print(case, record.get('completed_full_horizon'), record.get('error', record.get('failure')))
    write_json(output / 'summary.json', {'cases': records})
    return records


if __name__ == '__main__':
    main()
