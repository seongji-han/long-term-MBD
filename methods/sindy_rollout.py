from pathlib import Path

import numpy as np

def target_rows(system):
    return {
        'single_pendulum': [1],
        'double_pendulum': [2, 3],
        'VT': [0, 1, 2],
    }[system]

def select_coefficients(coefficients, system, n_frequencies=4):
    coefficients = np.asarray(coefficients, dtype=float)
    rows = target_rows(system)
    candidate_count = {
        'single_pendulum': 2 + 8 * n_frequencies,
        'double_pendulum': 154,
        'VT': 363,
    }[system]
    if coefficients.shape == (candidate_count, candidate_count):
        coefficients = coefficients[rows]
    if coefficients.shape != (len(rows), candidate_count):
        raise ValueError(f'Expected {len(rows)} x {candidate_count} selected coefficients.')
    if not np.isfinite(coefficients).all():
        raise ValueError('SINDy coefficients must be finite.')
    return coefficients.copy()

def load_coefficients(path, system, n_frequencies=4):
    with np.load(Path(path), allow_pickle=False) as archive:
        for key in ('target_rows', 'selected_rows'):
            if key in archive and not np.array_equal(archive[key], target_rows(system)):
                raise ValueError(f'{key} does not match the acceleration derivative rows.')
        return select_coefficients(archive['coefficients'], system, n_frequencies)

def candidate_features(state, derivative, system, n_frequencies=4):
    state = np.asarray(state, dtype=float)
    derivative = np.asarray(derivative, dtype=float)
    if system == 'single_pendulum':
        q, velocity = state.T
        fourier = np.column_stack([
            value for frequency in range(1, n_frequencies + 1)
            for value in (np.sin(frequency * q), np.cos(frequency * q),
                          np.sin(frequency * velocity), np.cos(frequency * velocity))
        ])
        return np.concatenate([
            derivative,
            (fourier[:, :, None] * derivative[:, None, :]).reshape(len(state), -1),
        ], axis=1)
    if system == 'double_pendulum':
        q1, q2, w1, w2 = state.T
        g1 = np.column_stack([np.cos(q1), np.sin(q1), np.cos(q1) * np.sin(q1)])
        g2 = np.column_stack([np.cos(q2), np.sin(q2), np.cos(q2) * np.sin(q2)])
        coordinates = np.concatenate([
            (g1[:, :, None] * g2[:, None, :]).reshape(len(state), -1), g1, g2,
        ], axis=1)
        velocities = np.column_stack([np.ones(len(state)), w1, w2, w1 * w1, w2 * w2, w1 * w2])
    elif system == 'VT':
        blocks = [np.column_stack([np.cos(q), np.sin(q), np.cos(q) * np.sin(q)])
                  for q in state[:, :3].T]
        coordinates = np.concatenate([
            (blocks[1][:, :, None] * blocks[2][:, None, :]).reshape(len(state), -1),
            (blocks[0][:, :, None] * blocks[2][:, None, :]).reshape(len(state), -1),
            (blocks[0][:, :, None] * blocks[1][:, None, :]).reshape(len(state), -1),
            blocks[2], blocks[0], blocks[1],
        ], axis=1)
        velocity = state[:, 3:]
        velocities = np.column_stack([np.ones(len(state)), velocity, velocity * velocity])
    else:
        raise ValueError(f'Unknown SINDy system: {system}')
    return np.concatenate([
        derivative,
        (coordinates[:, :, None] * velocities[:, None, :]).reshape(len(state), -1),
        (coordinates[:, :, None] * derivative[:, None, :]).reshape(len(state), -1),
    ], axis=1)

def causal_prediction(state, time, coefficients, system, n_frequencies=4,
                      start_index=20, velocity_scale=None):
    state = np.asarray(state, dtype=float)
    time = np.asarray(time, dtype=float).reshape(-1)
    state_size = {'single_pendulum': 2, 'double_pendulum': 4, 'VT': 6}[system]
    if state.shape != (len(time), state_size) or len(time) < 4:
        raise ValueError('Observed state and time arrays have incompatible dimensions.')
    if not np.isfinite(state).all() or not np.isfinite(time).all():
        raise ValueError('Observed states and timestamps must be finite.')
    delta = np.diff(time)
    dt = float(np.median(delta))
    if dt <= 0 or not np.allclose(delta, dt, rtol=1e-10, atol=1e-14):
        raise ValueError('Second-order backward differences require uniformly increasing time.')
    if int(start_index) != start_index or not 3 <= start_index < len(time):
        raise ValueError('start_index must be an integer from 3 through len(time)-1.')
    coefficients = select_coefficients(coefficients, system, n_frequencies)
    target_indices = np.arange(int(start_index), len(time))
    observation_indices = target_indices - 1
    observed = state[:, 3:] if system == 'VT' else state
    derivative = (3 * observed[observation_indices]
                  - 4 * observed[observation_indices - 1]
                  + observed[observation_indices - 2]) / (2 * dt)
    features = candidate_features(state[observation_indices], derivative, system, n_frequencies)
    prediction = features @ coefficients.T
    baseline = derivative[:, state_size // 2:] if system != 'VT' else derivative
    if system == 'VT':
        if velocity_scale is None:
            raise ValueError('VT requires velocity_scale=(velocity_std+1e-8)*1e-3.')
        scale = np.asarray(velocity_scale, dtype=float)
        if scale.shape != (3,) or not np.isfinite(scale).all() or np.any(scale <= 0):
            raise ValueError('VT velocity_scale must contain three positive finite values.')
        prediction = prediction * scale
        baseline = baseline * scale
    elif velocity_scale is not None:
        raise ValueError('velocity_scale is used only for VT.')
    return {
        'prediction': prediction,
        'baseline_backward_difference_hold': baseline,
        'target_indices': target_indices,
        'observation_indices': observation_indices,
        'time': time[target_indices],
        'observation_time': time[observation_indices],
        'forecast_horizon': dt,
        'protocol': 'causal_observation_assisted_backward_difference_one_step_hold',
        'acceleration_unit': 'm/s^2' if system == 'VT' else 'rad/s^2',
    }
