import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--method', choices=['MLP', 'SINDy'], required=True)
    args = parser.parse_args()
    amendment = ROOT / 'amendments' / '004_six_dof_family.json'
    assert amendment.exists()
    assert json.loads((ROOT / 'data' / 'chain_N6_validation.json').read_text())['status'] == 'passed'
    if args.method == 'MLP':
        import torch
        import mlp_lstm as m
        torch.set_num_threads(2)
        torch.set_num_interop_threads(1)
        protocol = json.loads((ROOT / 'protocol.json').read_text())
        extension = json.loads((ROOT / 'amendments' / '001_mlp_width_validation_extension.json').read_text())
        protocol['grids']['MLP']['widths'] = sorted(set(protocol['grids']['MLP']['widths'] + extension['additional_widths']))
        m.run_study('MLP', 6, protocol)
        return
    import numpy as np
    import sindy_custom_mass_spring as s
    n = 6
    data = s.load_data(n)
    fits = [s.fit_one(n, i, data) for i in range(n)]
    directory = s.OUTPUT / 'N6'
    s.write_json(directory / 'all_fits_complete.json', {
        'all_fits_completed_before_test': True,
        'amendment_sha256': s.digest(amendment),
        'fits': fits,
    })
    coefficients = s.load_coefficients(n)
    scores = {}
    for split in ['train', 'valid', 'test']:
        indices, prediction = s.predict(data[f'q_{split}'], data[f'v_{split}'], coefficients)
        reference = data[f'a_{split}'][indices]
        times = data[f't_{split}'][indices]
        scores[split] = s.metric(prediction, reference)
        if split == 'test':
            mask = times > 5.0
            assert mask.sum() == 3000
            scores['extrapolation'] = s.metric(prediction[mask], reference[mask])
            scores['interpolation'] = s.metric(prediction[~mask], reference[~mask])
            scores['acceleration_persistence_extrapolation'] = s.metric(data['a_test'][indices - 1][mask], reference[mask])
            destination = directory / 'seed_42'
            destination.mkdir(exist_ok=True)
            np.savez_compressed(destination / 'prediction.npz', time=times,
                                reference=reference, prediction=prediction,
                                target_indices=indices, observation_indices=indices - 1)
        else:
            np.savez_compressed(directory / f'{split}_prediction.npz', time=times,
                                reference=reference, prediction=prediction)
    audit = s.audit_case(n, data, coefficients)
    s.write_json(directory / 'completion_audit.json', audit)
    metadata = {
        'method': 'SINDy_PI_custom', 'dof': n, 'deterministic': True, 'seed': 42,
        'candidate_rule': 'Unchanged local mechanical candidates from amendment002, extended to6DOF by amendment004.',
        'prediction_protocol': 'Previous measured positions and velocities; one-step hold; no acceleration RHS or future observation inputs.',
        'test_evaluated_after_all_fits': True, 'scores': scores, 'audit': audit,
        'amendment_sha256': s.digest(amendment),
        'data_sha256': s.digest(ROOT / 'data' / 'chain_N6.npz'),
        'prediction_sha256': s.digest(destination / 'prediction.npz'),
    }
    s.write_json(destination / 'metadata.json', metadata)
    print(json.dumps({'method': 'SINDy_PI_custom', 'n': n, 'status': 'complete',
                      'extrapolation_percent': scores['extrapolation']['joint_nrmse'] * 100}), flush=True)


if __name__ == '__main__':
    main()
