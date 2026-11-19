import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'methods'))
import mlp_lstm
import neural_ode
import pinn
import sindy_custom_mass_spring as sindy


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def replay(method, n, seed, metadata, data, times):
    torch.set_num_threads(2 if method in ('PINN', 'NeuralODE') else 1)
    if method in ('MLP', 'LSTM'):
        identity = mlp_lstm.trial_name(metadata['config'], seed)
        if method == 'LSTM':
            checkpoint = ROOT / 'results/LSTM_family_246/trials' / f'N{n}_l20_{identity}' / 'checkpoint.pt'
        else:
            checkpoint = ROOT / 'results/MLP' / f'N{n}/trials' / identity / 'checkpoint.pt'
        saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
        model = mlp_lstm.make_model(method, n, metadata['config'])
        model.load_state_dict(saved['model_state'])
        mean = data['a_train'].mean(axis=0)
        scale = data['a_train'].std(axis=0)
        np.testing.assert_array_equal(mean, metadata['normalization_mean'])
        np.testing.assert_array_equal(scale, metadata['normalization_scale'])
        if method == 'LSTM':
            inputs = mlp_lstm.windows((data['a_test'] - mean) / scale, 20)[60:]
        else:
            inputs = (times / 5.)[:, None]
        prediction = mlp_lstm.predict_tensor(model, torch.tensor(inputs, dtype=torch.float32))
        return prediction.numpy().astype(np.float64) * scale + mean, [checkpoint]
    if method == 'PINN':
        checkpoint = ROOT / metadata['checkpoint']
        saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
        model = pinn.PINN(n, saved['config']['depth'], saved['config']['width'])
        model.load_state_dict(saved['state_dict'])
        model.eval()
        with torch.no_grad():
            prediction = model.derivatives(torch.tensor(times, dtype=pinn.DTYPE).reshape(-1, 1))[2].numpy()
        return prediction, [checkpoint]
    if method == 'NeuralODE':
        directory = ROOT / 'results/NeuralODE' / f'N{n}'
        config = {k: metadata[k] for k in ('depth', 'width', 'lr', 'seed')}
        trial = metadata['trial_directory'] if seed == 42 else 'repeats/' + neural_ode.trial_name(config)
        checkpoint = directory / trial / 'best.pt'
        model = neural_ode.ODEFunc(3*n, metadata['depth'], metadata['width'])
        model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True))
        model.eval()
        train = np.concatenate([data['q_train'], data['v_train'], data['a_train']], axis=1)
        mean, scale = train.mean(axis=0), train.std(axis=0)
        np.testing.assert_array_equal(mean, metadata['normalization_mean'])
        np.testing.assert_array_equal(scale, metadata['normalization_std'])
        initial = np.concatenate([data['q_test'][0], data['v_test'][0], data['a_test'][0]])
        initial = torch.tensor((initial - mean) / scale, dtype=torch.float32)
        with torch.no_grad():
            states = neural_ode.integrate(model, initial, len(data['t_test']), float(np.diff(data['t_test']).mean())).numpy() * scale + mean
        return states[20:, 2*n:], [checkpoint]
    checkpoints = [ROOT / 'results/SINDy_PI_custom' / f'N{n}/row_{i}/coefficients.npz' for i in range(n)]
    coefficients = []
    for checkpoint in checkpoints:
        with np.load(checkpoint, allow_pickle=False) as archive:
            coefficients.append(archive['coefficients'])
    _, prediction = sindy.predict(data['q_test'], data['v_test'], coefficients)
    return prediction, checkpoints


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--replay', action='store_true')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    snapshot = json.loads((ROOT / 'analysis/family_246_execution_hashes.json').read_text())
    for name, expected in snapshot['source_hashes'].items():
        assert sha(ROOT / name) == expected, name
    for n, expected in snapshot['data_hashes'].items():
        assert sha(ROOT / f'data/chain_N{n}.npz') == expected, n
    expected = json.loads((ROOT / 'analysis/family_246_summary.json').read_text())
    family = json.loads((ROOT / 'results/LSTM_family_246/evaluation_summary.json').read_text())
    freeze = ROOT / 'results/LSTM_family_246/selection_frozen.json'
    assert family['status'] == 'complete' and family['selection_freeze_sha256'] == sha(freeze)
    results = []
    for item in expected['files']:
        n, method, seed = item['dof'], item['method'], item['seed']
        prediction_file = ROOT / item['prediction']
        metadata_file = prediction_file.with_name('metadata.json')
        assert sha(prediction_file) == item['prediction_sha256']
        assert sha(metadata_file) == item['metadata_sha256']
        metadata = json.loads(metadata_file.read_text())
        with np.load(ROOT / f'data/chain_N{n}.npz', allow_pickle=False) as source:
            data = {key: source[key] for key in source.files}
        with np.load(prediction_file, allow_pickle=False) as source:
            times, reference, prediction = source['time'], source['reference'], source['prediction']
        indices = np.rint(times / .005).astype(int)
        np.testing.assert_allclose(times, data['t_test'][indices], rtol=0, atol=1e-12)
        np.testing.assert_array_equal(reference, data['a_test'][indices])
        external = times > 5.
        np.testing.assert_array_equal(indices[external], np.arange(1001, 4001))
        score = float(np.linalg.norm(prediction[external] - reference[external]) / np.linalg.norm(reference[external]))
        np.testing.assert_allclose(score, item['nrmse'], rtol=1e-12)
        record = {'dof': n, 'method': method, 'seed': seed, 'nrmse': score, 'post_training_samples': int(external.sum())}
        if args.replay:
            regenerated, checkpoints = replay(method, n, seed, metadata, data, times)
            np.testing.assert_allclose(regenerated, prediction, rtol=2e-6, atol=2e-6)
            record['replay_max_absolute_difference'] = float(np.max(np.abs(regenerated - prediction)))
            record['checkpoints'] = [{'path': str(p.relative_to(ROOT)), 'sha256': sha(p)} for p in checkpoints]
        results.append(record)
    for row in expected['scores']:
        scores = [x['nrmse'] for x in results if x['dof'] == row['dof'] and x['method'] == row['method']]
        np.testing.assert_allclose(np.mean(scores) * 100, row['mean_percent'], rtol=1e-12)
        if len(scores) > 1:
            np.testing.assert_allclose(np.std(scores, ddof=1) * 100, row['sample_sd_percentage_points'], rtol=1e-12)
    report = {'status': 'passed', 'selected_prediction_count': len(results), 'replayed': args.replay,
              'source_and_data_hashes_verified': True, 'means_and_sample_standard_deviations_verified': True,
              'results': results}
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({'status': 'passed', 'selected_prediction_count': len(results), 'replayed': args.replay,
                      'maximum_replay_difference': max((x.get('replay_max_absolute_difference', 0.) for x in results), default=0.)}))


if __name__ == '__main__':
    main()
