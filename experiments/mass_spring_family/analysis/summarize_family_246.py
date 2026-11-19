import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    snapshot = json.loads((ROOT / 'analysis' / 'family_246_execution_hashes.json').read_text())
    for name, expected in snapshot['source_hashes'].items():
        assert sha(ROOT / name) == expected, f'Source changed during execution: {name}'
    for n, expected in snapshot['data_hashes'].items():
        assert sha(ROOT / 'data' / f'chain_N{n}.npz') == expected, f'Input data changed: {n}'
    family_file = ROOT / 'results' / 'LSTM_family_246' / 'evaluation_summary.json'
    family = json.loads(family_file.read_text())
    assert family['status'] == 'complete'
    scores, files = [], []
    for n in (2, 4, 6):
        source = ROOT / 'data' / f'chain_N{n}.npz'
        with np.load(source, allow_pickle=False) as archive:
            reference_times = archive['t_test']
            reference_values = archive['a_test']
        for method in ('MLP', 'LSTM', 'PINN', 'NeuralODE', 'SINDy_PI_custom'):
            seeds = (42,) if method == 'SINDy_PI_custom' else (42, 123, 2026)
            values = []
            for seed in seeds:
                if method == 'LSTM':
                    directory = ROOT / 'results' / 'LSTM_family_246' / 'evaluation' / f'N{n}' / f'overall_seed_{seed}'
                else:
                    directory = ROOT / 'results' / method / f'N{n}' / f'seed_{seed}'
                prediction_file = directory / 'prediction.npz'
                metadata_file = directory / 'metadata.json'
                metadata = json.loads(metadata_file.read_text())
                with np.load(prediction_file, allow_pickle=False) as archive:
                    t, ref, pred = archive['time'], archive['reference'], archive['prediction']
                indices = np.rint(t / 0.005).astype(int)
                np.testing.assert_allclose(t, reference_times[indices], rtol=0, atol=1e-12)
                np.testing.assert_allclose(ref, reference_values[indices], rtol=1e-12, atol=1e-12)
                mask = t > 5.0
                assert mask.sum() == 3000 and pred.shape == ref.shape and np.isfinite(pred).all()
                np.testing.assert_array_equal(indices[mask], np.arange(1001, 4001))
                error = float(np.linalg.norm(pred[mask] - ref[mask]) / np.linalg.norm(ref[mask]))
                if method == 'LSTM':
                    np.testing.assert_allclose(error, metadata['extrapolation_nrmse'], rtol=1e-12)
                if method == 'SINDy_PI_custom':
                    np.testing.assert_allclose(error, metadata['scores']['extrapolation']['joint_nrmse'], rtol=1e-12)
                values.append(error)
                files.append({'dof': n, 'method': method, 'seed': seed,
                              'prediction': str(prediction_file.relative_to(ROOT)),
                              'prediction_sha256': sha(prediction_file),
                              'metadata_sha256': sha(metadata_file),
                              'data_sha256': sha(source), 'nrmse': error, 'post_training_samples': 3000})
            scores.append({'dof': n, 'method': method, 'seed_count': len(seeds),
                           'mean_percent': float(np.mean(values) * 100),
                           'sample_sd_percentage_points': float(np.std(values, ddof=1) * 100) if len(values) > 1 else None,
                           'seed_scores_percent': [v * 100 for v in values]})
    result = {'status': 'complete', 'dofs': [2, 4, 6], 'metric': 'Relative L2 acceleration NRMSE at t > 5s: norm(prediction-reference)/norm(reference)',
              'amendment_sha256': sha(ROOT / 'amendments' / '004_six_dof_family.json'),
              'LSTM_family_summary_sha256': sha(family_file), 'scores': scores, 'files': files,
              'scope': 'Author-approved follow-up after the original 2/4/8-DOF and partial LSTM results were known.',
              'original_8dof_results_preserved': True, 'full_80_candidate_LSTM_search_completed': False}
    (ROOT / 'analysis' / 'family_246_summary.json').write_text(json.dumps(result, indent=2) + '\n')
    rows = ['# Nonlinear mass–spring family: 2, 4, and 6 DOF', '',
            'Post-training acceleration NRMSE (%), t > 5 s. Neural-model entries show mean ± sample standard deviation over seeds 42, 123, and 2026; customized SINDy-PI is deterministic.', '',
            '| Method | 2 DOF | 4 DOF | 6 DOF |', '|---|---:|---:|---:|']
    for method in ('MLP', 'LSTM', 'PINN', 'NeuralODE', 'SINDy_PI_custom'):
        cells = []
        for n in (2, 4, 6):
            row = next(s for s in scores if s['method'] == method and s['dof'] == n)
            cell = f"{row['mean_percent']:.4f}"
            if row['sample_sd_percentage_points'] is not None:
                cell += f" ± {row['sample_sd_percentage_points']:.4f}"
            cells.append(cell)
        rows.append('| ' + method + ' | ' + ' | '.join(cells) + ' |')
    rows += ['', 'LSTM uses actual past acceleration windows of 20 samples for each next-step prediction; SINDy-PI uses previous measured positions and velocities. MLP and PINN evaluate time directly; Neural ODE integrates from its initial state without response updates.', '',
             'LSTM selection uses the same 13 completed architecture/learning-rate candidates and common validation target index 80 onward for all three DOFs. The 2/4-DOF structures were fixed before 6-DOF generation. This follow-up adds selected-seed repetitions; it does not complete the stopped 80-candidate search. MLP, PINN, and Neural ODE retain 16, 8, and 8 candidates, respectively. Training spans 0–5 s and the sampling interval is 0.005 s.', '',
             'Earlier 2/4-DOF LSTM three-seed summaries correspond to the original 8-candidate selections and must not be relabeled as results of this 13-candidate follow-up. Existing 8-DOF outputs remain preserved. These comparisons describe one mechanical family with one initial-condition construction per DOF; the three seeds quantify neural-network training variability.', '']
    (ROOT / 'analysis' / 'family_246_report.md').write_text('\n'.join(rows))
    print(json.dumps({'status': 'complete', 'audited_predictions': len(files), 'scores': scores}))


if __name__ == '__main__':
    main()
