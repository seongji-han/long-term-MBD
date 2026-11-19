from pathlib import Path
import argparse, csv, json
import numpy as np
from scipy.signal import welch
ROOT = Path(__file__).resolve().parents[1]

def spectral_metrics(z):
    mask = z['extrapolation_mask']
    time = z['time'][mask]
    ref = z['reference'][mask]
    fs = 1 / np.mean(np.diff(time))
    rows = []
    psdarrays = {}
    for j in range(3):
        f, p = welch(ref[:, j], fs=fs, window='hann', nperseg=1024, noverlap=512, detrend='constant', scaling='density')
        support = f <= min(40000.0, fs / 2)
        f = f[support]
        p = p[support]
        cent = np.trapz(f * p, f) / np.trapz(p, f)
        dom = f[1:][np.argmax(p[1:])]
        psdarrays[f'frequency_{j}'] = f
        psdarrays[f'reference_psd_{j}'] = p
        for k in list(z['methods']) + ['baseline_previous_observation', 'baseline_backward_difference_hold']:
            pred = z[k if k.startswith('baseline_') else 'pred_' + k][mask, j]
            fm, pm = welch(pred, fs=fs, window='hann', nperseg=1024, noverlap=512, detrend='constant', scaling='density')
            pm = pm[support]
            assert np.array_equal(fm[support], f)
            cm = np.trapz(f * pm, f) / np.trapz(pm, f) if np.trapz(pm, f) > 0 else np.nan
            dis = np.sqrt(np.trapz((pm - p) ** 2, f) / (np.trapz(p * p, f) + 1e-30))
            high = f >= 10000.0
            rows.append({'method': k, 'component': 'xyz'[j], 'nrmse': float(np.linalg.norm(pred - ref[:, j]) / np.linalg.norm(ref[:, j])), 'spectral_centroid_relative_error': float(abs(cm - cent) / (abs(cent) + 1e-15)), 'normalized_psd_discrepancy': float(dis), 'reference_centroid_hz': float(cent), 'predicted_centroid_hz': float(cm), 'reference_dominant_frequency_hz': float(dom), 'predicted_dominant_frequency_hz': float(f[1:][np.argmax(pm[1:])]), 'hf_energy_ratio_above_10khz': float(np.trapz(pm[high], f[high]) / (np.trapz(p[high], f[high]) + 1e-30))})
            psdarrays[k + f'_psd_{j}'] = pm
    params = {'window': 'periodic Hann', 'nperseg': 1024, 'noverlap': 512, 'detrend': 'constant', 'scaling': 'density', 'sample_rate_hz': float(fs), 'frequency_support_hz': [float(f[0]), float(f[-1])], 'scored_time': [float(time[0]), float(time[-1])], 'samples': len(time), 'response_units': 'm/s²', 'psd_units': '(m/s²)^2/Hz', 'psd_discrepancy': 'sqrt(trapz((Ppred-Pref)^2,f)/trapz(Pref^2,f))', 'no_resampling': 'canonical time grid shared by all methods; no interpolation or shift optimization'}
    return (params, rows, psdarrays)

def write_spectral(output_dir, params, rows, psdarrays):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / 'vt_frequency_metrics.json').write_text(json.dumps({'parameters': params, 'rows': rows}, indent=2))
    np.savez_compressed(output_dir / 'vt_frequency_psd.npz', **psdarrays)
    with (output_dir / 'vt_frequency_metrics.csv').open('w', newline='') as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    labels = {'SINDy_PI': 'SINDy', 'NeuralODE': 'Neural ODE', 'baseline_previous_observation': 'Previous observation', 'baseline_backward_difference_hold': 'Backward-FD hold'}
    table = 'Method & NRMSE & Centroid error & PSD discrepancy ' + chr(92) * 2 + chr(10) + chr(10).join((labels.get(row['method'], row['method']) + ' & ' + f"{row['nrmse']:.6f} & {row['spectral_centroid_relative_error']:.6f} & {row['normalized_psd_discrepancy']:.6f}" + ' ' + chr(92) * 2 for row in rows if row['component'] == 'z'))
    (output_dir / 'vt_frequency_table_rows.tex').write_text(table + '\n')

def interval_metric(prediction, reference):
    error = np.asarray(prediction, float) - np.asarray(reference, float)
    finite = np.isfinite(error).all()
    denominator = np.linalg.norm(reference)
    component_denominator = np.linalg.norm(reference, axis=0)
    return {'n': len(reference), 'vector_nrmse': float(np.linalg.norm(error) / denominator) if finite and denominator else None, 'component_nrmse': (np.linalg.norm(error, axis=0) / component_denominator).tolist() if finite and np.all(component_denominator) else None, 'all_finite': bool(finite)}

def main(data_dir=None, output_dir=None, check_reference=True):
    data_dir = Path(data_dir) if data_dir is not None else ROOT / 'data/revision/evaluation_results'
    output_dir = Path(output_dir) if output_dir is not None else ROOT / 'results/metrics'
    metadata = json.loads((data_dir / 'metrics.json').read_text())
    summary = {key: metadata[key] for key in ['format_version', 'common_start', 'metric']}
    summary['cases'] = {}
    for case, record in metadata['cases'].items():
        with np.load(data_dir / (case + '.npz'), allow_pickle=False) as values:
            time = values['time']
            reference = values['reference']
            assert len(time) == record['samples'] and reference.ndim == 2
            assert np.all(np.diff(time) > 0)
            np.testing.assert_allclose(np.diff(time), record['time_step'], rtol=1e-09, atol=1e-12)
            assert time[0] == values['full_reference_time'][20]
            np.testing.assert_array_equal(reference, values['full_reference'][20:])
            np.testing.assert_array_equal(values['baseline_previous_observation'], values['full_reference'][19:-1])
            np.testing.assert_array_equal(values['interpolation_mask'], time < record['boundary'])
            np.testing.assert_array_equal(values['extrapolation_mask'], time >= record['boundary'])
            methods = list(values['methods']) + ['baseline_previous_observation', 'baseline_backward_difference_hold']
            scores = {}
            for interval, mask in [('interpolation', values['interpolation_mask']), ('extrapolation', values['extrapolation_mask']), ('full_matched', np.ones(len(time), dtype=bool))]:
                scores[interval] = {}
                for method in methods:
                    prediction = values[method if method.startswith('baseline_') else 'pred_' + method]
                    assert prediction.shape == reference.shape and np.isfinite(prediction).all()
                    result = interval_metric(prediction[mask], reference[mask])
                    if check_reference:
                        expected = record['metrics'][interval][method]
                        assert result['n'] == expected['n'] and result['all_finite'] == expected['all_finite']
                        np.testing.assert_allclose(result['vector_nrmse'], expected['vector_nrmse'], rtol=1e-12, atol=1e-14)
                        np.testing.assert_allclose(result['component_nrmse'], expected['component_nrmse'], rtol=1e-12, atol=1e-14)
                    scores[interval][method] = result
            summary['cases'][case] = {key: record[key] for key in ['case', 'units', 'common_start_raw_index', 'common_start_time', 'last_time', 'time_step', 'boundary', 'methods', 'samples', 'interpolation_samples', 'extrapolation_samples']}
            summary['cases'][case]['metrics'] = scores
    assert len(summary['cases']) == 9 and (not metadata['pending_cases'])
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / 'metrics.json').write_text(json.dumps(summary, indent=2))
    with (output_dir / 'metrics.csv').open('w', newline='') as output:
        writer = csv.writer(output)
        writer.writerow(['case', 'interval', 'method', 'n', 'vector_nrmse', 'component_nrmse'])
        for case, record in summary['cases'].items():
            for interval, methods in record['metrics'].items():
                for method, score in methods.items():
                    writer.writerow([case, interval, method, score['n'], score['vector_nrmse'], json.dumps(score['component_nrmse'])])
    with np.load(data_dir / 'vt.npz', allow_pickle=False) as values:
        parameters, rows, arrays = spectral_metrics(values)
    if check_reference:
        expected = json.loads((data_dir / 'vt_frequency_metrics.json').read_text())
        assert len(rows) == len(expected['rows'])
        for actual, previous in zip(rows, expected['rows']):
            for key, value in previous.items():
                if isinstance(value, (float, int)):
                    np.testing.assert_allclose(actual[key], value, rtol=1e-12, atol=1e-14, equal_nan=True)
                else:
                    assert actual[key] == value
    write_spectral(output_dir, parameters, rows, arrays)
    return summary
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-dir', type=Path)
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--no-check', action='store_true')
    args = parser.parse_args()
    result = main(args.data_dir, args.output_dir, not args.no_check)
    print(json.dumps({'cases': len(result['cases'])}))
