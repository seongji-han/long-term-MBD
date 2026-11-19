import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import LogLocator, MaxNLocator
import numpy as np


HERE = Path(__file__).resolve().parent
INPUTS = HERE / 'plot_inputs.npz'
MANIFEST = HERE / 'plot_manifest.json'
OUTPUT = HERE.parent / 'figures'
DOFS = (2, 4, 6)
METHODS = ('MLP', 'LSTM', 'PINN', 'NeuralODE', 'SINDy_PI_custom')
COLORS = {'MLP': '#1f77b4', 'LSTM': '#ff7f0e', 'PINN': '#2ca02c',
          'NeuralODE': '#9467bd', 'SINDy_PI_custom': '#d62728'}
LABELS = {'NeuralODE': 'Neural ODE', 'SINDy_PI_custom': 'SINDy-PI'}
CAPTIONS = {
    'family_observed_responses': 'First-mass acceleration for the 2-, 4-, and 6-DOF chains under continuing observations. The selected seed-42 LSTM and customized SINDy-PI predictions are shown with the reference. Pale red shading marks the interval beyond the 5 s training boundary. Predictions retain their actual stored timestamps; no reference values are prepended to predicted traces.',
    'family_unassisted_responses': 'First-mass acceleration for the 2-, 4-, and 6-DOF chains without response updates, using the selected seed-42 models. Columns show MLP, PINN, and Neural ODE. Each panel displays its full response range on an independent vertical scale. Pale red shading marks the interval beyond the 5 s training boundary.',
    'family_learning_histories': 'Training objectives (solid, method colors) and validation acceleration NRMSE ratios (black dashed) for the selected seed-42 neural models. Rows correspond to 2, 4, and 6 DOF. Training objectives are normalized acceleration MSE for MLP/LSTM, normalized state [q,v,a] MSE for Neural ODE, and the equation/initial-condition objective for PINN. PINN uses 3000 Adam steps followed by 1000 L-BFGS steps; the dotted line marks this transition. Circles mark the selected validation checkpoints. The two plotted quantities are dimensionless but have different definitions.'}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def refresh(root):
    root = root.resolve()
    sources, arrays, history_definitions = {}, {}, []

    def register(path):
        sources[str(path.relative_to(root))] = sha(path)
        return path

    def read_json(path):
        return json.loads(register(path).read_text())

    def read_npz(path):
        with np.load(register(path), allow_pickle=False) as archive:
            return {key: archive[key] for key in archive.files}

    family = read_json(root / 'results/LSTM_family_246/evaluation_summary.json')
    assert family['status'] == 'complete'
    for n in DOFS:
        data = read_npz(root / 'data' / f'chain_N{n}.npz')
        arrays[f'response_N{n}_reference_time'] = data['t_test']
        arrays[f'response_N{n}_reference'] = data['a_test'][:, 0]
        for method in METHODS:
            if method == 'LSTM':
                directory = root / 'results/LSTM_family_246/evaluation' / f'N{n}' / 'overall_seed_42'
            else:
                directory = root / 'results' / method / f'N{n}' / 'seed_42'
            prediction = read_npz(directory / 'prediction.npz')
            metadata = read_json(directory / 'metadata.json')
            indices = np.rint(prediction['time'] / 0.005).astype(int)
            np.testing.assert_allclose(prediction['time'], data['t_test'][indices], rtol=0, atol=1e-12)
            np.testing.assert_allclose(prediction['reference'], data['a_test'][indices], rtol=1e-12, atol=1e-12)
            assert np.isfinite(prediction['prediction']).all()
            np.testing.assert_array_equal(indices[prediction['time'] > 5], np.arange(1001, 4001))
            arrays[f'response_N{n}_{method}_time'] = prediction['time']
            arrays[f'response_N{n}_{method}'] = prediction['prediction'][:, 0]
            if method == 'SINDy_PI_custom':
                continue
            prefix = f'history_N{n}_{method}'
            if method in ('MLP', 'LSTM'):
                config = metadata['config']
                identity = f"d{config['depth']}_w{config['width']}_lr{config['lr']:.0e}_s42"
                if method == 'LSTM':
                    history_path = root / 'results/LSTM_family_246/trials' / f'N{n}_l20_{identity}' / 'history.npz'
                else:
                    history_path = root / 'results/MLP' / f'N{n}' / 'trials' / identity / 'history.npz'
                history = read_npz(history_path)
                train_x, train_y = history['epoch'], history['train_normalized_mse']
                valid_x, valid_y = history['epoch'], history['valid_acceleration_nrmse']
                selected = metadata['best_epoch']
                objective = 'Normalized acceleration MSE'
            elif method == 'PINN':
                history_path = root / metadata['history_file']
                history = read_json(history_path)
                def step(stage, iteration):
                    return iteration + (3000 if stage == 'lbfgs' else 0)
                train_x = np.asarray([step(row[0], row[1]) for row in history['training']])
                train_y = np.asarray([row[2] for row in history['training']])
                valid_x = np.asarray([step(row['stage'], row['iteration']) for row in history['validation']])
                valid_y = np.asarray([row['nrmse'] for row in history['validation']])
                selected = step(*metadata['selected_at'])
                objective = 'Equation residual plus initial displacement and velocity objectives'
            else:
                history_path = root / 'results/NeuralODE' / f'N{n}' / metadata['trial_directory'] / 'history.npz'
                history = read_npz(history_path)
                train_x, train_y = history['train_step'], history['train_loss']
                valid_x, valid_y = history['validation_step'], history['validation_nrmse']
                selected = metadata['best_iteration']
                objective = 'Normalized state [q,v,a] MSE'
            for label, values in [('train_x', train_x), ('train_y', train_y), ('valid_x', valid_x), ('valid_y', valid_y)]:
                values = np.asarray(values)
                assert np.isfinite(values).all()
                if label.endswith('_y'):
                    assert np.all(values > 0)
                arrays[f'{prefix}_{label}'] = values
            arrays[f'{prefix}_selected_step'] = np.asarray(selected)
            assert selected in valid_x
            history_definitions.append({'dof': n, 'method': method, 'seed': 42,
                                        'history': str(history_path.relative_to(root)),
                                        'training_objective': objective,
                                        'validation_metric': 'Physical joint acceleration NRMSE, ratio',
                                        'validation_target_start_index': 20 if method == 'LSTM' else None,
                                        'LSTM_configuration_selection_start_index': 80 if method == 'LSTM' else None,
                                        'selected_step': int(selected)})
    HERE.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(INPUTS, **arrays)
    manifest = {'status': 'inputs_verified', 'dofs': list(DOFS), 'seed': 42,
                'response_component': 'First mass acceleration (m/s^2)',
                'response_component_selection': 'Same first component for every method and system size; not selected by error',
                'post_training_indices': [1001, 4000], 'post_training_samples': 3000,
                'source_files_sha256': sources, 'plot_inputs_sha256': sha(INPUTS),
                'learning_history_definitions': history_definitions, 'captions': CAPTIONS}
    MANIFEST.write_text(json.dumps(manifest, indent=2) + '\n')


def response_axis(ax):
    ax.axvspan(5, 20, color='red', alpha=0.10, linewidth=0, zorder=-2)
    ax.set_xlim(0, 20)
    ax.set_xticks([0, 5, 10, 15, 20])
    ax.margins(y=0.07)
    ax.grid(True, which='major', linestyle='--', linewidth=0.65, color='0.67')
    ax.set_axisbelow(True)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4))


def save(fig, name, destination, outputs):
    for suffix in ('pdf', 'png'):
        path = destination / f'{name}.{suffix}'
        fig.savefig(path, dpi=300, facecolor='white')
        outputs[path.name] = sha(path)
    plt.close(fig)


def plot(destination):
    manifest = json.loads(MANIFEST.read_text())
    assert sha(INPUTS) == manifest['plot_inputs_sha256']
    with np.load(INPUTS, allow_pickle=False) as archive:
        inputs = {key: archive[key] for key in archive.files}
    destination.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.family': 'serif', 'font.size': 8.5,
                         'axes.labelsize': 9, 'axes.titlesize': 9,
                         'legend.fontsize': 8.5, 'xtick.labelsize': 8,
                         'ytick.labelsize': 8, 'lines.linewidth': 1.5,
                         'axes.linewidth': 0.75, 'pdf.fonttype': 42, 'ps.fonttype': 42,
                         'mathtext.fontset': 'dejavuserif'})
    outputs = {}
    fig, axes = plt.subplots(3, 1, figsize=(5.2, 4.4), sharex=True)
    for row, (ax, n) in enumerate(zip(axes, DOFS)):
        ax.plot(inputs[f'response_N{n}_reference_time'], inputs[f'response_N{n}_reference'], color='black', linewidth=2, label='Reference')
        for method in ('LSTM', 'SINDy_PI_custom'):
            ax.plot(inputs[f'response_N{n}_{method}_time'], inputs[f'response_N{n}_{method}'], color=COLORS[method], label=LABELS.get(method, method))
        response_axis(ax)
        ax.set_title(f'({chr(97 + row)}) {n} DOF', loc='left', pad=4)
        ax.set_ylabel(r'$\ddot q_1$ (m/s$^2$)')
    axes[-1].set_xlabel(r'$t$ (s)')
    fig.legend(*axes[0].get_legend_handles_labels(), loc='upper center', ncol=3, frameon=False, bbox_to_anchor=(0.56, 1.005))
    fig.subplots_adjust(left=0.14, right=0.985, bottom=0.10, top=0.88, hspace=0.43)
    save(fig, 'family_observed_responses', destination, outputs)

    fig, axes = plt.subplots(3, 3, figsize=(5.2, 4.8), sharex=True)
    for row, n in enumerate(DOFS):
        for col, method in enumerate(('MLP', 'PINN', 'NeuralODE')):
            ax = axes[row, col]
            ax.plot(inputs[f'response_N{n}_reference_time'], inputs[f'response_N{n}_reference'], color='black', linewidth=2)
            ax.plot(inputs[f'response_N{n}_{method}_time'], inputs[f'response_N{n}_{method}'], color=COLORS[method])
            response_axis(ax)
            ax.set_xticks([0, 10, 20])
            ax.set_title(f'({chr(97 + row * 3 + col)}) {n} DOF', loc='left', pad=4, fontsize=8.5)
            if col == 0:
                ax.set_ylabel(r'$\ddot q_1$ (m/s$^2$)')
            if row == 2:
                ax.set_xlabel(r'$t$ (s)')
    handles = [Line2D([0], [0], color='black', linewidth=2, label='Reference')]
    handles += [Line2D([0], [0], color=COLORS[m], linewidth=1.5, label=LABELS.get(m, m)) for m in ('MLP', 'PINN', 'NeuralODE')]
    fig.legend(handles=handles, loc='upper center', ncol=4, frameon=False, bbox_to_anchor=(0.52, 1.005), handlelength=1.8, columnspacing=1.1)
    for col, method in enumerate(('MLP', 'PINN', 'NeuralODE')):
        axes[0, col].text(0.5, 1.30, LABELS.get(method, method), transform=axes[0, col].transAxes, ha='center', va='bottom', fontsize=9)
    fig.subplots_adjust(left=0.12, right=0.985, bottom=0.09, top=0.83, wspace=0.42, hspace=0.53)
    save(fig, 'family_unassisted_responses', destination, outputs)

    fig, axes = plt.subplots(3, 4, figsize=(5.2, 4.9))
    for row, n in enumerate(DOFS):
        for col, method in enumerate(('MLP', 'LSTM', 'PINN', 'NeuralODE')):
            ax = axes[row, col]
            prefix = f'history_N{n}_{method}'
            train_x, train_y = inputs[f'{prefix}_train_x'], inputs[f'{prefix}_train_y']
            valid_x, valid_y = inputs[f'{prefix}_valid_x'], inputs[f'{prefix}_valid_y']
            selected = int(inputs[f'{prefix}_selected_step'])
            ax.semilogy(train_x, train_y, color=COLORS[method], linewidth=1.0)
            ax.semilogy(valid_x, valid_y, color='black', linestyle='--', linewidth=1.0)
            at_selected = np.flatnonzero(valid_x == selected)[-1]
            ax.plot(selected, valid_y[at_selected], marker='o', markerfacecolor='white', markeredgecolor='black', markersize=3.3, linestyle='none', zorder=5, clip_on=False)
            maximum = {'MLP': 2000, 'LSTM': 2000, 'PINN': 4000, 'NeuralODE': 3000}[method]
            ax.set_xlim(0, maximum)
            ax.set_xticks([0, maximum])
            ax.set_xticklabels(['0', f'{maximum // 1000}k'])
            ax.yaxis.set_major_locator(LogLocator(base=10, numticks=4))
            ax.grid(True, which='major', linestyle='--', linewidth=0.6, color='0.75')
            ax.set_axisbelow(True)
            ax.set_title(f'{n} DOF', loc='left', fontsize=8.3, pad=3)
            if method == 'PINN':
                ax.axvline(3000, color='0.5', linestyle=':', linewidth=0.7)
            if col == 0:
                ax.set_ylabel('Objective / NRMSE', fontsize=8)
            if row == 2:
                ax.set_xlabel('Epoch' if method in ('MLP', 'LSTM') else 'Step', fontsize=8.5)
            if row == 0:
                ax.text(0.5, 1.33, LABELS.get(method, method), transform=ax.transAxes, ha='center', va='bottom', fontsize=8.5)
            ax.tick_params(axis='both', labelsize=7.5, pad=2)
    handles = [Line2D([0], [0], color='0.4', linewidth=1.1, label='Training objective'),
               Line2D([0], [0], color='black', linestyle='--', linewidth=1.1, label='Validation NRMSE'),
               Line2D([0], [0], marker='o', markerfacecolor='white', color='black', linestyle='none', markersize=3.3, label='Selected')]
    fig.legend(handles=handles, loc='upper center', ncol=3, frameon=False, bbox_to_anchor=(0.52, 1.005), fontsize=8, columnspacing=1.0, handlelength=1.8)
    fig.subplots_adjust(left=0.13, right=0.985, bottom=0.09, top=0.83, wspace=0.65, hspace=0.55)
    save(fig, 'family_learning_histories', destination, outputs)
    manifest.update(status='complete', plotting_script_sha256=sha(Path(__file__)), outputs_sha256=outputs,
                    figures_count=3, output_directory='figures',
                    style={'font': 'serif', 'response_linewidth': 1.5, 'reference_linewidth': 2,
                           'post_training_shading': 'pale red, t=5..20', 'x_limits': [0, 20],
                           'response_ranges': 'All stored values displayed without clipping; independent panel y scales'})
    MANIFEST.write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps({'status': 'complete', 'figures': list(CAPTIONS), 'source_files': len(manifest['source_files_sha256'])}))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--refresh-from', type=Path)
    parser.add_argument('--output-dir', type=Path, default=OUTPUT)
    args = parser.parse_args()
    if args.refresh_from:
        refresh(args.refresh_from)
    plot(args.output_dir)


if __name__ == '__main__':
    main()
