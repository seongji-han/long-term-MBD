from pathlib import Path
import argparse, hashlib, json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import LogLocator, NullLocator, MaxNLocator
ROOT = Path(__file__).resolve().parents[1]
BLUE = '#1f77b4'
RED = '#d62728'

def draw(ax, case, model):
    prefix = case + '__' + model
    x = z[prefix + '__x']
    field = 'train_loss_total' if model == 'PINN' else 'train_loss'
    y = z[prefix + '__' + field]
    assert np.all(np.isfinite(y)) and np.all(y > 0)
    if model == 'NeuralODE':
        ax.plot(x, y, color=BLUE, alpha=0.32, lw=0.55, rasterized=True)
        n = len(x) // 100
        mx = np.median(x[:n * 100].reshape(n, 100), axis=1)
        my = np.median(y[:n * 100].reshape(n, 100), axis=1)
        ax.plot(mx, my, color='black', lw=1.1)
    else:
        ax.plot(x, y, color=BLUE, marker='o' if model == 'PINN' else None, ms=2.1)
    vk = prefix + '__' + ('valid_loss_total' if model == 'PINN' else 'valid_loss')
    vals = [y]
    if vk in z:
        v = z[vk]
        assert np.all(np.isfinite(v)) and np.all(v > 0)
        vals.append(v)
        ax.plot(x, v, color=RED, ls='--', lw=1.05, marker='s' if model == 'PINN' else None, ms=1.8)
        if model in ['MLP', 'LSTM']:
            i = int(np.argmin(v))
            ax.plot(x[i], v[i], 'o', ms=3.6, mfc='white', mec='black', mew=0.8, zorder=5, clip_on=False)
    values = np.concatenate(vals)
    lo, hi = (float(values.min()), float(values.max()))
    margin = max(0.12, 0.045 * (np.log10(hi) - np.log10(lo)))
    ax.set_yscale('log')
    ax.set_ylim(10 ** (np.log10(lo) - margin), 10 ** (np.log10(hi) + margin))
    ax.set_xlim(0, float(x[-1]))
    ax.xaxis.set_major_locator(MaxNLocator(3, integer=True))
    ax.yaxis.set_major_locator(LogLocator(base=10, numticks=4))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.tick_params(axis='both', labelsize=9.5, length=3, pad=2)
    ax.grid(True, ls='--', lw=0.5, alpha=0.35)
    ax.set_axisbelow(True)
    plot_records.append({'run_id': prefix, 'n_training_records': len(y), 'n_validation_records': len(z[vk]) if vk in z else 0, 'all_raw_records_plotted': True, 'x_end': float(x[-1]), 'y_min_display': ax.get_ylim()[0], 'y_max_display': ax.get_ylim()[1], 'node_block_median_size': 100 if model == 'NeuralODE' else None})

def legend(fig):
    h = [Line2D([], [], color=BLUE, label='Training'), Line2D([], [], color=RED, ls='--', label='Validation / PINN test residual'), Line2D([], [], color='black', lw=1.1, label='Neural ODE: 100-step median'), Line2D([], [], color='none', marker='o', mfc='white', mec='black', ms=4, label='Minimum validation MSE (MLP/LSTM)')]
    fig.legend(handles=h, loc='upper center', ncol=2, frameon=False, fontsize=10, bbox_to_anchor=(0.54, 1.003), columnspacing=1.6, handlelength=2.2)

def save(fig, name):
    fig.savefig(OUT / (name + '.pdf'))
    fig.savefig(OUT / (name + '.png'), dpi=220)
    plt.close(fig)

def main(data_dir=None, output_dir=None):
    global z, OUT, plot_records
    data_dir = Path(data_dir) if data_dir is not None else ROOT / 'data/revision/learning_history'
    OUT = Path(output_dir) if output_dir is not None else ROOT / 'results/figures/learning_history'
    OUT.mkdir(parents=True, exist_ok=True)
    input_path = data_dir / 'selected_learning_histories.npz'
    plot_records = []
    plt.rcdefaults()
    plt.rcParams.update({'font.family': 'serif', 'font.size': 10.5, 'axes.linewidth': 0.8, 'lines.linewidth': 1.15, 'pdf.fonttype': 42, 'ps.fonttype': 42})
    with np.load(input_path, allow_pickle=False) as z:
        models = ['MLP', 'LSTM', 'NeuralODE', 'PINN']
        titles = ['MLP', 'LSTM', 'Neural ODE', 'PINN']
        cases = ['sp_clean', 'dp_weak', 'dp_moderate', 'dp_strong']
        labels = ['Single\npendulum', 'Double\npendulum\nweak', 'Double\npendulum\nmoderate', 'Double\npendulum\nstrong']
        fig, axes = plt.subplots(4, 4, figsize=(7.8, 6.6))
        fig.subplots_adjust(left=0.17, right=0.99, bottom=0.075, top=0.87, hspace=0.5, wspace=0.49)
        for r, (case, label) in enumerate(zip(cases, labels)):
            for c, (model, title) in enumerate(zip(models, titles)):
                ax = axes[r, c]
                draw(ax, case, model)
                if r == 0:
                    ax.set_title(title, fontsize=12, pad=8)
                if c == 0:
                    fig.text(0.055, (ax.get_position().y0 + ax.get_position().y1) / 2, label, ha='center', va='center', fontsize=10.5)
                if r == 3:
                    ax.set_xlabel('Epoch' if model in ['MLP', 'LSTM'] else 'Iteration' if model == 'NeuralODE' else 'Training step', fontsize=10.5)
        legend(fig)
        save(fig, 'selected_loss_clean')
        cases = ['sp_noise10', 'sp_noise20', 'sp_noise30', 'sp_noise40', 'vt']
        labels = ['Single\npendulum\n10% noise', 'Single\npendulum\n20% noise', 'Single\npendulum\n30% noise', 'Single\npendulum\n40% noise', 'Transmission']
        fig, axes = plt.subplots(5, 3, figsize=(7.8, 7.2))
        fig.subplots_adjust(left=0.18, right=0.99, bottom=0.07, top=0.88, hspace=0.5, wspace=0.39)
        for r, (case, label) in enumerate(zip(cases, labels)):
            for c, (model, title) in enumerate(zip(models[:3], titles[:3])):
                ax = axes[r, c]
                if case == 'vt' and model == 'NeuralODE':
                    ax.axis('off')
                    continue
                draw(ax, case, model)
                if r == 0:
                    ax.set_title(title, fontsize=12, pad=8)
                if c == 0:
                    fig.text(0.06 if case == 'vt' else 0.055, (ax.get_position().y0 + ax.get_position().y1) / 2, label, ha='center', va='center', fontsize=9.5 if case == 'vt' else 10.5)
                if r == 4 or (r == 3 and model == 'NeuralODE'):
                    ax.set_xlabel('Iteration' if model == 'NeuralODE' else 'Epoch', fontsize=10.5)
        legend(fig)
        save(fig, 'selected_loss_noise_and_transmission')
        manifest = {'source_npz_sha256': hashlib.sha256(input_path.read_bytes()).hexdigest(), 'unique_histories_plotted': len(plot_records), 'policy': 'All raw loss records shown; no downsampling or loss-value clipping. Neural ODE overlay uses medians of complete consecutive blocks of 100 recorded iterations. PINN totals sum stored residual components; duplicate recorded steps preserved. Black circles identify minimum validation MSE for MLP/LSTM. Four duplicate noisy-SP PINN histories shown only once with clean-SP PINN.', 'panels': plot_records}
        (OUT / 'plot_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    return manifest
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-dir', type=Path)
    parser.add_argument('--output-dir', type=Path)
    args = parser.parse_args()
    result = main(args.data_dir, args.output_dir)
    print(json.dumps({'figures': 2, 'panels': result['unique_histories_plotted']}))
