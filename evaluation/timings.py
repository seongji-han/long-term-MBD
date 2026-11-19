from pathlib import Path
import argparse, csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator, NullLocator
import numpy as np
ROOT = Path(__file__).resolve().parents[1]

def main(data_dir=None, output_dir=None):
    data_dir = Path(data_dir) if data_dir is not None else ROOT / 'data/revision/historical_metadata'
    OUT = Path(output_dir) if output_dir is not None else ROOT / 'results/figures/timings'
    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcdefaults()
    with (data_dir / 'historical_timings.csv').open(newline='') as f:
        rows = {(r['case'], r['model']): r for r in csv.DictReader(f)}
    models = ['MLP', 'LSTM', 'PINN', 'NeuralODE', 'SINDy']
    labels = ['MLP', 'LSTM', 'PINN', 'Neural ODE', 'SINDy']
    plt.rcParams.update({'font.family': 'serif', 'font.size': 10, 'axes.linewidth': 0.8, 'pdf.fonttype': 42, 'ps.fonttype': 42})
    fig, axes = plt.subplots(2, 1, figsize=(6.4, 6.1), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.14, right=0.98, bottom=0.08, top=0.92, hspace=0.24)
    x = np.arange(len(models))
    width = 0.36
    floor = 1e-05
    for ax, case, title in zip(axes, ['SP clean', 'DP weak'], ['(a) Single pendulum', '(b) Double pendulum, weak']):
        for field, shift, color, label in [('train_seconds', -width / 2, 'b', 'Training'), ('inference_seconds', width / 2, 'r', 'Evaluation (inference)')]:
            values = np.array([float(rows[case, m][field]) for m in models])
            ax.bar(x + shift, values - floor, bottom=floor, width=width, color=color, alpha=0.6, label=label, zorder=3)
            for xp, value in zip(x + shift, values):
                ax.text(xp, value * 1.22, f'{value:.3g}', ha='center', va='bottom', fontsize=8, color=color)
        ax.set_yscale('log')
        ax.set_ylim(floor, 10000.0)
        ax.yaxis.set_major_locator(LogLocator(base=10, numticks=7))
        ax.yaxis.set_minor_locator(NullLocator())
        ax.set_ylabel('Recorded time (s)')
        ax.set_title(title, fontsize=10, loc='left')
        ax.grid(axis='y', linestyle='--', linewidth=0.6, alpha=0.4, zorder=0)
        ax.set_xlim(-0.55, len(models) - 0.45)
        ax.set_xticks(x, labels)
    axes[0].tick_params(axis='x', labelbottom=True)
    fig.legend(*axes[0].get_legend_handles_labels(), loc='upper center', ncol=2, frameon=False, bbox_to_anchor=(0.55, 1.005))
    fig.savefig(OUT / 'historical_training_evaluation_times.pdf')
    fig.savefig(OUT / 'historical_training_evaluation_times.png', dpi=300)
    plt.close(fig)
    return OUT / 'historical_training_evaluation_times.pdf'
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-dir', type=Path)
    parser.add_argument('--output-dir', type=Path)
    args = parser.parse_args()
    print(main(args.data_dir, args.output_dir))
