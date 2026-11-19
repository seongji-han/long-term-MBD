from pathlib import Path
import argparse, json, csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import ticker, colors
if __package__:
    from .metrics import spectral_metrics, write_spectral
else:
    from metrics import spectral_metrics, write_spectral
ROOT = Path(__file__).resolve().parents[1]
C = {'MLP': '#1f77b4', 'LSTM': '#ff7f0e', 'PINN': '#2ca02c', 'SINDy_PI': '#d62728', 'NeuralODE': '#9467bd'}
LABEL = {'SINDy_PI': 'SINDy', 'NeuralODE': 'Neural ODE', 'baseline_previous_observation': 'Previous observation', 'baseline_backward_difference_hold': 'Backward-FD hold'}

def label(k):
    return LABEL.get(k, k)

def save(fig, rel):
    p = DATA / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(p.with_suffix('.png'), dpi=300)
    fig.savefig(p.with_suffix('.pdf'))
    plt.close(fig)
    manifest['figures'].append(str(p.with_suffix('.png').relative_to(MAN)))

def axes_style(ax, boundary=5, xlim=(0, 20), ylim=None, log=False):
    ax.grid(True, which='major', ls='--', lw=1)
    ax.set_xlim(xlim)
    ax.set_xlabel('$t$ (s)')
    if log:
        ax.set_yscale('log')
    if ylim:
        ax.set_ylim(ylim)
    ax.axvspan(boundary, xlim[1], color='red', alpha=0.1, zorder=-2)

def legend(fig, ax, ncol=6, top=0.995):
    h, l = ax.get_legend_handles_labels()
    fig.legend(h, l, ncol=ncol, loc='upper center', bbox_to_anchor=(0.53, top), frameon=False, fontsize=11)

def cumulative(z, k):
    err = np.cumsum((z['pred_' + k] - z['reference']) ** 2, axis=0)
    den = np.cumsum(np.sum(z['reference'] ** 2, axis=1))
    return np.sqrt(err / den[:, None])

def plot_traces(ax, z, dim, ylim, case):
    ax.plot(z['time'], z['reference'][:, dim], 'k-', lw=2, label='Reference')
    for k in z['methods']:
        y = z['pred_' + k][:, dim]
        ax.plot(z['time'], y, '-', color=C[k], label=label(k))
        manifest['trajectory_plot_clipping'].setdefault(case, {})[f'{k}_component{dim + 1}'] = int(np.sum((y < ylim[0]) | (y > ylim[1])))
    axes_style(ax, ylim=ylim)
    ax.set_ylabel('$\\ddot{\\theta}_{%d}$ (rad/s$^2$)' % (dim + 1))

def single_trajectory():
    z = D['sp_clean']
    fig, ax = plt.subplots(1, 2, figsize=(12, 6))
    fig.subplots_adjust(left=0.08, right=0.97, top=0.9, bottom=0.11, wspace=0.28)
    plot_traces(ax[0], z, 0, (-5, 5), 'sp_clean')
    ax[0].set_ylabel('$\\ddot{\\theta}$ (rad/s$^2$)')
    dt = float(np.median(np.diff(z['time'])))
    freq = np.fft.rfftfreq(len(z['time']), dt)
    for k in ['Reference'] + list(z['methods']):
        sig = z['reference'][:, 0] if k == 'Reference' else z['pred_' + k][:, 0]
        amp = 2 * abs(np.fft.rfft(sig)) / len(sig)
        amp[0] /= 2
        if len(sig) % 2 == 0:
            amp[-1] /= 2
        ax[1].semilogy(freq, amp, color='k' if k == 'Reference' else C[k], lw=2 if k == 'Reference' else 1.5, label=label(k))
    ax[1].set_xlim(0, 5)
    ax[1].set_ylim(0.0001, 100.0)
    ax[1].set_xlabel('Frequency (Hz)')
    ax[1].set_ylabel('Amplitude (rad/s$^2$)')
    ax[1].grid(True, ls='--', lw=1)
    legend(fig, ax[0])
    save(fig, 'single_pendulum/prediction_sinpen')
    manifest['single_fft'] = {'definition': 'Single-sided amplitude 2|rFFT(a)|/N on matched time samples; DC/Nyquist coefficients halved; no detrending', 'display_frequency_hz': [0, 5], 'log_amplitude_limits': [0.0001, 100.0], 'reason_for_changed_axes': 'Original source used default FFT axis on (N,1) arrays, so original 60–100 Hz display did not represent a time Fourier spectrum.'}

def trajectories():
    single_trajectory()
    for key, folder, ylim in [('dp_weak', 'moremoderate', [(-2, 2), (-2, 2)]), ('dp_moderate', 'moderate', [(-12, 12), (-10, 10)]), ('dp_strong', 'chaotic', [(-80, 80), (-160, 160)])]:
        z = D[key]
        fig, ax = plt.subplots(2, 1, figsize=(11, 7))
        fig.subplots_adjust(left=0.1, right=0.98, top=0.9, bottom=0.1, hspace=0.26)
        for j in range(2):
            plot_traces(ax[j], z, j, ylim[j], key)
        legend(fig, ax[0])
        name = 'prediction_doupen' if key == 'dp_weak' else 'prediction_doupen_' + folder
        save(fig, 'double_pendulum/' + folder + '/' + name)
    for key, rel in [('sp_clean', 'single_pendulum/RMSE_sinpen'), ('dp_weak', 'double_pendulum/moremoderate/RMSE_doupen')]:
        z = D[key]
        dims = z['reference'].shape[1]
        fig, axes = plt.subplots(1, dims, figsize=(7, 7) if dims == 1 else (11.5, 5.5), squeeze=False)
        fig.subplots_adjust(left=0.13 if dims == 1 else 0.09, right=0.98, top=0.89, bottom=0.11, wspace=0.28)
        for j, ax in enumerate(axes[0]):
            for k in z['methods']:
                ax.plot(z['time'], cumulative(z, k)[:, j], color=C[k], label=label(k))
            axes_style(ax, ylim=(1e-07, 1000.0), log=True)
            ax.set_ylabel('Cumulative RRMSE' if dims == 1 else f'Cumulative RRMSE, mass {j + 1}')
        legend(fig, axes[0, 0], ncol=3 if dims == 1 else 5)
        save(fig, rel)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    fig.subplots_adjust(left=0.1, right=0.98, top=0.89, bottom=0.09, wspace=0.24, hspace=0.28)
    for i, key in enumerate(['dp_weak', 'dp_moderate']):
        z = D[key]
        for j in range(2):
            for k in z['methods']:
                axes[i, j].plot(z['time'], cumulative(z, k)[:, j], color=C[k], label=label(k))
            axes_style(axes[i, j], ylim=(1e-07, 1000.0), log=True)
            axes[i, j].set_ylabel('Cumulative RRMSE\n(' + ('Weak' if i == 0 else 'Moderate') + ' sensitivity)')
            axes[i, j].set_title(f'Mass {j + 1}')
    legend(fig, axes[0, 0], ncol=5)
    save(fig, 'double_pendulum/moderate/RMSE_weak_vs_moderate')
    import shutil
    for ext in ['png', 'pdf']:
        shutil.copyfile(DATA / 'double_pendulum/moderate' / ('RMSE_weak_vs_moderate.' + ext), DATA / 'double_pendulum/moderate' / ('RMSE_doupen_weak_vs_moderate.' + ext))
    vt_trajectory()

def vt_trajectory():
    z = D['vt']
    methods = ['MLP', 'LSTM', 'SINDy_PI', 'NeuralODE']
    fig, axes = plt.subplots(4, 3, figsize=(12, 7))
    fig.subplots_adjust(left=0.15, right=0.98, top=0.95, bottom=0.09, wspace=0.34, hspace=0.72)
    lims = [(-3500, 3000), (-150, 120), (-500, 1200)]
    for i, k in enumerate(methods):
        for j in range(3):
            ax = axes[i, j]
            ax.plot(z['time'], z['reference'][:, j], 'k-', lw=1.5)
            y = z['pred_' + k][:, j]
            ax.plot(z['time'], y, color=C[k])
            axes_style(ax, 0.05, (0, 0.5), lims[j])
            ax.set_ylabel('$a_{A,%s}$' % 'xyz'[j])
            ax.ticklabel_format(axis='y', style='sci', scilimits=(-1, 1))
            manifest['trajectory_plot_clipping'].setdefault('vt', {})[f'{k}_component{j + 1}'] = int(np.sum((y < lims[j][0]) | (y > lims[j][1])))
            if j == 0:
                ax.text(-0.44, 0.5, 'Neural\nODE' if k == 'NeuralODE' else label(k), transform=ax.transAxes, ha='center', va='center', bbox={'edgecolor': 'k', 'facecolor': 'none', 'lw': 1.5}, fontsize=11)
    save(fig, 'VT/prediction_comparison')

def noise():
    keys = ['sp_clean', 'noise10', 'noise20', 'noise30', 'noise40']
    names = ['clean', '10%', '20%', '30%', '40%']
    palette = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    fig.subplots_adjust(left=0.09, right=0.98, top=0.91, bottom=0.09, wspace=0.22, hspace=0.25)
    for ax, k in zip(axes.ravel(), ['MLP', 'LSTM', 'PINN', 'SINDy_PI']):
        z = D['sp_clean']
        ax.plot(z['time'], z['reference'][:, 0], 'k-', lw=2, label='Reference')
        for key, name, col in zip(keys, names, palette):
            ax.plot(D[key]['time'], D[key]['pred_' + k][:, 0], color=col, label=name)
        axes_style(ax, ylim=(-5, 5))
        ax.set_ylabel('Acceleration')
        ax.text(0.84, 0.86, label(k), transform=ax.transAxes, ha='center', bbox={'edgecolor': 'k', 'facecolor': 'none', 'lw': 1.5})
    legend(fig, axes[0, 0], 6)
    save(fig, 'Noise/prediction_comparison_noise')
    fig = plt.figure(figsize=(10, 8))
    gs = fig.add_gridspec(3, 2)
    axes = [fig.add_subplot(gs[0, :])] + [fig.add_subplot(gs[i, j]) for i in [1, 2] for j in [0, 1]]
    fig.subplots_adjust(left=0.09, right=0.98, top=0.94, bottom=0.09, wspace=0.25, hspace=0.4)
    pos = axes[0].get_position()
    axes[0].set_position([pos.x0 + pos.width * 0.2, pos.y0, pos.width * 0.6, pos.height])
    for ax, key, name in zip(axes, keys, names):
        z = D[key]
        ax.plot(z['time'], z['reference'][:, 0], 'k-', lw=2, label='Reference')
        ax.plot(z['time'], z['pred_NeuralODE'][:, 0], color=C['NeuralODE'], label='Neural ODE')
        axes_style(ax, ylim=(-5, 5))
        ax.set_ylabel('Acceleration')
        ax.text(0.8, 0.83, name, transform=ax.transAxes, bbox={'edgecolor': 'k', 'facecolor': 'none', 'lw': 1.5})
    save(fig, 'Noise/prediction_comparison_noise_NeuralODE')
    fig, axes = plt.subplots(3, 2, figsize=(8, 8))
    fig.subplots_adjust(left=0.13, right=0.98, top=0.9, bottom=0.08, wspace=0.38, hspace=0.32)
    for i, k in enumerate(['MLP', 'LSTM', 'SINDy_PI']):
        for key, name, col in zip(keys, names, palette):
            z = D[key]
            axes[i, 0].plot(z['time'], cumulative(z, k)[:, 0], color=col, label=name)
        axes_style(axes[i, 0], ylim=(1e-05, 1000.0), log=True)
        axes[i, 0].set_ylabel('Cumulative RRMSE')
        axes[i, 0].text(0.94, 0.86, label(k), ha='right', transform=axes[i, 0].transAxes, bbox={'edgecolor': 'k', 'facecolor': 'none', 'lw': 1.2})
        x = np.arange(5)
        a = [M['cases'][q]['metrics']['interpolation'][k]['vector_nrmse'] for q in keys]
        b = [M['cases'][q]['metrics']['extrapolation'][k]['vector_nrmse'] for q in keys]
        axes[i, 1].bar(x - 0.12, a, 0.24, color='b', alpha=0.6, label='Interpolation')
        axes[i, 1].bar(x + 0.12, b, 0.24, color='r', alpha=0.6, label='Extrapolation')
        axes[i, 1].plot(x - 0.12, a, 'bo-', lw=2, ms=5)
        axes[i, 1].plot(x + 0.12, b, 'ro-', lw=2, ms=5)
        axes[i, 1].set_xticks(x, ['0%', '10%', '20%', '30%', '40%'])
        axes[i, 1].set_xlabel('Noise level')
        axes[i, 1].set_ylabel('NRMSE')
        axes[i, 1].grid(True, axis='y', ls='--', lw=0.6)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc='upper left', bbox_to_anchor=(0.1, 0.99), ncol=3, fontsize=10, frameon=False)
    h, l = axes[0, 1].get_legend_handles_labels()
    fig.legend(h, l, loc='upper right', bbox_to_anchor=(0.99, 0.99), fontsize=10, frameon=False)
    save(fig, 'Noise/RRMSE_noise')

def spectral():
    z = D['vt']
    params, rows, psdarrays = spectral_metrics(z)
    fs = params['sample_rate_hz']
    write_spectral(METRICS, params, rows, psdarrays)
    fig, ax = plt.subplots(figsize=(8, 5))
    fig.subplots_adjust(left=0.13, right=0.98, top=0.88, bottom=0.14)
    f = psdarrays['frequency_2']
    ax.semilogy(f, psdarrays['reference_psd_2'], 'k-', lw=2, label='Reference')
    for k in z['methods']:
        ax.semilogy(f, psdarrays[k + '_psd_2'], color=C[k], label=label(k))
    ax.set_xlabel('Frequency (Hz)')
    ax.set_ylabel('PSD [(m/s$^2$)$^2$/Hz]')
    ax.grid(True, ls='--', lw=1)
    ax.set_xlim(0, fs / 2)
    legend(fig, ax, ncol=5)
    save(fig, 'VT/PSD_dim2')
    manifest['welch_parameters'] = params

def wavelet():
    import pywt
    z = D['vt']
    methods = ['Reference', 'MLP', 'LSTM', 'SINDy_PI', 'NeuralODE']
    panels = []
    dt = np.median(np.diff(z['time']))
    scales = np.arange(1, 200)
    nyquist = 1 / (2 * dt)
    for k in methods:
        sig = z['reference'][:, 2] if k == 'Reference' else z['pred_' + k][:, 2]
        for j, mask in enumerate([z['interpolation_mask'], z['extrapolation_mask']]):
            coef, f = pywt.cwt(sig[mask], scales, 'morl', sampling_period=dt, method='fft')
            valid = f <= nyquist
            panels.append((k, j, z['time'][mask], f[valid][::-1], abs(coef[valid])[::-1]))
    vmax = max((p[4].max() for p in panels))
    vmin = vmax * 1e-06
    norm = colors.LogNorm(vmin=vmin, vmax=vmax, clip=True)
    fig, ax = plt.subplots(5, 2, figsize=(12, 11))
    fig.subplots_adjust(left=0.17, right=0.82, top=0.95, bottom=0.08, wspace=0.35, hspace=0.55)
    for k, j, t, f, mag in panels:
        i = methods.index(k)
        im = ax[i, j].pcolormesh(t, f, np.maximum(mag, vmin), cmap='viridis', norm=norm, shading='auto', rasterized=True)
        ax[i, j].set_ylim(float(f[0]), min(float(f[-1]), nyquist))
        ax[i, j].set_xlim((float(t[0]), float(t[-1])))
        ax[i, j].ticklabel_format(axis='y', style='sci', scilimits=(-1, 1))
        ax[i, j].set_ylabel('Frequency (Hz)', fontsize=10)
        ax[i, j].tick_params(labelsize=10)
        ax[i, j].yaxis.get_offset_text().set_fontsize(9)
        ax[i, j].set_xticks(np.arange(0.01, 0.051, 0.01) if j == 0 else [0.1, 0.2, 0.3, 0.4, 0.5])
        if i == 4:
            ax[i, j].set_xlabel('$t$ (s)')
        if j == 0:
            ax[i, j].text(-0.34, 0.5, 'Neural\nODE' if k == 'NeuralODE' else label(k), transform=ax[i, j].transAxes, ha='center', va='center', fontsize=11, bbox={'edgecolor': 'k', 'facecolor': 'none', 'lw': 1.2})
    ax[0, 0].set_title('Interpolation interval', fontsize=13)
    ax[0, 1].set_title('Extrapolation interval', fontsize=13)
    cbax = fig.add_axes([0.86, 0.15, 0.018, 0.7])
    cb = fig.colorbar(im, cax=cbax)
    cb.set_label('Wavelet magnitude (log scale)', fontsize=11)
    cb.ax.tick_params(labelsize=10)
    save(fig, 'VT/wavelet_dim2')
    manifest['wavelet'] = {'wavelet': 'morl', 'computed_scales': [1, 199], 'shown_scales': 'those with pseudo-frequency <= Nyquist (2..199)', 'nyquist_hz': float(nyquist), 'color_normalization': 'one shared LogNorm(max*1e-6,max) across all models and both intervals; physical m/s² inputs; values below display floor mapped to floor', 'maximum_magnitude': float(vmax), 'display_floor': float(vmin), 'frequency_band_hz': [float(panels[0][3][0]), float(panels[0][3][-1])], 'frequency_axis': 'actual nonuniform pseudo-frequency positions through pcolormesh, no linear imshow frequency distortion', 'time_support': 'separate matched interpolation/extrapolation samples, no padding with reference predictions', 'pywavelets_version': pywt.__version__}
    return True

def main(data_dir=None, output_dir=None, metrics_dir=None, selection='all'):
    global O, MAN, DATA, M, D, manifest, METRICS
    O = Path(data_dir) if data_dir is not None else ROOT / 'data/revision/evaluation_results'
    DATA = Path(output_dir) if output_dir is not None else ROOT / 'results/figures'
    MAN = DATA.parent
    METRICS = Path(metrics_dir) if metrics_dir is not None else DATA.parent / 'metrics'
    DATA.mkdir(parents=True, exist_ok=True)
    M = json.loads((O / 'metrics.json').read_text())
    D = {key: np.load(O / (key + '.npz'), allow_pickle=False) for key in M['cases']}
    plt.rcdefaults()
    plt.rc('font', family='serif', size=13)
    plt.rcParams['lines.linewidth'] = 1.5
    manifest = {'cumulative_plot_definition': 'component error numerator divided by total vector reference energy, matching original DP convention; distinct from proper component NRMSE in metrics tables', 'cumulative_common_start': 'original test index20', 'figure4_common_axes': {'time': [0, 20], 'log_y': [1e-07, 1000.0]}, 'trajectory_plot_clipping': {}, 'figures': []}
    try:
        if selection == 'all':
            trajectories()
            noise()
            spectral()
            wavelet()
        elif selection == 'trajectories':
            trajectories()
        elif selection == 'noise':
            noise()
        elif selection == 'single':
            single_trajectory()
        elif selection == 'vt':
            vt_trajectory()
        elif selection == 'spectral':
            spectral()
        elif selection == 'wavelet':
            wavelet()
        else:
            raise ValueError(selection)
        manifest['figures'] = list(dict.fromkeys(manifest['figures']))
        (DATA / 'figure_manifest.json').write_text(json.dumps(manifest, indent=2))
        return manifest
    finally:
        for values in D.values():
            values.close()
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-dir', type=Path)
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--metrics-dir', type=Path)
    parser.add_argument('--selection', choices=['all', 'trajectories', 'noise', 'single', 'vt', 'spectral', 'wavelet'], default='all')
    args = parser.parse_args()
    result = main(args.data_dir, args.output_dir, args.metrics_dir, args.selection)
    print(json.dumps({'figures': len(result['figures'])}))
