#!/usr/bin/env python3
"""
Figure generation for the 6G THz Motorcycle Swarm paper (Two-Hop v2).

Generates all figures as publication-quality PDF files:
- Fig 2: Throughput vs. distance (4 algorithms)
- Fig 3: Latency vs. speed (mean + P99 with URLLC threshold)
- Fig 4: PDR vs. lean angle (all 4 algorithms + no-IRS)
- Fig 5: Beam squint gain loss vs. steering angle
- Fig 6: H-RISPO convergence analysis
- Fig 7: Scalability (throughput + latency vs. swarm size)
- Fig 8: Baseline comparison bar chart

Usage:
    python generate_figures.py --results-dir results --config config.json
"""

import argparse
import json
import os
import numpy as np

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import rcParams

# Publication settings
rcParams['font.family'] = 'serif'
rcParams['font.serif'] = ['Latin Modern Roman', 'Computer Modern Roman',
                           'DejaVu Serif', 'Times New Roman']
rcParams['mathtext.fontset'] = 'cm'
rcParams['font.size'] = 10
rcParams['axes.labelsize'] = 11
rcParams['xtick.labelsize'] = 9
rcParams['ytick.labelsize'] = 9
rcParams['legend.fontsize'] = 8.5
rcParams['figure.dpi'] = 300
rcParams['savefig.bbox'] = 'tight'
rcParams['savefig.pad_inches'] = 0.05
rcParams['axes.linewidth'] = 0.6
rcParams['xtick.major.width'] = 0.5
rcParams['ytick.major.width'] = 0.5
rcParams['grid.linewidth'] = 0.4

# Colorblind-friendly color scheme
COLORS = {
    'hrispo': '#0072B2',
    'sdr': '#D55E00',
    'ao': '#009E73',
    'random': '#CC79A7',
    'threshold': '#666666',
    'no_irs': '#E69F00',
}

MARKERS = {
    'hrispo': 's',
    'sdr': '^',
    'ao': 'D',
    'random': 'v',
    'no_irs': 'o',
}


def load_json(path: str) -> dict:
    with open(path) as f:
        return json.load(f)


def fig_throughput_vs_distance(config: dict, dist_data: dict, output_dir: str):
    """Fig 2: Throughput vs inter-vehicle distance for all 4 algorithms."""
    distances = config['distance_sweep']['distances_m']

    fig, ax = plt.subplots(figsize=(3.5, 2.8))

    for algo, label, color, marker in [
        ('hrispo', 'H-RISPO', COLORS['hrispo'], MARKERS['hrispo']),
        ('sdr', 'SDR', COLORS['sdr'], MARKERS['sdr']),
        ('ao', 'AO', COLORS['ao'], MARKERS['ao']),
        ('random', 'Random', COLORS['random'], MARKERS['random']),
    ]:
        means = []
        stds = []
        for d in distances:
            key = str(d)
            if key in dist_data and algo in dist_data[key]:
                means.append(dist_data[key][algo]['mean'])
                stds.append(dist_data[key][algo].get('std', 0))
            else:
                means.append(0)
                stds.append(0)

        means = np.array(means)
        stds = np.array(stds)

        ax.plot(distances, means, color=color, label=label,
                marker=marker, markersize=4, linewidth=1.5)
        if np.any(stds > 0):
            ax.fill_between(distances, np.maximum(means - stds, 0), means + stds,
                           color=color, alpha=0.15)

    ax.set_xlabel('Hop distance $d_1 = d_2$ (m)')
    ax.set_ylabel('Throughput (Gbps)')
    ax.legend(loc='upper right', framealpha=0.9, ncol=2)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, max(distances) + 2)
    ax.set_ylim(bottom=0)

    fig.savefig(os.path.join(output_dir, 'fig_throughput_vs_distance.pdf'),
                format='pdf')
    plt.close(fig)
    print("  Generated: fig_throughput_vs_distance.pdf")


def fig_latency_vs_speed(config: dict, speed_data: dict, output_dir: str):
    """Fig 3: Latency (mean + P99) vs speed with URLLC threshold."""
    speeds = config['speed_sweep']['speeds_kmh']

    fig, ax = plt.subplots(figsize=(3.5, 2.8))

    mean_vals = []
    mean_stds = []
    p99_vals = []
    p99_stds = []

    for v in speeds:
        key = str(v)
        if key in speed_data:
            sd = speed_data[key]
            if isinstance(sd.get('mean'), dict):
                mean_vals.append(sd['mean']['mean'])
                mean_stds.append(sd['mean'].get('std', 0))
            else:
                mean_vals.append(sd['mean'])
                mean_stds.append(sd.get('std', 0))

            if isinstance(sd.get('p99'), dict):
                p99_vals.append(sd['p99']['mean'])
                p99_stds.append(sd['p99'].get('std', 0))
            elif 'p99_mean' in sd:
                p99_vals.append(sd['p99_mean'])
                p99_stds.append(sd.get('p99_std', 0))
            else:
                p99_vals.append(sd.get('p99', 0))
                p99_stds.append(0)

    mean_vals = np.array(mean_vals)
    mean_stds = np.array(mean_stds)
    p99_vals = np.array(p99_vals)
    p99_stds = np.array(p99_stds)

    ax.plot(speeds, mean_vals, color=COLORS['hrispo'],
            marker='s', markersize=4, linewidth=1.5, label='Mean latency')
    ax.fill_between(speeds, mean_vals - mean_stds, mean_vals + mean_stds,
                   color=COLORS['hrispo'], alpha=0.15)

    ax.plot(speeds, p99_vals, color=COLORS['sdr'],
            marker='^', markersize=4, linewidth=1.5, linestyle='--',
            label='P99 latency')
    if np.any(p99_stds > 0):
        ax.fill_between(speeds, p99_vals - p99_stds, p99_vals + p99_stds,
                       color=COLORS['sdr'], alpha=0.12)

    ax.axhline(y=5, color=COLORS['threshold'], linestyle=':',
               linewidth=1.2, label='URLLC 5 ms')
    ax.axhline(y=10, color='#999999', linestyle=':',
               linewidth=0.8, label='Perception 10 ms')

    ax.set_xlabel('Speed (km/h)')
    ax.set_ylabel('Latency (ms)')
    ax.legend(loc='upper left', framealpha=0.9, fontsize=8)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(60, 370)
    ax.set_ylim(0, None)

    fig.savefig(os.path.join(output_dir, 'fig_latency_vs_speed.pdf'),
                format='pdf')
    plt.close(fig)
    print("  Generated: fig_latency_vs_speed.pdf")


def fig_pdr_vs_lean(config: dict, lean_data: dict, output_dir: str):
    """Fig 4: PDR vs lean angle (all 4 algorithms + no-IRS)."""
    angles = config['lean_angle_sweep']['angles_deg']

    fig, ax = plt.subplots(figsize=(3.5, 2.8))

    for mode, label, color, marker in [
        ('hrispo', 'H-RISPO', COLORS['hrispo'], MARKERS['hrispo']),
        ('sdr', 'SDR', COLORS['sdr'], MARKERS['sdr']),
        ('ao', 'AO', COLORS['ao'], MARKERS['ao']),
        ('random', 'Random', COLORS['random'], MARKERS['random']),
        ('no_irs', 'No IRS', COLORS['no_irs'], MARKERS['no_irs']),
    ]:
        means = []
        stds = []
        for phi in angles:
            key = str(phi)
            if key in lean_data and mode in lean_data[key]:
                means.append(lean_data[key][mode]['mean'])
                stds.append(lean_data[key][mode].get('std', 0))
            else:
                means.append(0)
                stds.append(0)

        means = np.array(means)
        stds = np.array(stds)

        ax.plot(angles, means, color=color, label=label,
                marker=marker, markersize=4, linewidth=1.5)
        if np.any(stds > 0):
            ax.fill_between(angles, np.clip(means - stds, 0, 1),
                           np.clip(means + stds, 0, 1),
                           color=color, alpha=0.12)

    ax.axhline(y=0.98, color=COLORS['threshold'], linestyle=':',
               linewidth=1.2, label='Target PDR')
    ax.set_xlabel('Lean angle (degrees)')
    ax.set_ylabel('Packet delivery ratio')
    ax.legend(loc='lower left', framealpha=0.9, fontsize=7.5, ncol=2)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(-2, 68)
    ax.set_ylim(-0.02, 1.05)

    fig.savefig(os.path.join(output_dir, 'fig_pdr_vs_lean.pdf'),
                format='pdf')
    plt.close(fig)
    print("  Generated: fig_pdr_vs_lean.pdf")


def fig_beam_squint(config: dict, bs_data: dict, output_dir: str):
    """Fig 5: Beam squint gain loss vs steering angle."""
    angles_deg = bs_data['angles_deg']

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7, 2.8))

    freq_colors = {
        295: ('#009E73', '--'),
        297.5: ('#56B4E9', '-.'),
        300: (COLORS['hrispo'], '-'),
        302.5: ('#E69F00', '-.'),
        305: (COLORS['sdr'], '--'),
    }
    for f_ghz in [295, 300, 305]:
        key = str(f_ghz)
        if key in bs_data:
            color, ls = freq_colors.get(f_ghz, ('#000000', '-'))
            ax1.plot(angles_deg, bs_data[key], color=color, linestyle=ls,
                     linewidth=1.5, label=f'{f_ghz} GHz')

    ax1.set_xlabel('Steering angle (degrees)')
    ax1.set_ylabel('Normalized gain (dB)')
    ax1.set_title('(a) Gain vs. frequency', fontsize=10)
    ax1.legend(loc='lower left', framealpha=0.9)
    ax1.grid(True, alpha=0.3)

    losses = bs_data.get('loss_305_vs_center', [0] * len(angles_deg))
    ax2.plot(angles_deg, losses, color=COLORS['sdr'], linewidth=1.5,
             marker='o', markersize=3)
    ax2.set_xlabel('Steering angle (degrees)')
    ax2.set_ylabel('Gain loss at 305 GHz (dB)')
    ax2.set_title('(b) Band-edge loss', fontsize=10)
    ax2.grid(True, alpha=0.3)

    fig.tight_layout(w_pad=2.0)
    fig.savefig(os.path.join(output_dir, 'fig_beam_squint.pdf'),
                format='pdf')
    plt.close(fig)
    print("  Generated: fig_beam_squint.pdf")


def fig_convergence(config: dict, conv_data: dict, output_dir: str):
    """Fig 6: H-RISPO convergence analysis."""
    fig, ax = plt.subplots(figsize=(3.5, 2.8))

    speed_styles = {
        'Static': (COLORS['hrispo'], '-', 's'),
        '200 km/h': (COLORS['ao'], '--', 'D'),
        '350 km/h': (COLORS['sdr'], '-.', '^'),
    }

    for label in conv_data:
        if label in speed_styles:
            color, ls, marker = speed_styles[label]
            levels = conv_data[label]['levels']
            rates = conv_data[label]['normalized_rate_mean']
            stds = conv_data[label].get('normalized_rate_std', [0] * len(rates))

            ax.plot(levels, rates, color=color, linestyle=ls,
                    linewidth=1.5, label=label, marker=marker, markersize=4)
            if any(s > 0 for s in stds):
                rates_arr = np.array(rates)
                stds_arr = np.array(stds)
                ax.fill_between(levels, rates_arr - stds_arr,
                               rates_arr + stds_arr, color=color, alpha=0.12)

    ax.axhline(y=1.0, color=COLORS['threshold'], linestyle=':',
               linewidth=1, label='Optimal bound')
    ax.set_xlabel('Hierarchical level')
    ax.set_ylabel('Normalized rate (vs. optimal)')
    ax.legend(loc='lower right', framealpha=0.9)
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0.3, 1.15)

    fig.savefig(os.path.join(output_dir, 'fig_convergence.pdf'),
                format='pdf')
    plt.close(fig)
    print("  Generated: fig_convergence.pdf")


def fig_scalability(config: dict, scale_data: dict, output_dir: str):
    """Fig 7: Scalability analysis."""
    swarm_sizes = config['scalability_analysis']['swarm_sizes']

    fig, ax1 = plt.subplots(figsize=(3.5, 2.8))
    ax2 = ax1.twinx()

    throughputs = []
    throughput_stds = []
    latencies = []
    latency_stds = []

    for M in swarm_sizes:
        key = str(M)
        if key in scale_data:
            throughputs.append(scale_data[key]['throughput']['mean'])
            throughput_stds.append(scale_data[key]['throughput'].get('std', 0))
            latencies.append(scale_data[key]['latency']['mean'])
            latency_stds.append(scale_data[key]['latency'].get('std', 0))
        else:
            throughputs.append(0)
            throughput_stds.append(0)
            latencies.append(0)
            latency_stds.append(0)

    throughputs = np.array(throughputs)
    throughput_stds = np.array(throughput_stds)
    latencies = np.array(latencies)
    latency_stds = np.array(latency_stds)

    ln1 = ax1.plot(swarm_sizes, throughputs, color=COLORS['hrispo'],
                   marker='s', markersize=4, linewidth=1.5, label='Throughput')
    if np.any(throughput_stds > 0):
        ax1.fill_between(swarm_sizes, np.maximum(throughputs - throughput_stds, 0),
                        throughputs + throughput_stds,
                        color=COLORS['hrispo'], alpha=0.15)

    ln2 = ax2.plot(swarm_sizes, latencies, color=COLORS['sdr'],
                   marker='^', markersize=4, linewidth=1.5, linestyle='--',
                   label='Latency')
    if np.any(latency_stds > 0):
        ax2.fill_between(swarm_sizes, latencies - latency_stds,
                        latencies + latency_stds,
                        color=COLORS['sdr'], alpha=0.12)

    ax1.set_xlabel('Swarm size ($M$)')
    ax1.set_ylabel('Per-motorcycle throughput (Gbps)', color=COLORS['hrispo'])
    ax2.set_ylabel('Mean latency (ms)', color=COLORS['sdr'])
    ax1.tick_params(axis='y', labelcolor=COLORS['hrispo'])
    ax2.tick_params(axis='y', labelcolor=COLORS['sdr'])

    lines = ln1 + ln2
    labels = [l.get_label() for l in lines]
    ax1.legend(lines, labels, loc='center right', framealpha=0.9)
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim(bottom=0)

    fig.savefig(os.path.join(output_dir, 'fig_scalability.pdf'),
                format='pdf')
    plt.close(fig)
    print("  Generated: fig_scalability.pdf")


def fig_baseline_comparison(mc_data: dict, output_dir: str):
    """Bar chart comparing all algorithms."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7, 2.8))

    algos = ['H-RISPO', 'SDR', 'AO', 'Random']
    algo_keys = ['hrispo', 'sdr', 'ao', 'random']
    colors = [COLORS[k] for k in algo_keys]

    # Throughput bars
    means = [mc_data['throughput'][k]['mean'] for k in algo_keys]
    stds = [mc_data['throughput'][k]['std'] for k in algo_keys]
    x = np.arange(len(algos))
    ax1.bar(x, means, yerr=stds, capsize=3, color=colors, width=0.6,
            edgecolor='black', linewidth=0.3)
    ax1.set_xticks(x)
    ax1.set_xticklabels(algos, fontsize=8)
    ax1.set_ylabel('Throughput (Gbps)')
    ax1.set_title('(a) Throughput', fontsize=10)
    ax1.grid(True, alpha=0.3, axis='y')

    # Computation time bars (log scale)
    comp_means = [mc_data['comp_time'][k]['mean'] for k in algo_keys]
    ax2.bar(x, comp_means, color=colors, width=0.6,
            edgecolor='black', linewidth=0.3)
    ax2.set_xticks(x)
    ax2.set_xticklabels(algos, fontsize=8)
    ax2.set_ylabel('Computation time (ms)')
    ax2.set_title('(b) Computation time', fontsize=10)
    ax2.set_yscale('log')
    ax2.grid(True, alpha=0.3, axis='y')

    fig.tight_layout(w_pad=2.0)
    fig.savefig(os.path.join(output_dir, 'fig_baseline_comparison.pdf'),
                format='pdf')
    plt.close(fig)
    print("  Generated: fig_baseline_comparison.pdf")


def main():
    parser = argparse.ArgumentParser(description='Generate publication figures')
    parser.add_argument('--results-dir', type=str, default='results')
    parser.add_argument('--config', type=str, default='config.json')
    parser.add_argument('--output-dir', type=str, default='figures')
    args = parser.parse_args()

    config = load_json(args.config)
    os.makedirs(args.output_dir, exist_ok=True)

    agg = load_json(os.path.join(args.results_dir, 'aggregated_results.json'))

    print("Generating figures (Two-Hop v2)...")
    fig_throughput_vs_distance(config, agg['distance_sweep'], args.output_dir)
    fig_latency_vs_speed(config, agg['speed_sweep'], args.output_dir)
    fig_pdr_vs_lean(config, agg['lean_sweep'], args.output_dir)
    fig_beam_squint(config, agg['beam_squint'], args.output_dir)
    fig_convergence(config, agg['convergence'], args.output_dir)
    fig_scalability(config, agg['scalability'], args.output_dir)
    fig_baseline_comparison(agg['main_mc'], args.output_dir)

    print(f"\nAll figures saved to {args.output_dir}/")


if __name__ == '__main__':
    main()
