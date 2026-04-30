#!/usr/bin/env python3
"""
Evaluation script for 6G THz Motorcycle Swarm Simulation.

Reads all experiment results and produces:
- Comprehensive evaluation summary
- Confidence intervals
- LaTeX tables ready for paper.tex

Usage:
    python evaluate.py --results-dir results --config config.json
"""

import argparse
import json
import os
import numpy as np
from scipy import stats


def load_json(path: str) -> dict:
    with open(path, 'r') as f:
        return json.load(f)


def ci_95(mean: float, std: float, n: int) -> tuple:
    """95% confidence interval using t-distribution."""
    if n <= 1 or std == 0:
        return (mean, mean)
    t_val = stats.t.ppf(0.975, df=n - 1)
    margin = t_val * std / np.sqrt(n)
    return (mean - margin, mean + margin)


def main():
    parser = argparse.ArgumentParser(description='Evaluate simulation results')
    parser.add_argument('--results-dir', type=str, default='results')
    parser.add_argument('--config', type=str, default='config.json')
    parser.add_argument('--output-dir', type=str, default='results')
    args = parser.parse_args()

    config = load_json(args.config)
    n_seeds = len(config['monte_carlo']['seeds'])
    os.makedirs(args.output_dir, exist_ok=True)

    # Load all results
    agg = load_json(os.path.join(args.results_dir, 'aggregated_results.json'))
    mc = agg['main_mc']
    dist = agg['distance_sweep']
    speed = agg['speed_sweep']
    lean = agg['lean_sweep']
    bs = agg['beam_squint']
    conv = agg['convergence']
    scale = agg['scalability']
    bd = agg['latency_breakdown']
    alpha_s = agg['alpha_sensitivity']

    print("=" * 70)
    print("EVALUATION SUMMARY")
    print("=" * 70)

    # --- Main MC ---
    print("\n--- MAIN MONTE CARLO RESULTS ---")
    print(f"{'Algorithm':<10} {'Throughput (Gbps)':<25} {'Mean Lat (ms)':<20} {'P99 Lat (ms)':<20} {'Comp Time (ms)':<20}")
    print("-" * 95)
    for algo in ['hrispo', 'sdr', 'ao', 'random']:
        t = mc['throughput'][algo]
        l = mc['latency'][algo]
        c = mc['comp_time'][algo]
        print(f"{algo:<10} {t['mean']:.2f} +/- {t['std']:.2f}"
              f"{'':>5}{l['mean']:.3f} +/- {l['std']:.3f}"
              f"{'':>3}{l['p99_mean']:.3f} +/- {l['p99_std']:.3f}"
              f"{'':>3}{c['mean']:.5f} +/- {c['std']:.5f}")

    print(f"\n--- PDR ---")
    for mode in ['hrispo', 'no_irs']:
        p = mc['pdr'][mode]
        lo, hi = ci_95(p['mean'], p['std'], n_seeds)
        print(f"  {mode:<10}: {p['mean']:.4f} +/- {p['std']:.4f}  (95% CI: [{lo:.4f}, {hi:.4f}])")

    # --- H-RISPO vs SDR percentage ---
    hrispo_mean = mc['throughput']['hrispo']['mean']
    sdr_mean = mc['throughput']['sdr']['mean']
    pct_of_sdr = hrispo_mean / max(sdr_mean, 1e-10) * 100
    print(f"\nH-RISPO achieves {pct_of_sdr:.1f}% of SDR throughput")

    # --- Latency breakdown ---
    print(f"\n--- LATENCY BREAKDOWN ---")
    for comp in ['propagation', 'irs_reconfig', 'processing', 'mac',
                 'scheduling', 'beam_tracking', 'queueing',
                 'retransmission', 'beam_reacquisition', 'total']:
        if comp in bd:
            b = bd[comp]
            extra = ""
            if 'p99_ms' in b:
                extra = f"  (P99: {b['p99_ms']:.3f} ms)"
            print(f"  {comp:<22}: {b['mean_ms']:.4f} +/- {b['std_ms']:.4f} ms{extra}")

    # --- Convergence ---
    print(f"\n--- CONVERGENCE ---")
    for label in conv:
        rates = conv[label]['normalized_rate_mean']
        print(f"  {label:<15}: final level rate = {rates[-1]:.4f} of SDR")

    # --- Beam squint ---
    print(f"\n--- BEAM SQUINT ---")
    angles = bs['angles_deg']
    losses_305 = bs['loss_305_vs_center']
    for i, a in enumerate(angles):
        print(f"  theta={a:>3}deg: loss at 305 GHz = {losses_305[i]:.2f} dB")

    # --- Scalability ---
    print(f"\n--- SCALABILITY ---")
    for M_str in sorted(scale.keys(), key=lambda x: int(x)):
        s = scale[M_str]
        print(f"  M={M_str:>3}: throughput={s['throughput']['mean']:.2f} Gbps, "
              f"latency={s['latency']['mean']:.2f} ms")

    # --- Alpha sensitivity ---
    print(f"\n--- ALPHA SENSITIVITY ---")
    best_alpha = None
    best_cap = 0
    for alpha_str in sorted(alpha_s.keys(), key=lambda x: float(x)):
        a = alpha_s[alpha_str]
        # Handle nested dict from cross-seed aggregation
        if isinstance(a.get('mean'), dict):
            cap = a['mean']['mean']
            std_val = a['mean'].get('std', 0)
        else:
            cap = a['mean']
            std_val = a.get('std', 0)
        print(f"  alpha={alpha_str}: throughput={cap:.2f} +/- {std_val:.2f} Gbps")
        if cap > best_cap:
            best_cap = cap
            best_alpha = alpha_str
    print(f"  Best alpha: {best_alpha} ({best_cap:.2f} Gbps)")

    # --- Build evaluation_summary.json ---
    summary = {
        'n_seeds': n_seeds,
        'hrispo_vs_sdr_pct': pct_of_sdr,
        'hrispo_throughput_gbps': mc['throughput']['hrispo'],
        'sdr_throughput_gbps': mc['throughput']['sdr'],
        'ao_throughput_gbps': mc['throughput']['ao'],
        'random_throughput_gbps': mc['throughput']['random'],
        'hrispo_latency_ms': mc['latency']['hrispo'],
        'hrispo_pdr': mc['pdr']['hrispo'],
        'no_irs_pdr': mc['pdr']['no_irs'],
        'convergence_static_final': conv.get('Static', {}).get('normalized_rate_mean', [0])[-1],
        'convergence_350_final': conv.get('350 km/h', {}).get('normalized_rate_mean', [0])[-1],
        'beam_squint_45deg_305ghz': losses_305[angles.index(45)] if 45 in angles else losses_305[5],
        'latency_breakdown': bd,
        'scalability': scale,
        'alpha_sensitivity': alpha_s,
        'best_alpha': best_alpha,
    }

    summary_path = os.path.join(args.output_dir, 'evaluation_summary.json')
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)
    print(f"\nEvaluation summary saved to {summary_path}")


if __name__ == '__main__':
    main()
