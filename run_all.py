#!/usr/bin/env python3
"""
One-command orchestrator for complete experiment execution.

Runs:
1. simulate.py with all 5 seeds (all experiments)
2. evaluate.py to produce summary tables
3. generate_figures.py to produce publication PDF figures

Usage:
    python run_all.py
    python run_all.py --config config.json
    python run_all.py --quick   # reduced scenarios for testing
"""

import argparse
import os
import subprocess
import sys
import time


def run_step(name: str, cmd: list, cwd: str = None):
    """Run a subprocess step with logging."""
    print(f"\n{'='*60}")
    print(f"STEP: {name}")
    print(f"CMD:  {' '.join(cmd)}")
    print(f"{'='*60}\n")

    t0 = time.time()
    result = subprocess.run(cmd, cwd=cwd, capture_output=False)
    elapsed = time.time() - t0

    if result.returncode != 0:
        print(f"\nERROR: {name} failed with return code {result.returncode}")
        sys.exit(1)

    print(f"\n[OK] {name} completed in {elapsed:.1f}s")
    return elapsed


def main():
    parser = argparse.ArgumentParser(description='Run all experiments end-to-end')
    parser.add_argument('--config', type=str, default='config.json')
    parser.add_argument('--python', type=str, default=sys.executable)
    parser.add_argument('--quick', action='store_true',
                        help='Reduced scenarios for quick testing')
    args = parser.parse_args()

    script_dir = os.path.dirname(os.path.abspath(__file__))

    # Create output directories
    os.makedirs(os.path.join(script_dir, 'results'), exist_ok=True)
    os.makedirs(os.path.join(script_dir, 'figures'), exist_ok=True)
    os.makedirs(os.path.join(script_dir, 'logs'), exist_ok=True)

    print("=" * 60)
    print("6G THz Motorcycle Swarm -- Full Experiment Pipeline")
    print("=" * 60)

    t_total = time.time()
    quick_flag = ['--quick'] if args.quick else []

    # Step 1: Run simulation with all seeds
    t1 = run_step(
        "Monte Carlo Simulation (all seeds, all experiments)",
        [args.python, os.path.join(script_dir, 'simulate.py'),
         '--config', os.path.join(script_dir, args.config),
         '--all-seeds',
         '--output-dir', os.path.join(script_dir, 'results')]
        + quick_flag,
        cwd=script_dir
    )

    # Step 2: Evaluate results
    t2 = run_step(
        "Evaluation & Summary",
        [args.python, os.path.join(script_dir, 'evaluate.py'),
         '--results-dir', os.path.join(script_dir, 'results'),
         '--config', os.path.join(script_dir, args.config),
         '--output-dir', os.path.join(script_dir, 'results')],
        cwd=script_dir
    )

    # Step 3: Generate figures
    t3 = run_step(
        "Figure Generation",
        [args.python, os.path.join(script_dir, 'generate_figures.py'),
         '--results-dir', os.path.join(script_dir, 'results'),
         '--config', os.path.join(script_dir, args.config),
         '--output-dir', os.path.join(script_dir, 'figures')],
        cwd=script_dir
    )

    elapsed_total = time.time() - t_total
    print(f"\n{'='*60}")
    print(f"ALL DONE in {elapsed_total:.1f}s")
    print(f"  Simulation: {t1:.1f}s")
    print(f"  Evaluation: {t2:.1f}s")
    print(f"  Figures:    {t3:.1f}s")
    print(f"Results:  {os.path.join(script_dir, 'results')}/")
    print(f"Figures:  {os.path.join(script_dir, 'figures')}/")
    print(f"{'='*60}")


if __name__ == '__main__':
    main()
