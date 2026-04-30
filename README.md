# 6G THz-IRS Communications for Cooperative Perception in Motorcycle Swarms

Reproducibility package for the paper submitted to *Vehicular Communications* (Elsevier).

## Overview

Monte Carlo simulation of a 6G terahertz (300 GHz) IRS-assisted communications architecture for motorcycle swarm cooperative perception. Includes the H-RISPO algorithm, three baselines (SDR, AO, random-phase), and a motorcycle-specific THz channel model with lean-induced degradation, body blockage, vibration, and beam squint.

## Requirements

- Python 3.10+
- CPU only (no GPU required)
- ~4 GB RAM
- ~500 MB disk space for results

## Setup

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate
# Linux/Mac
# source .venv/bin/activate

pip install -r requirements.txt
```

## Run all experiments

```bash
python run_all.py
```

This executes 9 sub-experiments with 5 random seeds (42, 123, 456, 789, 1024) and 200 scenarios per seed (1000 total):

1. **Main Monte Carlo**: Throughput, latency, SNR, PDR for H-RISPO, SDR, AO, and Random baselines
2. **Distance sweep**: Throughput vs. inter-vehicle distance (3--30 m)
3. **Speed sweep**: Latency vs. motorcycle speed (80--350 km/h)
4. **Lean angle sweep**: PDR vs. lean angle (0--64 degrees)
5. **Beam squint analysis**: IRS gain loss vs. steering angle at band edges
6. **Convergence analysis**: H-RISPO normalized rate vs. hierarchical level (static, 200 km/h, 350 km/h)
7. **Scalability analysis**: Per-motorcycle throughput/latency vs. swarm size M={4, 8, 12, 22, 30}
8. **Latency breakdown**: Component-wise latency decomposition
9. **Alpha sensitivity**: Smoothing factor sweep (0.3--0.8)

## Individual scripts

```bash
# Run simulation only
python simulate.py --config config.json --output-dir results

# Run evaluation (requires results from simulate.py)
python evaluate.py --results-dir results --config config.json

# Generate figures (requires results from simulate.py)
python generate_figures.py --results-dir results --output-dir figures --config config.json
```

## Results

### JSON files
- `results/aggregated_results.json` -- All metrics (mean +/- std across 5 seeds)
- `results/main_mc.json` -- Per-seed main Monte Carlo results
- `results/distance_sweep.json` -- Throughput vs. distance
- `results/speed_sweep.json` -- Latency vs. speed
- `results/lean_sweep.json` -- PDR vs. lean angle
- `results/beam_squint.json` -- Beam squint gain loss
- `results/convergence.json` -- H-RISPO convergence curves
- `results/scalability.json` -- Scalability with swarm size
- `results/latency_breakdown.json` -- Latency component breakdown
- `results/alpha_sensitivity.json` -- Alpha parameter sensitivity

### Figures (PDF)
- `figures/fig_throughput_vs_distance.pdf`
- `figures/fig_latency_vs_speed.pdf`
- `figures/fig_pdr_vs_lean.pdf`
- `figures/fig_beam_squint.pdf`
- `figures/fig_convergence.pdf`
- `figures/fig_scalability.pdf`
- `figures/fig_baseline_comparison.pdf`

## Key parameters

| Parameter | Value | Description |
|-----------|-------|-------------|
| `f_c` | 300 GHz | Carrier frequency |
| `B_agg` | 10 GHz | Aggregate bandwidth (4 x 2.5 GHz) |
| `K` | 16,384 | IRS elements (128x128 UPA) |
| `P_tx` | 30 dBm (1 W) | Transmit power |
| `G_tx/G_rx` | 10 dBi | Antenna gain |
| `M` | 12 | Default swarm size |
| `alpha` | 0.7 | H-RISPO smoothing factor |
| `gap_db` | 9 dB | Implementation gap |
| `se_max` | 6.5 b/s/Hz | Spectral efficiency cap |
| Seeds | 42, 123, 456, 789, 1024 | Random seeds |

All parameters are centralized in `config.json`.

## Verification

After running, verify results match the paper:

| Metric | Expected (mean +/- std) |
|--------|------------------------|
| H-RISPO throughput | 11.81 +/- 0.38 Gbps |
| H-RISPO mean latency | 2.10 +/- 0.08 ms |
| H-RISPO P99 latency | 5.64 +/- 1.17 ms |
| H-RISPO PDR | 0.588 +/- 0.016 |
| H-RISPO comp. time | 35.85 +/- 2.88 ms |
| Random throughput | 0.002 +/- 0.001 Gbps |
| SDR comp. time | 382.2 +/- 20.5 ms |

## Expected runtime

Approximately 5--10 minutes on a modern CPU (AMD Ryzen 7 / Intel i7).

## License

MIT License. See [LICENSE](LICENSE) for details.
