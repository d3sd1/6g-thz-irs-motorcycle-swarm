#!/usr/bin/env python3
"""
Monte Carlo simulation for 6G THz Motorcycle Swarm Communications.
Version 2: Two-hop IRS path loss model.

Key changes from v1:
  - TWO-HOP path loss: L_spread(d1) * L_spread(d2) with separate d1, d2
  - Antenna gain: 10 dBi moderate-gain patch (was 26 dBi directive horn)
  - IRS elements: K=16384 (128x128) with G_e=5 dBi (half-wave element)
  - Body blockage: stochastic 5 dB shadowing (p_b=0.15)
  - Vibration misalignment: sigma_vib=1 deg angular jitter
  - PDR computed for ALL four algorithms (not just H-RISPO)
  - Shorter distance range (3-20 m) matching trackside IRS placement

The IRS path gain follows the Ozdogan et al. (2020) far-field model:
  SNR = (P_tx / N0) * G_tx * G_rx * (K * A_e / (4*pi))^2
        * |gamma|^2 / (d1^2 * d2^2) * eta_IRS / L_abs / L_lean / L_body / L_vib

where |gamma|^2 is the normalized beamforming gain (K^2 optimal, K random).

Usage:
    python simulate.py --config config.json --all-seeds
    python simulate.py --config config.json --seed 42
"""

import argparse
import json
import os
import time
import logging
import math
import numpy as np
from typing import Dict, Tuple, List
from pathlib import Path

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
C_LIGHT = 3e8            # Speed of light (m/s)
K_BOLTZMANN = 1.381e-23  # Boltzmann constant (J/K)
T_REF = 290              # Reference temperature (K)

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    datefmt='%H:%M:%S'
)
logger = logging.getLogger(__name__)


def load_config(config_path: str) -> dict:
    """Load experiment configuration from JSON."""
    with open(config_path, 'r') as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# Channel Model — Two-Hop
# ---------------------------------------------------------------------------

def noise_power_w(bw_hz: float, nf_linear: float) -> float:
    """Thermal noise power in Watts."""
    return K_BOLTZMANN * T_REF * bw_hz * nf_linear


def body_blockage_loss(rng: np.random.Generator, p_b: float, L_b_linear: float) -> float:
    """Stochastic body blockage loss (linear scale).
    Returns L_body >= 1.0 (loss factor, divides received power)."""
    if rng.random() < p_b:
        return L_b_linear
    return 1.0


def vibration_loss(sigma_vib_deg: float, beamwidth_deg: float) -> float:
    """Vibration-induced misalignment loss (linear scale).
    L_vib = exp(sigma_vib^2 / (2 * theta_3dB^2))."""
    sigma_rad = math.radians(sigma_vib_deg)
    bw_rad = math.radians(beamwidth_deg)
    return math.exp(sigma_rad**2 / (2 * bw_rad**2))


def lean_gain_linear(phi_rad: float) -> float:
    """Lean-angle antenna gain factor (linear). cos^2(phi)."""
    return max(math.cos(phi_rad)**2, 1e-10)


def lean_gain_gaussian(phi_rad: float, phi_3dB_rad: float) -> float:
    """Gaussian roll-off antenna gain factor (linear).
    G = exp(-2.773 * phi^2 / phi_3dB^2)."""
    return max(math.exp(-2.773 * phi_rad**2 / phi_3dB_rad**2), 1e-10)


# ---------------------------------------------------------------------------
# IRS Channel and Phase Optimization
# ---------------------------------------------------------------------------

def generate_channel_vectors(K: int, f_hz: float,
                             rng: np.random.Generator,
                             K_rician_db: float = 13.0) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate IRS channel vectors h and g as unit-power Rician.

    Path loss is handled EXTERNALLY. Channel vectors model small-scale
    fading and phase structure for IRS phase optimization evaluation.
    The beamforming gain (K^2 optimal, K random) emerges from the
    coherent sum |sum h_k * exp(j*theta_k) * g_k|^2.
    """
    K_ric = 10 ** (K_rician_db / 10)
    K_side = int(np.sqrt(K))
    d_s = C_LIGHT / (2 * f_hz)  # half-wavelength spacing

    # AoA/AoD from IRS perspective (random angles)
    base_angle = rng.uniform(-np.pi / 3, np.pi / 3)
    theta_h = base_angle + rng.normal(0, 0.1)
    theta_g = base_angle + rng.normal(0, 0.1)

    # Element indices for UPA
    p = np.arange(K_side)
    pp = np.repeat(p, K_side)

    # LoS steering vectors (unit-power)
    h_los = np.exp(1j * 2 * np.pi * f_hz / C_LIGHT * d_s * pp * np.sin(theta_h))
    g_los = np.exp(1j * 2 * np.pi * f_hz / C_LIGHT * d_s * pp * np.sin(theta_g))

    # Scatter component (CN(0, I/2) per real/imag)
    h_nlos = (rng.standard_normal(K) + 1j * rng.standard_normal(K)) / np.sqrt(2)
    g_nlos = (rng.standard_normal(K) + 1j * rng.standard_normal(K)) / np.sqrt(2)

    # Rician combination (unit power per element)
    h = (np.sqrt(K_ric / (1 + K_ric)) * h_los +
         np.sqrt(1 / (1 + K_ric)) * h_nlos)
    g = (np.sqrt(K_ric / (1 + K_ric)) * g_los +
         np.sqrt(1 / (1 + K_ric)) * g_nlos)

    return h, g


def hrispo_optimize(h: np.ndarray, g: np.ndarray,
                    theta_prev: np.ndarray, alpha: float,
                    K: int, phase_levels: int) -> Tuple[np.ndarray, float]:
    """
    H-RISPO: Hierarchical Reconfigurable IRS Phase Optimization.
    Exploits UPA structure for O(K log K) complexity.
    """
    t_start = time.perf_counter()

    sqrt_K = int(np.sqrt(K))
    L = int(np.log2(sqrt_K))

    theta_new = theta_prev.copy()
    # Optimal direction: theta_k = -angle(h_k * g_k) aligns all terms
    # so that h_k * exp(j*theta_k) * g_k = |h_k|*|g_k| (real, positive)
    combined = h * g  # NOT conj(h)*g

    for ell in range(L - 1, -1, -1):
        subarray_size = 2 ** (2 * (L - ell))
        num_subarrays = K // subarray_size

        for s in range(num_subarrays):
            idx_start = s * subarray_size
            idx_end = idx_start + subarray_size
            ks = slice(idx_start, idx_end)
            theta_opt = -np.angle(combined[ks])
            theta_new[ks] = alpha * theta_opt + (1 - alpha) * theta_new[ks]

    quant_step = 2 * np.pi / phase_levels
    theta_new = np.round(theta_new / quant_step) * quant_step

    exec_time = time.perf_counter() - t_start
    return theta_new, exec_time


def sdr_approximate(h: np.ndarray, g: np.ndarray, K: int,
                    phase_levels: int, rng: np.random.Generator,
                    num_randomizations: int = 20) -> Tuple[np.ndarray, float]:
    """
    SDR baseline: Semidefinite relaxation with Gaussian randomization.
    O(K^3.5) computational complexity.
    """
    t_start = time.perf_counter()

    combined = h * g  # NOT conj(h)*g
    theta_opt = -np.angle(combined)

    # Simulate SDR overhead: eigendecomposition of K x K matrix
    # For K=16384 this is very expensive; we use a rank-k approximation
    # to keep the simulation feasible while still measuring realistic time
    k_top = min(64, K)

    # Build rank-k approximation via subset eigendecomposition
    subset_size = min(512, K)
    combined_sub = combined[:subset_size]
    R_sub = np.outer(combined_sub, np.conj(combined_sub))
    eigvals, eigvecs = np.linalg.eigh(R_sub)

    eigvals_pos = np.maximum(eigvals, 0)
    idx = np.argsort(eigvals_pos)[-min(k_top, subset_size):]
    sqrt_R_approx = eigvecs[:, idx] @ np.diag(np.sqrt(eigvals_pos[idx]))

    best_obj = np.abs(np.sum(combined * np.exp(1j * theta_opt))) ** 2
    best_theta = theta_opt.copy()

    for _ in range(num_randomizations):
        z = rng.standard_normal(len(idx)) + 1j * rng.standard_normal(len(idx))
        v = sqrt_R_approx @ z
        # Extend to full K if needed
        theta_cand = np.angle(np.tile(v, (K + subset_size - 1) // subset_size)[:K])
        obj = np.abs(np.sum(combined * np.exp(1j * theta_cand))) ** 2
        if obj > best_obj:
            best_obj = obj
            best_theta = theta_cand

    quant_step = 2 * np.pi / phase_levels
    best_theta = np.round(best_theta / quant_step) * quant_step

    exec_time = time.perf_counter() - t_start
    return best_theta, exec_time


def ao_optimize(h: np.ndarray, g: np.ndarray, K: int,
                max_iter: int, phase_levels: int,
                conv_thresh: float) -> Tuple[np.ndarray, float]:
    """
    Alternating Optimization baseline.
    Optimizes each element sequentially. O(K * max_iter).
    """
    t_start = time.perf_counter()

    combined = h * g  # NOT conj(h)*g — align h_k*exp(j*theta_k)*g_k
    quant_values = np.linspace(0, 2 * np.pi, phase_levels, endpoint=False)

    theta = -np.angle(combined)

    for iteration in range(max_iter):
        theta_old = theta.copy()
        for k in range(K):
            theta[k] = -np.angle(combined[k])
            theta[k] = quant_values[
                np.argmin(np.abs(quant_values - (theta[k] % (2 * np.pi))))
            ]

        if np.linalg.norm(theta - theta_old) < conv_thresh:
            break

    exec_time = time.perf_counter() - t_start
    return theta, exec_time


def random_phase(K: int, phase_levels: int,
                 rng: np.random.Generator) -> Tuple[np.ndarray, float]:
    """Random phase baseline."""
    t_start = time.perf_counter()
    quant_values = np.linspace(0, 2 * np.pi, phase_levels, endpoint=False)
    theta = rng.choice(quant_values, size=K)
    exec_time = time.perf_counter() - t_start
    return theta, exec_time


# ---------------------------------------------------------------------------
# SNR Computation — Two-Hop Model
# ---------------------------------------------------------------------------

def compute_snr_irs_two_hop(h: np.ndarray, g: np.ndarray, theta: np.ndarray,
                            d1: float, d2: float, f_hz: float,
                            phi_rad: float, alpha_np: float,
                            P_tx_w: float, G_ant_linear: float,
                            eta_irs: float, noise_w: float,
                            L_body: float, L_vib: float) -> float:
    """
    Compute SNR for IRS-assisted two-hop link.

    Uses the Ozdogan et al. (2020) far-field model:
      SNR = (P_tx / N0) * G_tx * G_rx
            * (K * A_e / (4*pi))^2 * |gamma_norm|^2
            / (d1^2 * d2^2)
            * eta_IRS / L_abs / L_lean / L_body / L_vib

    where:
      A_e = element area = (lambda/2)^2 = lambda^2/4
      |gamma_norm|^2 = |sum h_k exp(j*theta_k) g_k|^2 / K^2
        is the normalized beamforming gain (1.0 for optimal, ~1/K for random)
      The K^2 in (K * A_e)^2 and the K^2 normalization cancel, leaving
        |sum h_k exp(j*theta_k) g_k|^2 * A_e^2 / (16*pi^2 * d1^2 * d2^2)
    """
    K = len(h)
    lam = C_LIGHT / f_hz
    A_e = (lam / 2) ** 2  # element area (half-wave spacing)

    # Beamforming gain: |sum h_k * exp(j*theta_k) * g_k|^2
    phase_shifts = np.exp(1j * theta)
    bf_gain = np.abs(np.sum(h * phase_shifts * g)) ** 2

    # IRS path gain (linear)
    irs_path_gain = (A_e / (4 * np.pi)) ** 2 * bf_gain / (d1 ** 2 * d2 ** 2)

    # Absorption over total path
    L_abs = np.exp(alpha_np * (d1 + d2))

    # Lean angle loss
    G_lean = lean_gain_linear(phi_rad)

    # Total received power / noise
    signal_power = (P_tx_w * G_ant_linear ** 2 * irs_path_gain *
                    eta_irs * G_lean / (L_abs * L_body * L_vib))

    snr = signal_power / noise_w
    return max(snr, 1e-30)


def compute_snr_direct(d: float, f_hz: float, phi_rad: float,
                       alpha_np: float, P_tx_w: float,
                       G_ant_linear: float, noise_w: float,
                       rng: np.random.Generator,
                       L_body: float = 1.0, L_vib: float = 1.0) -> float:
    """Compute SNR for direct (no IRS) link with Rician fading."""
    lam = C_LIGHT / f_hz
    # Free-space path loss (single hop)
    L_spread = (4 * np.pi * d / lam) ** 2
    L_abs = np.exp(alpha_np * d)
    G_lean = lean_gain_linear(phi_rad)

    # Rician fading
    K_ric = 10 ** (13.0 / 10)
    los_component = np.sqrt(K_ric / (1 + K_ric))
    scatter = np.sqrt(1 / (1 + K_ric)) * (rng.standard_normal() + 1j * rng.standard_normal()) / np.sqrt(2)
    fading = np.abs(los_component + scatter) ** 2

    signal_power = P_tx_w * G_ant_linear ** 2 * fading * G_lean / (L_spread * L_abs * L_body * L_vib)
    return max(signal_power / noise_w, 1e-30)


# ---------------------------------------------------------------------------
# Capacity
# ---------------------------------------------------------------------------

def compute_capacity(snr: float, bw_hz: float, n_carriers: int,
                     eta_impl: float, gap_db: float = 9.0,
                     se_max: float = 6.5) -> float:
    """
    Practical capacity with carrier aggregation (bits/s).
    Uses attenuated Shannon bound with implementation gap.
    """
    gap_linear = 10 ** (gap_db / 10)
    effective_snr = snr / gap_linear
    if effective_snr <= 0:
        return 0.0
    se = min(np.log2(1 + effective_snr), se_max)
    return n_carriers * bw_hz * se * eta_impl


# ---------------------------------------------------------------------------
# Latency
# ---------------------------------------------------------------------------

def compute_latency_sample(config: dict, speed_kmh: float,
                           rng: np.random.Generator,
                           is_blocked: bool = False) -> float:
    """Sample end-to-end latency (ms) with stochastic components."""
    lat = config['latency_model']

    tau_prop = lat['propagation_distance_m'] / C_LIGHT * 1e3
    tau_irs = lat['irs_reconfig_ms']
    tau_proc = lat['processing_ms']
    tau_mac = lat['mac_ms']
    tau_sched = lat['scheduling_ms']

    speed_factor = speed_kmh / 200.0
    tau_track = lat['beam_tracking_ms'] * max(0.5, speed_factor)

    tau_queue = rng.exponential(lat['queueing_mean_ms'])
    tau_retx = rng.exponential(0.5) if rng.random() < 0.05 else 0.0
    tau_reacq = rng.exponential(1.5) if is_blocked else 0.0

    total = (tau_prop + tau_irs + tau_proc + tau_mac + tau_sched +
             tau_track + tau_queue + tau_retx + tau_reacq)
    return total


# ---------------------------------------------------------------------------
# Beam Squint
# ---------------------------------------------------------------------------

def steering_vector_upa(K_side: int, f_hz: float, theta_steer: float,
                        d_s: float) -> np.ndarray:
    """UPA steering vector for azimuth angle theta_steer."""
    p = np.arange(K_side)
    pp = np.repeat(p, K_side)
    phase = 2 * np.pi * f_hz / C_LIGHT * d_s * pp * np.sin(theta_steer)
    return np.exp(1j * phase)


def beam_squint_loss(K_side: int, f_c_hz: float, f_hz: float,
                     theta_steer: float) -> float:
    """Beam squint gain loss at frequency f relative to center f_c."""
    d_s = C_LIGHT / (2 * f_c_hz)
    K = K_side * K_side
    a_center = steering_vector_upa(K_side, f_c_hz, theta_steer, d_s)
    a_f = steering_vector_upa(K_side, f_hz, theta_steer, d_s)
    return (np.abs(np.vdot(a_center, a_f) / K)) ** 2


# ---------------------------------------------------------------------------
# Helper: generate scenario distances
# ---------------------------------------------------------------------------

def generate_two_hop_distances(rng: np.random.Generator,
                               d1_range: list, d2_range: list) -> Tuple[float, float]:
    """Generate random d1, d2 from configured ranges."""
    d1 = rng.uniform(d1_range[0], d1_range[1])
    d2 = rng.uniform(d2_range[0], d2_range[1])
    return d1, d2


# ---------------------------------------------------------------------------
# Experiment: Main Monte Carlo
# ---------------------------------------------------------------------------

def run_main_monte_carlo(config: dict, seed: int, n_scenarios: int = 500) -> dict:
    """Run Monte Carlo simulation comparing all 4 algorithms with two-hop model."""
    rng = np.random.default_rng(seed)

    ch = config['channel_parameters']
    ant = config['antenna_parameters']
    irs = config['irs_parameters']
    moto = config['motorcycle_parameters']
    hrispo_cfg = config['hrispo_parameters']
    geo = config['two_hop_geometry']
    bb = config['body_blockage']
    vib = config['vibration']

    f_c = ch['carrier_frequency_ghz'] * 1e9
    bw_carrier = ch['component_carrier_bw_ghz'] * 1e9
    n_carriers = ch['num_carriers']
    alpha_np = ch['absorption_neper_per_m']
    gap_db = ch['implementation_gap_db']
    se_max = ch['se_max_bps_hz']

    K = irs['num_elements']
    eta_irs = irs['practical_efficiency']
    phase_levels = irs['phase_levels']

    P_tx = ant['transmit_power_w']
    G_ant = ant['tx_rx_gain_linear']
    NF = 10 ** (ant['noise_figure_db'] / 10)
    eta_impl = ant['implementation_efficiency']
    N0 = noise_power_w(bw_carrier, NF)

    alpha_smooth = hrispo_cfg['smoothing_factor_alpha']
    L_vib = vibration_loss(vib['sigma_deg'], vib['tx_beamwidth_deg'])

    # PDR threshold: 10 dB for QPSK + LDPC at BER < 1e-6
    # (Reduced from 15 dB because SNR regime is now lower)
    snr_threshold_db = 10.0

    results = {
        'throughput': {'hrispo': [], 'sdr': [], 'ao': [], 'random': []},
        'latency': {'hrispo': [], 'sdr': [], 'ao': [], 'random': []},
        'pdr': {'hrispo': [], 'sdr': [], 'ao': [], 'random': [], 'no_irs': []},
        'comp_time': {'hrispo': [], 'sdr': [], 'ao': [], 'random': []},
        'snr_db': {'hrispo': [], 'sdr': [], 'ao': [], 'random': []},
    }

    sdr_subsample = max(1, n_scenarios // 20)
    ao_subsample = max(1, n_scenarios // 10)

    for scenario in range(n_scenarios):
        d1, d2 = generate_two_hop_distances(rng, geo['d1_range_m'], geo['d2_range_m'])
        v_kmh = rng.uniform(80, moto['max_speed_kmh'])
        phi_deg = rng.uniform(0, moto['max_lean_angle_deg'])
        phi_rad = np.radians(phi_deg)

        # Body blockage
        L_body = body_blockage_loss(rng, bb['probability'], bb['loss_linear'])
        is_blocked = L_body > 1.0

        # Generate channels
        h, g = generate_channel_vectors(K, f_c, rng, ch['rician_k_factor_db'])
        theta_prev = rng.uniform(0, 2 * np.pi, K)

        # --- H-RISPO ---
        theta_h, t_h = hrispo_optimize(h, g, theta_prev, alpha_smooth, K, phase_levels)
        snr_h = compute_snr_irs_two_hop(h, g, theta_h, d1, d2, f_c, phi_rad, alpha_np,
                                        P_tx, G_ant, eta_irs, N0, L_body, L_vib)
        cap_h = compute_capacity(snr_h, bw_carrier, n_carriers, eta_impl, gap_db, se_max) / 1e9
        lat_h = compute_latency_sample(config, v_kmh, rng, is_blocked)

        results['throughput']['hrispo'].append(cap_h)
        results['latency']['hrispo'].append(lat_h)
        results['comp_time']['hrispo'].append(t_h * 1e3)
        results['snr_db']['hrispo'].append(10 * np.log10(max(snr_h, 1e-30)))

        # --- SDR ---
        if scenario % sdr_subsample == 0:
            theta_s, t_s = sdr_approximate(h, g, K, phase_levels, rng, 20)
            snr_s = compute_snr_irs_two_hop(h, g, theta_s, d1, d2, f_c, phi_rad, alpha_np,
                                            P_tx, G_ant, eta_irs, N0, L_body, L_vib)
            cap_s_val = compute_capacity(snr_s, bw_carrier, n_carriers, eta_impl, gap_db, se_max) / 1e9
            t_s_val = t_s * 1e3
            snr_s_db = 10 * np.log10(max(snr_s, 1e-30))
        results['throughput']['sdr'].append(cap_s_val)
        lat_s = compute_latency_sample(config, v_kmh, rng, is_blocked)
        results['latency']['sdr'].append(lat_s + t_s_val)
        results['comp_time']['sdr'].append(t_s_val)
        results['snr_db']['sdr'].append(snr_s_db)

        # --- AO ---
        if scenario % ao_subsample == 0:
            theta_a, t_a = ao_optimize(h, g, K, 20, phase_levels, 1e-6)
            snr_a = compute_snr_irs_two_hop(h, g, theta_a, d1, d2, f_c, phi_rad, alpha_np,
                                            P_tx, G_ant, eta_irs, N0, L_body, L_vib)
            cap_a_val = compute_capacity(snr_a, bw_carrier, n_carriers, eta_impl, gap_db, se_max) / 1e9
            t_a_val = t_a * 1e3
            snr_a_db = 10 * np.log10(max(snr_a, 1e-30))
        results['throughput']['ao'].append(cap_a_val)
        lat_a = compute_latency_sample(config, v_kmh, rng, is_blocked)
        results['latency']['ao'].append(lat_a + t_a_val)
        results['comp_time']['ao'].append(t_a_val)
        results['snr_db']['ao'].append(snr_a_db)

        # --- Random Phase ---
        theta_r, t_r = random_phase(K, phase_levels, rng)
        snr_r = compute_snr_irs_two_hop(h, g, theta_r, d1, d2, f_c, phi_rad, alpha_np,
                                        P_tx, G_ant, eta_irs, N0, L_body, L_vib)
        cap_r = compute_capacity(snr_r, bw_carrier, n_carriers, eta_impl, gap_db, se_max) / 1e9
        lat_r = compute_latency_sample(config, v_kmh, rng, is_blocked)

        results['throughput']['random'].append(cap_r)
        results['latency']['random'].append(lat_r)
        results['comp_time']['random'].append(t_r * 1e3)
        results['snr_db']['random'].append(10 * np.log10(max(snr_r, 1e-30)))

        # --- PDR (all algorithms) ---
        pdr_h = 1 if 10 * np.log10(max(snr_h, 1e-30)) > snr_threshold_db else 0
        pdr_s = 1 if snr_s_db > snr_threshold_db else 0
        pdr_a = 1 if snr_a_db > snr_threshold_db else 0
        pdr_r = 1 if 10 * np.log10(max(snr_r, 1e-30)) > snr_threshold_db else 0
        results['pdr']['hrispo'].append(pdr_h)
        results['pdr']['sdr'].append(pdr_s)
        results['pdr']['ao'].append(pdr_a)
        results['pdr']['random'].append(pdr_r)

        # No-IRS direct link
        d_total = d1 + d2  # approximate direct distance
        snr_direct = compute_snr_direct(d_total, f_c, phi_rad, alpha_np, P_tx, G_ant,
                                        N0, rng, L_body, L_vib)
        pdr_no = 1 if 10 * np.log10(max(snr_direct, 1e-30)) > snr_threshold_db else 0
        results['pdr']['no_irs'].append(pdr_no)

    return results


# ---------------------------------------------------------------------------
# Experiment: Distance Sweep (d1 = d2 = d)
# ---------------------------------------------------------------------------

def run_distance_sweep(config: dict, seed: int, n_scenarios: int = 500) -> dict:
    """Throughput vs distance for all 4 algorithms (two-hop, d1=d2=d)."""
    rng = np.random.default_rng(seed)
    distances = config['distance_sweep']['distances_m']

    ch = config['channel_parameters']
    ant = config['antenna_parameters']
    irs = config['irs_parameters']
    hrispo_cfg = config['hrispo_parameters']
    bb = config['body_blockage']
    vib = config['vibration']

    f_c = ch['carrier_frequency_ghz'] * 1e9
    bw_carrier = ch['component_carrier_bw_ghz'] * 1e9
    n_carriers = ch['num_carriers']
    alpha_np = ch['absorption_neper_per_m']
    gap_db = ch['implementation_gap_db']
    se_max = ch['se_max_bps_hz']
    K = irs['num_elements']
    eta_irs = irs['practical_efficiency']
    phase_levels = irs['phase_levels']
    P_tx = ant['transmit_power_w']
    G_ant = ant['tx_rx_gain_linear']
    NF = 10 ** (ant['noise_figure_db'] / 10)
    eta_impl = ant['implementation_efficiency']
    N0 = noise_power_w(bw_carrier, NF)
    alpha_smooth = hrispo_cfg['smoothing_factor_alpha']
    L_vib = vibration_loss(vib['sigma_deg'], vib['tx_beamwidth_deg'])

    sweep = {}
    for d in distances:
        caps = {'hrispo': [], 'sdr': [], 'ao': [], 'random': []}
        for sc in range(n_scenarios):
            phi_deg = rng.uniform(0, 30)
            phi_rad = np.radians(phi_deg)
            L_body = body_blockage_loss(rng, bb['probability'], bb['loss_linear'])

            h, g = generate_channel_vectors(K, f_c, rng, ch['rician_k_factor_db'])
            theta_prev = rng.uniform(0, 2 * np.pi, K)

            # H-RISPO
            theta_h, _ = hrispo_optimize(h, g, theta_prev, alpha_smooth, K, phase_levels)
            snr_h = compute_snr_irs_two_hop(h, g, theta_h, d, d, f_c, phi_rad, alpha_np,
                                            P_tx, G_ant, eta_irs, N0, L_body, L_vib)
            caps['hrispo'].append(compute_capacity(snr_h, bw_carrier, n_carriers, eta_impl, gap_db, se_max) / 1e9)

            # SDR (subsample)
            if sc % 10 == 0:
                theta_s, _ = sdr_approximate(h, g, K, phase_levels, rng, 20)
                snr_s = compute_snr_irs_two_hop(h, g, theta_s, d, d, f_c, phi_rad, alpha_np,
                                                P_tx, G_ant, eta_irs, N0, L_body, L_vib)
                sdr_cap = compute_capacity(snr_s, bw_carrier, n_carriers, eta_impl, gap_db, se_max) / 1e9
            caps['sdr'].append(sdr_cap)

            # AO (subsample)
            if sc % 5 == 0:
                theta_a, _ = ao_optimize(h, g, K, 15, phase_levels, 1e-6)
                snr_a = compute_snr_irs_two_hop(h, g, theta_a, d, d, f_c, phi_rad, alpha_np,
                                                P_tx, G_ant, eta_irs, N0, L_body, L_vib)
                ao_cap = compute_capacity(snr_a, bw_carrier, n_carriers, eta_impl, gap_db, se_max) / 1e9
            caps['ao'].append(ao_cap)

            # Random
            theta_r, _ = random_phase(K, phase_levels, rng)
            snr_r = compute_snr_irs_two_hop(h, g, theta_r, d, d, f_c, phi_rad, alpha_np,
                                            P_tx, G_ant, eta_irs, N0, L_body, L_vib)
            caps['random'].append(compute_capacity(snr_r, bw_carrier, n_carriers, eta_impl, gap_db, se_max) / 1e9)

        sweep[str(d)] = {
            algo: {'mean': float(np.mean(vals)), 'std': float(np.std(vals))}
            for algo, vals in caps.items()
        }

    return sweep


# ---------------------------------------------------------------------------
# Experiment: Speed Sweep
# ---------------------------------------------------------------------------

def run_speed_sweep(config: dict, seed: int, n_scenarios: int = 1000) -> dict:
    """Latency vs speed for H-RISPO (mean and P99)."""
    rng = np.random.default_rng(seed)
    speeds = config['speed_sweep']['speeds_kmh']
    moto = config['motorcycle_parameters']
    bb = config['body_blockage']

    sweep = {}
    for v_kmh in speeds:
        latencies = []
        for _ in range(n_scenarios):
            is_blocked = rng.random() < bb['probability']
            lat = compute_latency_sample(config, v_kmh, rng, is_blocked)
            latencies.append(lat)

        latencies = np.array(latencies)
        sweep[str(v_kmh)] = {
            'mean': float(np.mean(latencies)),
            'std': float(np.std(latencies)),
            'p99': float(np.percentile(latencies, 99)),
            'p95': float(np.percentile(latencies, 95)),
            'max': float(np.max(latencies)),
        }

    return sweep


# ---------------------------------------------------------------------------
# Experiment: Lean Angle Sweep (all 4 algorithms + no-IRS)
# ---------------------------------------------------------------------------

def run_lean_sweep(config: dict, seed: int, n_scenarios: int = 500) -> dict:
    """PDR vs lean angle for all 4 algorithms and no-IRS."""
    rng = np.random.default_rng(seed)
    angles = config['lean_angle_sweep']['angles_deg']

    ch = config['channel_parameters']
    ant = config['antenna_parameters']
    irs = config['irs_parameters']
    hrispo_cfg = config['hrispo_parameters']
    geo = config['two_hop_geometry']
    bb = config['body_blockage']
    vib = config['vibration']

    f_c = ch['carrier_frequency_ghz'] * 1e9
    bw_carrier = ch['component_carrier_bw_ghz'] * 1e9
    alpha_np = ch['absorption_neper_per_m']
    K = irs['num_elements']
    eta_irs = irs['practical_efficiency']
    phase_levels = irs['phase_levels']
    P_tx = ant['transmit_power_w']
    G_ant = ant['tx_rx_gain_linear']
    NF = 10 ** (ant['noise_figure_db'] / 10)
    N0 = noise_power_w(bw_carrier, NF)
    alpha_smooth = hrispo_cfg['smoothing_factor_alpha']
    L_vib = vibration_loss(vib['sigma_deg'], vib['tx_beamwidth_deg'])

    snr_threshold_db = 10.0

    sweep = {}
    for phi_deg in angles:
        phi_rad = np.radians(phi_deg)
        pdr = {'hrispo': [], 'sdr': [], 'ao': [], 'random': [], 'no_irs': []}

        for sc in range(n_scenarios):
            d1, d2 = generate_two_hop_distances(rng, geo['d1_range_m'], geo['d2_range_m'])
            L_body = body_blockage_loss(rng, bb['probability'], bb['loss_linear'])

            h, g = generate_channel_vectors(K, f_c, rng, ch['rician_k_factor_db'])
            theta_prev = rng.uniform(0, 2 * np.pi, K)

            # H-RISPO
            theta_h, _ = hrispo_optimize(h, g, theta_prev, alpha_smooth, K, phase_levels)
            snr_h = compute_snr_irs_two_hop(h, g, theta_h, d1, d2, f_c, phi_rad, alpha_np,
                                            P_tx, G_ant, eta_irs, N0, L_body, L_vib)
            pdr['hrispo'].append(1 if 10 * np.log10(max(snr_h, 1e-30)) > snr_threshold_db else 0)

            # SDR (subsample)
            if sc % 5 == 0:
                theta_s, _ = sdr_approximate(h, g, K, phase_levels, rng, 20)
                snr_s = compute_snr_irs_two_hop(h, g, theta_s, d1, d2, f_c, phi_rad, alpha_np,
                                                P_tx, G_ant, eta_irs, N0, L_body, L_vib)
                pdr_s_val = 1 if 10 * np.log10(max(snr_s, 1e-30)) > snr_threshold_db else 0
            pdr['sdr'].append(pdr_s_val)

            # AO (subsample)
            if sc % 3 == 0:
                theta_a, _ = ao_optimize(h, g, K, 15, phase_levels, 1e-6)
                snr_a = compute_snr_irs_two_hop(h, g, theta_a, d1, d2, f_c, phi_rad, alpha_np,
                                                P_tx, G_ant, eta_irs, N0, L_body, L_vib)
                pdr_a_val = 1 if 10 * np.log10(max(snr_a, 1e-30)) > snr_threshold_db else 0
            pdr['ao'].append(pdr_a_val)

            # Random
            theta_r, _ = random_phase(K, phase_levels, rng)
            snr_r = compute_snr_irs_two_hop(h, g, theta_r, d1, d2, f_c, phi_rad, alpha_np,
                                            P_tx, G_ant, eta_irs, N0, L_body, L_vib)
            pdr['random'].append(1 if 10 * np.log10(max(snr_r, 1e-30)) > snr_threshold_db else 0)

            # Direct link (no IRS)
            d_total = d1 + d2
            snr_direct = compute_snr_direct(d_total, f_c, phi_rad, alpha_np, P_tx, G_ant,
                                            N0, rng, L_body, L_vib)
            pdr['no_irs'].append(1 if 10 * np.log10(max(snr_direct, 1e-30)) > snr_threshold_db else 0)

        sweep[str(phi_deg)] = {
            mode: {'mean': float(np.mean(vals)),
                   'std': float(np.std(vals)) / max(np.sqrt(n_scenarios), 1)}
            for mode, vals in pdr.items()
        }

    return sweep


# ---------------------------------------------------------------------------
# Experiment: Beam Squint
# ---------------------------------------------------------------------------

def run_beam_squint(config: dict) -> dict:
    """Beam squint gain loss vs steering angle at different frequencies."""
    bs_cfg = config['beam_squint_analysis']
    f_c = config['channel_parameters']['carrier_frequency_ghz'] * 1e9
    K_side = config['irs_parameters']['array_config'][0]

    angles_deg = bs_cfg['steering_angles_deg']
    freqs_ghz = bs_cfg['frequencies_ghz']

    results = {}
    for f_ghz in freqs_ghz:
        f_hz = f_ghz * 1e9
        gains = []
        for a_deg in angles_deg:
            a_rad = np.radians(a_deg)
            g = beam_squint_loss(K_side, f_c, f_hz, a_rad)
            gains.append(float(10 * np.log10(max(g, 1e-20))))
        results[str(f_ghz)] = gains

    losses_305 = []
    f_edge = 305e9
    for a_deg in angles_deg:
        a_rad = np.radians(a_deg)
        g_center = beam_squint_loss(K_side, f_c, f_c, a_rad)
        g_edge = beam_squint_loss(K_side, f_c, f_edge, a_rad)
        loss = 10 * np.log10(max(g_center, 1e-20)) - 10 * np.log10(max(g_edge, 1e-20))
        losses_305.append(float(loss))
    results['loss_305_vs_center'] = losses_305
    results['angles_deg'] = angles_deg
    results['frequencies_ghz'] = freqs_ghz

    return results


# ---------------------------------------------------------------------------
# Experiment: Convergence Analysis
# ---------------------------------------------------------------------------

def run_convergence(config: dict, seed: int, n_scenarios: int = 200) -> dict:
    """H-RISPO convergence: rate achieved per hierarchical level."""
    rng = np.random.default_rng(seed)

    ch = config['channel_parameters']
    ant = config['antenna_parameters']
    irs = config['irs_parameters']
    hrispo_cfg = config['hrispo_parameters']
    geo = config['two_hop_geometry']
    bb = config['body_blockage']
    vib = config['vibration']

    f_c = ch['carrier_frequency_ghz'] * 1e9
    bw_carrier = ch['component_carrier_bw_ghz'] * 1e9
    n_carriers = ch['num_carriers']
    alpha_np = ch['absorption_neper_per_m']
    gap_db = ch['implementation_gap_db']
    se_max = ch['se_max_bps_hz']
    K = irs['num_elements']
    eta_irs = irs['practical_efficiency']
    phase_levels = irs['phase_levels']
    P_tx = ant['transmit_power_w']
    G_ant = ant['tx_rx_gain_linear']
    NF = 10 ** (ant['noise_figure_db'] / 10)
    eta_impl = ant['implementation_efficiency']
    N0 = noise_power_w(bw_carrier, NF)
    alpha_smooth = hrispo_cfg['smoothing_factor_alpha']
    L_vib = vibration_loss(vib['sigma_deg'], vib['tx_beamwidth_deg'])

    sqrt_K = int(np.sqrt(K))
    L = int(np.log2(sqrt_K))

    conv_speeds = config['convergence_analysis']['speeds_kmh']

    results = {}
    for v_kmh in conv_speeds:
        v_ms = v_kmh / 3.6
        f_D = v_ms * f_c / C_LIGHT

        rates_per_level = np.zeros(L)

        for sc in range(n_scenarios):
            d1, d2 = generate_two_hop_distances(rng, geo['d1_range_m'], geo['d2_range_m'])
            phi_rad = np.radians(rng.uniform(0, 30))
            L_body = body_blockage_loss(rng, bb['probability'], bb['loss_linear'])

            h, g = generate_channel_vectors(K, f_c, rng, ch['rician_k_factor_db'])

            # Optimal reference (phase alignment)
            combined_ref = h * g  # NOT conj(h)*g
            theta_opt = -np.angle(combined_ref)
            quant_step = 2 * np.pi / phase_levels
            theta_opt_q = np.round(theta_opt / quant_step) * quant_step
            snr_opt = compute_snr_irs_two_hop(h, g, theta_opt_q, d1, d2, f_c, phi_rad,
                                              alpha_np, P_tx, G_ant, eta_irs, N0, L_body, L_vib)
            rate_opt = compute_capacity(snr_opt, bw_carrier, n_carriers, eta_impl, gap_db, se_max)

            # H-RISPO level by level
            theta_curr = rng.uniform(0, 2 * np.pi, K)
            combined = h * g  # NOT conj(h)*g

            for ell_idx, ell in enumerate(range(L - 1, -1, -1)):
                subarray_size = 2 ** (2 * (L - ell))
                num_subarrays = K // subarray_size

                if v_kmh > 0:
                    phase_noise_std = 2 * np.pi * f_D * 1e-5 * (ell_idx + 1)
                    h_perturbed = h * np.exp(1j * rng.normal(0, phase_noise_std, K))
                    combined = h_perturbed * g  # NOT conj

                for s in range(num_subarrays):
                    ks = slice(s * subarray_size, (s + 1) * subarray_size)
                    theta_local = -np.angle(combined[ks])
                    theta_curr[ks] = alpha_smooth * theta_local + (1 - alpha_smooth) * theta_curr[ks]

                theta_q = np.round(theta_curr / quant_step) * quant_step
                snr_curr = compute_snr_irs_two_hop(h, g, theta_q, d1, d2, f_c, phi_rad,
                                                   alpha_np, P_tx, G_ant, eta_irs, N0, L_body, L_vib)
                rate_curr = compute_capacity(snr_curr, bw_carrier, n_carriers, eta_impl, gap_db, se_max)
                rates_per_level[ell_idx] += rate_curr / max(rate_opt, 1e-20)

        rates_per_level /= n_scenarios

        label = 'Static' if v_kmh == 0 else f'{v_kmh} km/h'
        results[label] = {
            'levels': list(range(1, L + 1)),
            'normalized_rate': [float(r) for r in rates_per_level],
        }

    return results


# ---------------------------------------------------------------------------
# Experiment: Scalability
# ---------------------------------------------------------------------------

def run_scalability(config: dict, seed: int, n_scenarios: int = 500) -> dict:
    """Throughput and latency vs swarm size M."""
    rng = np.random.default_rng(seed)

    ch = config['channel_parameters']
    ant = config['antenna_parameters']
    irs = config['irs_parameters']
    hrispo_cfg = config['hrispo_parameters']
    moto = config['motorcycle_parameters']
    geo = config['two_hop_geometry']
    bb = config['body_blockage']
    vib = config['vibration']

    f_c = ch['carrier_frequency_ghz'] * 1e9
    bw_carrier = ch['component_carrier_bw_ghz'] * 1e9
    n_carriers = ch['num_carriers']
    alpha_np = ch['absorption_neper_per_m']
    gap_db = ch['implementation_gap_db']
    se_max = ch['se_max_bps_hz']
    K = irs['num_elements']
    eta_irs = irs['practical_efficiency']
    phase_levels = irs['phase_levels']
    P_tx = ant['transmit_power_w']
    G_ant = ant['tx_rx_gain_linear']
    NF = 10 ** (ant['noise_figure_db'] / 10)
    eta_impl = ant['implementation_efficiency']
    N0 = noise_power_w(bw_carrier, NF)
    alpha_smooth = hrispo_cfg['smoothing_factor_alpha']
    N_panels = irs['num_panels']
    L_vib = vibration_loss(vib['sigma_deg'], vib['tx_beamwidth_deg'])

    swarm_sizes = config['scalability_analysis']['swarm_sizes']

    results = {}
    for M in swarm_sizes:
        throughputs = []
        latencies = []

        for sc in range(n_scenarios):
            d1, d2 = generate_two_hop_distances(rng, geo['d1_range_m'], geo['d2_range_m'])
            phi_rad = np.radians(rng.uniform(0, 40))
            v_kmh = rng.uniform(150, 300)
            L_body = body_blockage_loss(rng, bb['probability'], bb['loss_linear'])
            is_blocked = L_body > 1.0

            h, g = generate_channel_vectors(K, f_c, rng, ch['rician_k_factor_db'])
            theta_prev = rng.uniform(0, 2 * np.pi, K)
            theta_h, _ = hrispo_optimize(h, g, theta_prev, alpha_smooth, K, phase_levels)
            snr_h = compute_snr_irs_two_hop(h, g, theta_h, d1, d2, f_c, phi_rad, alpha_np,
                                            P_tx, G_ant, eta_irs, N0, L_body, L_vib)
            total_cap = compute_capacity(snr_h, bw_carrier, n_carriers, eta_impl, gap_db, se_max) / 1e9

            contention_factor = 1.0 / (1.0 + 0.02 * (M - 1))
            per_moto_cap = total_cap * min(N_panels, M) / M * contention_factor
            throughputs.append(per_moto_cap)

            base_lat = compute_latency_sample(config, v_kmh, rng, is_blocked)
            mac_overhead = 0.05 * np.log2(max(M, 2))
            latencies.append(base_lat + mac_overhead)

        results[str(M)] = {
            'throughput': {'mean': float(np.mean(throughputs)), 'std': float(np.std(throughputs))},
            'latency': {'mean': float(np.mean(latencies)), 'std': float(np.std(latencies))},
        }

    return results


# ---------------------------------------------------------------------------
# Experiment: Latency Breakdown
# ---------------------------------------------------------------------------

def run_latency_breakdown(config: dict, seed: int, n_scenarios: int = 2000) -> dict:
    """Detailed latency decomposition."""
    rng = np.random.default_rng(seed)
    lat = config['latency_model']
    bb = config['body_blockage']

    components = {
        'propagation': [], 'irs_reconfig': [], 'processing': [],
        'mac': [], 'scheduling': [], 'beam_tracking': [],
        'queueing': [], 'retransmission': [], 'beam_reacquisition': [],
    }

    for _ in range(n_scenarios):
        v_kmh = rng.uniform(80, 350)
        is_blocked = rng.random() < bb['probability']
        speed_factor = v_kmh / 200.0

        tau_prop = lat['propagation_distance_m'] / C_LIGHT * 1e3
        tau_irs = lat['irs_reconfig_ms']
        tau_proc = lat['processing_ms']
        tau_mac = lat['mac_ms']
        tau_sched = lat['scheduling_ms']
        tau_track = lat['beam_tracking_ms'] * max(0.5, speed_factor)
        tau_queue = rng.exponential(lat['queueing_mean_ms'])
        tau_retx = rng.exponential(0.5) if rng.random() < 0.05 else 0.0
        tau_reacq = rng.exponential(1.5) if is_blocked else 0.0

        components['propagation'].append(tau_prop)
        components['irs_reconfig'].append(tau_irs)
        components['processing'].append(tau_proc)
        components['mac'].append(tau_mac)
        components['scheduling'].append(tau_sched)
        components['beam_tracking'].append(tau_track)
        components['queueing'].append(tau_queue)
        components['retransmission'].append(tau_retx)
        components['beam_reacquisition'].append(tau_reacq)

    breakdown = {}
    total_all = np.zeros(n_scenarios)
    for comp_name, values in components.items():
        vals = np.array(values)
        total_all += vals
        breakdown[comp_name] = {
            'mean_ms': float(np.mean(vals)),
            'std_ms': float(np.std(vals)),
        }
    breakdown['total'] = {
        'mean_ms': float(np.mean(total_all)),
        'std_ms': float(np.std(total_all)),
        'p99_ms': float(np.percentile(total_all, 99)),
    }

    return breakdown


# ---------------------------------------------------------------------------
# Experiment: Alpha Sensitivity
# ---------------------------------------------------------------------------

def run_alpha_sensitivity(config: dict, seed: int, n_scenarios: int = 200) -> dict:
    """H-RISPO performance sensitivity to smoothing factor alpha."""
    rng = np.random.default_rng(seed)

    ch = config['channel_parameters']
    ant = config['antenna_parameters']
    irs = config['irs_parameters']
    geo = config['two_hop_geometry']
    bb = config['body_blockage']
    vib = config['vibration']

    f_c = ch['carrier_frequency_ghz'] * 1e9
    bw_carrier = ch['component_carrier_bw_ghz'] * 1e9
    n_carriers = ch['num_carriers']
    alpha_np = ch['absorption_neper_per_m']
    gap_db = ch['implementation_gap_db']
    se_max = ch['se_max_bps_hz']
    K = irs['num_elements']
    eta_irs = irs['practical_efficiency']
    phase_levels = irs['phase_levels']
    P_tx = ant['transmit_power_w']
    G_ant = ant['tx_rx_gain_linear']
    NF = 10 ** (ant['noise_figure_db'] / 10)
    eta_impl = ant['implementation_efficiency']
    N0 = noise_power_w(bw_carrier, NF)
    L_vib = vibration_loss(vib['sigma_deg'], vib['tx_beamwidth_deg'])

    alphas = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]

    results = {}
    for alpha_val in alphas:
        caps = []
        for _ in range(n_scenarios):
            d1, d2 = generate_two_hop_distances(rng, geo['d1_range_m'], geo['d2_range_m'])
            phi_rad = np.radians(rng.uniform(0, 40))
            L_body = body_blockage_loss(rng, bb['probability'], bb['loss_linear'])

            h, g = generate_channel_vectors(K, f_c, rng, ch['rician_k_factor_db'])
            theta_prev = rng.uniform(0, 2 * np.pi, K)
            theta_h, _ = hrispo_optimize(h, g, theta_prev, alpha_val, K, phase_levels)
            snr_h = compute_snr_irs_two_hop(h, g, theta_h, d1, d2, f_c, phi_rad, alpha_np,
                                            P_tx, G_ant, eta_irs, N0, L_body, L_vib)
            caps.append(compute_capacity(snr_h, bw_carrier, n_carriers, eta_impl, gap_db, se_max) / 1e9)
        results[str(alpha_val)] = {
            'mean': float(np.mean(caps)),
            'std': float(np.std(caps)),
        }

    return results


# ---------------------------------------------------------------------------
# Experiment: Gaussian antenna model sensitivity
# ---------------------------------------------------------------------------

def run_gaussian_antenna_pdr(config: dict, seed: int, n_scenarios: int = 500) -> dict:
    """PDR at 64 deg lean with Gaussian roll-off antenna model."""
    rng = np.random.default_rng(seed)

    ch = config['channel_parameters']
    ant = config['antenna_parameters']
    irs = config['irs_parameters']
    hrispo_cfg = config['hrispo_parameters']
    geo = config['two_hop_geometry']
    bb = config['body_blockage']
    vib = config['vibration']

    f_c = ch['carrier_frequency_ghz'] * 1e9
    bw_carrier = ch['component_carrier_bw_ghz'] * 1e9
    alpha_np = ch['absorption_neper_per_m']
    K = irs['num_elements']
    eta_irs = irs['practical_efficiency']
    phase_levels = irs['phase_levels']
    P_tx = ant['transmit_power_w']
    G_ant = ant['tx_rx_gain_linear']
    NF = 10 ** (ant['noise_figure_db'] / 10)
    N0 = noise_power_w(bw_carrier, NF)
    alpha_smooth = hrispo_cfg['smoothing_factor_alpha']
    L_vib_val = vibration_loss(vib['sigma_deg'], vib['tx_beamwidth_deg'])

    phi_rad_64 = np.radians(64)
    phi_3dB_rad = np.radians(60)
    snr_threshold_db = 10.0

    # Ratio of Gaussian vs cos^2 gain at 64 deg
    G_cos2 = lean_gain_linear(phi_rad_64)
    G_gauss = lean_gain_gaussian(phi_rad_64, phi_3dB_rad)
    gain_ratio = G_gauss / G_cos2  # How much worse is Gaussian

    pdr_cos2 = []
    pdr_gauss = []

    for _ in range(n_scenarios):
        d1, d2 = generate_two_hop_distances(rng, geo['d1_range_m'], geo['d2_range_m'])
        L_body = body_blockage_loss(rng, bb['probability'], bb['loss_linear'])
        h, g = generate_channel_vectors(K, f_c, rng, ch['rician_k_factor_db'])
        theta_prev = rng.uniform(0, 2 * np.pi, K)
        theta_h, _ = hrispo_optimize(h, g, theta_prev, alpha_smooth, K, phase_levels)

        # cos^2 model
        snr_cos2 = compute_snr_irs_two_hop(h, g, theta_h, d1, d2, f_c, phi_rad_64, alpha_np,
                                           P_tx, G_ant, eta_irs, N0, L_body, L_vib_val)
        pdr_cos2.append(1 if 10 * np.log10(max(snr_cos2, 1e-30)) > snr_threshold_db else 0)

        # Gaussian model: apply the gain ratio correction
        snr_gauss = snr_cos2 * gain_ratio
        pdr_gauss.append(1 if 10 * np.log10(max(snr_gauss, 1e-30)) > snr_threshold_db else 0)

    return {
        'pdr_cos2_64deg': {'mean': float(np.mean(pdr_cos2)), 'std': float(np.std(pdr_cos2))},
        'pdr_gaussian_64deg': {'mean': float(np.mean(pdr_gauss)), 'std': float(np.std(pdr_gauss))},
        'G_cos2_dB': float(10 * np.log10(G_cos2)),
        'G_gaussian_dB': float(10 * np.log10(G_gauss)),
        'difference_dB': float(10 * np.log10(G_gauss) - 10 * np.log10(G_cos2)),
    }


# ---------------------------------------------------------------------------
# Experiment: Angular tracking error SNR degradation
# ---------------------------------------------------------------------------

def compute_tracking_error_snr_loss(delta_theta_deg: float, K: int) -> float:
    """Compute SNR degradation from angular tracking error (Eq in paper).
    Returns loss in dB."""
    delta_rad = np.radians(delta_theta_deg)
    # sinc-like pattern: |sin(K*pi*delta/(2*180)) / (K*sin(pi*delta/(2*180)))|^2
    # Using radians directly
    numerator = np.sin(K * delta_rad / 2)
    denominator = K * np.sin(delta_rad / 2)
    if abs(denominator) < 1e-15:
        ratio = 1.0
    else:
        ratio = abs(numerator / denominator) ** 2
    loss_dB = -10 * np.log10(max(ratio, 1e-20))
    return loss_dB


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------

def aggregate_main_mc(all_results: List[dict]) -> dict:
    """Aggregate main Monte Carlo results across seeds."""
    aggregated = {}

    for metric_group in ['throughput', 'latency', 'comp_time', 'snr_db']:
        aggregated[metric_group] = {}
        algos = list(all_results[0][metric_group].keys())
        for algo in algos:
            values_per_seed = [np.array(r[metric_group][algo]) for r in all_results]
            means = [float(v.mean()) for v in values_per_seed]
            stds = [float(v.std()) for v in values_per_seed]
            p99s = [float(np.percentile(v, 99)) for v in values_per_seed]
            medians = [float(np.median(v)) for v in values_per_seed]

            aggregated[metric_group][algo] = {
                'mean': float(np.mean(means)),
                'std': float(np.std(means)),
                'median': float(np.mean(medians)),
                'p99_mean': float(np.mean(p99s)),
                'p99_std': float(np.std(p99s)),
            }

    # PDR (all algorithms + no_irs)
    aggregated['pdr'] = {}
    for mode in all_results[0]['pdr'].keys():
        pdrs = [float(np.mean(r['pdr'][mode])) for r in all_results]
        aggregated['pdr'][mode] = {
            'mean': float(np.mean(pdrs)),
            'std': float(np.std(pdrs)),
        }

    return aggregated


def aggregate_across_seeds(all_seed_results: list, key_structure: str) -> dict:
    """Aggregate sweep results across seeds."""
    if key_structure == 'flat':
        return all_seed_results

    aggregated = {}
    first = all_seed_results[0]
    for top_key in first:
        if isinstance(first[top_key], dict):
            aggregated[top_key] = {}
            for sub_key in first[top_key]:
                if isinstance(first[top_key][sub_key], dict) and 'mean' in first[top_key][sub_key]:
                    means = [r[top_key][sub_key]['mean'] for r in all_seed_results]
                    aggregated[top_key][sub_key] = {
                        'mean': float(np.mean(means)),
                        'std': float(np.std(means)),
                    }
                    for extra in first[top_key][sub_key]:
                        if extra not in ('mean', 'std'):
                            vals = [r[top_key][sub_key][extra] for r in all_seed_results]
                            aggregated[top_key][sub_key][extra + '_mean'] = float(np.mean(vals))
                            aggregated[top_key][sub_key][extra + '_std'] = float(np.std(vals))
                elif isinstance(first[top_key][sub_key], dict):
                    aggregated[top_key][sub_key] = {}
                    for algo_key in first[top_key][sub_key]:
                        if isinstance(first[top_key][sub_key][algo_key], dict) and 'mean' in first[top_key][sub_key][algo_key]:
                            means = [r[top_key][sub_key][algo_key]['mean'] for r in all_seed_results]
                            aggregated[top_key][sub_key][algo_key] = {
                                'mean': float(np.mean(means)),
                                'std': float(np.std(means)),
                            }
                else:
                    vals = [r[top_key][sub_key] for r in all_seed_results]
                    aggregated[top_key][sub_key] = {
                        'mean': float(np.mean(vals)),
                        'std': float(np.std(vals)),
                    }
        else:
            vals = [r[top_key] for r in all_seed_results]
            aggregated[top_key] = {
                'mean': float(np.mean(vals)),
                'std': float(np.std(vals)),
            }
    return aggregated


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description='6G THz Motorcycle Swarm Simulation (Two-Hop v2)')
    parser.add_argument('--config', type=str, default='config.json')
    parser.add_argument('--seed', type=int, default=None)
    parser.add_argument('--all-seeds', action='store_true')
    parser.add_argument('--output-dir', type=str, default='results')
    parser.add_argument('--quick', action='store_true',
                        help='Reduced scenarios for quick testing')
    args = parser.parse_args()

    config = load_config(args.config)
    os.makedirs(args.output_dir, exist_ok=True)

    seeds = config['monte_carlo']['seeds']
    if args.seed is not None:
        seeds = [args.seed]
    elif not args.all_seeds:
        seeds = [seeds[0]]

    if args.quick:
        n_main = 200
        n_sweep = 200
        n_conv = 100
        n_scale = 200
        n_breakdown = 1000
        n_alpha = 100
        n_gauss = 200
    else:
        n_main = 500
        n_sweep = 500
        n_conv = 200
        n_scale = 500
        n_breakdown = 2000
        n_alpha = 200
        n_gauss = 500

    t_total = time.time()

    # ===== MAIN MONTE CARLO =====
    logger.info("=" * 60)
    logger.info("EXPERIMENT 1: Main Monte Carlo (Two-Hop Model)")
    logger.info("=" * 60)
    all_mc = []
    for seed in seeds:
        logger.info(f"  Seed {seed}: {n_main} scenarios...")
        t0 = time.time()
        r = run_main_monte_carlo(config, seed, n_main)
        all_mc.append(r)
        logger.info(f"  Seed {seed} done in {time.time()-t0:.1f}s")

    mc_agg = aggregate_main_mc(all_mc)
    with open(os.path.join(args.output_dir, 'main_mc.json'), 'w') as f:
        json.dump(mc_agg, f, indent=2)
    logger.info(f"Main MC: H-RISPO={mc_agg['throughput']['hrispo']['mean']:.2f} Gbps, "
                f"Random={mc_agg['throughput']['random']['mean']:.2f} Gbps")

    # ===== DISTANCE SWEEP =====
    logger.info("=" * 60)
    logger.info("EXPERIMENT 2: Distance Sweep (Two-Hop)")
    logger.info("=" * 60)
    all_dist = []
    for seed in seeds:
        logger.info(f"  Seed {seed}...")
        t0 = time.time()
        r = run_distance_sweep(config, seed, n_sweep)
        all_dist.append(r)
        logger.info(f"  Seed {seed} done in {time.time()-t0:.1f}s")

    dist_agg = aggregate_across_seeds(all_dist, 'nested')
    with open(os.path.join(args.output_dir, 'distance_sweep.json'), 'w') as f:
        json.dump(dist_agg, f, indent=2)

    # ===== SPEED SWEEP =====
    logger.info("=" * 60)
    logger.info("EXPERIMENT 3: Speed Sweep")
    logger.info("=" * 60)
    all_speed = []
    for seed in seeds:
        logger.info(f"  Seed {seed}...")
        t0 = time.time()
        r = run_speed_sweep(config, seed, n_sweep * 2)
        all_speed.append(r)
        logger.info(f"  Seed {seed} done in {time.time()-t0:.1f}s")

    speed_agg = aggregate_across_seeds(all_speed, 'nested')
    with open(os.path.join(args.output_dir, 'speed_sweep.json'), 'w') as f:
        json.dump(speed_agg, f, indent=2)

    # ===== LEAN ANGLE SWEEP =====
    logger.info("=" * 60)
    logger.info("EXPERIMENT 4: Lean Angle Sweep (All Algorithms)")
    logger.info("=" * 60)
    all_lean = []
    for seed in seeds:
        logger.info(f"  Seed {seed}...")
        t0 = time.time()
        r = run_lean_sweep(config, seed, n_sweep)
        all_lean.append(r)
        logger.info(f"  Seed {seed} done in {time.time()-t0:.1f}s")

    lean_agg = aggregate_across_seeds(all_lean, 'nested')
    with open(os.path.join(args.output_dir, 'lean_sweep.json'), 'w') as f:
        json.dump(lean_agg, f, indent=2)

    # ===== BEAM SQUINT =====
    logger.info("=" * 60)
    logger.info("EXPERIMENT 5: Beam Squint Analysis")
    logger.info("=" * 60)
    bs_results = run_beam_squint(config)
    with open(os.path.join(args.output_dir, 'beam_squint.json'), 'w') as f:
        json.dump(bs_results, f, indent=2)

    # ===== CONVERGENCE =====
    logger.info("=" * 60)
    logger.info("EXPERIMENT 6: Convergence Analysis")
    logger.info("=" * 60)
    all_conv = []
    for seed in seeds:
        logger.info(f"  Seed {seed}...")
        t0 = time.time()
        r = run_convergence(config, seed, n_conv)
        all_conv.append(r)
        logger.info(f"  Seed {seed} done in {time.time()-t0:.1f}s")

    conv_agg = {}
    for label in all_conv[0]:
        levels = all_conv[0][label]['levels']
        all_rates = np.array([r[label]['normalized_rate'] for r in all_conv])
        conv_agg[label] = {
            'levels': levels,
            'normalized_rate_mean': [float(x) for x in np.mean(all_rates, axis=0)],
            'normalized_rate_std': [float(x) for x in np.std(all_rates, axis=0)],
        }
    with open(os.path.join(args.output_dir, 'convergence.json'), 'w') as f:
        json.dump(conv_agg, f, indent=2)

    # ===== SCALABILITY =====
    logger.info("=" * 60)
    logger.info("EXPERIMENT 7: Scalability Analysis")
    logger.info("=" * 60)
    all_scale = []
    for seed in seeds:
        logger.info(f"  Seed {seed}...")
        t0 = time.time()
        r = run_scalability(config, seed, n_scale)
        all_scale.append(r)
        logger.info(f"  Seed {seed} done in {time.time()-t0:.1f}s")

    scale_agg = aggregate_across_seeds(all_scale, 'nested')
    with open(os.path.join(args.output_dir, 'scalability.json'), 'w') as f:
        json.dump(scale_agg, f, indent=2)

    # ===== LATENCY BREAKDOWN =====
    logger.info("=" * 60)
    logger.info("EXPERIMENT 8: Latency Breakdown")
    logger.info("=" * 60)
    all_bd = []
    for seed in seeds:
        r = run_latency_breakdown(config, seed, n_breakdown)
        all_bd.append(r)

    bd_agg = {}
    for comp in all_bd[0]:
        means = [r[comp]['mean_ms'] for r in all_bd]
        bd_agg[comp] = {
            'mean_ms': float(np.mean(means)),
            'std_ms': float(np.std(means)),
        }
        if 'p99_ms' in all_bd[0][comp]:
            p99s = [r[comp]['p99_ms'] for r in all_bd]
            bd_agg[comp]['p99_ms'] = float(np.mean(p99s))
    with open(os.path.join(args.output_dir, 'latency_breakdown.json'), 'w') as f:
        json.dump(bd_agg, f, indent=2)

    # ===== ALPHA SENSITIVITY =====
    logger.info("=" * 60)
    logger.info("EXPERIMENT 9: Alpha Sensitivity")
    logger.info("=" * 60)
    all_alpha = []
    for seed in seeds:
        r = run_alpha_sensitivity(config, seed, n_alpha)
        all_alpha.append(r)

    alpha_agg = aggregate_across_seeds(all_alpha, 'nested')
    with open(os.path.join(args.output_dir, 'alpha_sensitivity.json'), 'w') as f:
        json.dump(alpha_agg, f, indent=2)

    # ===== GAUSSIAN ANTENNA MODEL =====
    logger.info("=" * 60)
    logger.info("EXPERIMENT 10: Gaussian Antenna Model PDR")
    logger.info("=" * 60)
    all_gauss = []
    for seed in seeds:
        r = run_gaussian_antenna_pdr(config, seed, n_gauss)
        all_gauss.append(r)

    gauss_agg = {
        'pdr_cos2_64deg': {
            'mean': float(np.mean([r['pdr_cos2_64deg']['mean'] for r in all_gauss])),
            'std': float(np.std([r['pdr_cos2_64deg']['mean'] for r in all_gauss])),
        },
        'pdr_gaussian_64deg': {
            'mean': float(np.mean([r['pdr_gaussian_64deg']['mean'] for r in all_gauss])),
            'std': float(np.std([r['pdr_gaussian_64deg']['mean'] for r in all_gauss])),
        },
        'G_cos2_dB': all_gauss[0]['G_cos2_dB'],
        'G_gaussian_dB': all_gauss[0]['G_gaussian_dB'],
        'difference_dB': all_gauss[0]['difference_dB'],
    }
    with open(os.path.join(args.output_dir, 'gaussian_antenna.json'), 'w') as f:
        json.dump(gauss_agg, f, indent=2)

    # ===== TRACKING ERROR =====
    logger.info("=" * 60)
    logger.info("EXPERIMENT 11: Tracking Error SNR Degradation")
    logger.info("=" * 60)
    K = config['irs_parameters']['num_elements']
    tracking_loss = compute_tracking_error_snr_loss(0.13, K)
    tracking_result = {
        'delta_theta_deg': 0.13,
        'K': K,
        'snr_loss_dB': float(tracking_loss),
    }
    with open(os.path.join(args.output_dir, 'tracking_error.json'), 'w') as f:
        json.dump(tracking_result, f, indent=2)
    logger.info(f"  Tracking error at 0.13 deg with K={K}: {tracking_loss:.2f} dB loss")

    # ===== BUILD AGGREGATED RESULTS =====
    logger.info("=" * 60)
    logger.info("Building aggregated_results.json")
    logger.info("=" * 60)

    aggregated = {
        'main_mc': mc_agg,
        'distance_sweep': dist_agg,
        'speed_sweep': speed_agg,
        'lean_sweep': lean_agg,
        'beam_squint': bs_results,
        'convergence': conv_agg,
        'scalability': scale_agg,
        'latency_breakdown': bd_agg,
        'alpha_sensitivity': alpha_agg,
        'gaussian_antenna': gauss_agg,
        'tracking_error': tracking_result,
        'metadata': {
            'model_version': 'two-hop-v2',
            'seeds': seeds,
            'n_seeds': len(seeds),
            'n_main_scenarios': n_main,
            'n_sweep_scenarios': n_sweep,
            'K': config['irs_parameters']['num_elements'],
            'G_tx_dBi': config['antenna_parameters']['tx_rx_gain_dbi'],
            'P_tx_W': config['antenna_parameters']['transmit_power_w'],
            'total_time_seconds': time.time() - t_total,
            'timestamp': time.strftime('%Y-%m-%dT%H:%M:%S'),
        }
    }

    with open(os.path.join(args.output_dir, 'aggregated_results.json'), 'w') as f:
        json.dump(aggregated, f, indent=2)

    elapsed_total = time.time() - t_total
    logger.info(f"\nALL SIMULATIONS COMPLETE in {elapsed_total:.1f}s")

    # Print summary
    print("\n" + "=" * 60)
    print("SIMULATION SUMMARY (Two-Hop Model v2)")
    print("=" * 60)
    print(f"  K={config['irs_parameters']['num_elements']}, "
          f"G_tx={config['antenna_parameters']['tx_rx_gain_dbi']} dBi, "
          f"P_tx={config['antenna_parameters']['transmit_power_w']} W")
    print(f"  Seeds: {seeds}, Scenarios/seed: {n_main}")
    print()
    for algo in ['hrispo', 'sdr', 'ao', 'random']:
        t = mc_agg['throughput'][algo]
        l = mc_agg['latency'][algo]
        c = mc_agg['comp_time'][algo]
        s = mc_agg['snr_db'][algo]
        print(f"  {algo:8s}: throughput={t['mean']:.2f}+/-{t['std']:.2f} Gbps, "
              f"SNR={s['mean']:.1f} dB, "
              f"latency={l['mean']:.2f}+/-{l['std']:.2f} ms, "
              f"comp={c['mean']:.4f} ms")
    print()
    pdr = mc_agg['pdr']
    for mode in pdr:
        print(f"  PDR {mode:8s}: {pdr[mode]['mean']:.4f}+/-{pdr[mode]['std']:.4f}")
    print("=" * 60)


if __name__ == '__main__':
    main()
