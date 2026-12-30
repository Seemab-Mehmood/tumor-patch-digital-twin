"""Rigorous automated verification suite for the Live Wearable Tumor Patch Digital Twin.

Validates:
1. Agent capacity (>= 25,000 active agents) and preallocated SoA zero-leak memory behavior.
2. PDE zero-flux Neumann mass conservation, non-negativity, maximum principle, and full
   coupled ABM+PDE numerical stability under all perturbations.
3. Real-time step latency (< 50 ms median and p90) with 25,000+ active agents.
4. Dual-modality wearable patch sensor filtering (adaptive Kalman + SavGol) and
   differential clinical biomarkers.
5. Online biophysical parameter inference convergence (<= 15% relative error on both
   true rho and true D across distinct regimes) and 14-day CI forecast validity.
6. Automated treatment resistance divergence alerting (NOMINAL during response,
   WATCH/CRITICAL during clonal rebound).
7. Clonal selection under targeted therapy in the hybrid ABM+PDE engine.
8. FastAPI REST endpoints, CSV export, and binary 'TWIN' WebSocket telemetry frame format.
"""

from __future__ import annotations

import csv
import gc
import io
import json
import math
from pathlib import Path
import struct
import sys
import time
import tracemalloc
from typing import List, Tuple

import numpy as np
import pytest
from fastapi.testclient import TestClient

# Ensure project root is importable regardless of pytest invocation path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.app import CSV_COLUMNS, FIELD_DOWNSAMPLE_SIZE, FRAME_MAGIC, app
from src.contracts import CARRYING_CAPACITY_MM3, DX_MM, GRID_SIZE, SENSOR_CHANNELS
from src.patch_sensor import WearablePatchSensor
from src.predictor import (
    FORECAST_HORIZON_DAYS,
    FORECAST_STEPS,
    BiophysicalPredictor,
    fisher_kpp_velocity,
    simulate_biophysical_trajectory,
)
from src.sim_engine import TumorMicroenvironmentSim, diffuse_field_neumann


# ---------------------------------------------------------------------------
# 1. Agent Count & Memory Leak Verification
# ---------------------------------------------------------------------------
def test_agent_count_and_no_memory_leaks() -> None:
    """Verify >= 25,000 active agents throughout perturbations and < 2 MB heap growth."""
    sim = TumorMicroenvironmentSim(seed=42)
    init_metrics = sim.get_current_metrics()
    assert init_metrics.total_agents >= 25_000, (
        f"Initial total_agents={init_metrics.total_agents} < 25,000"
    )

    # Warm up 10 steps to populate any one-time caches / lazy allocations
    for _ in range(10):
        m = sim.step(dt_days=0.05)
        assert m.total_agents >= 25_000

    gc.collect()
    tracemalloc.start()
    try:
        gc.collect()
        mem_start, _ = tracemalloc.get_traced_memory()
        min_agents = init_metrics.total_agents

        # Run 80 steady-state steps exercising all three perturbations
        for step_idx in range(80):
            if step_idx == 15:
                sim.trigger_perturbation("targeted_therapy", 1.0)
            elif step_idx == 35:
                sim.trigger_perturbation("hypoxia_angiogenesis", 1.0)
            elif step_idx == 55:
                sim.trigger_perturbation("immune_checkpoint", 1.0)
            elif step_idx == 70:
                sim.clear_perturbation("all")

            m = sim.step(dt_days=0.05)
            min_agents = min(min_agents, m.total_agents)
            assert m.total_agents >= 25_000, (
                f"Agent count dropped below 25,000 at steady step {step_idx}: {m.total_agents}"
            )
            assert sum(m.counts.values()) == m.total_agents
            assert bool(np.all(sim.alive[: sim.n_active]))
            assert not bool(np.any(sim.alive[sim.n_active :]))

        gc.collect()
        mem_end, mem_peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    net_growth_mb = (mem_end - mem_start) / (1024.0 * 1024.0)
    peak_delta_mb = (mem_peak - mem_start) / (1024.0 * 1024.0)
    print(
        f"\n[Memory & Agents] min_agents={min_agents}, final_agents={sim.n_active}, "
        f"net_heap_growth={net_growth_mb:.4f} MB, peak_delta={peak_delta_mb:.4f} MB"
    )
    assert net_growth_mb < 2.0, (
        f"Net Python heap growth {net_growth_mb:.3f} MB exceeded 2.0 MB limit (memory leak!)"
    )


# ---------------------------------------------------------------------------
# 2. PDE Mass Conservation & Coupled Numerical Stability
# ---------------------------------------------------------------------------
def test_pde_mass_conservation_and_stability() -> None:
    """Verify Neumann PDE mass conservation, maximum principle, and full ABM+PDE stability."""
    ny, nx = GRID_SIZE, GRID_SIZE
    yy, xx = np.meshgrid(
        np.linspace(0.0, 20.0, ny, dtype=np.float64),
        np.linspace(0.0, 20.0, nx, dtype=np.float64),
        indexing="ij",
    )

    # Asymmetric non-uniform 2D Gaussian + off-center localized rectangular step pulse
    gauss = 2.4 * np.exp(-(((xx - 6.2) ** 2) / (2.0 * 1.4**2) + ((yy - 13.7) ** 2) / (2.0 * 2.3**2)))
    step_pulse = np.where((xx >= 14.5) & (xx <= 16.0) & (yy >= 2.0) & (yy <= 3.5), 3.1, 0.0)
    u_init_f64 = (gauss + step_pulse).astype(np.float64)

    for dtype in (np.float64, np.float32):
        u_init = u_init_f64.astype(dtype)
        init_mass = float(np.sum(u_init, dtype=np.float64))
        init_max = float(np.max(u_init))
        init_var = float(np.var(u_init, dtype=np.float64))
        assert init_mass > 0.0

        for diff_coeff in (0.05, 0.25, 0.8):
            u = u_init.copy()
            for _ in range(50):
                u = diffuse_field_neumann(u, diffusion_coeff=diff_coeff, dt=0.05, dx=DX_MM)

            assert u.dtype == dtype
            assert np.all(np.isfinite(u)), f"NaN/Inf detected for D={diff_coeff} ({dtype})"
            u_min = float(np.min(u))
            u_max = float(np.max(u))
            final_mass = float(np.sum(u, dtype=np.float64))
            final_var = float(np.var(u, dtype=np.float64))
            rel_mass_err = abs(final_mass - init_mass) / init_mass

            print(
                f"\n[PDE Neumann {dtype.__name__} D={diff_coeff}] rel_mass_err={rel_mass_err:.3e}, "
                f"min={u_min:.3e}, max={u_max:.4f} (init_max={init_max:.4f}), "
                f"var_ratio={final_var / init_var:.4f}"
            )
            assert rel_mass_err < 1e-4, (
                f"Mass conservation violated for D={diff_coeff} ({dtype}): rel_err={rel_mass_err:.3e}"
            )
            assert u_min >= 0.0, f"Negative concentration for D={diff_coeff} ({dtype}): min={u_min}"
            assert u_max <= init_max + 1e-5, (
                f"Maximum principle violated for D={diff_coeff} ({dtype}): max={u_max} > {init_max}"
            )
            # Heat equation strictly dissipates L2 variance and lowers localized peak
            assert final_var < 0.95 * init_var, f"L2 variance failed to dissipate for D={diff_coeff}"
            assert u_max < init_max - 1e-3, f"Peak failed to diffuse for D={diff_coeff}"

    # Full coupled ABM + PDE stability test over 60 steps under all 3 perturbations
    sim = TumorMicroenvironmentSim(seed=101)
    for step_idx in range(60):
        if step_idx == 10:
            sim.trigger_perturbation("targeted_therapy", 1.2)
        elif step_idx == 25:
            sim.trigger_perturbation("hypoxia_angiogenesis", 1.2)
        elif step_idx == 40:
            sim.trigger_perturbation("immune_checkpoint", 1.2)

        sim.step(dt_days=0.05)

        grids = {
            "oxygen": (sim.oxygen, 0.0, 1.0 + 1e-6),
            "ecm": (sim.ecm, 0.0, 40.0 + 1e-5),
            "drug": (sim.drug, 0.0, 1.0 + 1e-6),
            "vascular": (sim.vascular, 0.0, 1.0 + 1e-6),
            "density": (sim.density, 0.0, float(sim.max_agents)),
        }
        for name, (grid, lo, hi) in grids.items():
            assert np.all(np.isfinite(grid)), f"{name} grid has NaN/Inf at step {step_idx}"
            gmin = float(np.min(grid))
            gmax = float(np.max(grid))
            assert gmin >= lo, f"{name} below {lo} at step {step_idx}: min={gmin}"
            assert gmax <= hi, f"{name} exceeded {hi} at step {step_idx}: max={gmax}"


# ---------------------------------------------------------------------------
# 3. Real-Time Step Latency Benchmark (< 50 ms Median & P90)
# ---------------------------------------------------------------------------
def test_step_latency_under_50ms() -> None:
    """Benchmark 30 consecutive sim.step() calls after 5 warmup steps with 25k+ agents."""
    sim = TumorMicroenvironmentSim(seed=42)

    for _ in range(5):
        m = sim.step(dt_days=0.05)
        assert m.total_agents >= 25_000

    step_times_ms: List[float] = []
    agent_counts: List[int] = []
    for _ in range(30):
        t0 = time.perf_counter()
        m = sim.step(dt_days=0.05)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        step_times_ms.append(elapsed_ms)
        agent_counts.append(m.total_agents)
        assert m.total_agents >= 25_000

    median_ms = float(np.median(step_times_ms))
    p90_ms = float(np.percentile(step_times_ms, 90))
    min_ms = float(np.min(step_times_ms))
    max_ms = float(np.max(step_times_ms))
    print(
        f"\n[Step Latency] agents={min(agent_counts)}..{max(agent_counts)}, "
        f"median={median_ms:.2f} ms, p90={p90_ms:.2f} ms, "
        f"min={min_ms:.2f} ms, max={max_ms:.2f} ms"
    )
    assert median_ms < 50.0, f"Median step latency {median_ms:.2f} ms >= 50.0 ms"
    assert p90_ms < 50.0, f"90th-percentile step latency {p90_ms:.2f} ms >= 50.0 ms"


# ---------------------------------------------------------------------------
# 4. Wearable Patch Sensor Filtering & Differential Biomarkers
# ---------------------------------------------------------------------------
def test_patch_sensor_filtering_and_biomarkers() -> None:
    """Verify adaptive Kalman + SavGol variance reduction, biomarkers, and raw passthrough."""
    sim = TumorMicroenvironmentSim(seed=42)
    sensor = WearablePatchSensor(n_channels=SENSOR_CHANNELS, noise_scale=1.0, filter_enabled=True, seed=7)

    raw_vols: List[float] = []
    filt_vols: List[float] = []
    raw_phis: List[float] = []
    filt_phis: List[float] = []
    raw_stiffs: List[float] = []
    filt_stiffs: List[float] = []
    raw_spatial_roughness: List[float] = []
    filt_spatial_roughness: List[float] = []

    dv_dt_series: List[float] = []
    delta_e_series: List[float] = []
    delta_phi_series: List[float] = []
    v_front_series: List[float] = []

    for i in range(40):
        m = sim.step(dt_days=0.05)
        r = sensor.scan(
            ecm_grid=sim.ecm,
            tumor_density=sim.get_tumor_density_grid(),
            prolif_density=sim.get_proliferative_density_grid(),
            necrotic_density=sim.get_necrotic_density_grid(),
            oxygen_grid=sim.oxygen,
            sim_time_days=m.sim_time_days,
            wall_time_s=i * 0.25,
            true_volume_mm3=m.tumor_volume_mm3,
            true_radius_mm=m.tumor_radius_mm,
            true_invasion_front_mm=m.invasion_front_mm,
        )

        # All four required differential biomarkers must be finite
        biomarkers = (
            r.dv_dt_mm3_day,
            r.delta_e_kpa,
            r.delta_phi_deg,
            r.invasion_front_velocity_mm_day,
        )
        assert all(math.isfinite(b) for b in biomarkers), f"Non-finite biomarker at step {i}: {biomarkers}"
        assert r.live_stiffness_profile_kpa.shape == (SENSOR_CHANNELS,)
        assert r.diff_stiffness_profile_kpa.shape == (SENSOR_CHANNELS,)
        assert np.all(np.isfinite(r.live_stiffness_profile_kpa))
        assert np.all(np.isfinite(r.diff_stiffness_profile_kpa))

        raw_vols.append(r.raw_volume_mm3)
        filt_vols.append(r.filtered_volume_mm3)
        raw_phis.append(r.raw_phase_angle_deg)
        filt_phis.append(r.filtered_phase_angle_deg)
        raw_stiffs.append(r.raw_mean_stiffness_kpa)
        filt_stiffs.append(r.filtered_mean_stiffness_kpa)
        raw_spatial_roughness.append(float(np.var(np.diff(r.raw_stiffness_profile_kpa, n=2))))
        filt_spatial_roughness.append(float(np.var(np.diff(r.live_stiffness_profile_kpa, n=2))))

        dv_dt_series.append(r.dv_dt_mm3_day)
        delta_e_series.append(r.delta_e_kpa)
        delta_phi_series.append(r.delta_phi_deg)
        v_front_series.append(r.invasion_front_velocity_mm_day)

    # High-frequency temporal variance (2nd-order finite differences remove linear growth trend)
    raw_vol_hf_var = float(np.var(np.diff(raw_vols[5:], n=2)))
    filt_vol_hf_var = float(np.var(np.diff(filt_vols[5:], n=2)))
    raw_phi_hf_var = float(np.var(np.diff(raw_phis[5:], n=2)))
    filt_phi_hf_var = float(np.var(np.diff(filt_phis[5:], n=2)))
    raw_stiff_hf_var = float(np.var(np.diff(raw_stiffs[5:], n=2)))
    filt_stiff_hf_var = float(np.var(np.diff(filt_stiffs[5:], n=2)))
    mean_raw_spatial_var = float(np.mean(raw_spatial_roughness[5:]))
    mean_filt_spatial_var = float(np.mean(filt_spatial_roughness[5:]))

    print(
        f"\n[Sensor Filter] HF var ratio (filt/raw): "
        f"vol={filt_vol_hf_var / raw_vol_hf_var:.3f}, "
        f"phi={filt_phi_hf_var / raw_phi_hf_var:.3f}, "
        f"stiff={filt_stiff_hf_var / raw_stiff_hf_var:.3f}, "
        f"spatial={mean_filt_spatial_var / mean_raw_spatial_var:.3f}"
    )
    assert filt_vol_hf_var < 0.5 * raw_vol_hf_var, "Kalman filter failed to suppress volume HF noise"
    assert filt_phi_hf_var < 0.5 * raw_phi_hf_var, "Kalman filter failed to suppress phase-angle HF noise"
    assert filt_stiff_hf_var < 0.5 * raw_stiff_hf_var, "Kalman filter failed to suppress stiffness HF noise"
    assert mean_filt_spatial_var < 0.3 * mean_raw_spatial_var, (
        "SavGol + temporal filter failed to smooth 64-channel spatial stiffness profile"
    )

    # Biomarkers should respond realistically to untreated tumor growth over 2.0 simulated days
    late_dv_dt = float(np.mean(dv_dt_series[20:]))
    late_v_front = float(np.mean(v_front_series[20:]))
    late_delta_e = float(np.mean(delta_e_series[25:]))
    print(
        f"[Biomarkers late mean] dV/dt={late_dv_dt:.2f} mm3/d, "
        f"v_front={late_v_front:.3f} mm/d, delta_E={late_delta_e:.3f} kPa, "
        f"delta_phi={float(np.mean(delta_phi_series[25:])):.3f} deg"
    )
    assert late_dv_dt > 0.0, f"Expected positive dV/dt during untreated growth, got {late_dv_dt}"
    assert late_v_front > -0.2 and abs(late_v_front) < 5.0, (
        f"Unrealistic invasion front velocity: {late_v_front}"
    )
    assert abs(late_delta_e) < 25.0 and abs(float(np.mean(delta_phi_series[25:]))) < 10.0
    # After 40 steps * 0.05 = 2.0 days, baseline window should be near 24h (1 day)
    assert 20.0 <= r.baseline_age_hours <= 26.0, f"Unexpected baseline age: {r.baseline_age_hours}h"

    # Disabling the filter must pass raw noisy measurements straight through
    sensor.set_config(filter_enabled=False)
    m_raw = sim.step(dt_days=0.05)
    r_raw = sensor.scan(
        ecm_grid=sim.ecm,
        tumor_density=sim.get_tumor_density_grid(),
        prolif_density=sim.get_proliferative_density_grid(),
        necrotic_density=sim.get_necrotic_density_grid(),
        oxygen_grid=sim.oxygen,
        sim_time_days=m_raw.sim_time_days,
        wall_time_s=40 * 0.25,
        true_volume_mm3=m_raw.tumor_volume_mm3,
        true_radius_mm=m_raw.tumor_radius_mm,
        true_invasion_front_mm=m_raw.invasion_front_mm,
    )
    assert r_raw.filter_enabled is False
    assert r_raw.filtered_volume_mm3 == pytest.approx(r_raw.raw_volume_mm3, rel=0.0, abs=1e-12)
    assert r_raw.filtered_radius_mm == pytest.approx(r_raw.raw_radius_mm, rel=0.0, abs=1e-12)
    assert r_raw.filtered_mean_stiffness_kpa == pytest.approx(
        r_raw.raw_mean_stiffness_kpa, rel=0.0, abs=1e-12
    )
    assert r_raw.filtered_phase_angle_deg == pytest.approx(
        r_raw.raw_phase_angle_deg, rel=0.0, abs=1e-12
    )
    assert np.allclose(r_raw.live_stiffness_profile_kpa, r_raw.raw_stiffness_profile_kpa, atol=1e-12)


# ---------------------------------------------------------------------------
# 5. Predictor Parameter Convergence & Rolling 14-Day Forecast Verification
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "true_rho,true_D,init_rho,init_D,seed",
    [
        (0.22, 0.080, 0.12, 0.030, 123),
        (0.14, 0.045, 0.30, 0.110, 456),
    ],
)
def test_predictor_converges_on_true_D_and_rho_from_noisy_patch_data(
    true_rho: float,
    true_D: float,
    init_rho: float,
    init_D: float,
    seed: int,
) -> None:
    """Verify online EKF+NLS recovers true rho and D within 15% from noisy patch data."""
    rng = np.random.default_rng(seed)
    K = CARRYING_CAPACITY_MM3
    V0 = 180.0
    R0 = 3.5
    times = np.arange(0.0, 6.05, 0.10, dtype=np.float64)  # 61 frames over 6.0 days

    V_true, R_true = simulate_biophysical_trajectory(
        rho=true_rho,
        D=true_D,
        V0=V0,
        R0=R0,
        times_days=times,
        K=K,
        kappa_tx=0.0,
    )
    dv_true = true_rho * V_true * np.log(K / V_true)
    vf_true = fisher_kpp_velocity(true_rho, true_D)

    # Realistic Gaussian measurement noise matching filtered wearable patch outputs
    V_noisy = np.maximum(V_true + rng.normal(0.0, 0.025 * V_true), 1.0)
    R_noisy = np.maximum(R_true + rng.normal(0.0, 0.015 * R_true), 0.1)
    dv_noisy = dv_true + rng.normal(0.0, 0.08 * np.maximum(np.abs(dv_true), 5.0))
    vf_noisy = vf_true + rng.normal(0.0, 0.08 * vf_true, size=times.size)

    predictor = BiophysicalPredictor(
        carrying_capacity_mm3=K,
        initial_rho=init_rho,
        initial_D=init_D,
        seed=seed,
    )

    state = None
    for i in range(times.size):
        state = predictor.assimilate_observation(
            sim_time_days=float(times[i]),
            volume_mm3=float(V_noisy[i]),
            radius_mm=float(R_noisy[i]),
            dv_dt=float(dv_noisy[i]),
            front_velocity=float(vf_noisy[i]),
            active_perturbations={},
        )

    assert state is not None
    rho_rel_err = abs(state.inferred_rho - true_rho) / true_rho
    D_rel_err = abs(state.inferred_D - true_D) / true_D

    print(
        f"\n[Predictor Convergence] true=(rho={true_rho:.3f}, D={true_D:.4f}) "
        f"init=({init_rho:.3f}, {init_D:.4f}) -> "
        f"inferred=(rho={state.inferred_rho:.4f} [err={100*rho_rel_err:.2f}%], "
        f"D={state.inferred_D:.5f} [err={100*D_rel_err:.2f}%]), "
        f"fit_rmse={state.fit_rmse_mm3:.2f} mm3"
    )
    assert rho_rel_err <= 0.15, (
        f"inferred_rho={state.inferred_rho:.4f} deviated {100*rho_rel_err:.1f}% from true_rho={true_rho}"
    )
    assert D_rel_err <= 0.15, (
        f"inferred_D={state.inferred_D:.5f} deviated {100*D_rel_err:.1f}% from true_D={true_D}"
    )

    # Verify rolling 14-day forecast structure, finiteness, and 95% confidence bounds
    t_final = float(times[-1])
    assert len(state.forecast_days) == FORECAST_STEPS == 29
    assert len(state.forecast_volume_mm3) == 29
    assert len(state.forecast_lower_95) == 29
    assert len(state.forecast_upper_95) == 29
    assert len(state.forecast_radius_mm) == 29

    assert state.forecast_days[0] == pytest.approx(t_final, abs=1e-9)
    assert state.forecast_days[-1] == pytest.approx(t_final + FORECAST_HORIZON_DAYS, abs=1e-9)
    assert np.all(np.diff(state.forecast_days) > 0.0)

    f_mean = np.asarray(state.forecast_volume_mm3, dtype=np.float64)
    f_low = np.asarray(state.forecast_lower_95, dtype=np.float64)
    f_high = np.asarray(state.forecast_upper_95, dtype=np.float64)
    f_rad = np.asarray(state.forecast_radius_mm, dtype=np.float64)

    assert np.all(np.isfinite(f_mean))
    assert np.all(np.isfinite(f_low))
    assert np.all(np.isfinite(f_high))
    assert np.all(np.isfinite(f_rad))
    assert np.all(f_low >= 0.0)
    assert np.all(f_low <= f_mean + 1e-9)
    assert np.all(f_mean <= f_high + 1e-9)
    # 14-day CI should be non-degenerate at horizon
    assert f_high[-1] > f_low[-1]


# ---------------------------------------------------------------------------
# 6. Automated Treatment Resistance Divergence Alert Verification
# ---------------------------------------------------------------------------
def test_treatment_resistance_divergence_alert() -> None:
    """Verify NOMINAL during therapeutic response and WATCH/CRITICAL on clonal rebound."""
    rng = np.random.default_rng(77)
    K = CARRYING_CAPACITY_MM3
    predictor = BiophysicalPredictor(carrying_capacity_mm3=K, initial_rho=0.16, initial_D=0.05, seed=77)

    # Phase 1: Untreated baseline growth (days 0.0 -> 2.0, 21 steps)
    t_base = np.arange(0.0, 2.05, 0.10)
    V_base, R_base = simulate_biophysical_trajectory(0.18, 0.05, 220.0, 3.6, t_base, K=K)
    for i in range(t_base.size):
        dv = 0.18 * V_base[i] * math.log(K / V_base[i])
        vf = fisher_kpp_velocity(0.18, 0.05)
        st = predictor.assimilate_observation(
            sim_time_days=float(t_base[i]),
            volume_mm3=float(V_base[i] + rng.normal(0.0, 2.0)),
            radius_mm=float(R_base[i] + rng.normal(0.0, 0.02)),
            dv_dt=float(dv),
            front_velocity=float(vf),
            active_perturbations={},
        )
        assert st.alert.severity == "NOMINAL"
        assert st.alert.active is False

    # Phase 2: Targeted therapy activated; tumor initially responds & regresses (days 2.1 -> 3.5)
    v_tx_start = float(V_base[-1])
    r_tx_start = float(R_base[-1])
    tx_pert = {"targeted_therapy": 1.0}
    kappa = 0.14

    v_curr = v_tx_start
    r_curr = r_tx_start
    t_curr = float(t_base[-1])
    for step in range(1, 16):
        t_curr = round(float(t_base[-1]) + 0.10 * step, 4)
        elapsed = t_curr - float(t_base[-1])
        v_curr = v_tx_start * math.exp(-kappa * elapsed)
        r_curr = r_tx_start * ((v_curr / v_tx_start) ** (1.0 / 3.0))
        dv_curr = -kappa * v_curr
        st = predictor.assimilate_observation(
            sim_time_days=t_curr,
            volume_mm3=float(v_curr + rng.normal(0.0, 1.5)),
            radius_mm=float(r_curr),
            dv_dt=float(dv_curr),
            front_velocity=-0.05,
            active_perturbations=tx_pert,
        )
        assert st.alert.severity == "NOMINAL", (
            f"False alert during therapeutic regression at t={t_curr}: {st.alert}"
        )
        assert st.alert.active is False

    # Phase 3: Clonal resistance emerges -> tumor rebounds sharply above expected response curve
    v_rebound = v_curr
    r_rebound = r_curr
    last_state = st
    for step in range(1, 21):
        t_curr = round(t_curr + 0.10, 4)
        dv_reb = 0.28 * v_rebound * math.log(K / max(v_rebound, 1.0))
        v_rebound = v_rebound + dv_reb * 0.10
        r_rebound = r_rebound + 0.03
        last_state = predictor.assimilate_observation(
            sim_time_days=t_curr,
            volume_mm3=float(v_rebound),
            radius_mm=float(r_rebound),
            dv_dt=float(dv_reb),
            front_velocity=0.30,
            active_perturbations=tx_pert,
        )

    alert = last_state.alert
    print(
        f"\n[Resistance Alert] active={alert.active}, severity={alert.severity}, "
        f"sigma={alert.divergence_sigma:+.2f}, obs={alert.observed_volume_mm3:.1f}, "
        f"exp={alert.expected_volume_mm3:.1f}, detected_day={alert.detected_at_day}"
    )
    assert alert.active is True, f"Expected active resistance alert on rebound, got {alert}"
    assert alert.severity in ("WATCH", "CRITICAL")
    assert alert.divergence_sigma > 0.0
    assert alert.expected_volume_mm3 is not None
    assert alert.observed_volume_mm3 is not None
    assert alert.observed_volume_mm3 > alert.expected_volume_mm3
    assert alert.detected_at_day is not None


# ---------------------------------------------------------------------------
# 7. Clonal Selection Under Targeted Therapy
# ---------------------------------------------------------------------------
def test_clonal_selection_under_targeted_therapy() -> None:
    """Verify targeted therapy selects for resistant subclones over 80 simulation steps."""
    sim = TumorMicroenvironmentSim(seed=42)
    m0 = sim.get_current_metrics()
    init_mean_res = m0.mean_resistance
    init_res_frac = m0.resistant_fraction

    sim.trigger_perturbation("targeted_therapy", 1.0)
    m_final = m0
    for _ in range(80):
        m_final = sim.step(dt_days=0.05)

    print(
        f"\n[Clonal Selection] t=0: mean_res={init_mean_res:.4f}, res_frac={init_res_frac:.4f} -> "
        f"t={m_final.sim_time_days:.2f}d: mean_res={m_final.mean_resistance:.4f}, "
        f"res_frac={m_final.resistant_fraction:.4f}, "
        f"prolif={m_final.counts['proliferative']}, tumor_vol={m_final.tumor_volume_mm3:.1f}"
    )
    assert m_final.mean_resistance > init_mean_res + 0.15, (
        f"Expected significant increase in mean_resistance: {init_mean_res:.4f} -> {m_final.mean_resistance:.4f}"
    )
    assert m_final.resistant_fraction > init_res_frac + 0.15, (
        f"Expected significant increase in resistant_fraction: {init_res_frac:.4f} -> {m_final.resistant_fraction:.4f}"
    )
    assert m_final.mean_drug > 0.05, "Expected active targeted drug concentration in tissue"


# ---------------------------------------------------------------------------
# 8. FastAPI Endpoints & Binary WebSocket Protocol Verification
# ---------------------------------------------------------------------------
def test_fastapi_endpoints_and_binary_websocket() -> None:
    """Verify REST endpoints, CSV export, and binary 'TWIN' WebSocket telemetry frames."""
    with TestClient(app) as client:
        # 1. GET /
        resp_root = client.get("/")
        assert resp_root.status_code == 200
        assert "text/html" in resp_root.headers.get("content-type", "")
        assert len(resp_root.text) > 100

        # 2. GET /api/health
        resp_health = client.get("/api/health")
        assert resp_health.status_code == 200
        health = resp_health.json()
        assert health["status"] == "ok"
        assert health["total_agents"] >= 25_000
        assert "inferred_rho" in health and "inferred_D" in health
        assert "config" in health

        # 3. POST /api/perturb
        resp_perturb = client.post(
            "/api/perturb", json={"action": "targeted_therapy", "intensity": 1.0}
        )
        assert resp_perturb.status_code == 200
        p_data = resp_perturb.json()
        assert p_data["action"] == "targeted_therapy"
        assert p_data["active_perturbations"].get("targeted_therapy", 0.0) == pytest.approx(1.0)

        # Invalid perturbation must return 400
        resp_bad_perturb = client.post("/api/perturb", json={"action": "invalid_drug", "intensity": 1.0})
        assert resp_bad_perturb.status_code == 400

        # 4. POST /api/config
        resp_cfg = client.post(
            "/api/config",
            json={
                "filter_enabled": True,
                "noise_scale": 0.75,
                "overlay_mode": "ecm",
                "sim_speed": 1.5,
                "patch_hz": 20.0,
            },
        )
        assert resp_cfg.status_code == 200
        cfg_data = resp_cfg.json()
        assert cfg_data["status"] == "ok"
        assert cfg_data["config"]["overlay_mode"] == "ecm"
        assert cfg_data["config"]["noise_scale"] == pytest.approx(0.75)
        assert cfg_data["config"]["sim_speed"] == pytest.approx(1.5)

        # Invalid overlay_mode must return 400
        resp_bad_cfg = client.post("/api/config", json={"overlay_mode": "nonexistent"})
        assert resp_bad_cfg.status_code == 400

        # 5. GET /api/export/csv
        resp_csv = client.get("/api/export/csv")
        assert resp_csv.status_code == 200
        assert "text/csv" in resp_csv.headers.get("content-type", "")
        reader = list(csv.reader(io.StringIO(resp_csv.text)))
        assert len(reader) >= 2, f"Expected CSV header + >=1 row, got {len(reader)} rows"
        assert reader[0] == CSV_COLUMNS
        assert len(reader[1]) == len(CSV_COLUMNS)
        # Validate agent count in first row
        assert int(reader[1][2]) >= 25_000

        # 6. WebSocket /ws/telemetry binary frame unpacking & Panel A/B/C/D validation
        with client.websocket_connect("/ws/telemetry") as ws:
            frame = ws.receive_bytes()

        assert len(frame) >= 16, f"Binary WS frame too short: {len(frame)} bytes"
        magic, n_agents, field_size, json_len = struct.unpack("<4sIII", frame[:16])
        assert magic == FRAME_MAGIC == b"TWIN"
        assert n_agents >= 25_000, f"WebSocket frame reported n_agents={n_agents} < 25,000"
        assert field_size == FIELD_DOWNSAMPLE_SIZE == 64

        agents_len = n_agents * 6
        fields_len = 3 * field_size * field_size
        expected_total_len = 16 + agents_len + fields_len + json_len
        assert len(frame) == expected_total_len, (
            f"Frame byte length mismatch: actual={len(frame)}, expected={expected_total_len}"
        )

        # Verify agents binary buffer is valid and in-range
        agents_offset = 16
        fields_offset = agents_offset + agents_len
        json_offset = fields_offset + fields_len
        agents_raw = np.frombuffer(
            frame[agents_offset:fields_offset],
            dtype=np.dtype([("x", "<u2"), ("y", "<u2"), ("t", "u1"), ("r", "u1")]),
        )
        assert agents_raw.size == n_agents
        assert int(np.max(agents_raw["t"])) <= 4

        # Parse and verify Panel A/B/C/D JSON payload
        payload = json.loads(frame[json_offset:].decode("utf-8"))
        for top_key in ("metrics", "patch", "prediction", "history", "config"):
            assert top_key in payload, f"Missing top-level JSON key '{top_key}'"

        # Panel A: ABM + PDE metrics
        metrics_js = payload["metrics"]
        for k in (
            "step",
            "sim_time_days",
            "step_ms",
            "fps",
            "total_agents",
            "counts",
            "resistant_fraction",
            "tumor_volume_mm3",
            "mean_ecm_kpa",
            "mean_oxygen_tumor",
            "active_perturbations",
            "true_rho",
            "true_D",
        ):
            assert k in metrics_js, f"Missing Panel A field metrics.{k}"
        assert metrics_js["total_agents"] == n_agents

        # Panel B: Wearable patch profiles & differential biomarkers
        patch_js = payload["patch"]
        for k in (
            "x_mm",
            "baseline_stiffness",
            "raw_stiffness",
            "live_stiffness",
            "diff_stiffness",
            "baseline_impedance",
            "live_impedance",
            "dv_dt",
            "delta_e_kpa",
            "delta_phi_deg",
            "front_velocity",
            "raw_phase_angle",
            "filtered_phase_angle",
            "raw_volume",
            "filtered_volume",
            "respiratory_artifact",
            "baseline_age_hours",
            "filter_enabled",
        ):
            assert k in patch_js, f"Missing Panel B field patch.{k}"
        assert len(patch_js["live_stiffness"]) == SENSOR_CHANNELS
        assert len(patch_js["diff_stiffness"]) == SENSOR_CHANNELS

        # Panel C: Predictor & 14-day forecast + alert
        pred_js = payload["prediction"]
        for k in (
            "inferred_rho",
            "inferred_D",
            "rho_std",
            "D_std",
            "fitted_volume",
            "fit_rmse",
            "forecast_days",
            "forecast_volume",
            "forecast_lower_95",
            "forecast_upper_95",
            "expected_therapy_volume",
            "alert",
        ):
            assert k in pred_js, f"Missing Panel C field prediction.{k}"
        assert len(pred_js["forecast_days"]) == FORECAST_STEPS == 29
        for ak in (
            "active",
            "severity",
            "divergence_sigma",
            "expected_volume_mm3",
            "observed_volume_mm3",
            "detected_at_day",
            "message",
        ):
            assert ak in pred_js["alert"], f"Missing alert field prediction.alert.{ak}"

        # Panel D: History & Config
        hist_js = payload["history"]
        for hk in ("t", "raw_vol", "filt_vol", "fit_vol", "exp_tx_vol", "raw_phi", "filt_phi"):
            assert hk in hist_js, f"Missing Panel D history field history.{hk}"
            assert len(hist_js[hk]) >= 1

        cfg_js = payload["config"]
        for ck in ("running", "patch_hz", "sim_speed", "filter_enabled", "noise_scale", "overlay_mode"):
            assert ck in cfg_js, f"Missing config field config.{ck}"

        print(
            f"\n[FastAPI & WS] frame_bytes={len(frame)}, n_agents={n_agents}, "
            f"field_bytes={fields_len}, json_bytes={json_len}, csv_rows={len(reader)-1}"
        )

        # Cleanly reset shared runtime back to defaults
        resp_reset = client.post("/api/perturb", json={"action": "reset", "intensity": 1.0})
        assert resp_reset.status_code == 200
        client.post(
            "/api/config",
            json={
                "running": True,
                "patch_hz": 20.0,
                "sim_speed": 1.0,
                "filter_enabled": True,
                "noise_scale": 1.0,
                "overlay_mode": "oxygen",
            },
        )


# ---------------------------------------------------------------------------
# 9. Hardware BLE/Serial Codec (CRC-16) & IMU NLMS Motion Cancellation
# ---------------------------------------------------------------------------
def test_hardware_ble_codec_crc16_and_imu_motion_cancellation() -> None:
    """Verify 76-byte BLE CRC-16 framing, peel-off QA, and IMU NLMS motion rejection."""
    from src.hardware_ingest import (
        BLE_PACKET_SIZE,
        HardwareIngestionEngine,
        pack_ble_packet,
        unpack_ble_packet,
    )

    hw = HardwareIngestionEngine(seed=109)
    hw.set_simulator_config(enabled=True, motion_canceller_enabled=True, motion_burst=True)

    # 1. Verify binary CRC-16 round-trip & corruption rejection
    pkt = hw.simulator.generate_packet(1.25, 0.62, 9.8, 0.56, 0.14)
    wire = pack_ble_packet(pkt)
    assert len(wire) == BLE_PACKET_SIZE
    decoded = unpack_ble_packet(wire)
    assert decoded.seq == pkt.seq
    assert decoded.eis_r_ohm[2] == pytest.approx(pkt.eis_r_ohm[2], abs=1e-3)

    corrupted = bytearray(wire)
    corrupted[20] ^= 0xFF
    with pytest.raises(ValueError, match="CRC-16"):
        hw.ingest_binary(bytes(corrupted))
    assert hw.crc_errors == 1

    # 2. Run 60 burst packets and confirm IMU NLMS reduces motion variance
    raw_phases = []
    clean_phases = []
    last_tel = None
    for i in range(60):
        last_tel = hw.step_if_simulated(i * 0.1, 0.60, 10.2, 0.58, 0.14)
        assert last_tel is not None
        if i >= 20:
            raw_phases.append(last_tel.raw_phase_50khz_deg)
            clean_phases.append(last_tel.clean_phase_50khz_deg)

    assert last_tel is not None
    assert 30.0 <= last_tel.clean_sto2_pct <= 100.0
    assert last_tel.contact_status == "GOOD"
    raw_var = float(np.var(raw_phases))
    clean_var = float(np.var(clean_phases))
    assert clean_var < raw_var * 0.70, f"IMU NLMS did not suppress motion: clean={clean_var:.4f}, raw={raw_var:.4f}"
    assert last_tel.motion_rejection_db > 2.0

    # 3. Verify peel-off fault detection
    hw.set_simulator_config(peel_off_fault=True)
    fault_tel = hw.step_if_simulated(7.0, 0.60, 10.2, 0.58, 0.14)
    assert fault_tel is not None
    assert fault_tel.contact_status == "PEEL_OFF"


# ---------------------------------------------------------------------------
# 10. Adaptive Therapy Counterfactual Optimizer & Closed-Loop Dosing
# ---------------------------------------------------------------------------
def test_adaptive_therapy_counterfactual_optimizer() -> None:
    """Verify optimal adaptive dosing outperforms Continuous MTD on TTP, resistance & dose."""
    from src.adaptive_optimizer import AdaptiveTherapyOptimizer

    opt = AdaptiveTherapyOptimizer()
    res = opt.optimize(
        anchor_day=4.0,
        current_volume_mm3=450.0,
        resistant_fraction=0.06,
        inferred_rho=0.18,
        horizon_days=30.0,
    )
    assert set(res.strategies.keys()) == {"mtd", "adaptive_custom", "adaptive_optimal", "combo_checkpoint"}
    mtd = res.strategies["mtd"]
    best = res.strategies["adaptive_optimal"]
    combo = res.strategies["combo_checkpoint"]

    assert best.ttp_days > mtd.ttp_days, f"Expected Adaptive TTP ({best.ttp_days}) > MTD ({mtd.ttp_days})"
    assert best.ttp_gain_vs_mtd_days > 0.0
    assert best.final_resistant_pct < mtd.final_resistant_pct
    assert best.dose_saved_pct >= 20.0
    assert combo.final_resistant_pct < best.final_resistant_pct

    # Test closed-loop ON/OFF holiday switching
    opt.engage_auto_adaptive(anchor_volume_mm3=500.0, pause_threshold=0.55, resume_threshold=0.95, dose_intensity=1.0)
    assert opt.step_live_controller(480.0) == pytest.approx(1.0)
    assert opt.step_live_controller(260.0) == pytest.approx(0.0)  # enters holiday
    assert opt.auto_cycles_completed == 1
    assert opt.step_live_controller(400.0) == pytest.approx(0.0)  # stays in holiday
    assert opt.step_live_controller(485.0) == pytest.approx(1.0)  # resumes dosing


# ---------------------------------------------------------------------------
# 11. FastAPI Hardware Ingestion & Adaptive Counterfactual Endpoints
# ---------------------------------------------------------------------------
def test_fastapi_hardware_ingest_and_counterfactual_endpoints() -> None:
    """Verify /api/ingest/hardware, /api/hardware/simulator, /ws/hardware, and /api/counterfactual."""
    import base64
    from src.hardware_ingest import BLESerialPatchSimulator, pack_ble_packet

    with TestClient(app) as client:
        # 1. Valid binary BLE packet via POST /api/ingest/hardware
        sim_hw = BLESerialPatchSimulator()
        pkt = sim_hw.generate_packet(2.0, 0.65, 11.0, 0.55, 0.12)
        wire = pack_ble_packet(pkt)
        resp_ok = client.post(
            "/api/ingest/hardware",
            json={
                "device_id": "TEST-AD5940",
                "transport": "BLE_GATT",
                "packet_b64": base64.b64encode(wire).decode("ascii"),
            },
        )
        assert resp_ok.status_code == 200
        hw_data = resp_ok.json()["hardware"]
        assert hw_data["source_mode"] == "EXTERNAL_HARDWARE"
        assert hw_data["device_id"] == "TEST-AD5940"

        # 2. Corrupted CRC packet rejected with HTTP 400
        bad = bytearray(wire)
        bad[-1] ^= 0xAA
        resp_bad = client.post(
            "/api/ingest/hardware",
            json={"packet_b64": base64.b64encode(bytes(bad)).decode("ascii")},
        )
        assert resp_bad.status_code == 400

        # 3. Binary WebSocket /ws/hardware ingress
        with client.websocket_connect("/ws/hardware") as ws_hw:
            ws_hw.send_bytes(wire)
            ack = ws_hw.receive_json()
            assert ack["status"] == "ok"
            assert ack["hardware"]["packet_count"] >= 1

        # 4. Hardware simulator controls
        resp_sim = client.post(
            "/api/hardware/simulator",
            json={"enabled": True, "motion_burst": True, "inject_test_packet": True},
        )
        assert resp_sim.status_code == 200

        # 5. Counterfactual optimization & live adaptive loop engage/disengage
        resp_cf = client.post(
            "/api/counterfactual",
            json={"pause_threshold": 0.55, "resume_threshold": 0.95, "dose_intensity": 1.0, "apply_mode": "optimal"},
        )
        assert resp_cf.status_code == 200
        cf_js = resp_cf.json()["counterfactual"]
        assert "mtd" in cf_js["strategies"]
        assert "adaptive_optimal" in cf_js["strategies"]
        assert cf_js["controller"]["enabled"] is True

        resp_off = client.post("/api/counterfactual", json={"apply_mode": "off"})
        assert resp_off.status_code == 200
        assert resp_off.json()["counterfactual"]["controller"]["enabled"] is False
        client.post("/api/perturb", json={"action": "reset", "intensity": 1.0})


# ---------------------------------------------------------------------------
# 12. Streamlit Community Cloud App Smoke Verification
# ---------------------------------------------------------------------------
def test_streamlit_session_twin_smoke() -> None:
    """Verify streamlit_app.SessionDigitalTwin initializes, advances, optimizes, and injects BLE frames."""
    from src.hardware_ingest import BLE_PACKET_SIZE
    from streamlit_app import SessionDigitalTwin

    twin = SessionDigitalTwin()
    assert twin.latest_metrics.total_agents >= 25_000
    twin.advance(3)
    assert twin.latest_metrics.total_agents >= 25_000
    assert twin.latest_cf.recommended_key in ("mtd", "adaptive_custom", "adaptive_optimal", "combo_checkpoint")
    hw = twin.inject_binary_ble_test()
    assert hw["source_mode"] == "EXTERNAL_HARDWARE"
    assert len(twin.last_wire_hex) == 2 * BLE_PACKET_SIZE  # 80 bytes = 160 hex chars


# ---------------------------------------------------------------------------
# 13. Launch Portal: 3-Level Pre-Booking (Individual 1-Pc Lock) & Nitor-S Ward API
# ---------------------------------------------------------------------------
def test_launch_portal_three_level_prebook_and_nitors_registration() -> None:
    """Verify /launch/ serves HTML, Individual locks to 1 piece + addons, and Nitor-S registers cleanly."""
    from src.app import LEADS_FILE

    existed_before = LEADS_FILE.exists()
    prior_content = LEADS_FILE.read_text(encoding="utf-8") if existed_before else None

    try:
        with TestClient(app) as client:
            r_page = client.get("/launch/")
            assert r_page.status_code == 200
            assert "Nitor Solo + Add-Ons" in r_page.text

            # Individual level strictly enforces 1 piece even if units > 1 is passed
            r_ind = client.post(
                "/api/prebook",
                json={
                    "name": "Dr. Solo Clinician",
                    "organization": "Lahore Breast Clinic",
                    "city": "Lahore, Punjab",
                    "email": "solo@clinic.pk",
                    "phone": "+92 300 1112223",
                    "booking_level": "individual",
                    "tier": "Nitor Solo (Individual — 1 Piece)",
                    "units": 4,
                    "addons": ["Optical NIRS StO2 Sensor Module", "+25 Sterile Patch Cartridges"],
                    "estimated_total_pkr": 257750,
                    "refundable_token_pkr": 30930,
                },
            )
            assert r_ind.status_code == 200
            rec = r_ind.json()["record"]
            assert rec["units"] == 1
            assert rec["booking_level"] == "individual"
            assert len(rec["addons"]) == 2
            assert r_ind.json()["reference_id"].startswith("NTR-2026-")

            # Hospital Nitor-S clinical ward registration
            r_hosp = client.post(
                "/api/register-nitors",
                json={
                    "hospital_name": "INMOL Oncology",
                    "ward_name": "Ward A",
                    "hospital_category": "PAEC Nuclear Oncology Center",
                    "city": "Lahore, Punjab",
                    "representative_name": "Prof. Test",
                    "email": "hod@inmol.org.pk",
                    "phone": "+92 300 9998887",
                    "ward_beds": 60,
                },
            )
            assert r_hosp.status_code == 200
            assert r_hosp.json()["reference_id"].startswith("NTRS-PK-")
    finally:
        if existed_before and prior_content is not None:
            LEADS_FILE.write_text(prior_content, encoding="utf-8")
        elif LEADS_FILE.exists():
            LEADS_FILE.unlink()


