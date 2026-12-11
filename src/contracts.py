"""Shared biophysical constants, data structures, and interfaces across modules."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional
import numpy as np

# Spatial domain constants
DOMAIN_SIZE_MM: float = 20.0
GRID_SIZE: int = 128
DX_MM: float = DOMAIN_SIZE_MM / GRID_SIZE  # 0.15625 mm
SENSOR_CHANNELS: int = 64

# Agent type IDs (stored as uint8 in Structure-of-Arrays)
AGENT_PROLIFERATIVE: int = 0
AGENT_HYPOXIC: int = 1
AGENT_NECROTIC: int = 2
AGENT_TCELL: int = 3
AGENT_STROMAL: int = 4

AGENT_TYPE_NAMES: Dict[int, str] = {
    AGENT_PROLIFERATIVE: "proliferative",
    AGENT_HYPOXIC: "hypoxic",
    AGENT_NECROTIC: "necrotic",
    AGENT_TCELL: "tcell",
    AGENT_STROMAL: "stromal",
}

# Reference biophysical carrying capacity (mm^3) for Gompertzian volume model
CARRYING_CAPACITY_MM3: float = 4200.0


@dataclass
class SimulationMetrics:
    """Ground-truth biophysical summary extracted from the ABM + PDE step."""

    step: int
    sim_time_days: float
    step_ms: float
    total_agents: int
    counts: Dict[str, int]
    tumor_cell_count: int
    resistant_fraction: float
    mean_resistance: float
    tumor_radius_mm: float
    tumor_area_mm2: float
    tumor_volume_mm3: float
    invasion_front_mm: float
    mean_oxygen_tumor: float
    mean_ecm_kpa: float
    peak_ecm_kpa: float
    mean_drug: float
    true_rho: float
    true_D: float
    active_perturbations: Dict[str, float]


@dataclass
class PatchReading:
    """Single acquisition frame from the synthetic wearable patch sensor."""

    sim_time_days: float
    wall_time_s: float
    filter_enabled: bool
    # 64-channel spatial arrays along x in [0, DOMAIN_SIZE_MM]
    x_positions_mm: np.ndarray
    baseline_stiffness_profile_kpa: np.ndarray
    raw_stiffness_profile_kpa: np.ndarray
    live_stiffness_profile_kpa: np.ndarray
    diff_stiffness_profile_kpa: np.ndarray
    baseline_impedance_ohm: np.ndarray
    live_impedance_ohm: np.ndarray
    # Scalar raw vs filtered measurements
    raw_volume_mm3: float
    filtered_volume_mm3: float
    raw_radius_mm: float
    filtered_radius_mm: float
    raw_mean_stiffness_kpa: float
    filtered_mean_stiffness_kpa: float
    raw_phase_angle_deg: float
    filtered_phase_angle_deg: float
    respiratory_artifact: float
    hydration_drift: float
    # Four required differential biomarkers (Live vs 24h dynamic baseline)
    dv_dt_mm3_day: float
    delta_e_kpa: float
    delta_phi_deg: float
    invasion_front_velocity_mm_day: float
    baseline_age_hours: float


@dataclass
class ResistanceAlert:
    """Automated treatment resistance / model divergence alert payload."""

    active: bool = False
    severity: str = "NOMINAL"  # NOMINAL | WATCH | CRITICAL
    divergence_sigma: float = 0.0
    expected_volume_mm3: Optional[float] = None
    observed_volume_mm3: Optional[float] = None
    detected_at_day: Optional[float] = None
    message: str = "Tumor response within predicted biophysical envelope."


@dataclass
class PredictionState:
    """Real-time inferred biophysical parameters and rolling 14-day forecast."""

    sim_time_days: float
    inferred_rho: float
    inferred_D: float
    rho_std: float
    D_std: float
    fitted_volume_mm3: float
    fitted_radius_mm: float
    fit_rmse_mm3: float
    forecast_days: List[float] = field(default_factory=list)
    forecast_volume_mm3: List[float] = field(default_factory=list)
    forecast_lower_95: List[float] = field(default_factory=list)
    forecast_upper_95: List[float] = field(default_factory=list)
    forecast_radius_mm: List[float] = field(default_factory=list)
    expected_therapy_volume_mm3: Optional[float] = None
    alert: ResistanceAlert = field(default_factory=ResistanceAlert)
