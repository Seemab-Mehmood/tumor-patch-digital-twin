"""Real-time FastAPI streaming server for the Live Wearable Tumor Patch Digital Twin.

Provides:
- Thread-safe ``DigitalTwinRuntime`` coordinating the vectorized ABM+PDE engine,
  64-channel synthetic epidermal patch sensor, and online EKF+NLS biophysical predictor.
- High-throughput compact binary WebSocket streaming (``WS /ws/telemetry``) driven by
  a single shared asynchronous broadcaster started via FastAPI ``lifespan``.
- REST control and export endpoints (``/api/health``, ``/api/perturb``, ``/api/config``,
  ``/api/export/csv``) and static serving of the offline WebGL2/Canvas dashboard.

Strictly compatible with Python 3.9+ (uses ``typing.Optional/Dict/List`` throughout).
"""

import asyncio
import base64
from collections import deque
from contextlib import asynccontextmanager
import csv
import io
import json
import math
from pathlib import Path
import struct
import threading
import time
from typing import Any, AsyncIterator, Deque, Dict, Iterator, List, Optional, Set

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

try:
    from .adaptive_optimizer import AdaptiveTherapyOptimizer, CounterfactualComparison
    from .contracts import PatchReading, PredictionState, SimulationMetrics
    from .hardware_ingest import HardwareIngestionEngine, HardwarePacket, pack_ble_packet
    from .patch_sensor import WearablePatchSensor
    from .predictor import BiophysicalPredictor
    from .sim_engine import TumorMicroenvironmentSim
except ImportError:
    from adaptive_optimizer import AdaptiveTherapyOptimizer, CounterfactualComparison  # type: ignore[no-redef]
    from contracts import PatchReading, PredictionState, SimulationMetrics  # type: ignore[no-redef]
    from hardware_ingest import HardwareIngestionEngine, HardwarePacket, pack_ble_packet  # type: ignore[no-redef]
    from patch_sensor import WearablePatchSensor  # type: ignore[no-redef]
    from predictor import BiophysicalPredictor  # type: ignore[no-redef]
    from sim_engine import TumorMicroenvironmentSim  # type: ignore[no-redef]


# Paths & constants
BASE_DIR: Path = Path(__file__).resolve().parent.parent
FRONTEND_DIR: Path = BASE_DIR / "frontend"
LAUNCH_DIR: Path = BASE_DIR / "launch"
PITCH_DIR: Path = BASE_DIR / "punjab_pitch"
LEADS_FILE: Path = LAUNCH_DIR / "submissions.jsonl"

FRAME_MAGIC: bytes = b"TWIN"
FIELD_DOWNSAMPLE_SIZE: int = 64
HISTORY_MAX_FRAMES: int = 1200
WS_HISTORY_MAX_POINTS: int = 54
WS_HISTORY_RECENT_EXACT: int = 24

VALID_PERTURBATIONS: Set[str] = {
    "targeted_therapy",
    "hypoxia_angiogenesis",
    "immune_checkpoint",
    "reset",
}
VALID_OVERLAY_MODES: Set[str] = {
    "oxygen",
    "ecm",
    "drug",
    "composite",
}

CSV_COLUMNS: List[str] = [
    "step",
    "sim_time_days",
    "total_agents",
    "proliferative",
    "hypoxic",
    "necrotic",
    "tcell",
    "stromal",
    "resistant_fraction",
    "true_volume_mm3",
    "raw_volume_mm3",
    "filtered_volume_mm3",
    "dv_dt_mm3_day",
    "delta_e_kpa",
    "delta_phi_deg",
    "invasion_front_velocity_mm_day",
    "inferred_rho",
    "inferred_D",
    "forecast_14d_mm3",
    "alert_severity",
    "step_ms",
]


def _finite(value: Any, fallback: float = 0.0) -> float:
    """Sanitize a numeric value to a finite Python float."""
    try:
        val = float(value)
    except (TypeError, ValueError):
        return fallback
    return val if math.isfinite(val) else fallback


def _round_finite(value: Any, ndigits: int = 3, fallback: float = 0.0) -> float:
    """Sanitize and round a float for compact JSON transmission."""
    return round(_finite(value, fallback), ndigits)


def _round_optional(value: Optional[float], ndigits: int = 2) -> Optional[float]:
    """Sanitize and round an optional float, preserving None."""
    if value is None:
        return None
    val = float(value)
    if not math.isfinite(val):
        return None
    return round(val, ndigits)


def _round_list(arr: Any, ndigits: int = 2) -> List[float]:
    """Convert an iterable/ndarray into a compact list of finite rounded floats."""
    return [round(_finite(v, 0.0), ndigits) for v in arr]


class PerturbRequest(BaseModel):
    """Payload for triggering a biophysical perturbation or resetting the twin."""

    action: str
    intensity: float = Field(default=1.0, ge=0.0, le=2.0)


class ConfigRequest(BaseModel):
    """Payload for updating live acquisition, simulation, filter, or display settings."""

    running: Optional[bool] = None
    patch_hz: Optional[float] = Field(default=None, ge=5.0, le=30.0)
    sim_speed: Optional[float] = Field(default=None, ge=0.5, le=4.0)
    filter_enabled: Optional[bool] = None
    noise_scale: Optional[float] = Field(default=None, ge=0.0, le=2.0)
    overlay_mode: Optional[str] = None


class HardwareIngestRequest(BaseModel):
    """Real hardware BLE/Serial ingestion frame (binary CRC-16 base64 or decoded JSON)."""

    device_id: str = "PATCH-AD5940-EXT"
    transport: str = "BLE_GATT"
    packet_b64: Optional[str] = None
    seq: Optional[int] = None
    timestamp_s: Optional[float] = None
    eis_r_ohm: Optional[List[float]] = None
    eis_x_ohm: Optional[List[float]] = None
    red_adc: Optional[float] = None
    ir_adc: Optional[float] = None
    imu_ax_g: Optional[float] = None
    imu_ay_g: Optional[float] = None
    imu_az_g: Optional[float] = None
    us_stiffness_kpa: Optional[float] = None
    battery_mv: int = 3980
    contact_ok: bool = True
    motion_burst: bool = False


class HardwareSimConfigRequest(BaseModel):
    """Controls for the built-in BLE/Serial AD5940 + StO2 + IMU patch simulator."""

    enabled: Optional[bool] = None
    motion_canceller_enabled: Optional[bool] = None
    motion_burst: Optional[bool] = None
    peel_off_fault: Optional[bool] = None
    noise_scale: Optional[float] = Field(default=None, ge=0.0, le=2.5)
    inject_test_packet: bool = False


class CounterfactualRequest(BaseModel):
    """Clinician parameters for the real-time Adaptive Therapy Counterfactual Optimizer."""

    pause_threshold: Optional[float] = Field(default=None, ge=0.25, le=0.88)
    resume_threshold: Optional[float] = Field(default=None, ge=0.50, le=1.12)
    dose_intensity: Optional[float] = Field(default=None, ge=0.35, le=1.50)
    horizon_days: Optional[float] = Field(default=None, ge=14.0, le=60.0)
    apply_mode: Optional[str] = None  # "optimal" | "custom" | "combo" | "off"


class PrebookRequest(BaseModel):
    """Pre-booking reservation for Nitor wearable tumor patch scanner (Individual, Hospital, Enterprise)."""

    name: str
    organization: str
    city: str
    email: str
    phone: str
    booking_level: str = "individual"  # individual | hospital | enterprise
    tier: str = "Nitor Solo (Individual — 1 Piece)"
    payment_model: str = "prebook"  # prebook | zero_capex
    units: int = Field(default=1, ge=1, le=500)
    addons: List[str] = Field(default_factory=list)
    estimated_total_pkr: Optional[int] = None
    refundable_token_pkr: Optional[int] = None
    notes: Optional[str] = ""


class NitorSWardRegistrationRequest(BaseModel):
    """Hospital / Oncology Ward Representative registration for Nitor-S clinical testing."""

    hospital_name: str
    ward_name: str
    hospital_category: str
    city: str
    representative_name: str
    email: str
    phone: str
    ward_beds: int = Field(default=20, ge=1, le=2000)
    irb_status: str = "Institutional IRB Available"
    tumor_focus: str = "Breast Cancer (Neoadjuvant Chemo)"


class TelemetryHub:
    """Non-blocking fan-out hub for binary WebSocket telemetry clients.

    Each client gets a bounded queue (maxsize=2) with drop-oldest semantics so a
    slow or disconnected browser tab never stalls the simulation broadcaster.
    """

    def __init__(self) -> None:
        self._clients: Set[asyncio.Queue] = set()

    def register(self) -> asyncio.Queue:
        queue: asyncio.Queue = asyncio.Queue(maxsize=2)
        self._clients.add(queue)
        return queue

    def unregister(self, queue: asyncio.Queue) -> None:
        self._clients.discard(queue)

    @property
    def client_count(self) -> int:
        return len(self._clients)

    def broadcast(self, frame: bytes) -> None:
        for queue in list(self._clients):
            if queue.full():
                try:
                    queue.get_nowait()
                except asyncio.QueueEmpty:
                    pass
            try:
                queue.put_nowait(frame)
            except asyncio.QueueFull:
                pass


class DigitalTwinRuntime:
    """Thread-safe coordinator for the tumor ABM+PDE sim, wearable patch, and predictor."""

    def __init__(self) -> None:
        self._lock: threading.RLock = threading.RLock()

        # Core biophysical engines
        self.sim: TumorMicroenvironmentSim = TumorMicroenvironmentSim()
        self.sensor: WearablePatchSensor = WearablePatchSensor()
        self.predictor: BiophysicalPredictor = BiophysicalPredictor()
        self.hardware: HardwareIngestionEngine = HardwareIngestionEngine()
        self.optimizer: AdaptiveTherapyOptimizer = AdaptiveTherapyOptimizer()
        self.latest_counterfactual: Optional[CounterfactualComparison] = None
        self._cf_tick_counter: int = 0

        # Runtime & acquisition configuration
        self.running: bool = True
        self.target_fps: float = 25.0
        self.patch_hz: float = 20.0
        self.sim_speed: float = 1.0
        self.filter_enabled: bool = True
        self.noise_scale: float = 1.0
        self.overlay_mode: str = "oxygen"

        # Telemetry history (up to 1200 frames for Panel C + CSV export)
        self.history: Deque[Dict[str, Any]] = deque(maxlen=HISTORY_MAX_FRAMES)

        # Wall-clock pacing and FPS tracking
        self._t0_wall: float = time.perf_counter()
        self._last_tick_wall: float = self._t0_wall
        self.fps: float = self.patch_hz

        # Cached latest state
        self.latest_metrics: SimulationMetrics = self.sim.get_current_metrics()
        self.latest_reading: Optional[PatchReading] = None
        self.latest_prediction: Optional[PredictionState] = None
        self.latest_frame: bytes = b""

        # Synchronize initial sensor config and capture frame 0 immediately
        self.sensor.set_config(
            filter_enabled=self.filter_enabled,
            noise_scale=self.noise_scale,
        )
        self._capture_initial_state()

    def _compute_dt_days(self) -> float:
        """Map ``sim_speed`` in [0.5, 4.0] smoothly onto ``dt_days`` in [0.025, 0.15]."""
        speed = max(0.5, min(4.0, float(self.sim_speed)))
        if speed <= 1.0:
            dt = 0.05 * speed
        else:
            dt = 0.05 + ((speed - 1.0) / 3.0) * 0.10
        return max(0.025, min(0.15, dt))

    def _scan_sensor(self, metrics: SimulationMetrics, wall_time_s: float) -> PatchReading:
        """Acquire a synthetic wearable patch frame from current simulation fields."""
        return self.sensor.scan(
            ecm_grid=self.sim.ecm,
            tumor_density=self.sim.get_tumor_density_grid(),
            prolif_density=self.sim.get_proliferative_density_grid(),
            necrotic_density=self.sim.get_necrotic_density_grid(),
            oxygen_grid=self.sim.oxygen,
            sim_time_days=metrics.sim_time_days,
            wall_time_s=wall_time_s,
            true_volume_mm3=metrics.tumor_volume_mm3,
            true_radius_mm=metrics.tumor_radius_mm,
            true_invasion_front_mm=metrics.invasion_front_mm,
        )

    def _record_history_entry(
        self,
        metrics: SimulationMetrics,
        reading: PatchReading,
        prediction: PredictionState,
    ) -> None:
        """Append one complete telemetry row to the rolling 1200-frame history deque."""
        counts = metrics.counts
        forecast_14d = (
            _finite(prediction.forecast_volume_mm3[-1], prediction.fitted_volume_mm3)
            if prediction.forecast_volume_mm3
            else _finite(prediction.fitted_volume_mm3, 0.0)
        )
        entry: Dict[str, Any] = {
            "step": int(metrics.step),
            "sim_time_days": _finite(metrics.sim_time_days, 0.0),
            "total_agents": int(metrics.total_agents),
            "proliferative": int(counts.get("proliferative", 0)),
            "hypoxic": int(counts.get("hypoxic", 0)),
            "necrotic": int(counts.get("necrotic", 0)),
            "tcell": int(counts.get("tcell", 0)),
            "stromal": int(counts.get("stromal", 0)),
            "resistant_fraction": _finite(metrics.resistant_fraction, 0.0),
            "true_volume_mm3": _finite(metrics.tumor_volume_mm3, 0.0),
            "raw_volume_mm3": _finite(reading.raw_volume_mm3, 0.0),
            "filtered_volume_mm3": _finite(reading.filtered_volume_mm3, 0.0),
            "fitted_volume_mm3": _finite(prediction.fitted_volume_mm3, 0.0),
            "expected_therapy_volume_mm3": _round_optional(
                prediction.expected_therapy_volume_mm3, 3
            ),
            "raw_phase_angle_deg": _finite(reading.raw_phase_angle_deg, 0.0),
            "filtered_phase_angle_deg": _finite(reading.filtered_phase_angle_deg, 0.0),
            "dv_dt_mm3_day": _finite(reading.dv_dt_mm3_day, 0.0),
            "delta_e_kpa": _finite(reading.delta_e_kpa, 0.0),
            "delta_phi_deg": _finite(reading.delta_phi_deg, 0.0),
            "invasion_front_velocity_mm_day": _finite(
                reading.invasion_front_velocity_mm_day, 0.0
            ),
            "inferred_rho": _finite(prediction.inferred_rho, 0.0),
            "inferred_D": _finite(prediction.inferred_D, 0.0),
            "forecast_14d_mm3": forecast_14d,
            "alert_severity": str(prediction.alert.severity),
            "step_ms": _finite(metrics.step_ms, 0.0),
        }
        self.history.append(entry)

    def _capture_initial_state(self) -> None:
        """Seed t = 0 sensor reading, predictor state, history, and initial binary frame."""
        with self._lock:
            self._t0_wall = time.perf_counter()
            self._last_tick_wall = self._t0_wall
            metrics = self.sim.get_current_metrics()
            reading = self._scan_sensor(metrics, wall_time_s=0.0)
            prediction = self.predictor.update(
                reading, active_perturbations=metrics.active_perturbations
            )
            self.latest_metrics = metrics
            self.latest_reading = reading
            self.latest_prediction = prediction
            self._step_hardware_locked(metrics, wall_time_s=0.0)
            self._refresh_counterfactual_locked()
            self._record_history_entry(metrics, reading, prediction)
            self.latest_frame = self._pack_binary_frame_locked()

    def _step_hardware_locked(self, metrics: SimulationMetrics, wall_time_s: float) -> None:
        """Advance built-in AD5940+StO2+IMU BLE/Serial simulator when no external patch streams."""
        counts = metrics.counts
        total_tumor = max(
            1,
            int(counts.get("proliferative", 0))
            + int(counts.get("hypoxic", 0))
            + int(counts.get("necrotic", 0)),
        )
        prolif_frac = float(counts.get("proliferative", 0)) / float(total_tumor)
        nec_frac = float(counts.get("necrotic", 0)) / float(total_tumor)
        self.hardware.step_if_simulated(
            wall_time_s=wall_time_s,
            mean_oxygen=float(metrics.mean_oxygen_tumor),
            mean_ecm_kpa=float(metrics.mean_ecm_kpa),
            prolif_fraction=prolif_frac,
            necrotic_fraction=nec_frac,
        )

    def _refresh_counterfactual_locked(self) -> None:
        """Re-evaluate Adaptive Therapy counterfactual strategies from current twin state."""
        m = self.latest_metrics
        p = self.latest_prediction
        rho = float(p.inferred_rho) if p is not None else float(m.true_rho)
        vol = float(self.latest_reading.filtered_volume_mm3) if self.latest_reading is not None else float(m.tumor_volume_mm3)
        self.latest_counterfactual = self.optimizer.optimize(
            anchor_day=float(m.sim_time_days),
            current_volume_mm3=max(40.0, vol),
            resistant_fraction=float(m.resistant_fraction),
            inferred_rho=rho,
        )

    def _build_counterfactual_payload_locked(self) -> Dict[str, Any]:
        if self.latest_counterfactual is None:
            self._refresh_counterfactual_locked()
        assert self.latest_counterfactual is not None
        out = self.latest_counterfactual.to_dict()
        out["controller"] = self.optimizer.controller_status()
        return out

    def _build_compact_history_locked(self) -> Dict[str, List[Any]]:
        """Serialize rolling telemetry history, downsampling older points to keep JSON <6 KB."""
        items = list(self.history)
        n = len(items)
        if n > WS_HISTORY_MAX_POINTS:
            # Preserve exact 1:1 resolution on the newest frames for smooth phase-angle strips,
            # while evenly sampling the earlier clinical arc from t = 0 onward.
            n_recent = min(WS_HISTORY_RECENT_EXACT, n)
            n_older_budget = WS_HISTORY_MAX_POINTS - n_recent
            older = items[: n - n_recent]
            recent = items[n - n_recent :]
            if n_older_budget <= 1 or len(older) <= n_older_budget:
                selected = older + recent
            else:
                last_old_idx = len(older) - 1
                indices = [
                    int(round(i * last_old_idx / float(n_older_budget - 1)))
                    for i in range(n_older_budget)
                ]
                # Deduplicate while maintaining strictly increasing order
                dedup: List[int] = []
                prev = -1
                for idx in indices:
                    if idx != prev:
                        dedup.append(idx)
                        prev = idx
                selected = [older[idx] for idx in dedup] + recent
        else:
            selected = items

        return {
            "t": [_round_finite(row["sim_time_days"], 2) for row in selected],
            "raw_vol": [_round_finite(row["raw_volume_mm3"], 1) for row in selected],
            "filt_vol": [_round_finite(row["filtered_volume_mm3"], 1) for row in selected],
            "fit_vol": [_round_finite(row["fitted_volume_mm3"], 1) for row in selected],
            "exp_tx_vol": [
                _round_optional(row["expected_therapy_volume_mm3"], 1) for row in selected
            ],
            "raw_phi": [_round_finite(row["raw_phase_angle_deg"], 1) for row in selected],
            "filt_phi": [
                _round_finite(row["filtered_phase_angle_deg"], 1) for row in selected
            ],
        }

    def _build_json_payload_locked(self) -> Dict[str, Any]:
        """Construct the UTF-8 JSON metadata object embedded in each binary WS frame."""
        m = self.latest_metrics
        r = self.latest_reading
        p = self.latest_prediction
        if r is None or p is None:
            raise RuntimeError("DigitalTwinRuntime is not initialized.")

        alert = p.alert
        return {
            "metrics": {
                "step": int(m.step),
                "sim_time_days": _round_finite(m.sim_time_days, 3),
                "step_ms": _round_finite(m.step_ms, 2),
                "fps": _round_finite(self.fps, 1),
                "total_agents": int(m.total_agents),
                "counts": {str(k): int(v) for k, v in m.counts.items()},
                "resistant_fraction": _round_finite(m.resistant_fraction, 4),
                "tumor_volume_mm3": _round_finite(m.tumor_volume_mm3, 2),
                "mean_ecm_kpa": _round_finite(m.mean_ecm_kpa, 2),
                "mean_oxygen_tumor": _round_finite(m.mean_oxygen_tumor, 3),
                "active_perturbations": {
                    str(k): _round_finite(v, 2) for k, v in m.active_perturbations.items()
                },
                "true_rho": _round_finite(m.true_rho, 4),
                "true_D": _round_finite(m.true_D, 4),
            },
            "patch": {
                "x_mm": _round_list(r.x_positions_mm, 1),
                "baseline_stiffness": _round_list(r.baseline_stiffness_profile_kpa, 1),
                "raw_stiffness": _round_list(r.raw_stiffness_profile_kpa, 1),
                "live_stiffness": _round_list(r.live_stiffness_profile_kpa, 1),
                "diff_stiffness": _round_list(r.diff_stiffness_profile_kpa, 1),
                "baseline_impedance": [int(round(_finite(v, 0.0))) for v in r.baseline_impedance_ohm],
                "live_impedance": [int(round(_finite(v, 0.0))) for v in r.live_impedance_ohm],
                "dv_dt": _round_finite(r.dv_dt_mm3_day, 2),
                "delta_e_kpa": _round_finite(r.delta_e_kpa, 2),
                "delta_phi_deg": _round_finite(r.delta_phi_deg, 3),
                "front_velocity": _round_finite(r.invasion_front_velocity_mm_day, 3),
                "raw_phase_angle": _round_finite(r.raw_phase_angle_deg, 3),
                "filtered_phase_angle": _round_finite(r.filtered_phase_angle_deg, 3),
                "raw_volume": _round_finite(r.raw_volume_mm3, 2),
                "filtered_volume": _round_finite(r.filtered_volume_mm3, 2),
                "respiratory_artifact": _round_finite(r.respiratory_artifact, 3),
                "baseline_age_hours": _round_finite(r.baseline_age_hours, 2),
                "filter_enabled": bool(r.filter_enabled),
            },
            "prediction": {
                "inferred_rho": _round_finite(p.inferred_rho, 4),
                "inferred_D": _round_finite(p.inferred_D, 4),
                "rho_std": _round_finite(p.rho_std, 4),
                "D_std": _round_finite(p.D_std, 4),
                "fitted_volume": _round_finite(p.fitted_volume_mm3, 2),
                "fit_rmse": _round_finite(p.fit_rmse_mm3, 2),
                "forecast_days": _round_list(p.forecast_days, 1),
                "forecast_volume": _round_list(p.forecast_volume_mm3, 1),
                "forecast_lower_95": _round_list(p.forecast_lower_95, 1),
                "forecast_upper_95": _round_list(p.forecast_upper_95, 1),
                "expected_therapy_volume": _round_optional(
                    p.expected_therapy_volume_mm3, 2
                ),
                "alert": {
                    "active": bool(alert.active),
                    "severity": str(alert.severity),
                    "divergence_sigma": _round_finite(alert.divergence_sigma, 2),
                    "expected_volume_mm3": _round_optional(alert.expected_volume_mm3, 1),
                    "observed_volume_mm3": _round_optional(alert.observed_volume_mm3, 1),
                    "detected_at_day": _round_optional(alert.detected_at_day, 2),
                    "message": str(alert.message),
                },
            },
            "history": self._build_compact_history_locked(),
            "hardware": self.hardware.to_dict(),
            "counterfactual": self._build_counterfactual_payload_locked(),
            "config": self.get_config_locked(),
        }

    def _pack_binary_frame_locked(self) -> bytes:
        """Pack the current frame using the compact little-endian ``TWIN`` wire format.

        Layout:
            - Header (16 bytes): ``struct.pack('<4sIII', b'TWIN', n_agents, 64, json_len)``
            - Payload 1: ``n_agents * 6`` bytes from ``sim.pack_agents_binary()``
            - Payload 2: ``3 * 64 * 64 = 12288`` bytes (``oxygen`` + ``ecm`` + ``drug``)
            - Payload 3: ``json_len`` UTF-8 bytes
        """
        agents_bytes = self.sim.pack_agents_binary()
        n_agents = len(agents_bytes) // 6

        fields = self.sim.pack_fields_uint8(downsample=FIELD_DOWNSAMPLE_SIZE)
        field_bytes = fields["oxygen"] + fields["ecm"] + fields["drug"]

        payload = self._build_json_payload_locked()
        json_bytes = json.dumps(
            payload, separators=(",", ":"), allow_nan=False
        ).encode("utf-8")

        header = struct.pack(
            "<4sIII",
            FRAME_MAGIC,
            n_agents,
            FIELD_DOWNSAMPLE_SIZE,
            len(json_bytes),
        )
        return b"".join((header, agents_bytes, field_bytes, json_bytes))

    def tick(self) -> bytes:
        """Advance one simulation/acquisition cycle (or sensor-only refresh when paused)."""
        with self._lock:
            now_wall = time.perf_counter()
            dt_wall = max(now_wall - self._last_tick_wall, 1e-4)
            self._last_tick_wall = now_wall
            inst_fps = min(120.0, 1.0 / dt_wall)
            self.fps = 0.82 * self.fps + 0.18 * inst_fps

            wall_time_s = now_wall - self._t0_wall

            if self.running:
                # Closed-loop adaptive dosing controller modulates targeted therapy ON/OFF
                if self.optimizer.auto_adaptive_enabled:
                    cur_v = (
                        float(self.latest_reading.filtered_volume_mm3)
                        if self.latest_reading is not None
                        else float(self.latest_metrics.tumor_volume_mm3)
                    )
                    target_dose = self.optimizer.step_live_controller(cur_v)
                    if target_dose is not None:
                        self.sim.trigger_perturbation("targeted_therapy", intensity=target_dose)

                dt_days = self._compute_dt_days()
                metrics = self.sim.step(dt_days=dt_days)
                reading = self._scan_sensor(metrics, wall_time_s=wall_time_s)
                prediction = self.predictor.update(
                    reading, active_perturbations=metrics.active_perturbations
                )
                self.latest_metrics = metrics
                self.latest_reading = reading
                self.latest_prediction = prediction
                self._step_hardware_locked(metrics, wall_time_s=wall_time_s)
                self._cf_tick_counter += 1
                if self._cf_tick_counter >= 15:
                    self._cf_tick_counter = 0
                    self._refresh_counterfactual_locked()
                self._record_history_entry(metrics, reading, prediction)
            else:
                # Biological clock paused: keep live epidermal sensor acquisition alive so
                # filter toggles, noise changes, and respiratory waveforms respond immediately.
                metrics = self.sim.get_current_metrics()
                reading = self._scan_sensor(metrics, wall_time_s=wall_time_s)
                self.latest_metrics = metrics
                self.latest_reading = reading
                self._step_hardware_locked(metrics, wall_time_s=wall_time_s)

            frame = self._pack_binary_frame_locked()
            self.latest_frame = frame
            return frame

    def get_latest_frame(self) -> bytes:
        """Return the most recently packed binary telemetry frame."""
        with self._lock:
            return self.latest_frame

    def get_config_locked(self) -> Dict[str, Any]:
        return {
            "running": bool(self.running),
            "patch_hz": _round_finite(self.patch_hz, 1),
            "sim_speed": _round_finite(self.sim_speed, 2),
            "filter_enabled": bool(self.filter_enabled),
            "noise_scale": _round_finite(self.noise_scale, 2),
            "overlay_mode": str(self.overlay_mode),
        }

    def get_config(self) -> Dict[str, Any]:
        with self._lock:
            return self.get_config_locked()

    def update_config(self, req: ConfigRequest) -> Dict[str, Any]:
        """Apply partial runtime/sensor configuration updates atomically."""
        if req.overlay_mode is not None:
            mode = req.overlay_mode.strip().lower()
            if mode not in VALID_OVERLAY_MODES:
                raise ValueError(
                    f"Invalid overlay_mode '{req.overlay_mode}'. "
                    f"Expected one of {sorted(VALID_OVERLAY_MODES)}."
                )
        else:
            mode = None

        with self._lock:
            if req.running is not None:
                self.running = bool(req.running)
            if req.patch_hz is not None:
                self.patch_hz = max(5.0, min(30.0, float(req.patch_hz)))
                self.target_fps = self.patch_hz
            if req.sim_speed is not None:
                self.sim_speed = max(0.5, min(4.0, float(req.sim_speed)))
            if req.filter_enabled is not None:
                self.filter_enabled = bool(req.filter_enabled)
            if req.noise_scale is not None:
                self.noise_scale = max(0.0, min(2.0, float(req.noise_scale)))
            if mode is not None:
                self.overlay_mode = mode

            self.sensor.set_config(
                filter_enabled=self.filter_enabled,
                noise_scale=self.noise_scale,
            )

            # Refresh sensor snapshot and cached binary frame so changes reflect immediately
            wall_time_s = time.perf_counter() - self._t0_wall
            metrics = self.sim.get_current_metrics()
            self.latest_metrics = metrics
            self.latest_reading = self._scan_sensor(metrics, wall_time_s=wall_time_s)
            self.latest_frame = self._pack_binary_frame_locked()
            return self.get_config_locked()

    def apply_perturbation(self, action: str, intensity: float = 1.0) -> Dict[str, Any]:
        """Trigger/update a biophysical perturbation or perform a full system reset."""
        key = action.strip().lower()
        if key not in VALID_PERTURBATIONS:
            raise ValueError(
                f"Invalid action '{action}'. Expected one of {sorted(VALID_PERTURBATIONS)}."
            )

        with self._lock:
            if key == "reset":
                self.sim.reset()
                self.sensor.reset()
                self.sensor.set_config(
                    filter_enabled=self.filter_enabled,
                    noise_scale=self.noise_scale,
                )
                self.predictor.reset()
                self.hardware.reset()
                self.optimizer.reset()
                self._cf_tick_counter = 0
                self.history.clear()
                self._capture_initial_state()
            else:
                if key == "targeted_therapy":
                    # Manual targeted therapy toggle overrides auto-adaptive loop
                    self.optimizer.auto_adaptive_enabled = False
                self.sim.trigger_perturbation(key, intensity=float(intensity))
                # Update cached metrics & frame immediately with new active_perturbations
                metrics = self.sim.get_current_metrics()
                metrics.active_perturbations = dict(self.sim.active_perturbations)
                self.latest_metrics = metrics
                self._refresh_counterfactual_locked()
                self.latest_frame = self._pack_binary_frame_locked()

            return self.get_health_summary_locked()

    def ingest_hardware(self, req: HardwareIngestRequest) -> Dict[str, Any]:
        """Ingest a real external BLE/Serial hardware packet (binary CRC-16 or JSON)."""
        with self._lock:
            if req.packet_b64 is not None:
                try:
                    raw = base64.b64decode(req.packet_b64, validate=True)
                except Exception as exc:
                    raise ValueError(f"Invalid base64 packet_b64 payload: {exc}")
                self.hardware.ingest_binary(
                    raw,
                    device_id=req.device_id,
                    transport=req.transport,
                    external=True,
                )
            else:
                eis_r = req.eis_r_ohm if req.eis_r_ohm and len(req.eis_r_ohm) >= 5 else [520.0, 485.0, 440.0, 405.0, 375.0]
                eis_x = req.eis_x_ohm if req.eis_x_ohm and len(req.eis_x_ohm) >= 5 else [-24.0, -38.0, -49.0, -44.0, -31.0]
                pkt = HardwarePacket(
                    seq=int(req.seq if req.seq is not None else self.hardware.packet_count + 1),
                    timestamp_s=float(req.timestamp_s if req.timestamp_s is not None else (time.perf_counter() - self._t0_wall)),
                    device_id=req.device_id,
                    transport=req.transport,
                    eis_r_ohm=[float(v) for v in eis_r[:5]],
                    eis_x_ohm=[float(v) for v in eis_x[:5]],
                    red_adc=float(req.red_adc if req.red_adc is not None else 18500.0),
                    ir_adc=float(req.ir_adc if req.ir_adc is not None else 24200.0),
                    imu_ax_g=float(req.imu_ax_g if req.imu_ax_g is not None else 0.0),
                    imu_ay_g=float(req.imu_ay_g if req.imu_ay_g is not None else 0.0),
                    imu_az_g=float(req.imu_az_g if req.imu_az_g is not None else 1.0),
                    us_stiffness_kpa=float(req.us_stiffness_kpa if req.us_stiffness_kpa is not None else 8.5),
                    battery_mv=int(req.battery_mv),
                    contact_ok=bool(req.contact_ok),
                    motion_burst=bool(req.motion_burst),
                    simulated=False,
                )
                self.hardware.ingest_packet(pkt, external=True)

            self.latest_frame = self._pack_binary_frame_locked()
            return {"status": "ok", "hardware": self.hardware.to_dict()}

    def configure_hardware_simulator(self, req: HardwareSimConfigRequest) -> Dict[str, Any]:
        """Update BLE/Serial hardware simulator & IMU motion canceller settings."""
        with self._lock:
            cfg = self.hardware.set_simulator_config(
                enabled=req.enabled,
                motion_canceller_enabled=req.motion_canceller_enabled,
                motion_burst=req.motion_burst,
                peel_off_fault=req.peel_off_fault,
                noise_scale=req.noise_scale,
            )
            if req.inject_test_packet:
                wall_s = time.perf_counter() - self._t0_wall
                m = self.latest_metrics
                pkt = self.hardware.simulator.generate_packet(
                    wall_time_s=wall_s,
                    mean_oxygen=float(m.mean_oxygen_tumor),
                    mean_ecm_kpa=float(m.mean_ecm_kpa),
                    prolif_fraction=0.55,
                    necrotic_fraction=0.14,
                )
                pkt.device_id = "AD5940-BLE-TEST"
                pkt.transport = "BLE_GATT"
                pkt.simulated = False
                wire = pack_ble_packet(pkt)
                self.hardware.ingest_binary(
                    wire, device_id=pkt.device_id, transport=pkt.transport, external=True
                )
            else:
                self._step_hardware_locked(
                    self.latest_metrics, wall_time_s=time.perf_counter() - self._t0_wall
                )
            self.latest_frame = self._pack_binary_frame_locked()
            return {"status": "ok", "simulator": cfg, "hardware": self.hardware.to_dict()}

    def run_counterfactual(self, req: CounterfactualRequest) -> Dict[str, Any]:
        """Evaluate clinician adaptive therapy counterfactuals & optionally engage closed-loop control."""
        with self._lock:
            m = self.latest_metrics
            p = self.latest_prediction
            rho = float(p.inferred_rho) if p is not None else float(m.true_rho)
            vol = (
                float(self.latest_reading.filtered_volume_mm3)
                if self.latest_reading is not None
                else float(m.tumor_volume_mm3)
            )
            cf = self.optimizer.optimize(
                anchor_day=float(m.sim_time_days),
                current_volume_mm3=max(40.0, vol),
                resistant_fraction=float(m.resistant_fraction),
                inferred_rho=rho,
                custom_pause_threshold=req.pause_threshold,
                custom_resume_threshold=req.resume_threshold,
                custom_dose_intensity=req.dose_intensity,
                horizon_days=req.horizon_days,
            )
            self.latest_counterfactual = cf

            mode = (req.apply_mode or "").strip().lower()
            if mode == "optimal":
                self.optimizer.engage_auto_adaptive(
                    anchor_volume_mm3=vol,
                    pause_threshold=cf.optimal_pause_threshold,
                    resume_threshold=cf.optimal_resume_threshold,
                    dose_intensity=cf.optimal_dose_intensity,
                )
                self.sim.trigger_perturbation("targeted_therapy", intensity=cf.optimal_dose_intensity)
            elif mode == "custom":
                self.optimizer.engage_auto_adaptive(
                    anchor_volume_mm3=vol,
                    pause_threshold=self.optimizer.custom_pause_threshold,
                    resume_threshold=self.optimizer.custom_resume_threshold,
                    dose_intensity=self.optimizer.custom_dose_intensity,
                )
                self.sim.trigger_perturbation("targeted_therapy", intensity=self.optimizer.custom_dose_intensity)
            elif mode == "combo":
                self.optimizer.engage_auto_adaptive(
                    anchor_volume_mm3=vol,
                    pause_threshold=cf.optimal_pause_threshold,
                    resume_threshold=cf.optimal_resume_threshold,
                    dose_intensity=cf.optimal_dose_intensity,
                )
                self.sim.trigger_perturbation("targeted_therapy", intensity=cf.optimal_dose_intensity)
                self.sim.trigger_perturbation("immune_checkpoint", intensity=1.0)
            elif mode == "off":
                self.optimizer.auto_adaptive_enabled = False
                self.sim.trigger_perturbation("targeted_therapy", intensity=0.0)

            self.latest_metrics = self.sim.get_current_metrics()
            self.latest_metrics.active_perturbations = dict(self.sim.active_perturbations)
            self.latest_frame = self._pack_binary_frame_locked()
            return {"status": "ok", "counterfactual": self._build_counterfactual_payload_locked()}

    def get_health_summary_locked(self) -> Dict[str, Any]:
        m = self.latest_metrics
        p = self.latest_prediction
        inferred_rho = _round_finite(p.inferred_rho, 4) if p is not None else 0.0
        inferred_D = _round_finite(p.inferred_D, 4) if p is not None else 0.0
        alert_severity = str(p.alert.severity) if p is not None else "NOMINAL"
        return {
            "status": "ok",
            "step": int(m.step),
            "total_agents": int(m.total_agents),
            "step_ms": _round_finite(m.step_ms, 2),
            "fps": _round_finite(self.fps, 1),
            "sim_time_days": _round_finite(m.sim_time_days, 3),
            "tumor_volume_mm3": _round_finite(m.tumor_volume_mm3, 2),
            "resistant_fraction": _round_finite(m.resistant_fraction, 4),
            "active_perturbations": {
                str(k): _round_finite(v, 2) for k, v in m.active_perturbations.items()
            },
            "inferred_rho": inferred_rho,
            "inferred_D": inferred_D,
            "alert_severity": alert_severity,
            "config": self.get_config_locked(),
        }

    def get_health_summary(self) -> Dict[str, Any]:
        with self._lock:
            return self.get_health_summary_locked()

    def snapshot_history(self) -> List[Dict[str, Any]]:
        """Return a thread-safe shallow copy of recorded history rows for CSV export."""
        with self._lock:
            return list(self.history)


# Shared runtime & WebSocket hub instances
runtime: DigitalTwinRuntime = DigitalTwinRuntime()
hub: TelemetryHub = TelemetryHub()


async def _simulation_broadcaster(stop_event: asyncio.Event) -> None:
    """Single shared background loop stepping the twin and fanning out binary frames."""
    loop = asyncio.get_running_loop()
    while not stop_event.is_set():
        t_start = time.perf_counter()
        try:
            frame = await loop.run_in_executor(None, runtime.tick)
            hub.broadcast(frame)
        except asyncio.CancelledError:
            break
        except Exception:
            # Keep the background loop alive across any unexpected transient error
            await asyncio.sleep(0.05)
            continue

        patch_hz = max(5.0, min(30.0, float(runtime.patch_hz)))
        period = 1.0 / patch_hz
        elapsed = time.perf_counter() - t_start
        sleep_s = max(0.002, period - elapsed)
        try:
            await asyncio.wait_for(stop_event.wait(), timeout=sleep_s)
        except asyncio.TimeoutError:
            pass


@asynccontextmanager
async def lifespan(app_instance: FastAPI) -> AsyncIterator[None]:
    """Start the shared simulation broadcaster on startup and stop it cleanly on exit."""
    stop_event = asyncio.Event()
    task = asyncio.create_task(_simulation_broadcaster(stop_event))
    try:
        yield
    finally:
        stop_event.set()
        try:
            await asyncio.wait_for(task, timeout=2.0)
        except (asyncio.TimeoutError, asyncio.CancelledError):
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass


app = FastAPI(
    title="Live Wearable Tumor Patch Scan & Predictive Digital Twin",
    lifespan=lifespan,
)

if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")
if LAUNCH_DIR.exists():
    app.mount("/launch", StaticFiles(directory=str(LAUNCH_DIR), html=True), name="launch")
if PITCH_DIR.exists():
    app.mount("/pitch", StaticFiles(directory=str(PITCH_DIR), html=True), name="pitch")


_leads_lock = threading.Lock()


def _append_lead_record(record: Dict[str, Any]) -> None:
    """Persist Nitor pre-bookings and Nitor-S ward registrations to JSONL cleanly."""
    with _leads_lock:
        LAUNCH_DIR.mkdir(parents=True, exist_ok=True)
        with LEADS_FILE.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")


@app.post("/api/prebook")
async def api_prebook(request: PrebookRequest) -> Dict[str, Any]:
    """Record a Nitor pre-booking reservation ahead of the April 15, 2026 launch."""
    level = request.booking_level.strip().lower()
    units = 1 if level == "individual" else int(request.units)
    ref_id = f"NTR-2026-{int(time.time() * 1000) % 10000:04d}"
    record: Dict[str, Any] = {
        "kind": "PREBOOK_NITOR",
        "reference_id": ref_id,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "booking_level": level,
        "name": request.name.strip(),
        "organization": request.organization.strip(),
        "city": request.city.strip(),
        "email": request.email.strip(),
        "phone": request.phone.strip(),
        "tier": request.tier.strip(),
        "payment_model": request.payment_model.strip().lower(),
        "units": units,
        "addons": [str(a).strip() for a in request.addons if str(a).strip()],
        "estimated_total_pkr": request.estimated_total_pkr,
        "refundable_token_pkr": request.refundable_token_pkr,
        "notes": (request.notes or "").strip(),
    }
    _append_lead_record(record)
    return {"status": "ok", "reference_id": ref_id, "record": record}


@app.post("/api/register-nitors")
async def api_register_nitors(request: NitorSWardRegistrationRequest) -> Dict[str, Any]:
    """Register a Pakistani hospital/oncology ward representative for Nitor-S clinical testing."""
    ref_id = f"NTRS-PK-{int(time.time() * 1000) % 10000:04d}"
    record: Dict[str, Any] = {
        "kind": "NITORS_WARD_PILOT",
        "reference_id": ref_id,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "hospital_name": request.hospital_name.strip(),
        "ward_name": request.ward_name.strip(),
        "hospital_category": request.hospital_category.strip(),
        "city": request.city.strip(),
        "representative_name": request.representative_name.strip(),
        "email": request.email.strip(),
        "phone": request.phone.strip(),
        "ward_beds": int(request.ward_beds),
        "irb_status": request.irb_status.strip(),
        "tumor_focus": request.tumor_focus.strip(),
    }
    _append_lead_record(record)
    return {"status": "ok", "reference_id": ref_id, "record": record}


@app.get("/api/leads/summary")
async def api_leads_summary() -> Dict[str, Any]:
    """Return aggregate counts of recorded Nitor pre-bookings and Nitor-S hospital sites."""
    prebooks = 0
    wards = 0
    if LEADS_FILE.exists():
        with _leads_lock:
            for line in LEADS_FILE.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                try:
                    item = json.loads(line)
                    if item.get("kind") == "PREBOOK_NITOR":
                        prebooks += 1
                    elif item.get("kind") == "NITORS_WARD_PILOT":
                        wards += 1
                except json.JSONDecodeError:
                    pass
    return {"status": "ok", "prebookings": prebooks, "nitors_wards": wards}


@app.get("/", include_in_schema=False)
async def serve_dashboard() -> FileResponse:
    """Serve the standalone offline clinical dashboard."""
    index_path = FRONTEND_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Dashboard frontend/index.html not found.")
    return FileResponse(str(index_path))


@app.get("/api/health")
async def api_health() -> Dict[str, Any]:
    """Return live runtime health, biophysical status, and latency metrics."""
    summary = runtime.get_health_summary()
    summary["connected_clients"] = hub.client_count
    return summary


@app.post("/api/perturb")
async def api_perturb(request: PerturbRequest) -> Dict[str, Any]:
    """Trigger a biophysical perturbation (or full digital-twin reset)."""
    try:
        summary = runtime.apply_perturbation(
            action=request.action,
            intensity=request.intensity,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    hub.broadcast(runtime.get_latest_frame())
    summary["action"] = request.action.strip().lower()
    summary["intensity"] = float(request.intensity)
    return summary


@app.post("/api/config")
async def api_config(request: ConfigRequest) -> Dict[str, Any]:
    """Update live simulation, patch sensor, filter, or visualization settings."""
    try:
        config = runtime.update_config(request)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    hub.broadcast(runtime.get_latest_frame())
    return {
        "status": "ok",
        "config": config,
    }


@app.post("/api/ingest/hardware")
async def api_ingest_hardware(request: HardwareIngestRequest) -> Dict[str, Any]:
    """Ingest real BLE/Serial wearable patch packet (AD5940 EIS + optical StO2 + IMU)."""
    try:
        result = runtime.ingest_hardware(request)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    hub.broadcast(runtime.get_latest_frame())
    return result


@app.post("/api/hardware/simulator")
async def api_hardware_simulator(request: HardwareSimConfigRequest) -> Dict[str, Any]:
    """Control built-in BLE/Serial AD5940+StO2+IMU patch simulator & IMU motion canceller."""
    result = runtime.configure_hardware_simulator(request)
    hub.broadcast(runtime.get_latest_frame())
    return result


@app.get("/api/hardware/status")
async def api_hardware_status() -> Dict[str, Any]:
    """Return latest processed hardware patch telemetry and BLE/Serial QA stats."""
    with runtime._lock:
        return {"status": "ok", "hardware": runtime.hardware.to_dict()}


@app.get("/api/counterfactual")
async def api_get_counterfactual() -> Dict[str, Any]:
    """Return latest Adaptive Therapy counterfactual comparison and controller state."""
    with runtime._lock:
        return {"status": "ok", "counterfactual": runtime._build_counterfactual_payload_locked()}


@app.post("/api/counterfactual")
async def api_post_counterfactual(request: CounterfactualRequest) -> Dict[str, Any]:
    """Run live counterfactual optimization and optionally engage closed-loop adaptive therapy."""
    result = runtime.run_counterfactual(request)
    hub.broadcast(runtime.get_latest_frame())
    return result


@app.websocket("/ws/hardware")
async def ws_hardware(websocket: WebSocket) -> None:
    """Real-time hardware ingress WebSocket accepting binary 76-byte CRC-16 or JSON packets."""
    await websocket.accept()
    try:
        while True:
            msg = await websocket.receive()
            if msg.get("type") == "websocket.disconnect":
                break
            raw_bytes = msg.get("bytes")
            text_data = msg.get("text")
            if raw_bytes is not None:
                try:
                    with runtime._lock:
                        runtime.hardware.ingest_binary(
                            raw_bytes,
                            device_id="PATCH-WS-BIN",
                            transport="BLE_GATT",
                            external=True,
                        )
                        runtime.latest_frame = runtime._pack_binary_frame_locked()
                        ack = {"status": "ok", "hardware": runtime.hardware.to_dict()}
                    hub.broadcast(runtime.get_latest_frame())
                    await websocket.send_json(ack)
                except ValueError as exc:
                    await websocket.send_json({"status": "error", "detail": str(exc)})
            elif text_data is not None:
                try:
                    payload = json.loads(text_data)
                    req = HardwareIngestRequest(**payload)
                    ack = runtime.ingest_hardware(req)
                    hub.broadcast(runtime.get_latest_frame())
                    await websocket.send_json(ack)
                except Exception as exc:
                    await websocket.send_json({"status": "error", "detail": str(exc)})
    except WebSocketDisconnect:
        pass


def _iter_csv_rows(rows: List[Dict[str, Any]]) -> Iterator[str]:
    """Stream RFC-4180 CSV output from a snapshot of telemetry history rows."""
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(CSV_COLUMNS)
    yield buf.getvalue()
    buf.seek(0)
    buf.truncate(0)

    for row in rows:
        writer.writerow(
            [
                int(row["step"]),
                f"{_finite(row['sim_time_days']):.4f}",
                int(row["total_agents"]),
                int(row["proliferative"]),
                int(row["hypoxic"]),
                int(row["necrotic"]),
                int(row["tcell"]),
                int(row["stromal"]),
                f"{_finite(row['resistant_fraction']):.5f}",
                f"{_finite(row['true_volume_mm3']):.3f}",
                f"{_finite(row['raw_volume_mm3']):.3f}",
                f"{_finite(row['filtered_volume_mm3']):.3f}",
                f"{_finite(row['dv_dt_mm3_day']):.3f}",
                f"{_finite(row['delta_e_kpa']):.3f}",
                f"{_finite(row['delta_phi_deg']):.4f}",
                f"{_finite(row['invasion_front_velocity_mm_day']):.4f}",
                f"{_finite(row['inferred_rho']):.5f}",
                f"{_finite(row['inferred_D']):.5f}",
                f"{_finite(row['forecast_14d_mm3']):.3f}",
                str(row["alert_severity"]),
                f"{_finite(row['step_ms']):.3f}",
            ]
        )
        yield buf.getvalue()
        buf.seek(0)
        buf.truncate(0)


@app.get("/api/export/csv")
async def api_export_csv() -> StreamingResponse:
    """Download the complete recorded telemetry time-series as a CSV file."""
    rows = runtime.snapshot_history()
    headers = {
        "Content-Disposition": 'attachment; filename="tumor_patch_telemetry.csv"',
        "Cache-Control": "no-store",
    }
    return StreamingResponse(
        _iter_csv_rows(rows),
        media_type="text/csv",
        headers=headers,
    )


@app.websocket("/ws/telemetry")
async def ws_telemetry(websocket: WebSocket) -> None:
    """Stream compact binary ``TWIN`` frames to connected dashboard clients."""
    await websocket.accept()
    queue = hub.register()

    async def _sender() -> None:
        initial = runtime.get_latest_frame()
        if initial:
            await websocket.send_bytes(initial)
        while True:
            frame = await queue.get()
            await websocket.send_bytes(frame)

    async def _receiver() -> None:
        while True:
            msg = await websocket.receive()
            if msg.get("type") == "websocket.disconnect":
                break

    sender_task = asyncio.create_task(_sender())
    receiver_task = asyncio.create_task(_receiver())
    try:
        _, pending = await asyncio.wait(
            {sender_task, receiver_task},
            return_when=asyncio.FIRST_COMPLETED,
        )
        for task in pending:
            task.cancel()
        for task in pending:
            try:
                await task
            except (asyncio.CancelledError, WebSocketDisconnect, Exception):
                pass
        # Propagate nothing on normal disconnect
        for done_task in (sender_task, receiver_task):
            if done_task.done() and not done_task.cancelled():
                try:
                    done_task.result()
                except (WebSocketDisconnect, RuntimeError, Exception):
                    pass
    finally:
        hub.unregister(queue)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
