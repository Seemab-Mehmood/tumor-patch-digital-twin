"""Real hardware ingestion API, BLE/Serial packet codec, and adaptive IMU motion canceller.

Implements an end-to-end hardware abstraction layer for a multi-modal wearable tumor patch:
1. Analog Devices AD5940 / AD5941 Multi-Frequency Bio-Impedance Spectroscopy (EIS)
   sweeping [5, 15, 50, 100, 250] kHz with Cole-Cole phase angle extraction and
   electrode-skin contact QA diagnostics.
2. Optical NIRS / DOSI Tissue Oxygenation (AFE4960-class 660 nm Red / 850 nm IR)
   computing StO2 (%), oxy/deoxy-Hb balance, and perfusion index.
3. 3-Axis MEMS IMU (ax, ay, az in g) driving a real-time 4-tap Normalized LMS
   (NLMS) Adaptive Noise Canceller that learns motion-coupling transfer weights and
   actively cancels respiratory / ambulatory artifacts from EIS and StO2 streams.
4. Binary BLE GATT / Serial packet framing with 0xAA55 sync header and CRC-16/CCITT.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import math
import struct
import time
from typing import Any, Deque, Dict, List, Optional, Tuple

import numpy as np

# Hardware protocol constants
BLE_SYNC_MAGIC: bytes = b"\xAA\x55"
BLE_PROTOCOL_VERSION: int = 1
EIS_FREQUENCIES_KHZ: Tuple[float, ...] = (5.0, 15.0, 50.0, 100.0, 250.0)

# Compact binary packet layout (little-endian, 64 bytes total):
#   2s : sync magic (0xAA 0x55)
#   B  : version (1)
#   B  : flags (bit0=contact_ok, bit1=motion_burst, bit2=simulated)
#   I  : seq_num (uint32)
#   f  : timestamp_s (float32)
#   5f : eis_r_ohm [5, 15, 50, 100, 250 kHz]
#   5f : eis_x_ohm [5, 15, 50, 100, 250 kHz] (capacitive reactance, negative)
#   f  : red_adc (660 nm intensity)
#   f  : ir_adc  (850 nm intensity)
#   3f : imu_ax_g, imu_ay_g, imu_az_g
#   f  : us_stiffness_kpa (wearable elastography patch readout)
#   H  : battery_mv (uint16)
#   H  : crc16_ccitt (uint16 over preceding 62 bytes)
_PACKET_BODY_FMT: str = "<2sBBIf5f5fff3ffH"
_PACKET_FULL_FMT: str = _PACKET_BODY_FMT + "H"
BLE_PACKET_SIZE: int = struct.calcsize(_PACKET_FULL_FMT)  # 80 bytes


def crc16_ccitt(data: bytes, init: int = 0xFFFF) -> int:
    """Compute standard CRC-16/CCITT-FALSE checksum for BLE/Serial packet integrity."""
    crc = init & 0xFFFF
    for byte in data:
        crc ^= (byte << 8)
        for _ in range(8):
            if crc & 0x8000:
                crc = ((crc << 1) ^ 0x1021) & 0xFFFF
            else:
                crc = (crc << 1) & 0xFFFF
    return crc


@dataclass
class HardwarePacket:
    """Decoded multi-modal wearable patch hardware acquisition frame."""

    seq: int
    timestamp_s: float
    device_id: str = "PATCH-AD5940-01"
    transport: str = "BLE_SIM"  # BLE_SIM | BLE_GATT | SERIAL_USB | REST_API
    eis_r_ohm: List[float] = field(default_factory=lambda: [520.0, 485.0, 440.0, 405.0, 375.0])
    eis_x_ohm: List[float] = field(default_factory=lambda: [-24.0, -38.0, -49.0, -44.0, -31.0])
    red_adc: float = 18500.0
    ir_adc: float = 24200.0
    imu_ax_g: float = 0.0
    imu_ay_g: float = 0.0
    imu_az_g: float = 1.0
    us_stiffness_kpa: float = 8.5
    battery_mv: int = 3980
    contact_ok: bool = True
    motion_burst: bool = False
    simulated: bool = True


@dataclass
class ProcessedHardwareTelemetry:
    """Processed, IMU motion-cancelled hardware telemetry ready for clinical display & fusion."""

    connected: bool
    source_mode: str  # "INTERNAL_SYNTHETIC" | "BLE_SERIAL_SIM" | "EXTERNAL_HARDWARE"
    device_id: str
    transport: str
    packet_count: int
    crc_errors: int
    last_seq: int
    last_packet_age_s: float
    # AD5940 Multi-Frequency EIS
    eis_frequencies_khz: List[float]
    eis_r_ohm: List[float]
    eis_x_ohm: List[float]
    eis_mag_ohm: List[float]
    raw_phase_50khz_deg: float
    clean_phase_50khz_deg: float
    cole_alpha: float
    intracellular_ratio: float
    contact_impedance_ohm: float
    contact_status: str  # "GOOD" | "DEGRADED" | "PEEL_OFF"
    # Optical NIRS / DOSI StO2
    raw_sto2_pct: float
    clean_sto2_pct: float
    hbo2_index: float
    hhb_index: float
    perfusion_index_pct: float
    # 3-Axis IMU Adaptive Motion Cancellation
    imu_ax_g: float
    imu_ay_g: float
    imu_az_g: float
    imu_motion_g: float
    motion_canceller_enabled: bool
    motion_rejection_db: float
    motion_burst_active: bool
    # Elastography proxy & battery
    us_stiffness_kpa: float
    battery_pct: int


def pack_ble_packet(pkt: HardwarePacket) -> bytes:
    """Serialize a HardwarePacket into an 80-byte CRC-16 protected BLE/Serial frame."""
    r_vals = [float(pkt.eis_r_ohm[i]) for i in range(5)]
    x_vals = [float(pkt.eis_x_ohm[i]) for i in range(5)]
    flags = (
        (0x01 if pkt.contact_ok else 0)
        | (0x02 if pkt.motion_burst else 0)
        | (0x04 if pkt.simulated else 0)
    )
    body = struct.pack(
        _PACKET_BODY_FMT,
        BLE_SYNC_MAGIC,
        BLE_PROTOCOL_VERSION,
        flags,
        int(pkt.seq) & 0xFFFFFFFF,
        float(pkt.timestamp_s),
        r_vals[0],
        r_vals[1],
        r_vals[2],
        r_vals[3],
        r_vals[4],
        x_vals[0],
        x_vals[1],
        x_vals[2],
        x_vals[3],
        x_vals[4],
        float(pkt.red_adc),
        float(pkt.ir_adc),
        float(pkt.imu_ax_g),
        float(pkt.imu_ay_g),
        float(pkt.imu_az_g),
        float(pkt.us_stiffness_kpa),
        max(0, min(65535, int(pkt.battery_mv))),
    )
    checksum = crc16_ccitt(body)
    return body + struct.pack("<H", checksum)


def unpack_ble_packet(
    raw: bytes,
    device_id: str = "PATCH-AD5940-EXT",
    transport: str = "BLE_GATT",
) -> HardwarePacket:
    """Validate sync word + CRC-16 and unpack a binary BLE/Serial hardware frame."""
    if len(raw) != BLE_PACKET_SIZE:
        raise ValueError(
            f"Invalid BLE packet length: got {len(raw)} bytes, expected {BLE_PACKET_SIZE}."
        )
    if raw[:2] != BLE_SYNC_MAGIC:
        raise ValueError(f"Invalid BLE sync header: {raw[:2]!r} (expected {BLE_SYNC_MAGIC!r}).")

    expected_crc = struct.unpack("<H", raw[-2:])[0]
    computed_crc = crc16_ccitt(raw[:-2])
    if expected_crc != computed_crc:
        raise ValueError(
            f"CRC-16 mismatch: packet=0x{expected_crc:04X}, computed=0x{computed_crc:04X}."
        )

    fields = struct.unpack(_PACKET_FULL_FMT, raw)
    version = fields[1]
    if version != BLE_PROTOCOL_VERSION:
        raise ValueError(f"Unsupported BLE protocol version: {version}.")
    flags = fields[2]
    seq = int(fields[3])
    ts = float(fields[4])
    eis_r = [float(v) for v in fields[5:10]]
    eis_x = [float(v) for v in fields[10:15]]
    red_adc = float(fields[15])
    ir_adc = float(fields[16])
    ax, ay, az = float(fields[17]), float(fields[18]), float(fields[19])
    us_kpa = float(fields[20])
    batt_mv = int(fields[21])

    return HardwarePacket(
        seq=seq,
        timestamp_s=ts,
        device_id=device_id,
        transport=transport,
        eis_r_ohm=eis_r,
        eis_x_ohm=eis_x,
        red_adc=red_adc,
        ir_adc=ir_adc,
        imu_ax_g=ax,
        imu_ay_g=ay,
        imu_az_g=az,
        us_stiffness_kpa=us_kpa,
        battery_mv=batt_mv,
        contact_ok=bool(flags & 0x01),
        motion_burst=bool(flags & 0x02),
        simulated=bool(flags & 0x04),
    )


class AdaptiveIMUMotionCanceller:
    """4-tap Normalized LMS (NLMS) adaptive filter using 3-axis IMU as noise reference.

    Given a noisy physiological channel ``d(k) = s(k) + h^T * m(k)`` and an IMU
    dynamic acceleration vector ``m(k)``, the NLMS filter estimates the coupling
    filter ``w(k)`` online so that ``e(k) = d(k) - w(k)^T * x(k)`` recovers ``s(k)``
    even during breathing surges, walking, or posture shifts.
    """

    def __init__(self, n_taps: int = 3, mu: float = 0.45, eps: float = 1e-4) -> None:
        self.n_taps = int(n_taps)
        self.mu = float(mu)
        self.eps = float(eps)
        self.reset()

    def reset(self) -> None:
        self._g_est = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        self._buf_x = np.zeros(self.n_taps, dtype=np.float64)
        self._buf_y = np.zeros(self.n_taps, dtype=np.float64)
        self._buf_z = np.zeros(self.n_taps, dtype=np.float64)
        # Weights for [x_taps, y_taps, z_taps]
        self._w_phase = np.zeros(3 * self.n_taps, dtype=np.float64)
        self._w_sto2 = np.zeros(3 * self.n_taps, dtype=np.float64)
        self._phase_dc: Optional[float] = None
        self._sto2_dc: Optional[float] = None
        self._raw_var_hist: Deque[float] = deque(maxlen=60)
        self._clean_var_hist: Deque[float] = deque(maxlen=60)
        self.last_rejection_db: float = 0.0

    def update(
        self,
        raw_phase_deg: float,
        raw_sto2_pct: float,
        ax_g: float,
        ay_g: float,
        az_g: float,
        enabled: bool = True,
    ) -> Tuple[float, float, float, float]:
        """Cancel IMU-correlated motion interference from phase angle & StO2.

        Returns:
            ``(clean_phase_deg, clean_sto2_pct, dynamic_motion_g, rejection_db)``
        """
        acc = np.array([ax_g, ay_g, az_g], dtype=np.float64)
        # Slow gravity estimator (tau ~60 samples) preserves 0.25 Hz respiratory AC in dyn
        self._g_est = 0.985 * self._g_est + 0.015 * acc
        dyn = acc - self._g_est
        motion_mag = float(np.linalg.norm(dyn))

        # Shift tapped delay lines
        self._buf_x = np.roll(self._buf_x, 1)
        self._buf_y = np.roll(self._buf_y, 1)
        self._buf_z = np.roll(self._buf_z, 1)
        self._buf_x[0] = dyn[0]
        self._buf_y[0] = dyn[1]
        self._buf_z[0] = dyn[2]
        ref = np.concatenate((self._buf_x, self._buf_y, self._buf_z))

        # Track slow physiological baseline so NLMS only cancels zero-mean AC motion
        if self._phase_dc is None:
            self._phase_dc = float(raw_phase_deg)
            self._sto2_dc = float(raw_sto2_pct)
        else:
            self._phase_dc = 0.985 * self._phase_dc + 0.015 * float(raw_phase_deg)
            self._sto2_dc = 0.985 * self._sto2_dc + 0.015 * float(raw_sto2_pct)

        d_phase = float(raw_phase_deg) - self._phase_dc
        d_sto2 = float(raw_sto2_pct) - self._sto2_dc

        y_phase = float(np.dot(self._w_phase, ref))
        y_sto2 = float(np.dot(self._w_sto2, ref))
        e_phase = d_phase - y_phase
        e_sto2 = d_sto2 - y_sto2

        # Normalized LMS weight update (leaky regularization prevents drift)
        power = float(np.dot(ref, ref)) + self.eps
        step = self.mu / power
        if motion_mag > 0.003:
            self._w_phase = 0.998 * self._w_phase + step * e_phase * ref
            self._w_sto2 = 0.998 * self._w_sto2 + step * e_sto2 * ref
            np.clip(self._w_phase, -24.0, 24.0, out=self._w_phase)
            np.clip(self._w_sto2, -45.0, 45.0, out=self._w_sto2)

        # Evaluate post-update residual (a-posteriori cancellation power)
        e_phase_post = d_phase - float(np.dot(self._w_phase, ref))
        e_sto2_post = d_sto2 - float(np.dot(self._w_sto2, ref))

        self._raw_var_hist.append(d_phase * d_phase)
        self._clean_var_hist.append(e_phase_post * e_phase_post)

        if len(self._raw_var_hist) >= 6:
            p_raw = float(np.mean(self._raw_var_hist)) + 1e-6
            p_clean = float(np.mean(self._clean_var_hist)) + 1e-6
            ratio = max(1.0, p_raw / p_clean)
            self.last_rejection_db = float(min(30.0, 10.0 * math.log10(ratio)))
        else:
            self.last_rejection_db = 0.0

        if not enabled:
            return float(raw_phase_deg), float(raw_sto2_pct), motion_mag, 0.0

        clean_phase = float(np.clip(self._phase_dc + e_phase_post, 1.0, 15.0))
        clean_sto2 = float(np.clip(self._sto2_dc + e_sto2_post, 30.0, 100.0))
        return clean_phase, clean_sto2, motion_mag, self.last_rejection_db


class BLESerialPatchSimulator:
    """Physics-faithful BLE/Serial firmware simulator for an AD5940 + AFE4960 + IMU patch.

    Generates realistic multi-frequency Cole-Cole EIS sweeps, 660/850 nm NIRS optical
    photodiode counts, and 3-axis MEMS accelerometer readings (including configurable
    respiratory motion and ambulatory motion bursts) directly coupled to the digital
    twin's true biophysical state.
    """

    def __init__(self, device_id: str = "AD5940-NIRS-PATCH-01", seed: int = 109) -> None:
        self.device_id = device_id
        self._rng = np.random.default_rng(seed)
        self._seq: int = 0
        self._battery_mv: float = 4120.0
        self.motion_burst: bool = False
        self.peel_off_fault: bool = False
        self.noise_scale: float = 1.0

    def reset(self) -> None:
        self._seq = 0
        self._battery_mv = 4120.0
        self.motion_burst = False
        self.peel_off_fault = False

    def generate_packet(
        self,
        wall_time_s: float,
        mean_oxygen: float,
        mean_ecm_kpa: float,
        prolif_fraction: float,
        necrotic_fraction: float,
    ) -> HardwarePacket:
        """Synthesize one complete multi-modal hardware patch sample."""
        self._seq += 1
        self._battery_mv = max(3450.0, self._battery_mv - 0.015)

        # 3-Axis IMU: gravity on Z + respiratory chest motion (0.26 Hz) + optional burst
        resp = 0.075 * math.sin(2.0 * math.pi * 0.26 * wall_time_s) + 0.025 * math.sin(
            2.0 * math.pi * 0.52 * wall_time_s + 0.6
        )
        burst_x = 0.0
        burst_y = 0.0
        burst_z = 0.0
        if self.motion_burst:
            burst_x = 0.34 * math.sin(2.0 * math.pi * 1.45 * wall_time_s)
            burst_y = 0.28 * math.cos(2.0 * math.pi * 1.90 * wall_time_s + 0.4)
            burst_z = 0.42 * math.sin(2.0 * math.pi * 1.15 * wall_time_s + 1.1)

        ns = max(0.0, float(self.noise_scale))
        ax = float(0.04 * resp + burst_x + self._rng.normal(0.0, 0.008 * ns))
        ay = float(0.03 * resp + burst_y + self._rng.normal(0.0, 0.008 * ns))
        az = float(1.0 + resp + burst_z + self._rng.normal(0.0, 0.010 * ns))

        # True motion coupling artifact entering skin-electrode & optical paths
        dyn_motion_coupling = 3.2 * (resp + burst_z) + 1.8 * burst_x - 1.2 * burst_y

        # Cole-Cole bio-impedance spectrum across [5, 15, 50, 100, 250] kHz
        # Healthy+proliferative cellularity raises membrane reactance; necrosis drops it
        r_inf = 335.0 + 3.2 * max(0.0, mean_ecm_kpa - 3.0)
        r_0 = 565.0 - 95.0 * necrotic_fraction + 55.0 * prolif_fraction
        if self.peel_off_fault:
            r_0 += 1400.0
            r_inf += 1200.0
        f_char = 54.0 + 18.0 * prolif_fraction - 12.0 * necrotic_fraction  # kHz
        alpha = float(np.clip(0.76 + 0.08 * prolif_fraction - 0.14 * necrotic_fraction, 0.52, 0.90))

        eis_r: List[float] = []
        eis_x: List[float] = []
        for freq_khz in EIS_FREQUENCIES_KHZ:
            # Cole-Cole impedance Z(w) = R_inf + (R_0 - R_inf) / (1 + (j * f / f_c)^alpha)
            ratio = (freq_khz / max(f_char, 5.0)) ** alpha
            angle = 0.5 * math.pi * alpha
            denom_re = 1.0 + ratio * math.cos(angle)
            denom_im = ratio * math.sin(angle)
            denom_sq = denom_re * denom_re + denom_im * denom_im
            z_re = r_inf + (r_0 - r_inf) * denom_re / denom_sq
            z_im = -(r_0 - r_inf) * denom_im / denom_sq

            # Inject correlated motion interference (strongest at lower frequencies)
            freq_weight = 1.0 / (1.0 + 0.015 * freq_khz)
            z_re += (6.5 * dyn_motion_coupling * freq_weight + self._rng.normal(0.0, 1.8 * ns))
            z_im += (-4.2 * dyn_motion_coupling * freq_weight + self._rng.normal(0.0, 0.9 * ns))
            eis_r.append(float(max(40.0, z_re)))
            eis_x.append(float(min(-1.0, z_im)))

        # Optical NIRS (660 nm Red / 850 nm IR) mapping mean_oxygen [0,1] -> StO2 [48%..94%]
        true_sto2 = float(np.clip(48.0 + 46.0 * mean_oxygen, 42.0, 97.5))
        noisy_sto2 = float(
            np.clip(
                true_sto2 + 3.6 * dyn_motion_coupling + self._rng.normal(0.0, 0.45 * ns),
                35.0,
                99.5,
            )
        )
        # Invert Beer-Lambert calibration: StO2 = 110 - 25 * (OD_red / OD_ir)
        # Using synthetic ADC ratio R_opt = red_adc / ir_adc in [0.42, 3.0]
        r_opt = max(0.35, (110.0 - noisy_sto2) / 25.0)
        ir_adc = float(24000.0 + 350.0 * math.sin(2.0 * math.pi * 1.15 * wall_time_s) + self._rng.normal(0.0, 60.0 * ns))
        red_adc = float(max(1000.0, ir_adc * (0.42 * r_opt)))

        us_kpa = float(
            max(
                1.5,
                mean_ecm_kpa + 0.45 * dyn_motion_coupling + self._rng.normal(0.0, 0.25 * ns),
            )
        )

        return HardwarePacket(
            seq=self._seq,
            timestamp_s=float(wall_time_s),
            device_id=self.device_id,
            transport="BLE_SIM",
            eis_r_ohm=eis_r,
            eis_x_ohm=eis_x,
            red_adc=red_adc,
            ir_adc=ir_adc,
            imu_ax_g=ax,
            imu_ay_g=ay,
            imu_az_g=az,
            us_stiffness_kpa=us_kpa,
            battery_mv=int(round(self._battery_mv)),
            contact_ok=not self.peel_off_fault,
            motion_burst=self.motion_burst,
            simulated=True,
        )


class HardwareIngestionEngine:
    """Manages real BLE/Serial hardware ingestion, built-in patch simulation, and IMU denoising."""

    def __init__(self, seed: int = 109) -> None:
        self.simulator = BLESerialPatchSimulator(seed=seed)
        self.canceller = AdaptiveIMUMotionCanceller()
        self.simulator_enabled: bool = True
        self.motion_canceller_enabled: bool = True
        self.packet_count: int = 0
        self.crc_errors: int = 0
        self._last_external_wall: float = -1e9
        self._last_packet_wall: float = time.perf_counter()
        self.latest: Optional[ProcessedHardwareTelemetry] = None

    def reset(self) -> None:
        self.simulator.reset()
        self.canceller.reset()
        self.packet_count = 0
        self.crc_errors = 0
        self._last_external_wall = -1e9
        self.latest = None

    def set_simulator_config(
        self,
        enabled: Optional[bool] = None,
        motion_canceller_enabled: Optional[bool] = None,
        motion_burst: Optional[bool] = None,
        peel_off_fault: Optional[bool] = None,
        noise_scale: Optional[float] = None,
    ) -> Dict[str, Any]:
        if enabled is not None:
            self.simulator_enabled = bool(enabled)
        if motion_canceller_enabled is not None:
            self.motion_canceller_enabled = bool(motion_canceller_enabled)
        if motion_burst is not None:
            self.simulator.motion_burst = bool(motion_burst)
        if peel_off_fault is not None:
            self.simulator.peel_off_fault = bool(peel_off_fault)
        if noise_scale is not None:
            self.simulator.noise_scale = max(0.0, min(2.5, float(noise_scale)))
        return {
            "simulator_enabled": self.simulator_enabled,
            "motion_canceller_enabled": self.motion_canceller_enabled,
            "motion_burst": self.simulator.motion_burst,
            "peel_off_fault": self.simulator.peel_off_fault,
            "noise_scale": round(self.simulator.noise_scale, 2),
        }

    def ingest_binary(
        self,
        raw: bytes,
        device_id: str = "PATCH-AD5940-EXT",
        transport: str = "BLE_GATT",
        external: bool = True,
    ) -> ProcessedHardwareTelemetry:
        """Decode a 76-byte CRC-16 protected binary BLE/Serial packet and process it."""
        try:
            pkt = unpack_ble_packet(raw, device_id=device_id, transport=transport)
        except ValueError:
            self.crc_errors += 1
            raise
        return self.ingest_packet(pkt, external=external)

    def ingest_packet(
        self,
        pkt: HardwarePacket,
        external: bool = False,
    ) -> ProcessedHardwareTelemetry:
        """Process a decoded HardwarePacket through EIS, NIRS StO2, QA, and IMU NLMS cancellation."""
        now = time.perf_counter()
        self.packet_count += 1
        self._last_packet_wall = now
        if external:
            self._last_external_wall = now

        # 1. AD5940 Multi-frequency EIS magnitudes & 50 kHz clinical phase angle (index 2)
        eis_r = [float(max(1.0, v)) for v in pkt.eis_r_ohm[:5]]
        eis_x = [float(v) for v in pkt.eis_x_ohm[:5]]
        eis_mag = [float(math.hypot(r, x)) for r, x in zip(eis_r, eis_x)]
        raw_phi_50 = float(math.degrees(math.atan2(abs(eis_x[2]), eis_r[2])))

        # Intracellular-to-extracellular conductivity ratio proxy (250 kHz vs 5 kHz)
        intracellular_ratio = float(np.clip(eis_mag[4] / max(eis_mag[0], 1.0), 0.35, 1.0))
        cole_alpha = float(np.clip(1.0 - 0.5 * (eis_mag[4] / max(eis_mag[0], 1.0)), 0.45, 0.92))

        contact_ohm = float(eis_r[0])
        if (not pkt.contact_ok) or contact_ohm > 1200.0:
            contact_status = "PEEL_OFF"
        elif contact_ohm > 760.0:
            contact_status = "DEGRADED"
        else:
            contact_status = "GOOD"

        # 2. Optical NIRS / DOSI StO2 extraction from 660 nm / 850 nm photodiode ADC ratio
        ir = max(100.0, float(pkt.ir_adc))
        red = max(100.0, float(pkt.red_adc))
        r_ratio = (red / ir) / 0.42
        raw_sto2 = float(np.clip(110.0 - 25.0 * r_ratio, 30.0, 99.5))

        # 3. 3-Axis MEMS IMU NLMS Adaptive Motion Cancellation
        clean_phi_50, clean_sto2, motion_g, rej_db = self.canceller.update(
            raw_phase_deg=raw_phi_50,
            raw_sto2_pct=raw_sto2,
            ax_g=pkt.imu_ax_g,
            ay_g=pkt.imu_ay_g,
            az_g=pkt.imu_az_g,
            enabled=self.motion_canceller_enabled,
        )

        # Hemoglobin & perfusion indices
        hbo2 = float(np.clip(clean_sto2 / 100.0, 0.0, 1.0))
        hhb = float(np.clip(1.0 - hbo2, 0.0, 1.0))
        perfusion_pct = float(np.clip(1.2 + 2.8 * hbo2 - 0.5 * min(motion_g, 1.0), 0.3, 6.0))

        # Battery voltage [3450..4200 mV] -> [0..100%]
        batt_pct = int(np.clip(round((pkt.battery_mv - 3450.0) / 7.5), 0, 100))

        if (now - self._last_external_wall) < 5.0:
            source_mode = "EXTERNAL_HARDWARE"
        elif self.simulator_enabled:
            source_mode = "BLE_SERIAL_SIM"
        else:
            source_mode = "INTERNAL_SYNTHETIC"

        telemetry = ProcessedHardwareTelemetry(
            connected=True,
            source_mode=source_mode,
            device_id=str(pkt.device_id),
            transport=str(pkt.transport),
            packet_count=int(self.packet_count),
            crc_errors=int(self.crc_errors),
            last_seq=int(pkt.seq),
            last_packet_age_s=0.0,
            eis_frequencies_khz=list(EIS_FREQUENCIES_KHZ),
            eis_r_ohm=[round(v, 1) for v in eis_r],
            eis_x_ohm=[round(v, 1) for v in eis_x],
            eis_mag_ohm=[round(v, 1) for v in eis_mag],
            raw_phase_50khz_deg=round(raw_phi_50, 3),
            clean_phase_50khz_deg=round(clean_phi_50, 3),
            cole_alpha=round(cole_alpha, 3),
            intracellular_ratio=round(intracellular_ratio, 3),
            contact_impedance_ohm=round(contact_ohm, 1),
            contact_status=contact_status,
            raw_sto2_pct=round(raw_sto2, 2),
            clean_sto2_pct=round(clean_sto2, 2),
            hbo2_index=round(hbo2, 3),
            hhb_index=round(hhb, 3),
            perfusion_index_pct=round(perfusion_pct, 2),
            imu_ax_g=round(float(pkt.imu_ax_g), 3),
            imu_ay_g=round(float(pkt.imu_ay_g), 3),
            imu_az_g=round(float(pkt.imu_az_g), 3),
            imu_motion_g=round(motion_g, 3),
            motion_canceller_enabled=bool(self.motion_canceller_enabled),
            motion_rejection_db=round(rej_db, 1),
            motion_burst_active=bool(pkt.motion_burst),
            us_stiffness_kpa=round(float(pkt.us_stiffness_kpa), 2),
            battery_pct=batt_pct,
        )
        self.latest = telemetry
        return telemetry

    def step_if_simulated(
        self,
        wall_time_s: float,
        mean_oxygen: float,
        mean_ecm_kpa: float,
        prolif_fraction: float,
        necrotic_fraction: float,
    ) -> Optional[ProcessedHardwareTelemetry]:
        """Generate and ingest a simulated BLE/Serial packet if no external device is active."""
        now = time.perf_counter()
        if (now - self._last_external_wall) < 5.0 and self.latest is not None:
            self.latest.last_packet_age_s = round(now - self._last_packet_wall, 2)
            return self.latest
        if not self.simulator_enabled:
            if self.latest is not None:
                self.latest.source_mode = "INTERNAL_SYNTHETIC"
                self.latest.connected = False
                self.latest.last_packet_age_s = round(now - self._last_packet_wall, 2)
            return self.latest

        pkt = self.simulator.generate_packet(
            wall_time_s=wall_time_s,
            mean_oxygen=mean_oxygen,
            mean_ecm_kpa=mean_ecm_kpa,
            prolif_fraction=prolif_fraction,
            necrotic_fraction=necrotic_fraction,
        )
        # Round-trip through real binary BLE codec + CRC-16 check to guarantee wire fidelity!
        wire = pack_ble_packet(pkt)
        return self.ingest_binary(
            wire,
            device_id=pkt.device_id,
            transport="BLE_SIM",
            external=False,
        )

    def to_dict(self) -> Dict[str, Any]:
        """Serialize current processed hardware state for WebSocket/REST payloads."""
        t = self.latest
        if t is None:
            return {
                "connected": False,
                "source_mode": "INTERNAL_SYNTHETIC",
                "device_id": self.simulator.device_id,
                "transport": "BLE_SIM",
                "packet_count": 0,
                "crc_errors": 0,
                "eis_frequencies_khz": list(EIS_FREQUENCIES_KHZ),
                "eis_r_ohm": [520.0, 485.0, 440.0, 405.0, 375.0],
                "eis_x_ohm": [-24.0, -38.0, -49.0, -44.0, -31.0],
                "eis_mag_ohm": [520.6, 486.5, 442.7, 407.4, 376.3],
                "raw_phase_50khz_deg": 6.35,
                "clean_phase_50khz_deg": 6.35,
                "contact_impedance_ohm": 520.0,
                "contact_status": "GOOD",
                "raw_sto2_pct": 75.0,
                "clean_sto2_pct": 75.0,
                "perfusion_index_pct": 3.0,
                "imu_ax_g": 0.0,
                "imu_ay_g": 0.0,
                "imu_az_g": 1.0,
                "imu_motion_g": 0.0,
                "motion_canceller_enabled": self.motion_canceller_enabled,
                "motion_rejection_db": 0.0,
                "motion_burst_active": self.simulator.motion_burst,
                "simulator_enabled": self.simulator_enabled,
                "peel_off_fault": self.simulator.peel_off_fault,
                "us_stiffness_kpa": 8.0,
                "battery_pct": 95,
            }
        return {
            "connected": t.connected,
            "source_mode": t.source_mode,
            "device_id": t.device_id,
            "transport": t.transport,
            "packet_count": t.packet_count,
            "crc_errors": t.crc_errors,
            "last_seq": t.last_seq,
            "last_packet_age_s": t.last_packet_age_s,
            "eis_frequencies_khz": t.eis_frequencies_khz,
            "eis_r_ohm": t.eis_r_ohm,
            "eis_x_ohm": t.eis_x_ohm,
            "eis_mag_ohm": t.eis_mag_ohm,
            "raw_phase_50khz_deg": t.raw_phase_50khz_deg,
            "clean_phase_50khz_deg": t.clean_phase_50khz_deg,
            "cole_alpha": t.cole_alpha,
            "intracellular_ratio": t.intracellular_ratio,
            "contact_impedance_ohm": t.contact_impedance_ohm,
            "contact_status": t.contact_status,
            "raw_sto2_pct": t.raw_sto2_pct,
            "clean_sto2_pct": t.clean_sto2_pct,
            "hbo2_index": t.hbo2_index,
            "hhb_index": t.hhb_index,
            "perfusion_index_pct": t.perfusion_index_pct,
            "imu_ax_g": t.imu_ax_g,
            "imu_ay_g": t.imu_ay_g,
            "imu_az_g": t.imu_az_g,
            "imu_motion_g": t.imu_motion_g,
            "motion_canceller_enabled": t.motion_canceller_enabled,
            "motion_rejection_db": t.motion_rejection_db,
            "motion_burst_active": t.motion_burst_active,
            "simulator_enabled": self.simulator_enabled,
            "peel_off_fault": self.simulator.peel_off_fault,
            "us_stiffness_kpa": t.us_stiffness_kpa,
            "battery_pct": t.battery_pct,
        }
