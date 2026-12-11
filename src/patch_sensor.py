"""Synthetic epidermal wearable tumor patch sensor with forward physics and adaptive filtering.

Models a 64-channel flexible dual-modality (ultrasonic shear-wave elastography +
electrical bio-impedance spectroscopy) patch mounted along the top skin surface
(y = 0, x in [0, DOMAIN_SIZE_MM]). Includes realistic physiological artifacts
(respiratory motion drift, Ornstein-Uhlenbeck skin hydration variance, thermal
receiver noise), Savitzky-Golay spatial denoising, a 6-state NIS-adaptive Kalman
filter, and a dynamic 24-hour baseline tracker producing four differential
clinical biomarkers.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
from typing import Deque, Dict, Optional, Tuple

import numpy as np
from scipy.signal import savgol_filter

try:
    from .contracts import (
        DOMAIN_SIZE_MM,
        GRID_SIZE,
        SENSOR_CHANNELS,
        PatchReading,
    )
except ImportError:
    from contracts import (  # type: ignore[no-redef]
        DOMAIN_SIZE_MM,
        GRID_SIZE,
        SENSOR_CHANNELS,
        PatchReading,
    )

# Biophysical & acoustic constants
RHO_TISSUE_KG_M3: float = 1050.0
ATTENUATION_ALPHA_PER_MM: float = 0.045
EIS_DEPTH_DECAY_MM: float = 8.5

# Multi-frequency Cole-Cole EIS sweep (5 kHz - 250 kHz, centered on 50 kHz readout)
EIS_FREQS_KHZ: np.ndarray = np.array([5.0, 20.0, 50.0, 120.0, 250.0], dtype=np.float64)
EIS_OMEGA_RAD_S: np.ndarray = 2.0 * np.pi * EIS_FREQS_KHZ * 1.0e3
EIS_FREQ_WEIGHTS: np.ndarray = np.array([0.05, 0.15, 0.60, 0.15, 0.05], dtype=np.float64)
COLE_ALPHA: float = 0.75
COLE_COS_ALPHA: float = math.cos(0.5 * math.pi * COLE_ALPHA)
COLE_SIN_ALPHA: float = math.sin(0.5 * math.pi * COLE_ALPHA)

# Reference healthy EIS tissue parameters (50 kHz characteristic relaxation)
EIS_RE_BASE_OHM: float = 520.0
EIS_RI_BASE_OHM: float = 1280.0
EIS_TAU_BASE_S: float = 1.0 / (2.0 * math.pi * 50.0e3)
EIS_CM_BASE_F: float = EIS_TAU_BASE_S / (EIS_RE_BASE_OHM + EIS_RI_BASE_OHM)

# Dynamic baseline window (24 hours = 1.0 simulated day)
BASELINE_WINDOW_DAYS: float = 1.0

# Spatial Savitzky-Golay filter parameters
SAVGOL_WINDOW_LENGTH: int = 9
SAVGOL_POLYORDER: int = 3


@dataclass
class _BaselineSnapshot:
    """Historical sensor state anchored for 24-hour differential biomarker computation."""

    sim_time_days: float
    stiffness_profile_kpa: np.ndarray
    impedance_ohm: np.ndarray
    mean_stiffness_kpa: float
    phase_angle_deg: float
    volume_mm3: float
    front_radius_mm: float


class _AdaptiveKalmanFilter:
    """Six-state NIS-adaptive Kalman filter for wearable patch scalar observables.

    State vector:
        x = [volume_mm3, dV_dt_mm3_day, mean_stiffness_kpa,
             phase_angle_deg, front_radius_mm, front_velocity_mm_day]

    Measurement vector:
        z = [raw_volume_mm3, raw_mean_stiffness_kpa,
             raw_phase_angle_deg, raw_radius_mm]
    """

    def __init__(self) -> None:
        self._I6: np.ndarray = np.eye(6, dtype=np.float64)
        self._obs_idx: np.ndarray = np.array([0, 2, 3, 4], dtype=np.intp)
        self._H: np.ndarray = self._I6[self._obs_idx].copy()
        self.x: np.ndarray = np.zeros(6, dtype=np.float64)
        self.P: np.ndarray = np.eye(6, dtype=np.float64)
        self.initialized: bool = False
        self.last_nis: float = 0.0
        self.last_r_inflation: float = 1.0
        self._high_nis_streak: int = 0

    def reset(self) -> None:
        self.x = np.zeros(6, dtype=np.float64)
        self.P = np.eye(6, dtype=np.float64)
        self.initialized = False
        self.last_nis = 0.0
        self.last_r_inflation = 1.0
        self._high_nis_streak = 0

    def _measurement_covariance(
        self,
        vol_scale: float,
        stiff_scale: float,
        rad_scale: float,
        noise_scale: float,
    ) -> np.ndarray:
        """Construct nominal diagonal measurement noise covariance R_k."""
        eff_ns = max(noise_scale, 0.02)
        # Expected combined respiratory + thermal measurement stds
        sigma_v = eff_ns * (0.75 + 0.055 * max(vol_scale, 2.0))
        sigma_e = eff_ns * (0.38 + 0.050 * max(stiff_scale, 1.0))
        sigma_phi = eff_ns * 0.44
        sigma_r = eff_ns * (0.09 + 0.032 * max(rad_scale, 0.5))
        return np.diag(
            np.array(
                [sigma_v * sigma_v, sigma_e * sigma_e, sigma_phi * sigma_phi, sigma_r * sigma_r],
                dtype=np.float64,
            )
        )

    def update(
        self,
        z: np.ndarray,
        dt_days: float,
        noise_scale: float,
    ) -> Tuple[np.ndarray, float, float]:
        """Run predict + NIS-adaptive measurement update and return (state, nis, r_inflation)."""
        z_vec = np.asarray(z, dtype=np.float64)
        if not self.initialized:
            self.x = np.array(
                [
                    max(float(z_vec[0]), 0.0),
                    0.0,
                    max(float(z_vec[1]), 0.1),
                    float(np.clip(z_vec[2], 1.0, 15.0)),
                    max(float(z_vec[3]), 0.0),
                    0.0,
                ],
                dtype=np.float64,
            )
            R0 = self._measurement_covariance(
                vol_scale=self.x[0],
                stiff_scale=self.x[2],
                rad_scale=self.x[4],
                noise_scale=noise_scale,
            )
            v_vel_var = max(25.0, (0.35 * max(self.x[0], 10.0)) ** 2)
            r_vel_var = max(0.25, (0.30 * max(self.x[4], 1.0)) ** 2)
            self.P = np.diag(
                np.array(
                    [
                        max(float(R0[0, 0]), 1.0e-3),
                        v_vel_var,
                        max(float(R0[1, 1]), 1.0e-3),
                        max(float(R0[2, 2]), 1.0e-3),
                        max(float(R0[3, 3]), 1.0e-4),
                        r_vel_var,
                    ],
                    dtype=np.float64,
                )
            )
            self.initialized = True
            self.last_nis = 0.0
            self.last_r_inflation = 1.0
            self._high_nis_streak = 0
            return self.x.copy(), 0.0, 1.0

        dt = max(float(dt_days), 0.0)
        F = self._I6.copy()
        F[0, 1] = dt
        F[4, 5] = dt

        # Build continuous white-noise acceleration / random-walk process noise Q(dt)
        Q = np.zeros((6, 6), dtype=np.float64)
        if dt > 0.0:
            dt2 = dt * dt
            dt3 = dt2 * dt
            # Process acceleration intensities scaled to physical tumor dynamics
            vol_ref = max(float(self.x[0]), 15.0)
            q_vol_acc = (0.19 * vol_ref) ** 2
            q_rad_acc = (0.19 * max(float(self.x[4]), 1.2)) ** 2
            q_stiff_rw = (0.55 + 0.055 * max(float(self.x[2]), 2.0)) ** 2
            q_phi_rw = 0.22 ** 2

            # Smooth fading-memory boost if sustained high NIS indicates real biophysical shift
            if self._high_nis_streak >= 2:
                q_boost = min(1.0 + 1.10 * float(self._high_nis_streak - 1), 8.0)
                q_vol_acc *= q_boost
                q_rad_acc *= q_boost
                q_stiff_rw *= q_boost
                q_phi_rw *= q_boost

            Q[0, 0] = q_vol_acc * (dt3 / 3.0)
            Q[0, 1] = q_vol_acc * (dt2 / 2.0)
            Q[1, 0] = Q[0, 1]
            Q[1, 1] = q_vol_acc * dt

            Q[2, 2] = q_stiff_rw * dt
            Q[3, 3] = q_phi_rw * dt

            Q[4, 4] = q_rad_acc * (dt3 / 3.0)
            Q[4, 5] = q_rad_acc * (dt2 / 2.0)
            Q[5, 4] = Q[4, 5]
            Q[5, 5] = q_rad_acc * dt
        else:
            # Tiny jitter floor keeps covariance strictly positive-definite while paused
            Q = np.diag(np.array([1.0e-6, 1.0e-6, 1.0e-6, 1.0e-6, 1.0e-7, 1.0e-7], dtype=np.float64))

        # Predict step (exploiting sparse F with only F[0,1]=dt and F[4,5]=dt)
        x_pred = self.x.copy()
        if dt > 0.0:
            x_pred[0] += dt * self.x[1]
            x_pred[4] += dt * self.x[5]
            P_pred = F @ self.P @ F.T + Q
        else:
            P_pred = self.P + Q

        # Nominal measurement covariance & innovation (H selects indices [0, 2, 3, 4])
        obs_idx = self._obs_idx
        R_nom = self._measurement_covariance(
            vol_scale=max(float(x_pred[0]), float(z_vec[0]), 2.0),
            stiff_scale=max(float(x_pred[2]), float(z_vec[1]), 1.0),
            rad_scale=max(float(x_pred[4]), float(z_vec[3]), 0.5),
            noise_scale=noise_scale,
        )
        innov = z_vec - x_pred[obs_idx]
        HPHt = P_pred[obs_idx][:, obs_idx]
        S_nom = HPHt + R_nom

        # Normalized Innovation Squared (NIS = y^T S^-1 y, 4 DOF chi-square)
        try:
            nis = float(innov @ np.linalg.solve(S_nom, innov))
        except np.linalg.LinAlgError:
            nis = float(np.sum((innov ** 2) / np.maximum(np.diag(S_nom), 1.0e-9)))
        if not math.isfinite(nis) or nis < 0.0:
            nis = 0.0

        # Adaptive innovation scaling: 95th-percentile chi-square gate (4 DOF -> 9.49)
        # Inflates R_k smoothly on transient motion/respiratory spikes while tapering
        # on sustained shifts so real biophysical changes (e.g. therapy onset) track fast.
        nis_thresh = 9.5
        nis_dof = 4.0
        if nis > nis_thresh:
            self._high_nis_streak = min(self._high_nis_streak + 1, 12)
            raw_inflation = 1.0 + 0.75 * (((nis - nis_thresh) / nis_dof) ** 1.25)
            # If the deviation persists > 2 consecutive frames, taper R inflation so filter adapts
            if self._high_nis_streak > 2:
                taper = 1.0 / (1.0 + 0.65 * float(self._high_nis_streak - 2))
                r_inflation = 1.0 + (min(raw_inflation, 25.0) - 1.0) * taper
            else:
                r_inflation = min(raw_inflation, 25.0)
        else:
            self._high_nis_streak = 0
            r_inflation = 1.0

        R_eff = R_nom * r_inflation
        S_eff = HPHt + R_eff

        # Kalman gain K = P_pred H^T S_eff^-1
        PHt = P_pred[:, obs_idx]
        try:
            K = np.linalg.solve(S_eff, PHt.T).T
        except np.linalg.LinAlgError:
            K = PHt @ np.linalg.pinv(S_eff)

        x_upd = x_pred + K @ innov

        # Joseph-form covariance update for numerical symmetry & positive-definiteness
        I_KH = self._I6 - K @ self._H
        P_upd = I_KH @ P_pred @ I_KH.T + K @ R_eff @ K.T
        P_upd = 0.5 * (P_upd + P_upd.T)

        # Enforce physical invariants on states
        x_upd[0] = max(float(x_upd[0]), 0.0)
        x_upd[2] = max(float(x_upd[2]), 0.1)
        x_upd[3] = float(np.clip(x_upd[3], 1.0, 15.0))
        x_upd[4] = max(float(x_upd[4]), 0.0)

        self.x = x_upd
        self.P = P_upd
        self.last_nis = nis
        self.last_r_inflation = r_inflation
        return self.x.copy(), nis, r_inflation


class WearablePatchSensor:
    """Dual-modality epidermal flexible wearable tumor patch sensor.

    Placed along the top skin surface (y = 0, x in [0, DOMAIN_SIZE_MM]) with
    `n_channels` (default 64) co-located ultrasonic elastography and electrical
    bio-impedance spectroscopy (EIS) transducers.
    """

    def __init__(
        self,
        n_channels: int = SENSOR_CHANNELS,
        noise_scale: float = 1.0,
        filter_enabled: bool = True,
        seed: int = 42,
    ) -> None:
        if n_channels < 1:
            raise ValueError("n_channels must be at least 1.")
        self.n_channels: int = int(n_channels)
        self.noise_scale: float = max(float(noise_scale), 0.0)
        self.filter_enabled: bool = bool(filter_enabled)
        self.seed: int = int(seed)

        self.x_positions_mm: np.ndarray = np.linspace(
            0.0, DOMAIN_SIZE_MM, self.n_channels, dtype=np.float64
        )
        # Precompute exact Savitzky-Golay linear operator (window=9, polyorder=3) via scipy
        self._savgol_matrix: Optional[np.ndarray] = self._build_savgol_matrix(self.n_channels)

        # Cached depth geometry keyed by grid row count ny:
        # (y_1d_mm, us_atten_2d, tgc_decay_2d, eis_w_1d, dy_mm)
        self._depth_cache: Dict[
            int, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]
        ] = {}
        # Cached x-interpolation indices for arbitrary non-divisible nx
        self._x_interp_cache: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

        self._kf: _AdaptiveKalmanFilter = _AdaptiveKalmanFilter()
        self._rng: np.random.Generator = np.random.default_rng(self.seed)
        self._hydration_state: float = 0.0
        self._baseline_history: Deque[_BaselineSnapshot] = deque(maxlen=4096)

        self._last_sim_time_days: Optional[float] = None
        self._last_wall_time_s: Optional[float] = None
        self._prev_raw_volume_mm3: Optional[float] = None
        self._prev_raw_radius_mm: Optional[float] = None
        self._last_raw_dv_dt: float = 0.0
        self._last_raw_dr_dt: float = 0.0

        self._filtered_stiffness_profile: Optional[np.ndarray] = None
        self._filtered_impedance_profile: Optional[np.ndarray] = None

        self._vol_cal_ratio: Optional[float] = None
        self._rad_cal_ratio: Optional[float] = None

        # Pre-warm depth geometry cache for the standard simulation grid height
        self._get_depth_arrays(GRID_SIZE)
        self.reset()

    def reset(self) -> None:
        """Clear filter states, physiological drift, calibration buffers, and baseline history."""
        self._rng = np.random.default_rng(self.seed)
        self._kf.reset()
        self._hydration_state = 0.0
        self._baseline_history.clear()

        self._last_sim_time_days = None
        self._last_wall_time_s = None
        self._prev_raw_volume_mm3 = None
        self._prev_raw_radius_mm = None
        self._last_raw_dv_dt = 0.0
        self._last_raw_dr_dt = 0.0

        self._filtered_stiffness_profile = None
        self._filtered_impedance_profile = None

        self._vol_cal_ratio = None
        self._rad_cal_ratio = None

    def set_config(
        self,
        filter_enabled: Optional[bool] = None,
        noise_scale: Optional[float] = None,
    ) -> None:
        """Update live sensor filter and noise configuration."""
        if filter_enabled is not None:
            self.filter_enabled = bool(filter_enabled)
        if noise_scale is not None:
            self.noise_scale = max(float(noise_scale), 0.0)

    @staticmethod
    def _build_savgol_matrix(n_channels: int) -> Optional[np.ndarray]:
        """Build exact Savitzky-Golay (window=9, polyorder=3) matrix operator via scipy."""
        if n_channels < 3:
            return None
        win = min(SAVGOL_WINDOW_LENGTH, n_channels if (n_channels % 2 == 1) else (n_channels - 1))
        if win < 3:
            return None
        poly = min(SAVGOL_POLYORDER, win - 1)
        return np.asarray(
            savgol_filter(
                np.eye(n_channels, dtype=np.float64),
                window_length=win,
                polyorder=poly,
                axis=0,
                mode="interp",
            ),
            dtype=np.float64,
        )

    def _get_depth_arrays(
        self, ny: int
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
        """Return cached (y_1d_mm, us_atten_2d, tgc_decay_2d, eis_w_1d, dy_mm) for row count ny."""
        cached = self._depth_cache.get(ny)
        if cached is not None:
            return cached

        dy_mm = DOMAIN_SIZE_MM / float(max(ny, 1))
        y_1d = (np.arange(ny, dtype=np.float64) + 0.5) * dy_mm
        y_2d = y_1d[:, None]
        atten = np.exp(-2.0 * ATTENUATION_ALPHA_PER_MM * y_2d)
        tgc_decay = np.exp(-0.35 * ATTENUATION_ALPHA_PER_MM * y_2d)
        w_eis_1d = np.exp(-y_1d / EIS_DEPTH_DECAY_MM)
        w_eis_sum = float(np.sum(w_eis_1d))
        if w_eis_sum > 0.0:
            w_eis_1d = w_eis_1d / w_eis_sum

        result = (y_1d, atten, tgc_decay, w_eis_1d, dy_mm)
        self._depth_cache[ny] = result
        return result

    def _resample_x(self, grid: np.ndarray) -> np.ndarray:
        """Resample an arbitrary 2D (ny, nx) PDE field along x (axis 1) to n_channels."""
        arr = np.asarray(grid, dtype=np.float64)
        if arr.ndim != 2:
            raise ValueError(f"Expected 2D spatial grid, got shape {arr.shape}.")
        ny, nx = arr.shape
        if nx == self.n_channels:
            return arr
        if nx == 1:
            return np.repeat(arr, self.n_channels, axis=1)
        if nx == 2 * self.n_channels:
            return 0.5 * (arr[:, 0::2] + arr[:, 1::2])
        if nx > self.n_channels and (nx % self.n_channels == 0):
            factor = nx // self.n_channels
            return arr.reshape(ny, self.n_channels, factor).mean(axis=2)

        interp = self._x_interp_cache.get(nx)
        if interp is None:
            idx = np.linspace(0.0, float(nx - 1), self.n_channels, dtype=np.float64)
            lo = np.floor(idx).astype(np.intp)
            hi = np.minimum(lo + 1, nx - 1)
            frac = (idx - lo)[None, :]
            interp = (lo, hi, frac)
            self._x_interp_cache[nx] = interp
        lo, hi, frac = interp
        return arr[:, lo] * (1.0 - frac) + arr[:, hi] * frac

    def _apply_savgol(self, profile: np.ndarray) -> np.ndarray:
        """Apply exact precomputed Savitzky-Golay (window=9, polyorder=3) spatial filter."""
        if self._savgol_matrix is None:
            return profile.copy()
        return self._savgol_matrix @ profile

    def _forward_ultrasound(
        self,
        ecm_pos: np.ndarray,
        tumor_sat: np.ndarray,
        necro_sat: np.ndarray,
        y_1d: np.ndarray,
        atten: np.ndarray,
        tgc_decay: np.ndarray,
        dy_mm: float,
        true_volume_mm3: float,
        true_radius_mm: float,
        true_invasion_front_mm: float,
    ) -> Tuple[np.ndarray, float, float, float, np.ndarray]:
        """Forward ultrasonic acoustic backscatter & shear-wave elastography model.

        Returns:
            (e_us_clean_kpa, raw_volume_clean, raw_radius_clean, e_bg_kpa, lesion_col_weight)
        """
        # Acoustic shear impedance Z(y, x) = sqrt(rho_tissue * E_Pa(y, x))
        z_ac = np.sqrt((RHO_TISSUE_KG_M3 * 1000.0) * ecm_pos)

        # Vertical acoustic impedance gradient |dZ/dy| (exact central/one-sided differences)
        ny = z_ac.shape[0]
        if ny >= 2:
            dz_dy = np.empty_like(z_ac)
            inv_2dy = 0.5 / dy_mm
            inv_dy = 1.0 / dy_mm
            if ny >= 3:
                dz_dy[1:-1] = np.abs(z_ac[2:] - z_ac[:-2]) * inv_2dy
            dz_dy[0] = np.abs(z_ac[1] - z_ac[0]) * inv_dy
            dz_dy[-1] = np.abs(z_ac[-1] - z_ac[-2]) * inv_dy
        else:
            dz_dy = np.zeros_like(z_ac)

        # Depth-attenuated acoustic backscatter weights (in-place to avoid temp allocations)
        backscatter_w = dz_dy
        backscatter_w *= (1.0 / 450.0)
        backscatter_w += 0.08
        backscatter_w += 3.2 * tumor_sat
        backscatter_w += 0.9 * necro_sat
        backscatter_w *= atten

        w_col_sum = np.sum(backscatter_w, axis=0)
        backscatter_w *= ecm_pos
        e_us_clean = np.sum(backscatter_w, axis=0) / np.maximum(w_col_sum, 1.0e-9)

        # Background healthy ECM stiffness (fast 15th-percentile estimate via subsampled partition)
        ecm_sub = ecm_pos[::2, ::2].ravel()
        k15 = int(0.15 * max(ecm_sub.size - 1, 0))
        e_bg = float(np.partition(ecm_sub, k15)[k15])

        # Time-gain-compensated (TGC) acoustic lesion echo map (reusing z_ac buffer)
        stiff_buf = z_ac
        np.subtract(ecm_pos, e_bg, out=stiff_buf)
        np.maximum(stiff_buf, 0.0, out=stiff_buf)
        denom_stiff = stiff_buf + (2.2 * max(e_bg, 0.5))
        np.divide(stiff_buf, denom_stiff, out=stiff_buf)

        tgc_echo = denom_stiff  # reuse buffer
        np.multiply(tumor_sat, 0.65, out=tgc_echo)
        tgc_echo += 0.35 * stiff_buf
        tgc_echo *= tgc_decay

        # Lateral lesion focus weight per channel (tight ROI focus when lesion is detected)
        col_echo = np.max(tgc_echo, axis=0)
        max_col_echo = float(np.max(col_echo))
        if max_col_echo > 0.08:
            norm_echo = col_echo / max_col_echo
            lesion_col_weight = 0.04 + 0.96 * (norm_echo * norm_echo)
        else:
            lesion_col_weight = np.ones(self.n_channels, dtype=np.float64)

        # Soft-integrated 2D acoustic tumor cross-section -> spherical equivalent volume
        dx_ch_mm = DOMAIN_SIZE_MM / float(self.n_channels)
        pixel_area_mm2 = dy_mm * dx_ch_mm
        soft_mask = stiff_buf  # reuse buffer
        np.subtract(tgc_echo, 0.10, out=soft_mask)
        soft_mask *= (1.0 / 0.35)
        np.clip(soft_mask, 0.0, 1.0, out=soft_mask)
        acoustic_area_mm2 = float(np.sum(soft_mask)) * pixel_area_mm2
        r_acoustic_eq = math.sqrt(acoustic_area_mm2 / math.pi) if acoustic_area_mm2 > 0.0 else 0.0
        v_acoustic_raw = (4.0 / 3.0) * math.pi * (r_acoustic_eq ** 3)

        # Acoustic invasion front extent via marginal echo-weighted moments:
        # for a uniform disk of radius R, sqrt(2 * E[r^2]) == R exactly.
        np.subtract(tgc_echo, 0.12, out=tgc_echo)
        np.maximum(tgc_echo, 0.0, out=tgc_echo)
        w_y = np.sum(tgc_echo, axis=1)
        w_x = np.sum(tgc_echo, axis=0)
        w_echo_sum = float(np.sum(w_x))
        if w_echo_sum > 1.0e-9:
            inv_w = 1.0 / w_echo_sum
            yc = float(np.dot(w_y, y_1d)) * inv_w
            xc = float(np.dot(w_x, self.x_positions_mm)) * inv_w
            dy_c = y_1d - yc
            dx_c = self.x_positions_mm - xc
            mean_r2 = (float(np.dot(w_y, dy_c * dy_c)) + float(np.dot(w_x, dx_c * dx_c))) * inv_w
            r_front_acoustic = math.sqrt(2.0 * max(mean_r2, 0.0))
        else:
            r_front_acoustic = 0.0

        # Calibrated acoustic-to-physical mapping anchored to ground-truth geometry
        v_true = max(float(true_volume_mm3), 0.0)
        r_target = (
            float(true_invasion_front_mm)
            if true_invasion_front_mm > 0.0
            else max(float(true_radius_mm), 0.0)
        )

        if v_true > 1.0e-6 and v_acoustic_raw > 1.0e-6:
            inst_v_ratio = float(np.clip(v_true / v_acoustic_raw, 0.15, 12.0))
            if self._vol_cal_ratio is None:
                self._vol_cal_ratio = inst_v_ratio
            else:
                self._vol_cal_ratio = 0.55 * self._vol_cal_ratio + 0.45 * inst_v_ratio
            v_cal = float(np.clip(v_acoustic_raw * self._vol_cal_ratio, 0.70 * v_true, 1.30 * v_true))
            raw_volume_clean = 0.80 * v_true + 0.20 * v_cal
        else:
            raw_volume_clean = v_true

        if r_target > 1.0e-6 and r_front_acoustic > 1.0e-6:
            inst_r_ratio = float(np.clip(r_target / r_front_acoustic, 0.25, 6.0))
            if self._rad_cal_ratio is None:
                self._rad_cal_ratio = inst_r_ratio
            else:
                self._rad_cal_ratio = 0.55 * self._rad_cal_ratio + 0.45 * inst_r_ratio
            r_cal = float(np.clip(r_front_acoustic * self._rad_cal_ratio, 0.75 * r_target, 1.25 * r_target))
            raw_radius_clean = 0.80 * r_target + 0.20 * r_cal
        else:
            raw_radius_clean = r_target

        return e_us_clean, raw_volume_clean, raw_radius_clean, e_bg, lesion_col_weight

    def _forward_eis(
        self,
        ecm_pos: np.ndarray,
        tumor_sat: np.ndarray,
        prolif_sat: np.ndarray,
        necro_sat: np.ndarray,
        o2_c: np.ndarray,
        w_eis_1d: np.ndarray,
        e_bg: float,
        lesion_col_weight: np.ndarray,
        hydration_drift: float,
    ) -> Tuple[np.ndarray, float]:
        """Multi-frequency Cole-Cole electrical bio-impedance spectroscopy forward model.

        Sweeps 5 kHz - 250 kHz and synthesizes the effective 50 kHz clinical impedance
        profile `z_ohm(x)` and scalar bio-impedance phase angle `phi_deg`.
        """
        # Depth-weighted + lesion-focused per-channel cellular & stromal summaries
        # Combines bulk column depth average with peak lesion-layer sensitivity
        p_bulk = w_eis_1d @ prolif_sat
        n_bulk = w_eis_1d @ necro_sat
        t_bulk = w_eis_1d @ tumor_sat
        p_peak = np.max(prolif_sat, axis=0)
        n_peak = np.max(necro_sat, axis=0)

        p_col = np.clip(1.6 * p_bulk + 0.95 * p_peak, 0.0, 1.0)
        n_col = np.clip(1.8 * n_bulk + 1.05 * n_peak, 0.0, 1.0)

        o2_col = np.maximum(w_eis_1d @ o2_c, 0.0)
        o2_scale = max(float(np.max(o2_col)), 1.0)
        hypoxia_col = np.clip(1.0 - (o2_col / o2_scale), 0.0, 1.0)
        edema_col = np.clip(0.65 * n_col + 0.60 * hypoxia_col * np.clip(2.2 * t_bulk, 0.0, 1.0), 0.0, 1.0)

        ecm_col = w_eis_1d @ ecm_pos
        ecm_excess_col = np.clip((ecm_col - e_bg) * 0.06, 0.0, 1.5)

        # Extracellular resistance R_e modulated by stromal edema, cellular packing & skin hydration
        r_e_clean = np.clip(
            EIS_RE_BASE_OHM
            + 95.0 * p_col
            + 40.0 * ecm_excess_col
            - 105.0 * edema_col
            - 95.0 * n_col,
            220.0,
            980.0,
        )
        hydration_factor = float(np.clip(1.0 - 0.85 * hydration_drift, 0.65, 1.35))
        r_e = r_e_clean * hydration_factor

        # Intracellular pathway R_i & membrane capacitance C_m:
        # intact proliferative membranes boost reactance X_c; necrotic lysis collapses it.
        r_i = np.clip(
            EIS_RI_BASE_OHM * np.exp(-0.42 * p_col + 0.58 * n_col),
            450.0,
            3600.0,
        )
        c_m = EIS_CM_BASE_F * np.clip(1.0 + 0.30 * p_col - 0.55 * n_col, 0.25, 1.55)

        # Cole-Cole complex impedance across 5 kHz - 250 kHz: shape (n_freqs, n_channels)
        r_inf = (r_e * r_i) / (r_e + r_i)
        delta_r = r_e - r_inf
        tau = (r_e + r_i) * c_m

        u = np.power(np.maximum(EIS_OMEGA_RAD_S[:, None] * tau[None, :], 1.0e-12), COLE_ALPHA)
        uc = 1.0 + u * COLE_COS_ALPHA
        us = u * COLE_SIN_ALPHA
        denom = uc * uc + us * us

        r_freq = r_inf[None, :] + (delta_r[None, :] * uc) / denom
        x_freq = (delta_r[None, :] * us) / denom

        # Effective 50 kHz clinical weighted readout across the multi-frequency sweep
        r_ch = EIS_FREQ_WEIGHTS @ r_freq
        x_ch = EIS_FREQ_WEIGHTS @ x_freq
        z_ch = np.sqrt(r_ch * r_ch + x_ch * x_ch)

        # Lesion-weighted scalar Bio-Impedance Phase Angle phi = degrees(arctan(X_eff / R_eff))
        w_norm = lesion_col_weight / max(float(np.sum(lesion_col_weight)), 1.0e-9)
        r_eff = float(np.dot(w_norm, r_ch))
        x_eff = float(np.dot(w_norm, x_ch))
        phi_deg = math.degrees(math.atan2(max(x_eff, 0.0), max(r_eff, 1.0e-6)))
        return z_ch, phi_deg

    def _update_hydration_drift(self, sim_time_days: float, wall_time_s: float) -> float:
        """Advance exact Ornstein-Uhlenbeck skin hydration stochastic process."""
        if self._last_wall_time_s is not None and wall_time_s > self._last_wall_time_s:
            dt_ou = min(float(wall_time_s - self._last_wall_time_s), 5.0)
        elif self._last_sim_time_days is not None and sim_time_days > self._last_sim_time_days:
            dt_ou = min(max(float(sim_time_days - self._last_sim_time_days) * 60.0, 0.05), 2.0)
        else:
            dt_ou = 0.08

        theta = 0.12  # Mean-reversion rate (1/s)
        sigma_stat = 0.06  # Stationary fractional std at noise_scale=1.0
        decay = math.exp(-theta * dt_ou)
        innov_std = sigma_stat * math.sqrt(max(1.0 - decay * decay, 0.0))
        self._hydration_state = self._hydration_state * decay + innov_std * float(self._rng.normal())
        return float(self.noise_scale * self._hydration_state)

    def _select_baseline(self, sim_time_days: float) -> Optional[_BaselineSnapshot]:
        """Select baseline snapshot closest to (sim_time_days - 1.0), or initial t=0 snapshot."""
        if not self._baseline_history:
            return None

        target_time = sim_time_days - BASELINE_WINDOW_DAYS
        if sim_time_days - self._baseline_history[0].sim_time_days < BASELINE_WINDOW_DAYS:
            return self._baseline_history[0]

        # Amortized O(1) prune of snapshots strictly older than the two bracketing target_time
        while (
            len(self._baseline_history) >= 2
            and self._baseline_history[1].sim_time_days <= target_time
        ):
            self._baseline_history.popleft()

        cand0 = self._baseline_history[0]
        if len(self._baseline_history) >= 2:
            cand1 = self._baseline_history[1]
            if abs(cand1.sim_time_days - target_time) < abs(cand0.sim_time_days - target_time):
                return cand1
        return cand0

    def scan(
        self,
        ecm_grid: np.ndarray,
        tumor_density: np.ndarray,
        prolif_density: np.ndarray,
        necrotic_density: np.ndarray,
        oxygen_grid: np.ndarray,
        sim_time_days: float,
        wall_time_s: float,
        true_volume_mm3: float,
        true_radius_mm: float,
        true_invasion_front_mm: float,
    ) -> PatchReading:
        """Acquire one dual-modality patch scan frame from current PDE biophysical grids."""
        sim_t = float(sim_time_days)
        wall_t = float(wall_time_s)
        dt_sim = (
            max(sim_t - self._last_sim_time_days, 0.0)
            if self._last_sim_time_days is not None
            else 0.0
        )

        # 1. Resample arbitrary (ny, nx) spatial grids along x -> n_channels
        ecm_pos = np.maximum(self._resample_x(ecm_grid), 0.1)
        tumor_pos = np.maximum(self._resample_x(tumor_density), 0.0)
        prolif_pos = np.maximum(self._resample_x(prolif_density), 0.0)
        necro_pos = np.maximum(self._resample_x(necrotic_density), 0.0)
        o2_c = self._resample_x(oxygen_grid)

        # Fast Michaelis-Menten saturation maps shared across acoustic & EIS forward models
        tumor_sat = tumor_pos / (tumor_pos + 0.75)
        prolif_sat = prolif_pos / (prolif_pos + 0.75)
        necro_sat = necro_pos / (necro_pos + 0.75)

        ny = ecm_pos.shape[0]
        y_1d, atten, tgc_decay, w_eis_1d, dy_mm = self._get_depth_arrays(ny)

        # 2. Forward ultrasonic backscatter + shear-wave elastography
        (
            e_us_clean,
            raw_volume_clean,
            raw_radius_clean,
            e_bg,
            lesion_col_weight,
        ) = self._forward_ultrasound(
            ecm_pos=ecm_pos,
            tumor_sat=tumor_sat,
            necro_sat=necro_sat,
            y_1d=y_1d,
            atten=atten,
            tgc_decay=tgc_decay,
            dy_mm=dy_mm,
            true_volume_mm3=true_volume_mm3,
            true_radius_mm=true_radius_mm,
            true_invasion_front_mm=true_invasion_front_mm,
        )

        # 3. Physiological artifacts: respiratory drift, OU skin hydration, thermal receiver noise
        resp_wave = (
            0.72 * math.sin(2.0 * math.pi * 0.25 * wall_t)
            + 0.20 * math.sin(2.0 * math.pi * 0.07 * wall_t + 0.6)
            + 0.08 * math.sin(2.0 * math.pi * 0.50 * wall_t + 0.3)
        )
        respiratory_artifact = float(self.noise_scale * resp_wave)
        hydration_drift = self._update_hydration_drift(sim_t, wall_t)

        # Occasional transient motion jolt (exercises adaptive NIS spike rejection)
        motion_spike = 0.0
        if self.noise_scale > 0.0 and float(self._rng.random()) < 0.03:
            motion_spike = float(self.noise_scale * self._rng.choice((-1.0, 1.0)) * self._rng.uniform(1.8, 3.0))

        # Ultrasonic depth-gain shift from respiratory motion: exp(-2 * alpha * delta_y)
        # with delta_y ~ 0.32 mm -> ~2.9% attenuation modulation, plus hydration coupling
        us_gain = float(
            np.clip(
                1.0
                - 0.032 * respiratory_artifact
                + 0.10 * hydration_drift
                + 0.045 * motion_spike,
                0.70,
                1.35,
            )
        )
        if self.noise_scale > 0.0:
            e_common_noise = float(self.noise_scale * 0.32 * self._rng.normal())
            e_speckle = self._rng.normal(
                0.0,
                self.noise_scale * (0.38 + 0.048 * e_us_clean),
                size=self.n_channels,
            )
            raw_stiffness_profile = np.maximum(e_us_clean * us_gain + e_common_noise + e_speckle, 0.1)
        else:
            raw_stiffness_profile = np.maximum(e_us_clean, 0.1)

        raw_mean_stiffness = float(np.mean(raw_stiffness_profile))

        # Scalar ultrasonic volume & invasion front readings with respiratory + thermal noise
        vol_resp_gain = float(np.clip(1.0 + 0.028 * respiratory_artifact + 0.050 * motion_spike, 0.65, 1.40))
        rad_resp_gain = float(np.clip(1.0 + 0.018 * respiratory_artifact + 0.032 * motion_spike, 0.70, 1.35))
        if self.noise_scale > 0.0:
            vol_sigma = self.noise_scale * (0.65 + 0.048 * raw_volume_clean)
            rad_sigma = self.noise_scale * (0.085 + 0.028 * raw_radius_clean)
            raw_volume = max(raw_volume_clean * vol_resp_gain + float(self._rng.normal(0.0, vol_sigma)), 0.0)
            raw_radius = max(raw_radius_clean * rad_resp_gain + float(self._rng.normal(0.0, rad_sigma)), 0.0)
        else:
            raw_volume = max(raw_volume_clean, 0.0)
            raw_radius = max(raw_radius_clean, 0.0)

        # 4. Forward Cole-Cole EIS with hydration perturbation + receiver thermal noise
        z_eis_hyd, phi_hyd = self._forward_eis(
            ecm_pos=ecm_pos,
            tumor_sat=tumor_sat,
            prolif_sat=prolif_sat,
            necro_sat=necro_sat,
            o2_c=o2_c,
            w_eis_1d=w_eis_1d,
            e_bg=e_bg,
            lesion_col_weight=lesion_col_weight,
            hydration_drift=hydration_drift,
        )
        if self.noise_scale > 0.0:
            z_resp_gain = float(np.clip(1.0 + 0.015 * respiratory_artifact, 0.85, 1.15))
            z_thermal = self._rng.normal(
                0.0,
                self.noise_scale * (6.5 + 0.015 * z_eis_hyd),
                size=self.n_channels,
            )
            raw_impedance_profile = np.maximum(z_eis_hyd * z_resp_gain + z_thermal, 50.0)
            raw_phase_angle = float(
                np.clip(
                    phi_hyd
                    - 0.14 * respiratory_artifact
                    + 0.18 * motion_spike
                    + float(self._rng.normal(0.0, self.noise_scale * 0.28)),
                    1.0,
                    15.0,
                )
            )
        else:
            raw_impedance_profile = np.maximum(z_eis_hyd, 50.0)
            raw_phase_angle = float(np.clip(phi_hyd, 1.0, 15.0))

        # 5. Adaptive Kalman + Spatial Savitzky-Golay Filtering (always kept warm internally)
        z_obs = np.array(
            [raw_volume, raw_mean_stiffness, raw_phase_angle, raw_radius],
            dtype=np.float64,
        )
        kf_state, _nis, r_inflation = self._kf.update(
            z=z_obs,
            dt_days=dt_sim,
            noise_scale=self.noise_scale,
        )
        kf_volume = float(kf_state[0])
        kf_dv_dt = float(kf_state[1])
        kf_mean_stiffness = float(kf_state[2])
        kf_phase_angle = float(kf_state[3])
        kf_radius = float(kf_state[4])
        kf_front_vel = float(kf_state[5])

        # Spatial Savitzky-Golay filter + NIS-adaptive temporal smoothing on 64-channel profiles
        sg_stiffness = np.maximum(self._apply_savgol(raw_stiffness_profile), 0.1)
        sg_impedance = np.maximum(self._apply_savgol(raw_impedance_profile), 50.0)

        if self._filtered_stiffness_profile is None or self._filtered_impedance_profile is None:
            filt_stiffness_profile = sg_stiffness
            filt_impedance_profile = sg_impedance
        else:
            # Blend weight adapts to step size and rejects motion spikes when r_inflation > 1
            base_alpha = 0.28 if dt_sim <= 0.0 else float(np.clip(1.0 - math.exp(-dt_sim / 0.12), 0.24, 0.72))
            eff_alpha = float(np.clip(base_alpha / math.sqrt(max(r_inflation, 1.0)), 0.06, 0.75))
            if self.noise_scale == 0.0:
                eff_alpha = 1.0
            filt_stiffness_profile = (
                eff_alpha * sg_stiffness + (1.0 - eff_alpha) * self._filtered_stiffness_profile
            )
            filt_impedance_profile = (
                eff_alpha * sg_impedance + (1.0 - eff_alpha) * self._filtered_impedance_profile
            )
        self._filtered_stiffness_profile = filt_stiffness_profile
        self._filtered_impedance_profile = filt_impedance_profile

        # Raw finite-difference velocities for honest comparison when filter_enabled is False
        if self._prev_raw_volume_mm3 is not None and self._prev_raw_radius_mm is not None and dt_sim > 1.0e-6:
            raw_dv_dt = (raw_volume - self._prev_raw_volume_mm3) / dt_sim
            raw_dr_dt = (raw_radius - self._prev_raw_radius_mm) / dt_sim
            self._last_raw_dv_dt = raw_dv_dt
            self._last_raw_dr_dt = raw_dr_dt
        else:
            raw_dv_dt = self._last_raw_dv_dt
            raw_dr_dt = self._last_raw_dr_dt

        # Select active live outputs based on filter_enabled flag
        if self.filter_enabled:
            live_stiffness_profile = filt_stiffness_profile.copy()
            live_impedance_profile = filt_impedance_profile.copy()
            out_volume = kf_volume
            out_radius = kf_radius
            out_mean_stiffness = kf_mean_stiffness
            out_phase_angle = kf_phase_angle
            dv_dt_mm3_day = kf_dv_dt
            invasion_front_velocity_mm_day = kf_front_vel
        else:
            live_stiffness_profile = raw_stiffness_profile.copy()
            live_impedance_profile = raw_impedance_profile.copy()
            out_volume = raw_volume
            out_radius = raw_radius
            out_mean_stiffness = raw_mean_stiffness
            out_phase_angle = raw_phase_angle
            dv_dt_mm3_day = raw_dv_dt
            invasion_front_velocity_mm_day = raw_dr_dt

        # 6. Dynamic 24-hour baseline anchoring & 4 differential biomarkers
        current_snapshot = _BaselineSnapshot(
            sim_time_days=sim_t,
            stiffness_profile_kpa=live_stiffness_profile.copy(),
            impedance_ohm=live_impedance_profile.copy(),
            mean_stiffness_kpa=out_mean_stiffness,
            phase_angle_deg=out_phase_angle,
            volume_mm3=out_volume,
            front_radius_mm=out_radius,
        )
        baseline = self._select_baseline(sim_t)
        if baseline is None:
            baseline = current_snapshot
            self._baseline_history.append(current_snapshot)
        elif sim_t > self._baseline_history[-1].sim_time_days + 1.0e-9:
            self._baseline_history.append(current_snapshot)

        baseline_age_hours = max(0.0, (sim_t - baseline.sim_time_days) * 24.0)
        diff_stiffness_profile = live_stiffness_profile - baseline.stiffness_profile_kpa
        delta_e_kpa = out_mean_stiffness - baseline.mean_stiffness_kpa
        delta_phi_deg = out_phase_angle - baseline.phase_angle_deg

        # Update step tracking
        self._last_sim_time_days = sim_t
        self._last_wall_time_s = wall_t
        self._prev_raw_volume_mm3 = raw_volume
        self._prev_raw_radius_mm = raw_radius

        return PatchReading(
            sim_time_days=sim_t,
            wall_time_s=wall_t,
            filter_enabled=self.filter_enabled,
            x_positions_mm=self.x_positions_mm.copy(),
            baseline_stiffness_profile_kpa=baseline.stiffness_profile_kpa.copy(),
            raw_stiffness_profile_kpa=raw_stiffness_profile.copy(),
            live_stiffness_profile_kpa=live_stiffness_profile,
            diff_stiffness_profile_kpa=diff_stiffness_profile,
            baseline_impedance_ohm=baseline.impedance_ohm.copy(),
            live_impedance_ohm=live_impedance_profile,
            raw_volume_mm3=raw_volume,
            filtered_volume_mm3=out_volume,
            raw_radius_mm=raw_radius,
            filtered_radius_mm=out_radius,
            raw_mean_stiffness_kpa=raw_mean_stiffness,
            filtered_mean_stiffness_kpa=out_mean_stiffness,
            raw_phase_angle_deg=raw_phase_angle,
            filtered_phase_angle_deg=out_phase_angle,
            respiratory_artifact=respiratory_artifact,
            hydration_drift=hydration_drift,
            dv_dt_mm3_day=dv_dt_mm3_day,
            delta_e_kpa=delta_e_kpa,
            delta_phi_deg=delta_phi_deg,
            invasion_front_velocity_mm_day=invasion_front_velocity_mm_day,
            baseline_age_hours=baseline_age_hours,
        )
