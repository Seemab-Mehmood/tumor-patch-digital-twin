"""Online biophysical parameter estimation, 14-day forecasting, and resistance detection.

Implements a coupled Hybrid Gompertzian volumetric growth and Fisher-Kolmogorov
(Fisher-KPP) traveling invasion front forward model, paired with a 4-state
Extended Kalman Filter (EKF) fused with windowed regularized nonlinear least
squares (NLS), deterministic quasi-Monte Carlo 95% confidence forecasting, and
an automated treatment resistance / hyper-progression divergence detector.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import least_squares
from scipy.special import ndtri

try:
    from .contracts import (
        CARRYING_CAPACITY_MM3,
        PatchReading,
        PredictionState,
        ResistanceAlert,
    )
except ImportError:
    from contracts import (  # type: ignore[no-redef]
        CARRYING_CAPACITY_MM3,
        PatchReading,
        PredictionState,
        ResistanceAlert,
    )

# Parameter safety bounds
RHO_MIN: float = 0.005
RHO_MAX: float = 1.5
D_MIN: float = 0.001
D_MAX: float = 2.0
VOLUME_MIN_MM3: float = 1e-3
RADIUS_MIN_MM: float = 1e-3

# Forecast configuration
FORECAST_HORIZON_DAYS: float = 14.0
FORECAST_STEP_DAYS: float = 0.5
FORECAST_STEPS: int = 29  # 0.0, 0.5, ..., 14.0 days
FORECAST_ENSEMBLE_SIZE: int = 64

# Therapy regression expectations (day^-1 per unit intensity)
KAPPA_TARGETED_THERAPY: float = 0.14
KAPPA_IMMUNE_CHECKPOINT: float = 0.10

# Preallocated state-covariance diagonal bounds [V, R, rho, D]
_COV_MIN_VAR: np.ndarray = np.array([1.0, 1e-4, 4e-5, 1e-5], dtype=np.float64)
_EYE4: np.ndarray = np.eye(4, dtype=np.float64)


def _warmup_optimizer() -> None:
    """Trigger one-time SciPy TRF lazy imports at module load rather than first update."""
    try:
        least_squares(
            lambda x: x,
            np.array([0.5, 0.5], dtype=np.float64),
            jac=lambda x: np.eye(2, dtype=np.float64),
            bounds=(np.array([0.0, 0.0]), np.array([1.0, 1.0])),
            method="trf",
            loss="soft_l1",
            max_nfev=2,
        )
    except Exception:
        pass


_warmup_optimizer()


def _phi_exp(z: float) -> float:
    """Evaluate (1 - exp(-z)) / z accurately for all real z, including z -> 0."""
    if abs(z) < 1e-8:
        return 1.0 - 0.5 * z + (z * z) / 6.0
    return -math.expm1(-z) / z


def _phi_exp_vec(z: np.ndarray) -> np.ndarray:
    """Vectorized evaluation of (1 - exp(-z)) / z safe near z = 0."""
    z_arr = np.asarray(z, dtype=np.float64)
    small = np.abs(z_arr) < 1e-8
    safe_z = np.where(small, 1.0, z_arr)
    return np.where(
        small,
        1.0 - 0.5 * z_arr + (z_arr * z_arr) / 6.0,
        -np.expm1(-safe_z) / safe_z,
    )


def gompertz_step(
    V: float,
    rho: float,
    dt: float,
    K: float = CARRYING_CAPACITY_MM3,
    kappa_tx: float = 0.0,
) -> float:
    """Advance tumor volume V over duration dt under the Gompertzian burden law.

    Solves ``dV/dt = rho * V * ln(K / V) - kappa_tx * V`` using exact analytical
    closed-form integration in log-volume space, guaranteeing machine-precision
    accuracy and strict positivity for all ``V > 0`` and ``dt >= 0``.
    """
    V_safe = max(float(V), 1e-6)
    K_safe = max(float(K), 1e-3)
    dt_val = float(dt)
    if dt_val <= 0.0:
        return V_safe

    rho_val = max(float(rho), 0.0)
    kappa_val = float(kappa_tx)

    if kappa_val == 0.0:
        if rho_val == 0.0:
            return V_safe
        log_v_next = math.log(K_safe) + math.log(V_safe / K_safe) * math.exp(
            -rho_val * dt_val
        )
    else:
        phi = _phi_exp(rho_val * dt_val)
        log_v_next = math.log(V_safe) + (
            rho_val * math.log(K_safe / V_safe) - kappa_val
        ) * dt_val * phi

    max_log_v = math.log(max(K_safe * 5.0, V_safe * 5.0, 1e6))
    log_v_next = min(max(log_v_next, -14.0), max_log_v)
    return max(math.exp(log_v_next), 1e-6)


def fisher_kpp_velocity(rho: float, D: float) -> float:
    """Compute Fisher-Kolmogorov traveling invasion front speed ``2 * sqrt(D * rho)``."""
    return float(2.0 * np.sqrt(max(float(D), 1e-8) * max(float(rho), 1e-8)))


def simulate_biophysical_trajectory(
    rho: float,
    D: float,
    V0: float,
    R0: float,
    times_days: np.ndarray,
    K: float = CARRYING_CAPACITY_MM3,
    kappa_tx: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Integrate coupled Gompertz volume and Fisher-KPP radius at ``times_days``.

    Initial condition ``(V0, R0)`` applies at ``times_days[0]``.
    """
    t = np.asarray(times_days, dtype=np.float64).ravel()
    if t.size == 0:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)

    V0_safe = max(float(V0), 1e-6)
    R0_safe = max(float(R0), 1e-6)
    K_safe = max(float(K), 1e-3)
    rho_val = max(float(rho), 0.0)
    D_val = max(float(D), 1e-8)
    kappa_val = float(kappa_tx)

    if t.size == 1:
        return (
            np.array([V0_safe], dtype=np.float64),
            np.array([R0_safe], dtype=np.float64),
        )

    dt_from_start = np.maximum(t - t[0], 0.0)
    max_log_v = math.log(max(K_safe * 5.0, V0_safe * 5.0, 1e6))

    if kappa_val == 0.0:
        if rho_val == 0.0:
            V_traj = np.full(t.shape, V0_safe, dtype=np.float64)
        else:
            log_v = math.log(K_safe) + math.log(V0_safe / K_safe) * np.exp(
                -rho_val * dt_from_start
            )
            V_traj = np.maximum(np.exp(np.clip(log_v, -14.0, max_log_v)), 1e-6)
        v_front = fisher_kpp_velocity(rho_val, D_val)
        R_traj = np.maximum(R0_safe + v_front * dt_from_start, 1e-6)
        return V_traj, R_traj

    # Exact closed-form Gompertz with therapeutic regression term
    phi = _phi_exp_vec(rho_val * dt_from_start)
    log_v = math.log(V0_safe) + (
        rho_val * math.log(K_safe / V0_safe) - kappa_val
    ) * dt_from_start * phi
    V_traj = np.maximum(np.exp(np.clip(log_v, -14.0, max_log_v)), 1e-6)

    # Consistent invasion front radius under active therapy
    R_traj = np.empty(t.shape, dtype=np.float64)
    R_traj[0] = R0_safe
    for i in range(1, t.size):
        dt_i = max(float(t[i] - t[i - 1]), 0.0)
        if dt_i <= 0.0:
            R_traj[i] = R_traj[i - 1]
            continue
        v_prev = float(V_traj[i - 1])
        v_curr = float(V_traj[i])
        if v_curr < v_prev:
            # Tumor regressing: contract radius consistently with V^(1/3)
            R_traj[i] = max(
                1e-6, R_traj[i - 1] * ((v_curr / max(v_prev, 1e-6)) ** (1.0 / 3.0))
            )
        else:
            # Net growth despite therapy: attenuate proliferation driving Fisher-KPP
            v_mid = 0.5 * (v_prev + v_curr)
            log_k_v = max(math.log(K_safe / max(v_mid, 1e-6)), 1.0)
            rho_eff = max(rho_val - kappa_val / log_k_v, 1e-8)
            R_traj[i] = max(
                1e-6, R_traj[i - 1] + fisher_kpp_velocity(rho_eff, D_val) * dt_i
            )
    return V_traj, R_traj


@dataclass
class _BaselineSnapshot:
    """Past untreated forecast anchor used to detect unpredicted hyper-progression."""

    sim_time_days: float
    volume_mm3: float
    rho: float
    rho_std: float


def _halton_sequence(
    n_samples: int, bases: Tuple[int, ...], start_index: int
) -> np.ndarray:
    """Deterministic low-discrepancy Halton sequence in (0, 1)^d."""
    dim = len(bases)
    out = np.empty((n_samples, dim), dtype=np.float64)
    for j, base in enumerate(bases):
        inv_base = 1.0 / base
        for i in range(n_samples):
            idx = start_index + i
            f = inv_base
            r = 0.0
            while idx > 0:
                r += f * (idx % base)
                idx //= base
                f *= inv_base
            out[i, j] = r
    return out


class BiophysicalPredictor:
    """Real-time hybrid EKF + windowed NLS tumor digital twin estimator.

    Tracks state vector ``x = [V, R, rho, D]^T`` online, generates smooth 14-day
    quasi-Monte Carlo forecasts with 95% confidence bounds, and detects
    treatment resistance / unpredicted hyper-progression.
    """

    def __init__(
        self,
        carrying_capacity_mm3: float = CARRYING_CAPACITY_MM3,
        initial_rho: float = 0.15,
        initial_D: float = 0.04,
        seed: int = 42,
    ) -> None:
        self.carrying_capacity_mm3: float = max(float(carrying_capacity_mm3), 10.0)
        self._initial_rho: float = float(np.clip(initial_rho, RHO_MIN, RHO_MAX))
        self._initial_D: float = float(np.clip(initial_D, D_MIN, D_MAX))
        self._seed: int = int(seed)

        # Sliding window & NLS settings
        self._window_max_len: int = 80
        self._nls_min_samples: int = 12
        self._nls_interval: int = 5

        # Fixed forecast grid: 29 points [0.0, 0.5, ..., 14.0]
        self._forecast_dt_grid: np.ndarray = np.linspace(
            0.0, FORECAST_HORIZON_DAYS, FORECAST_STEPS, dtype=np.float64
        )
        # Precomputed deterministic whitened Sobol normal ensemble (64 x 4)
        self._ensemble_z: np.ndarray = self._build_quasi_normal_samples(
            FORECAST_ENSEMBLE_SIZE, self._seed
        )

        self.reset()

    def reset(
        self,
        initial_rho: Optional[float] = None,
        initial_D: Optional[float] = None,
    ) -> None:
        """Reset filter state, history window, and alert trackers."""
        if initial_rho is not None:
            self._initial_rho = float(np.clip(initial_rho, RHO_MIN, RHO_MAX))
        if initial_D is not None:
            self._initial_D = float(np.clip(initial_D, D_MIN, D_MAX))

        # State x = [V, R, rho, D]^T
        self._x: np.ndarray = np.array(
            [100.0, 2.5, self._initial_rho, self._initial_D], dtype=np.float64
        )
        self._P: np.ndarray = np.diag([400.0, 0.25, 0.22**2, 0.14**2]).astype(
            np.float64
        )
        self._initialized: bool = False
        self._last_time_days: Optional[float] = None
        self._step_count: int = 0
        self._regime_step_count: int = 0

        # Sliding window for current regime NLS fusion (preallocated zero-copy buffers)
        self._win_len: int = 0
        self._win_t: np.ndarray = np.empty(self._window_max_len, dtype=np.float64)
        self._win_V: np.ndarray = np.empty(self._window_max_len, dtype=np.float64)
        self._win_R: np.ndarray = np.empty(self._window_max_len, dtype=np.float64)
        self._win_dv: np.ndarray = np.empty(self._window_max_len, dtype=np.float64)
        self._win_vf: np.ndarray = np.empty(self._window_max_len, dtype=np.float64)
        self._win_ekf_V: np.ndarray = np.empty(self._window_max_len, dtype=np.float64)
        self._last_nls_v0: Optional[float] = None
        self._last_nls_t0: Optional[float] = None

        # Therapy resistance tracker
        self._tx_active: bool = False
        self._tx_start_day: Optional[float] = None
        self._tx_start_volume: Optional[float] = None
        self._tx_expected_volume: Optional[float] = None
        self._tx_last_day: Optional[float] = None
        self._tx_watch_streak: int = 0
        self._tx_critical_streak: int = 0
        self._tx_detected_at_day: Optional[float] = None

        # Untreated hyper-progression tracker
        self._baseline_history: Deque[_BaselineSnapshot] = deque(maxlen=120)
        self._hyper_streak: int = 0
        self._hyper_detected_at_day: Optional[float] = None

    @staticmethod
    def _build_quasi_normal_samples(n_samples: int, seed: int) -> np.ndarray:
        """Build a zero-mean, unit-covariance deterministic quasi-normal ensemble."""
        start_idx = 17 + (abs(int(seed)) % 997)
        u = _halton_sequence(n_samples, (2, 3, 5, 7), start_idx)
        u = np.clip(u, 1e-4, 1.0 - 1e-4)
        z = np.asarray(ndtri(u), dtype=np.float64)
        z -= np.mean(z, axis=0, keepdims=True)
        cov = np.cov(z, rowvar=False)
        try:
            chol = np.linalg.cholesky(cov + 1e-12 * _EYE4)
            z = np.linalg.solve(chol, z.T).T
        except np.linalg.LinAlgError:
            std = np.maximum(np.std(z, axis=0, keepdims=True), 1e-6)
            z = z / std
        return z

    @staticmethod
    def _sanitize_float(value: float, fallback: float) -> float:
        """Return finite float or fallback."""
        val = float(value)
        return val if math.isfinite(val) else float(fallback)

    def _clamp_state(self, x: np.ndarray) -> np.ndarray:
        """Clamp state vector into valid biophysical bounds."""
        K = self.carrying_capacity_mm3
        out = np.asarray(x, dtype=np.float64).copy()
        out[0] = float(np.clip(out[0], VOLUME_MIN_MM3, max(5.0 * K, 1e5)))
        out[1] = float(np.clip(out[1], RADIUS_MIN_MM, 100.0))
        out[2] = float(np.clip(out[2], RHO_MIN, RHO_MAX))
        out[3] = float(np.clip(out[3], D_MIN, D_MAX))
        return out

    def _stabilize_covariance(self, P: np.ndarray) -> np.ndarray:
        """Symmetrize covariance and enforce diagonal variance bounds quickly."""
        P_sym = 0.5 * (P + P.T)
        if not np.all(np.isfinite(P_sym)):
            return np.diag([100.0, 0.1, 0.05**2, 0.03**2]).astype(np.float64)

        max_v_var = max(self.carrying_capacity_mm3**2, 1e6)
        max_vars = (max_v_var, 100.0, 1.0, 1.0)
        for i in range(4):
            d_i = float(P_sym[i, i])
            if d_i < _COV_MIN_VAR[i]:
                P_sym[i, i] = _COV_MIN_VAR[i]
            elif d_i > max_vars[i]:
                scale = math.sqrt(max_vars[i] / d_i)
                P_sym[i, :] *= scale
                P_sym[:, i] *= scale
        return 0.5 * (P_sym + P_sym.T)

    def _safe_cholesky(self, P: np.ndarray) -> np.ndarray:
        """Return Cholesky factor of P, repairing near-singular matrices via eigh."""
        try:
            return np.linalg.cholesky(P)
        except np.linalg.LinAlgError:
            eigvals, eigvecs = np.linalg.eigh(0.5 * (P + P.T))
            max_v_var = max(self.carrying_capacity_mm3**2, 1e6)
            eigvals = np.clip(eigvals, 1e-6, max_v_var)
            P_pd = (eigvecs * eigvals) @ eigvecs.T
            for i in range(4):
                if P_pd[i, i] < _COV_MIN_VAR[i]:
                    P_pd[i, i] = _COV_MIN_VAR[i]
            self._P = 0.5 * (P_pd + P_pd.T)
            try:
                return np.linalg.cholesky(self._P)
            except np.linalg.LinAlgError:
                return np.diag(np.sqrt(np.maximum(np.diag(self._P), 1e-8)))

    def _ekf_predict(self, dt: float) -> None:
        """Advance EKF mean and covariance by dt days with analytical Jacobian F_k."""
        if dt <= 1e-12:
            return

        K = self.carrying_capacity_mm3
        V, R, rho, D = (
            float(self._x[0]),
            float(self._x[1]),
            float(self._x[2]),
            float(self._x[3]),
        )

        # State transition f(x, dt)
        V_next = gompertz_step(V, rho, dt, K=K, kappa_tx=0.0)
        v_front = fisher_kpp_velocity(rho, D)
        R_next = max(RADIUS_MIN_MM, R + v_front * dt)
        x_pred = self._clamp_state(np.array([V_next, R_next, rho, D], dtype=np.float64))

        # Analytical transition Jacobian F_k = df/dx
        exp_term = math.exp(-rho * dt)
        log_k_v = math.log(K / max(V, 1e-6))
        dV_dV = (V_next / max(V, 1e-6)) * exp_term
        dV_drho = V_next * log_k_v * dt * exp_term

        rho_s = max(rho, 1e-8)
        D_s = max(D, 1e-8)
        dR_drho = math.sqrt(D_s / rho_s) * dt
        dR_dD = math.sqrt(rho_s / D_s) * dt

        F = np.array(
            [
                [dV_dV, 0.0, dV_drho, 0.0],
                [0.0, 1.0, dR_drho, dR_dD],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )

        # Scale-aware process noise Q(dt): slow random walk on (rho, D)
        q_V = (max(1.0, 0.008 * V) ** 2) * dt
        q_R = (0.012**2) * dt
        q_rho = (0.012**2) * dt
        q_D = (0.008**2) * dt
        Q = np.diag([q_V, q_R, q_rho, q_D]).astype(np.float64)

        self._x = x_pred
        self._P = self._stabilize_covariance(F @ self._P @ F.T + Q)

    def _observation_model(
        self, x: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Compute observation prediction h(x) and analytical Jacobian H_k = dh/dx."""
        K = self.carrying_capacity_mm3
        V = max(float(x[0]), 1e-6)
        R = max(float(x[1]), 1e-6)
        rho = max(float(x[2]), 1e-8)
        D = max(float(x[3]), 1e-8)

        log_k_v = math.log(K / V)
        dv_pred = rho * V * log_k_v
        vf_pred = 2.0 * math.sqrt(D * rho)

        h = np.array([V, R, dv_pred, vf_pred], dtype=np.float64)
        H = np.array(
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [rho * (log_k_v - 1.0), 0.0, V * log_k_v, 0.0],
                [0.0, 0.0, math.sqrt(D / rho), math.sqrt(rho / D)],
            ],
            dtype=np.float64,
        )
        return h, H

    def _ekf_update(
        self,
        y: np.ndarray,
        use_dv: bool = True,
        use_vf: bool = True,
    ) -> None:
        """Perform Joseph-form EKF measurement update for y = [V, R, dV/dt, v_front]^T."""
        h, H = self._observation_model(self._x)

        V_ref = max(abs(float(y[0])), float(self._x[0]), 10.0)
        R_ref = max(abs(float(y[1])), float(self._x[1]), 1.0)
        dv_ref = max(abs(float(y[2])), abs(float(h[2])), 15.0)
        vf_ref = max(abs(float(y[3])), abs(float(h[3])), 0.10)

        sigma_V = max(3.0, 0.035 * V_ref)
        sigma_R = max(0.05, 0.025 * R_ref)
        sigma_dv = max(8.0, 0.14 * dv_ref)
        sigma_vf = max(0.035, 0.16 * vf_ref)

        active_idx: List[int] = [0, 1]
        if use_dv:
            active_idx.append(2)
        if use_vf:
            active_idx.append(3)

        idx = np.array(active_idx, dtype=np.int64)
        R_full = np.array(
            [sigma_V**2, sigma_R**2, sigma_dv**2, sigma_vf**2], dtype=np.float64
        )

        H_sub = H[idx, :]
        y_sub = y[idx]
        h_sub = h[idx]
        R_sub = np.diag(R_full[idx])

        innov = y_sub - h_sub
        S = H_sub @ self._P @ H_sub.T + R_sub

        # Mild Mahalanobis outlier inflation (> 4.5 sigma single-frame spike)
        try:
            S_inv_innov = np.linalg.solve(S, innov)
            mahal_sq = float(innov @ S_inv_innov)
            if mahal_sq > 25.0:
                inflate = min(16.0, mahal_sq / 20.0)
                R_sub = R_sub * inflate
                S = H_sub @ self._P @ H_sub.T + R_sub
            K_gain = np.linalg.solve(S, H_sub @ self._P).T
        except np.linalg.LinAlgError:
            K_gain = self._P @ H_sub.T @ np.linalg.pinv(S)

        x_upd = self._x + K_gain @ innov
        # Prevent clamped-rho boundary extrapolation from pumping D during active shrinkage
        if use_dv and float(y[2]) < 0.0 and x_upd[2] <= RHO_MIN + 1e-9:
            x_upd[3] = float(self._x[3])
        I_KH = _EYE4 - K_gain @ H_sub
        P_upd = I_KH @ self._P @ I_KH.T + K_gain @ R_sub @ K_gain.T

        self._x = self._clamp_state(x_upd)
        self._P = self._stabilize_covariance(P_upd)

    def _run_windowed_nls_fusion(self) -> None:
        """Fit sliding-window observations via bounded regularized NLS and fuse with EKF."""
        n = self._win_len
        if n < self._nls_min_samples:
            return

        times = self._win_t[:n]
        t0 = float(times[0])
        tau = np.maximum(times - t0, 0.0)
        t_span = float(tau[-1])
        if t_span < 1e-3:
            return

        V_obs = self._win_V[:n]
        R_obs = self._win_R[:n]
        dv_obs = self._win_dv[:n]
        vf_obs = self._win_vf[:n]

        K = self.carrying_capacity_mm3
        rho_prior = float(self._x[2])
        D_prior = float(self._x[3])

        # Gentle recency weighting: near-uniform on short windows, adaptive on long runs
        age_idx = np.arange(n - 1, -1, -1, dtype=np.float64)
        sqrt_w = np.exp(-0.008 * age_idx)

        # Robust scale factors per observation channel
        s_V = max(3.0, 0.03 * float(np.median(V_obs)))
        s_R = max(0.05, 0.02 * float(np.median(R_obs)))
        s_dv = max(10.0, 0.14 * max(float(np.median(np.abs(dv_obs))), 10.0))
        s_vf = max(0.04, 0.15 * max(float(np.median(np.abs(vf_obs))), 0.10))

        inv_sV = sqrt_w / s_V
        inv_sR = sqrt_w / s_R
        inv_sdv = sqrt_w / s_dv
        inv_svf = sqrt_w / s_vf

        # Very gentle prior regularization for well-conditioning
        reg_rho_scale = 0.15 / max(math.sqrt(max(float(self._P[2, 2]), 1e-6)), 0.25)
        reg_D_scale = 0.15 / max(math.sqrt(max(float(self._P[3, 3]), 1e-6)), 0.15)

        v0_lb = VOLUME_MIN_MM3
        v0_ub = max(2.5 * K, float(np.max(V_obs)) * 1.5, 100.0)
        r0_lb = RADIUS_MIN_MM
        r0_ub = max(50.0, float(np.max(R_obs)) * 2.0)

        v0_init = float(np.clip(V_obs[0], v0_lb + 1e-3, v0_ub - 1e-3))
        r0_init = float(np.clip(R_obs[0], r0_lb + 1e-3, r0_ub - 1e-3))
        x0 = np.array([v0_init, r0_init, rho_prior, D_prior], dtype=np.float64)
        lb = np.array([v0_lb, r0_lb, RHO_MIN, D_MIN], dtype=np.float64)
        ub = np.array([v0_ub, r0_ub, RHO_MAX, D_MAX], dtype=np.float64)
        x0 = np.clip(x0, lb + 1e-7, ub - 1e-7)

        log_K = math.log(K)

        def residuals(theta: np.ndarray) -> np.ndarray:
            v0, r0, rho, D = (
                float(theta[0]),
                float(theta[1]),
                float(theta[2]),
                float(theta[3]),
            )
            a = np.exp(-rho * tau)
            log_v0_k = math.log(v0 / K)
            g = -log_v0_k * a  # ln(K / V_pred)
            V_pred = np.exp(np.clip(log_K - g, -14.0, 20.0))
            vf = 2.0 * math.sqrt(D * rho)
            R_pred = r0 + vf * tau
            dv_pred = rho * V_pred * g

            out = np.empty(4 * n + 2, dtype=np.float64)
            out[0:n] = (V_pred - V_obs) * inv_sV
            out[n : 2 * n] = (R_pred - R_obs) * inv_sR
            out[2 * n : 3 * n] = (dv_pred - dv_obs) * inv_sdv
            out[3 * n : 4 * n] = (vf - vf_obs) * inv_svf
            out[4 * n] = reg_rho_scale * (rho - rho_prior)
            out[4 * n + 1] = reg_D_scale * (D - D_prior)
            return out

        def jacobian(theta: np.ndarray) -> np.ndarray:
            v0, _, rho, D = (
                float(theta[0]),
                float(theta[1]),
                float(theta[2]),
                float(theta[3]),
            )
            a = np.exp(-rho * tau)
            log_v0_k = math.log(v0 / K)
            g = -log_v0_k * a
            V_pred = np.exp(np.clip(log_K - g, -14.0, 20.0))
            dvf_drho = math.sqrt(D / rho)
            dvf_dD = math.sqrt(rho / D)

            J = np.zeros((4 * n + 2, 4), dtype=np.float64)

            # dV_pred / d[v0, r0, rho, D]
            J[0:n, 0] = (V_pred * (a / v0)) * inv_sV
            J[0:n, 2] = (V_pred * g * tau) * inv_sV

            # dR_pred / d[v0, r0, rho, D]
            J[n : 2 * n, 1] = inv_sR
            J[n : 2 * n, 2] = (dvf_drho * tau) * inv_sR
            J[n : 2 * n, 3] = (dvf_dD * tau) * inv_sR

            # d(dv_pred) / d[v0, r0, rho, D]
            J[2 * n : 3 * n, 0] = (rho * V_pred * (a / v0) * (g - 1.0)) * inv_sdv
            J[2 * n : 3 * n, 2] = (
                V_pred * g * (1.0 + rho * tau * (g - 1.0))
            ) * inv_sdv

            # dvf / d[v0, r0, rho, D]
            J[3 * n : 4 * n, 2] = dvf_drho * inv_svf
            J[3 * n : 4 * n, 3] = dvf_dD * inv_svf

            # Regularization rows
            J[4 * n, 2] = reg_rho_scale
            J[4 * n + 1, 3] = reg_D_scale
            return J

        try:
            res = least_squares(
                residuals,
                x0,
                jac=jacobian,
                bounds=(lb, ub),
                method="trf",
                loss="soft_l1",
                f_scale=1.5,
                ftol=1e-4,
                xtol=1e-4,
                gtol=1e-4,
                max_nfev=20,
            )
        except Exception:
            return

        if not np.all(np.isfinite(res.x)):
            return

        v0_opt, r0_opt, rho_opt, D_opt = (
            float(res.x[0]),
            float(res.x[1]),
            float(res.x[2]),
            float(res.x[3]),
        )
        # During sustained therapeutic regression (median dV/dt <= 0), untreated Gompertz
        # pins rho at RHO_MIN making D = vf^2 / (4 * rho) unidentifiable; hold D near prior.
        if float(np.median(dv_obs)) <= 0.0 and rho_opt <= RHO_MIN * 2.0:
            D_opt = D_prior
        self._last_nls_v0 = v0_opt
        self._last_nls_t0 = t0

        # Propagate NLS optimum to current time t_now = t0 + t_span
        V_end = gompertz_step(v0_opt, rho_opt, t_span, K=K, kappa_tx=0.0)
        R_end = max(RADIUS_MIN_MM, r0_opt + fisher_kpp_velocity(rho_opt, D_opt) * t_span)
        x_nls = self._clamp_state(np.array([V_end, R_end, rho_opt, D_opt], dtype=np.float64))

        # Estimate 4x4 Gauss-Newton parameter covariance at t0, then map to t_now
        dof = max(4 * n - 4, 1)
        s2 = float(np.clip(np.sum(res.fun[: 4 * n] ** 2) / dof, 0.25, 25.0))
        JTJ = res.jac.T @ res.jac + np.diag([1e-5, 1e-4, 1e-3, 1e-3])
        try:
            P_nls_0 = s2 * np.linalg.inv(JTJ)
        except np.linalg.LinAlgError:
            P_nls_0 = s2 * np.linalg.pinv(JTJ)

        # Jacobian M = d(V_end, R_end, rho, D) / d(v0, r0, rho, D)
        a_end = math.exp(-rho_opt * t_span)
        g_end = math.log(K / max(v0_opt, 1e-6)) * a_end
        M = np.array(
            [
                [(V_end / max(v0_opt, 1e-6)) * a_end, 0.0, V_end * g_end * t_span, 0.0],
                [
                    0.0,
                    1.0,
                    math.sqrt(D_opt / max(rho_opt, 1e-8)) * t_span,
                    math.sqrt(rho_opt / max(D_opt, 1e-8)) * t_span,
                ],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        # Inflate NLS covariance gently (1.5x) to avoid overconfidence on correlated data
        P_nls_end = self._stabilize_covariance(1.5 * (M @ P_nls_0 @ M.T))

        # Moment-matched gentle fusion (avoids double-counting while driving rapid convergence)
        alpha = min(0.60, 0.30 + 0.30 * min(float(n) / 40.0, 1.0))
        x_ekf = self._x
        P_ekf = self._P
        diff = x_nls - x_ekf

        x_fused = (1.0 - alpha) * x_ekf + alpha * x_nls
        # Keep V and R anchored primarily to EKF's latest measurement assimilation
        alpha_vr = 0.25 * alpha
        x_fused[0] = (1.0 - alpha_vr) * x_ekf[0] + alpha_vr * x_nls[0]
        x_fused[1] = (1.0 - alpha_vr) * x_ekf[1] + alpha_vr * x_nls[1]

        P_fused = (
            (1.0 - alpha) * P_ekf
            + alpha * P_nls_end
            + (alpha * (1.0 - alpha)) * np.outer(diff, diff)
        )

        self._x = self._clamp_state(x_fused)
        self._P = self._stabilize_covariance(P_fused)

    def _compute_fit_rmse(self) -> float:
        """Compute volumetric fit RMSE (mm^3) over the active sliding window."""
        n = self._win_len
        if n == 0:
            return 0.0
        if n == 1:
            return float(abs(self._win_ekf_V[0] - self._win_V[0]))

        times = self._win_t[:n]
        V_obs = self._win_V[:n]

        # Anchor model trajectory at the start of the current window
        K = self.carrying_capacity_mm3
        rho = float(self._x[2])
        t_start = float(times[0])
        if (
            self._last_nls_v0 is not None
            and self._last_nls_t0 is not None
            and t_start >= self._last_nls_t0
        ):
            v_start = gompertz_step(
                self._last_nls_v0, rho, t_start - self._last_nls_t0, K=K
            )
        else:
            v_start = max(float(self._win_ekf_V[0]), 1e-3)

        tau = np.maximum(times - t_start, 0.0)
        log_v = math.log(K) + math.log(v_start / K) * np.exp(-rho * tau)
        V_fit = np.maximum(np.exp(np.clip(log_v, -14.0, 20.0)), 1e-6)
        diff = V_fit - V_obs
        rmse = math.sqrt(float(np.dot(diff, diff)) / n)
        return rmse if math.isfinite(rmse) else 0.0

    def _generate_forecast(
        self, sim_time_days: float
    ) -> Tuple[List[float], List[float], List[float], List[float], List[float]]:
        """Generate 14-day rolling forecast (29 steps, 0.5d spacing) with 95% CI."""
        K = self.carrying_capacity_mm3
        chol = self._safe_cholesky(self._P)

        # Deterministic 64-trajectory quasi-Monte Carlo ensemble
        samples = self._x[None, :] + self._ensemble_z @ chol.T
        V0_s = np.clip(samples[:, 0], VOLUME_MIN_MM3, max(3.0 * K, 1e5))
        R0_s = np.maximum(samples[:, 1], RADIUS_MIN_MM)
        rho_s = np.clip(samples[:, 2], RHO_MIN, RHO_MAX)
        D_s = np.clip(samples[:, 3], D_MIN, D_MAX)

        dt_grid = self._forecast_dt_grid  # shape (29,)
        exp_term = np.exp(-rho_s[:, None] * dt_grid[None, :])
        log_ratio = np.log(V0_s / K)[:, None]
        max_log_v = math.log(max(5.0 * K, 1e6))
        V_ens = np.maximum(
            np.exp(np.clip(math.log(K) + log_ratio * exp_term, -14.0, max_log_v)),
            0.0,
        )

        v_front_s = 2.0 * np.sqrt(np.maximum(D_s, 1e-8) * np.maximum(rho_s, 1e-8))
        R_ens = np.maximum(R0_s[:, None] + v_front_s[:, None] * dt_grid[None, :], 0.0)

        # Fast exact order-statistic quantiles (equivalent to np.percentile linear method)
        V_sorted = np.sort(V_ens, axis=0)
        R_sorted = np.sort(R_ens, axis=0)
        n_ens = V_sorted.shape[0]
        if n_ens == 64:
            # 0.025*63 = 1.575, 0.5*63 = 31.5, 0.975*63 = 61.425
            V_low = 0.425 * V_sorted[1] + 0.575 * V_sorted[2]
            V_med = 0.5 * (V_sorted[31] + V_sorted[32])
            V_high = 0.575 * V_sorted[61] + 0.425 * V_sorted[62]
            R_med = 0.5 * (R_sorted[31] + R_sorted[32])
        else:
            V_med = np.median(V_sorted, axis=0)
            V_low = np.percentile(V_sorted, 2.5, axis=0)
            V_high = np.percentile(V_sorted, 97.5, axis=0)
            R_med = np.median(R_sorted, axis=0)

        V_med = np.maximum(V_med, 0.0)
        V_low = np.clip(V_low, 0.0, V_med)
        V_high = np.maximum(V_high, V_med)
        R_med = np.maximum(R_med, 0.0)

        forecast_days = (sim_time_days + dt_grid).tolist()
        return (
            forecast_days,
            V_med.tolist(),
            V_low.tolist(),
            V_high.tolist(),
            R_med.tolist(),
        )

    def _evaluate_resistance_alert(
        self,
        sim_time_days: float,
        volume_mm3: float,
        dv_dt: float,
        active_perturbations: Optional[Dict[str, float]],
    ) -> Tuple[ResistanceAlert, Optional[float]]:
        """Evaluate automated treatment resistance or untreated hyper-progression alert."""
        pert = active_perturbations or {}
        targeted = max(0.0, self._sanitize_float(pert.get("targeted_therapy", 0.0), 0.0))
        immune = max(0.0, self._sanitize_float(pert.get("immune_checkpoint", 0.0), 0.0))
        therapy_on = (targeted > 1e-6) or (immune > 1e-6)

        if therapy_on:
            kappa_expected = (
                KAPPA_TARGETED_THERAPY * targeted + KAPPA_IMMUNE_CHECKPOINT * immune
            )
            if not self._tx_active or self._tx_start_day is None or self._tx_start_volume is None:
                # Therapy newly activated: anchor drug-sensitive regression envelope
                self._tx_active = True
                self._tx_start_day = sim_time_days
                self._tx_start_volume = max(volume_mm3, 1e-3)
                self._tx_expected_volume = self._tx_start_volume
                self._tx_last_day = sim_time_days
                self._tx_watch_streak = 0
                self._tx_critical_streak = 0
                self._tx_detected_at_day = None
                self._hyper_streak = 0
                self._hyper_detected_at_day = None
            else:
                dt_tx = max(
                    0.0,
                    sim_time_days - (self._tx_last_day if self._tx_last_day is not None else sim_time_days),
                )
                prev_exp = (
                    self._tx_expected_volume
                    if self._tx_expected_volume is not None
                    else self._tx_start_volume
                )
                self._tx_expected_volume = max(
                    1e-3, prev_exp * math.exp(-kappa_expected * dt_tx)
                )
                self._tx_last_day = sim_time_days

            elapsed_tx = max(0.0, sim_time_days - self._tx_start_day)
            v_expected = float(self._tx_expected_volume)
            sigma_env = max(12.0, 0.06 * self._tx_start_volume) * (
                1.0 + 0.15 * elapsed_tx
            )

            raw_sigma = (volume_mm3 - v_expected) / sigma_env
            rebound_boost = 0.0
            if elapsed_tx >= 1.0 and dv_dt > 1.5:
                rebound_boost = min(
                    2.0, 0.4 + 0.5 * (dv_dt - 1.5) / max(0.15 * sigma_env, 2.0)
                )
            divergence_sigma = float(raw_sigma + rebound_boost)

            sustained_rebound = (
                elapsed_tx >= 1.0
                and dv_dt > 2.5
                and volume_mm3 > (v_expected + 2.0 * sigma_env)
            )
            # Allow a brief pharmacokinetic drug-loading / clearance onset window (0.75 days)
            is_critical = (elapsed_tx >= 0.75 and divergence_sigma >= 3.0) or sustained_rebound
            is_watch = elapsed_tx >= 0.75 and divergence_sigma >= 2.0

            if is_critical:
                self._tx_critical_streak += 1
                self._tx_watch_streak += 1
            elif is_watch:
                self._tx_watch_streak += 1
                self._tx_critical_streak = 0
            else:
                self._tx_watch_streak = 0
                self._tx_critical_streak = 0

            tx_label = (
                "combination targeted + checkpoint therapy"
                if (targeted > 1e-6 and immune > 1e-6)
                else ("targeted therapy" if targeted > 1e-6 else "immune checkpoint therapy")
            )

            if self._tx_critical_streak >= 3:
                if self._tx_detected_at_day is None:
                    self._tx_detected_at_day = sim_time_days
                alert = ResistanceAlert(
                    active=True,
                    severity="CRITICAL",
                    divergence_sigma=divergence_sigma,
                    expected_volume_mm3=v_expected,
                    observed_volume_mm3=float(volume_mm3),
                    detected_at_day=float(self._tx_detected_at_day),
                    message=(
                        f"CRITICAL therapeutic divergence ({divergence_sigma:+.2f}σ) under {tx_label}: "
                        f"suspected clonal resistance / volume rebound "
                        f"(observed {volume_mm3:.1f} vs expected {v_expected:.1f} mm³, "
                        f"dV/dt={dv_dt:+.1f} mm³/day)."
                    ),
                )
                return alert, v_expected

            if self._tx_watch_streak >= 3:
                if self._tx_detected_at_day is None:
                    self._tx_detected_at_day = sim_time_days
                alert = ResistanceAlert(
                    active=True,
                    severity="WATCH",
                    divergence_sigma=divergence_sigma,
                    expected_volume_mm3=v_expected,
                    observed_volume_mm3=float(volume_mm3),
                    detected_at_day=float(self._tx_detected_at_day),
                    message=(
                        f"WATCH therapeutic divergence ({divergence_sigma:+.2f}σ) under {tx_label}: "
                        f"volume tracking above drug-sensitive regression envelope "
                        f"(observed {volume_mm3:.1f} vs expected {v_expected:.1f} mm³)."
                    ),
                )
                return alert, v_expected

            self._tx_detected_at_day = None
            alert = ResistanceAlert(
                active=False,
                severity="NOMINAL",
                divergence_sigma=divergence_sigma,
                expected_volume_mm3=v_expected,
                observed_volume_mm3=float(volume_mm3),
                detected_at_day=None,
                message="Tumor response within predicted drug-sensitive biophysical envelope.",
            )
            return alert, v_expected

        # Therapy inactive: reset therapy trackers
        if self._tx_active:
            self._tx_active = False
            self._tx_start_day = None
            self._tx_start_volume = None
            self._tx_expected_volume = None
            self._tx_last_day = None
            self._tx_watch_streak = 0
            self._tx_critical_streak = 0
            self._tx_detected_at_day = None

        # Untreated hyper-progression monitoring vs prior baseline forecast
        divergence_sigma = 0.0
        v_prior_expected: Optional[float] = None
        if self._regime_step_count >= 15 and len(self._baseline_history) > 0:
            anchor: Optional[_BaselineSnapshot] = None
            for snap in self._baseline_history:
                lag = sim_time_days - snap.sim_time_days
                if 1.0 <= lag <= 5.0:
                    anchor = snap
                    break
            if anchor is not None:
                lag = sim_time_days - anchor.sim_time_days
                v_prior_expected = gompertz_step(
                    anchor.volume_mm3,
                    anchor.rho,
                    lag,
                    K=self.carrying_capacity_mm3,
                )
                v_hi = gompertz_step(
                    anchor.volume_mm3,
                    min(RHO_MAX, anchor.rho + 1.96 * anchor.rho_std),
                    lag,
                    K=self.carrying_capacity_mm3,
                )
                sigma_prior = max(
                    15.0,
                    0.08 * v_prior_expected,
                    (v_hi - v_prior_expected) / 1.96,
                )
                divergence_sigma = float((volume_mm3 - v_prior_expected) / sigma_prior)

        if divergence_sigma >= 3.5:
            self._hyper_streak += 1
        else:
            self._hyper_streak = 0
            self._hyper_detected_at_day = None
            # Only record calm baseline snapshots when not already diverging
            if self._regime_step_count >= 12 and divergence_sigma < 2.0:
                self._baseline_history.append(
                    _BaselineSnapshot(
                        sim_time_days=sim_time_days,
                        volume_mm3=float(self._x[0]),
                        rho=float(self._x[2]),
                        rho_std=float(math.sqrt(max(float(self._P[2, 2]), 1e-8))),
                    )
                )

        if self._hyper_streak >= 3 and v_prior_expected is not None:
            if self._hyper_detected_at_day is None:
                self._hyper_detected_at_day = sim_time_days
            severity = "CRITICAL" if divergence_sigma >= 4.5 else "WATCH"
            alert = ResistanceAlert(
                active=True,
                severity=severity,
                divergence_sigma=divergence_sigma,
                expected_volume_mm3=float(v_prior_expected),
                observed_volume_mm3=float(volume_mm3),
                detected_at_day=float(self._hyper_detected_at_day),
                message=(
                    f"{severity} unpredicted hyper-progression ({divergence_sigma:+.2f}σ): "
                    f"observed volume {volume_mm3:.1f} mm³ exceeds prior baseline forecast "
                    f"{v_prior_expected:.1f} mm³."
                ),
            )
            return alert, None

        alert = ResistanceAlert(
            active=False,
            severity="NOMINAL",
            divergence_sigma=divergence_sigma,
            expected_volume_mm3=v_prior_expected,
            observed_volume_mm3=float(volume_mm3),
            detected_at_day=None,
            message="Tumor response within predicted biophysical envelope.",
        )
        return alert, None

    def assimilate_observation(
        self,
        sim_time_days: float,
        volume_mm3: float,
        radius_mm: float,
        dv_dt: float,
        front_velocity: float,
        active_perturbations: Optional[Dict[str, float]] = None,
    ) -> PredictionState:
        """Assimilate a single scalar biomarker tuple and return updated PredictionState."""
        t_now = self._sanitize_float(
            sim_time_days,
            0.0 if self._last_time_days is None else self._last_time_days,
        )
        v_obs = max(VOLUME_MIN_MM3, self._sanitize_float(volume_mm3, float(self._x[0])))
        r_obs = max(RADIUS_MIN_MM, self._sanitize_float(radius_mm, float(self._x[1])))
        dv_obs = self._sanitize_float(dv_dt, 0.0)
        vf_obs = self._sanitize_float(front_velocity, 0.0)

        pert = active_perturbations or {}
        therapy_on = (
            max(0.0, self._sanitize_float(pert.get("targeted_therapy", 0.0), 0.0)) > 1e-6
            or max(0.0, self._sanitize_float(pert.get("immune_checkpoint", 0.0), 0.0))
            > 1e-6
        )

        # Detect therapy regime transition so NLS window does not mix pre/post therapy
        if self._initialized and (therapy_on != self._tx_active):
            self._win_len = 0
            self._last_nls_v0 = None
            self._last_nls_t0 = None
            self._regime_step_count = 0
            # Relax parameter covariance moderately to track post-shift effective kinetics
            self._P[2, 2] = max(float(self._P[2, 2]), 0.12**2)
            self._P[3, 3] = max(float(self._P[3, 3]), 0.06**2)
            self._P[2, 3] = 0.0
            self._P[3, 2] = 0.0

        y = np.array([v_obs, r_obs, dv_obs, vf_obs], dtype=np.float64)

        if not self._initialized:
            self._x = self._clamp_state(
                np.array([v_obs, r_obs, self._initial_rho, self._initial_D], dtype=np.float64)
            )
            self._P = np.diag(
                [
                    max(25.0, (0.05 * v_obs) ** 2),
                    max(0.02, (0.05 * r_obs) ** 2),
                    0.22**2,
                    0.14**2,
                ]
            ).astype(np.float64)
            self._initialized = True
            self._last_time_days = t_now
            # Assimilate derivative biomarkers on frame 0 only if non-zero (already warmed up)
            has_dv = abs(dv_obs) > 1e-9
            has_vf = abs(vf_obs) > 1e-9
            if has_dv or has_vf:
                self._ekf_update(y, use_dv=has_dv, use_vf=has_vf)
        else:
            dt = max(0.0, t_now - (self._last_time_days if self._last_time_days is not None else t_now))
            self._ekf_predict(dt)
            use_vf_step = not (therapy_on and dv_obs < 0.0)
            self._ekf_update(y, use_dv=True, use_vf=use_vf_step)
            self._last_time_days = t_now

        self._step_count += 1
        self._regime_step_count += 1

        # Append to preallocated sliding window buffer
        if self._win_len < self._window_max_len:
            w_idx = self._win_len
            self._win_len += 1
        else:
            w_idx = self._window_max_len - 1
            self._win_t[:-1] = self._win_t[1:]
            self._win_V[:-1] = self._win_V[1:]
            self._win_R[:-1] = self._win_R[1:]
            self._win_dv[:-1] = self._win_dv[1:]
            self._win_vf[:-1] = self._win_vf[1:]
            self._win_ekf_V[:-1] = self._win_ekf_V[1:]

        self._win_t[w_idx] = t_now
        self._win_V[w_idx] = v_obs
        self._win_R[w_idx] = r_obs
        self._win_dv[w_idx] = dv_obs
        self._win_vf[w_idx] = vf_obs
        self._win_ekf_V[w_idx] = float(self._x[0])

        # Periodic windowed regularized NLS fusion (every 5 updates once >= 12 samples)
        if self._win_len >= self._nls_min_samples and (
            self._regime_step_count % self._nls_interval == 0
            or self._win_len == self._nls_min_samples
        ):
            self._run_windowed_nls_fusion()

        fit_rmse = self._compute_fit_rmse()
        (
            forecast_days,
            forecast_vol,
            forecast_low,
            forecast_high,
            forecast_rad,
        ) = self._generate_forecast(t_now)

        alert, expected_tx_vol = self._evaluate_resistance_alert(
            sim_time_days=t_now,
            volume_mm3=v_obs,
            dv_dt=dv_obs,
            active_perturbations=active_perturbations,
        )

        rho_std = float(math.sqrt(max(float(self._P[2, 2]), 1e-10)))
        D_std = float(math.sqrt(max(float(self._P[3, 3]), 1e-10)))

        return PredictionState(
            sim_time_days=float(t_now),
            inferred_rho=float(self._x[2]),
            inferred_D=float(self._x[3]),
            rho_std=rho_std,
            D_std=D_std,
            fitted_volume_mm3=float(self._x[0]),
            fitted_radius_mm=float(self._x[1]),
            fit_rmse_mm3=float(fit_rmse),
            forecast_days=forecast_days,
            forecast_volume_mm3=forecast_vol,
            forecast_lower_95=forecast_low,
            forecast_upper_95=forecast_high,
            forecast_radius_mm=forecast_rad,
            expected_therapy_volume_mm3=expected_tx_vol,
            alert=alert,
        )

    def update(
        self,
        reading: PatchReading,
        active_perturbations: Optional[Dict[str, float]] = None,
    ) -> PredictionState:
        """Assimilate a PatchReading frame and return updated PredictionState."""
        return self.assimilate_observation(
            sim_time_days=reading.sim_time_days,
            volume_mm3=reading.filtered_volume_mm3,
            radius_mm=reading.filtered_radius_mm,
            dv_dt=reading.dv_dt_mm3_day,
            front_velocity=reading.invasion_front_velocity_mm_day,
            active_perturbations=active_perturbations,
        )
