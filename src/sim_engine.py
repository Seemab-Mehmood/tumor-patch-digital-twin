"""Vectorized 2D Hybrid Agent-Based & Reaction-Diffusion PDE Tumor Microenvironment Engine.

Implements ``TumorMicroenvironmentSim`` using preallocated contiguous Structure-of-Arrays
(SoA) buffers (``max_agents = 40_000``) coupled to a 128x128 finite-difference PDE grid
(oxygen, ECM stiffness, targeted drug, and vascular perfusion).

Grid convention:
    All 2D PDE and density arrays have shape ``(GRID_SIZE, GRID_SIZE)`` indexed as
    ``[iy, ix]`` where ``iy`` corresponds to ``y`` in ``[0, DOMAIN_SIZE_MM]`` (rows)
    and ``ix`` corresponds to ``x`` in ``[0, DOMAIN_SIZE_MM]`` (columns).
"""

from __future__ import annotations

import math
import time
from typing import Dict, List, Optional, Tuple

import numpy as np

try:
    from .contracts import (
        AGENT_HYPOXIC,
        AGENT_NECROTIC,
        AGENT_PROLIFERATIVE,
        AGENT_STROMAL,
        AGENT_TCELL,
        AGENT_TYPE_NAMES,
        DOMAIN_SIZE_MM,
        DX_MM,
        GRID_SIZE,
        SimulationMetrics,
    )
except ImportError:
    from contracts import (  # type: ignore[no-redef]
        AGENT_HYPOXIC,
        AGENT_NECROTIC,
        AGENT_PROLIFERATIVE,
        AGENT_STROMAL,
        AGENT_TCELL,
        AGENT_TYPE_NAMES,
        DOMAIN_SIZE_MM,
        DX_MM,
        GRID_SIZE,
        SimulationMetrics,
    )


_CFL_MAX_R: float = 0.20
_INV_DX: float = 1.0 / DX_MM
_CELL_AREA_MM2: float = DX_MM * DX_MM
_GRID_CELLS: int = GRID_SIZE * GRID_SIZE

_PACK_DTYPE = np.dtype(
    [
        ("x", "<u2"),
        ("y", "<u2"),
        ("t", "u1"),
        ("r", "u1"),
    ]
)

_VALID_PERTURBATIONS = frozenset(
    ("targeted_therapy", "hypoxia_angiogenesis", "immune_checkpoint")
)


def diffuse_field_neumann(
    field: np.ndarray,
    diffusion_coeff: float,
    dt: float,
    dx: float = DX_MM,
) -> np.ndarray:
    """Diffuse a 2D scalar field using a 5-point stencil with zero-flux Neumann BCs.

    Uses automatic CFL sub-stepping such that ``r = D * dt_sub / dx^2 <= 0.20`` and
    edge-replicated ghost cells (equivalent to ``np.pad(..., mode='edge')``).
    Internal updates accumulate in ``float64`` so total integral mass is conserved
    to machine precision (``< 1e-12`` relative error for ``float64`` inputs and
    ``< 1e-5`` relative error for ``float32`` inputs).

    Args:
        field: 2D array ``(H, W)`` of scalar concentrations.
        diffusion_coeff: Isotropic diffusion coefficient ``D`` in ``mm^2 / day``.
        dt: Time step duration in ``days``.
        dx: Uniform spatial grid spacing in ``mm``.

    Returns:
        Diffused 2D array with the same shape and floating dtype as ``field``.
    """
    arr = np.asarray(field)
    if arr.ndim != 2:
        raise ValueError(f"diffuse_field_neumann expects a 2D array, got {arr.ndim}D")
    if dx <= 0.0:
        raise ValueError(f"dx must be positive, got {dx}")
    if diffusion_coeff < 0.0 or dt < 0.0:
        raise ValueError(
            f"diffusion_coeff ({diffusion_coeff}) and dt ({dt}) must be non-negative"
        )

    out_dtype = arr.dtype if np.issubdtype(arr.dtype, np.floating) else np.float64
    if arr.size == 0 or diffusion_coeff == 0.0 or dt == 0.0:
        return arr.astype(out_dtype, copy=True)

    r_total = float(diffusion_coeff) * float(dt) / (float(dx) * float(dx))
    n_sub = max(1, int(math.ceil(r_total / _CFL_MAX_R)))
    r = r_total / float(n_sub)

    h, w = arr.shape
    u = np.array(arr, dtype=np.float64, copy=True)
    # Preallocate padded buffer once outside the sub-stepping loop (mode='edge').
    pad = np.empty((h + 2, w + 2), dtype=np.float64)
    lap = np.empty((h, w), dtype=np.float64)

    for _ in range(n_sub):
        pad[1:-1, 1:-1] = u
        # Zero-flux Neumann ghost boundaries (identical to np.pad(u, 1, mode='edge'))
        pad[0, 1:-1] = u[0, :]
        pad[-1, 1:-1] = u[-1, :]
        pad[:, 0] = pad[:, 1]
        pad[:, -1] = pad[:, -2]

        # 5-point Laplacian: (up + down + left + right) - 4 * center
        np.add(pad[:-2, 1:-1], pad[2:, 1:-1], out=lap)
        np.add(lap, pad[1:-1, :-2], out=lap)
        np.add(lap, pad[1:-1, 2:], out=lap)
        lap -= 4.0 * u
        u += r * lap

    if out_dtype == np.float64:
        return u
    return u.astype(out_dtype, copy=False)


class TumorMicroenvironmentSim:
    """High-throughput vectorized 2D hybrid ABM + coupled PDE tumor simulator.

    Preallocates all Structure-of-Arrays (SoA) buffers at ``max_agents`` (default
    40,000) to prevent per-step heap reallocations and memory leaks while maintaining
    sub-25 ms step latency for 25,000+ active agents on dual-core CPUs.
    """

    def __init__(
        self,
        max_agents: int = 40_000,
        seed: Optional[int] = 42,
    ) -> None:
        if max_agents < 26_000:
            raise ValueError(f"max_agents must be >= 26000, got {max_agents}")

        self.max_agents: int = int(max_agents)
        self.seed: Optional[int] = seed
        self._rng: np.random.Generator = np.random.Generator(np.random.SFC64(seed))

        # Core biophysical ground-truth parameters
        self.base_rho: float = 0.58  # Proliferation rate scale (day^-1)
        self.base_D: float = 0.045  # Tumor motility diffusion coefficient (mm^2/day)
        self.true_rho: float = self.base_rho
        self.true_D: float = self.base_D

        # Initial tumor center (mm)
        self._init_center_x: float = 10.0
        self._init_center_y: float = 9.5
        self.tumor_centroid: Tuple[float, float] = (
            self._init_center_x,
            self._init_center_y,
        )

        # Preallocated contiguous Structure-of-Arrays (SoA) buffers
        n_max = self.max_agents
        self.x: np.ndarray = np.zeros(n_max, dtype=np.float32)
        self.y: np.ndarray = np.zeros(n_max, dtype=np.float32)
        self.agent_type: np.ndarray = np.zeros(n_max, dtype=np.uint8)
        self.resistance: np.ndarray = np.zeros(n_max, dtype=np.float32)
        self.cell_cycle: np.ndarray = np.zeros(n_max, dtype=np.float32)
        self.necrotic_age: np.ndarray = np.zeros(n_max, dtype=np.float32)
        self.alive: np.ndarray = np.zeros(n_max, dtype=np.bool_)
        self.n_active: int = 0

        # Preallocated per-agent scratch buffers (zero per-step reallocations)
        self._buf_i32_x: np.ndarray = np.empty(n_max, dtype=np.int32)
        self._buf_i32_y: np.ndarray = np.empty(n_max, dtype=np.int32)
        self._buf_flat: np.ndarray = np.empty(n_max, dtype=np.int32)
        self._buf_bkey: np.ndarray = np.empty(n_max, dtype=np.int32)
        self._buf_f1: np.ndarray = np.empty(n_max, dtype=np.float32)
        self._buf_f2: np.ndarray = np.empty(n_max, dtype=np.float32)
        self._buf_f3: np.ndarray = np.empty(n_max, dtype=np.float32)
        self._buf_f4: np.ndarray = np.empty(n_max, dtype=np.float32)
        self._buf_rx: np.ndarray = np.empty(n_max, dtype=np.float32)
        self._buf_ry: np.ndarray = np.empty(n_max, dtype=np.float32)
        self._buf_u1: np.ndarray = np.empty(n_max, dtype=np.float32)
        self._buf_u2: np.ndarray = np.empty(n_max, dtype=np.float32)
        self._buf_keep: np.ndarray = np.empty(n_max, dtype=np.bool_)
        self._buf_u8: np.ndarray = np.empty(n_max, dtype=np.uint8)
        self._pack_buf: np.ndarray = np.empty(n_max, dtype=_PACK_DTYPE)

        # Preallocated 2D PDE fields (128 x 128, float32)
        shape_2d = (GRID_SIZE, GRID_SIZE)
        self.oxygen: np.ndarray = np.zeros(shape_2d, dtype=np.float32)
        self.ecm: np.ndarray = np.full(shape_2d, 3.0, dtype=np.float32)
        self.drug: np.ndarray = np.zeros(shape_2d, dtype=np.float32)
        self.vascular: np.ndarray = np.zeros(shape_2d, dtype=np.float32)

        # Density grids (computed once per step via single combined np.bincount)
        self._type_densities: np.ndarray = np.zeros((5, GRID_SIZE, GRID_SIZE), dtype=np.float32)
        self.prolif_density: np.ndarray = self._type_densities[AGENT_PROLIFERATIVE]
        self.hypoxic_density: np.ndarray = self._type_densities[AGENT_HYPOXIC]
        self.necrotic_density: np.ndarray = self._type_densities[AGENT_NECROTIC]
        self.tcell_density: np.ndarray = self._type_densities[AGENT_TCELL]
        self.stromal_density: np.ndarray = self._type_densities[AGENT_STROMAL]
        self.tumor_density: np.ndarray = np.zeros(shape_2d, dtype=np.float32)
        self.density: np.ndarray = np.zeros(shape_2d, dtype=np.float32)

        # Scratch 2D buffers for smoothing, gradients, and PDE arithmetic
        self._g_smooth1: np.ndarray = np.empty(shape_2d, dtype=np.float32)
        self._g_smooth2: np.ndarray = np.empty(shape_2d, dtype=np.float32)
        self._g_pressure: np.ndarray = np.empty(shape_2d, dtype=np.float32)
        self._g_tumor_sm: np.ndarray = np.empty(shape_2d, dtype=np.float32)
        self._g_tcell_sm: np.ndarray = np.empty(shape_2d, dtype=np.float32)
        self._g_hyp_sm: np.ndarray = np.empty(shape_2d, dtype=np.float32)
        self._g_prolif_sm: np.ndarray = np.empty(shape_2d, dtype=np.float32)
        self._grad_px: np.ndarray = np.empty(shape_2d, dtype=np.float32)
        self._grad_py: np.ndarray = np.empty(shape_2d, dtype=np.float32)
        self._grad_o2x: np.ndarray = np.empty(shape_2d, dtype=np.float32)
        self._grad_o2y: np.ndarray = np.empty(shape_2d, dtype=np.float32)
        self._grad_ecmx: np.ndarray = np.empty(shape_2d, dtype=np.float32)
        self._grad_ecmy: np.ndarray = np.empty(shape_2d, dtype=np.float32)
        self._grad_tx: np.ndarray = np.empty(shape_2d, dtype=np.float32)
        self._grad_ty: np.ndarray = np.empty(shape_2d, dtype=np.float32)

        # Preallocated float32 internal diffusion scratch buffers (2x less bandwidth)
        self._diff_pad32: np.ndarray = np.empty((GRID_SIZE + 2, GRID_SIZE + 2), dtype=np.float32)
        self._diff_lap32: np.ndarray = np.empty(shape_2d, dtype=np.float32)

        # Preallocated per-type combined drift velocity grids (5, 128, 128)
        # Indexed directly by bkey = agent_type * 16384 + flat_idx in two np.take calls!
        self._drift_x: np.ndarray = np.empty((5, GRID_SIZE, GRID_SIZE), dtype=np.float32)
        self._drift_y: np.ndarray = np.empty((5, GRID_SIZE, GRID_SIZE), dtype=np.float32)

        # Precomputed grid cell-center coordinates (mm)
        coords_1d = (np.arange(GRID_SIZE, dtype=np.float32) + np.float32(0.5)) * np.float32(DX_MM)
        self._grid_xx, self._grid_yy = np.meshgrid(coords_1d, coords_1d)
        self._grid_r0: np.ndarray = np.hypot(
            self._grid_xx - np.float32(self._init_center_x),
            self._grid_yy - np.float32(self._init_center_y),
        ).astype(np.float32)
        self._tissue_vasc_noise: np.ndarray = np.zeros(shape_2d, dtype=np.float32)
        self._tissue_ecm_base: np.ndarray = np.full(shape_2d, 3.0, dtype=np.float32)

        # Simulation clock and perturbation state
        self.step_count: int = 0
        self.sim_time_days: float = 0.0
        self.active_perturbations: Dict[str, float] = {}
        self._angio_elapsed: float = 0.0
        self._therapy_elapsed: float = 0.0
        self.last_metrics: Optional[SimulationMetrics] = None

        # Preallocated 5-element per-type Brownian LUT
        self._lut_brownian: np.ndarray = np.zeros(5, dtype=np.float32)

        self.reset(seed=seed)

    # ------------------------------------------------------------------
    # Initialization & Reset
    # ------------------------------------------------------------------
    def reset(self, seed: Optional[int] = None) -> None:
        """Reset all agents, PDE fields, clocks, and perturbations to t = 0."""
        if seed is not None:
            self.seed = seed
        self._rng = np.random.Generator(np.random.SFC64(self.seed))

        self.step_count = 0
        self.sim_time_days = 0.0
        self.active_perturbations.clear()
        self._angio_elapsed = 0.0
        self._therapy_elapsed = 0.0
        self.true_rho = self.base_rho
        self.true_D = self.base_D
        self.tumor_centroid = (self._init_center_x, self._init_center_y)

        # Reset SoA arrays in place
        self.alive.fill(False)
        self.resistance.fill(0.0)
        self.cell_cycle.fill(0.0)
        self.necrotic_age.fill(0.0)

        rng = self._rng
        cx = np.float32(self._init_center_x)
        cy = np.float32(self._init_center_y)

        n_prolif = 10_500
        n_hyp = 4_500
        n_nec = 2_000
        n_tcell = 3_000
        n_stromal = 6_000
        total = n_prolif + n_hyp + n_nec + n_tcell + n_stromal  # 26,000
        self.n_active = total
        self.alive[:total] = True

        # Helper for organic angular boundary perturbation of tumor spheroid
        def _organic_factor(theta: np.ndarray) -> np.ndarray:
            return (
                np.float32(1.0)
                + np.float32(0.055) * np.cos(np.float32(3.0) * theta + np.float32(0.4))
                + np.float32(0.035) * np.sin(np.float32(5.0) * theta - np.float32(0.9))
            )

        def _sample_resistance(count: int, theta_arr: Optional[np.ndarray] = None) -> np.ndarray:
            # Skewed sensitive population (~0.08 mean) + ~5% pre-existing resistant subclones (0.65-0.95)
            res = rng.beta(1.5, 17.0, size=count).astype(np.float32)
            n_res = max(1, int(round(0.05 * count)))
            if theta_arr is not None:
                # Seed ~60% of resistant cells into 3 realistic subclonal niches along the rim
                # and ~40% scattered, so clonal expansion produces vivid focal nodules.
                n_focal = int(round(0.6 * n_res))
                n_scatter = n_res - n_focal
                niche_angles = np.array([0.85, 2.95, 4.90], dtype=np.float32)
                # Compute circular distance to nearest niche
                dtheta = np.min(
                    np.abs(np.angle(np.exp(1j * (theta_arr[:, None] - niche_angles[None, :])))),
                    axis=1,
                )
                niche_candidates = np.flatnonzero(dtheta < 0.32)
                if niche_candidates.size >= n_focal:
                    focal_idx = rng.choice(niche_candidates, size=n_focal, replace=False)
                else:
                    focal_idx = rng.choice(count, size=n_focal, replace=False)
                scatter_idx = rng.choice(count, size=n_scatter, replace=False)
                res_idx = np.unique(np.concatenate((focal_idx, scatter_idx)))
                res[res_idx] = rng.uniform(0.65, 0.95, size=res_idx.size).astype(np.float32)
            else:
                res_idx = rng.choice(count, size=n_res, replace=False)
                res[res_idx] = rng.uniform(0.65, 0.95, size=n_res).astype(np.float32)
            np.clip(res, 0.0, 1.0, out=res)
            return res

        cursor = 0

        # 1. Proliferative outer shell (~10,500): radius ~2.45 - 3.65 mm
        sl = slice(cursor, cursor + n_prolif)
        theta_p = rng.uniform(0.0, 2.0 * math.pi, size=n_prolif).astype(np.float32)
        u_p = rng.random(n_prolif, dtype=np.float32)
        r_p = np.sqrt(np.float32(2.45 * 2.45) + u_p * np.float32(3.65 * 3.65 - 2.45 * 2.45))
        r_p *= _organic_factor(theta_p)
        r_p += rng.normal(0.0, 0.07, size=n_prolif).astype(np.float32)
        np.clip(r_p, 2.35, 3.95, out=r_p)
        self.x[sl] = cx + r_p * np.cos(theta_p)
        self.y[sl] = cy + r_p * np.sin(theta_p)
        self.agent_type[sl] = AGENT_PROLIFERATIVE
        self.resistance[sl] = _sample_resistance(n_prolif, theta_p)
        self.cell_cycle[sl] = rng.uniform(0.0, 0.92, size=n_prolif).astype(np.float32)
        cursor += n_prolif

        # 2. Hypoxic inner shell (~4,500): radius 1.4 - 2.5 mm
        sl = slice(cursor, cursor + n_hyp)
        theta_h = rng.uniform(0.0, 2.0 * math.pi, size=n_hyp).astype(np.float32)
        u_h = rng.random(n_hyp, dtype=np.float32)
        r_h = np.sqrt(np.float32(1.40 * 1.40) + u_h * np.float32(2.50 * 2.50 - 1.40 * 1.40))
        r_h *= _organic_factor(theta_h)
        self.x[sl] = cx + r_h * np.cos(theta_h)
        self.y[sl] = cy + r_h * np.sin(theta_h)
        self.agent_type[sl] = AGENT_HYPOXIC
        self.resistance[sl] = _sample_resistance(n_hyp, theta_h)
        self.cell_cycle[sl] = rng.uniform(0.0, 0.4, size=n_hyp).astype(np.float32)
        cursor += n_hyp

        # 3. Necrotic central anoxic core (~2,000): radius < 1.4 mm
        sl = slice(cursor, cursor + n_nec)
        theta_n = rng.uniform(0.0, 2.0 * math.pi, size=n_nec).astype(np.float32)
        r_n = np.float32(1.40) * np.sqrt(rng.random(n_nec, dtype=np.float32))
        r_n *= _organic_factor(theta_n)
        self.x[sl] = cx + r_n * np.cos(theta_n)
        self.y[sl] = cy + r_n * np.sin(theta_n)
        self.agent_type[sl] = AGENT_NECROTIC
        self.resistance[sl] = _sample_resistance(n_nec)
        self.necrotic_age[sl] = rng.uniform(0.0, 1.8, size=n_nec).astype(np.float32)
        cursor += n_nec

        # 4. Cytotoxic T-cells (~3,000): peritumoral cuff + tissue patrol
        sl = slice(cursor, cursor + n_tcell)
        n_cuff = int(round(0.65 * n_tcell))
        n_patrol = n_tcell - n_cuff
        theta_tc = rng.uniform(0.0, 2.0 * math.pi, size=n_cuff).astype(np.float32)
        u_tc = rng.random(n_cuff, dtype=np.float32)
        r_tc = np.sqrt(np.float32(3.20 * 3.20) + u_tc * np.float32(6.40 * 6.40 - 3.20 * 3.20))
        x_tc = np.empty(n_tcell, dtype=np.float32)
        y_tc = np.empty(n_tcell, dtype=np.float32)
        x_tc[:n_cuff] = cx + r_tc * np.cos(theta_tc)
        y_tc[:n_cuff] = cy + r_tc * np.sin(theta_tc)
        x_tc[n_cuff:] = rng.uniform(0.3, DOMAIN_SIZE_MM - 0.3, size=n_patrol).astype(np.float32)
        y_tc[n_cuff:] = rng.uniform(0.3, DOMAIN_SIZE_MM - 0.3, size=n_patrol).astype(np.float32)
        # Keep patrolling T-cells out of the deep anoxic core at t = 0
        dist_p = np.hypot(x_tc[n_cuff:] - cx, y_tc[n_cuff:] - cy)
        in_core = dist_p < 2.8
        if np.any(in_core):
            ang = rng.uniform(0.0, 2.0 * math.pi, size=int(np.count_nonzero(in_core))).astype(np.float32)
            rad = rng.uniform(4.2, 8.8, size=ang.size).astype(np.float32)
            idx_c = n_cuff + np.flatnonzero(in_core)
            x_tc[idx_c] = cx + rad * np.cos(ang)
            y_tc[idx_c] = cy + rad * np.sin(ang)
        self.x[sl] = x_tc
        self.y[sl] = y_tc
        self.agent_type[sl] = AGENT_TCELL
        cursor += n_tcell

        # 5. Stromal fibroblasts / ECM structural nodes (~6,000) across 20x20 mm
        sl = slice(cursor, cursor + n_stromal)
        n_desmo = 1_400  # Peritumoral CAF desmoplastic halo
        n_bg = n_stromal - n_desmo
        x_st = np.empty(n_stromal, dtype=np.float32)
        y_st = np.empty(n_stromal, dtype=np.float32)
        theta_ds = rng.uniform(0.0, 2.0 * math.pi, size=n_desmo).astype(np.float32)
        u_ds = rng.random(n_desmo, dtype=np.float32)
        r_ds = np.sqrt(np.float32(3.15 * 3.15) + u_ds * np.float32(5.60 * 5.60 - 3.15 * 3.15))
        x_st[:n_desmo] = cx + r_ds * np.cos(theta_ds)
        y_st[:n_desmo] = cy + r_ds * np.sin(theta_ds)
        x_st[n_desmo:] = rng.uniform(0.2, DOMAIN_SIZE_MM - 0.2, size=n_bg).astype(np.float32)
        y_st[n_desmo:] = rng.uniform(0.2, DOMAIN_SIZE_MM - 0.2, size=n_bg).astype(np.float32)
        # Keep stromal nodes out of central necrotic core
        dist_bg = np.hypot(x_st[n_desmo:] - cx, y_st[n_desmo:] - cy)
        in_nec = dist_bg < 2.2
        if np.any(in_nec):
            ang = rng.uniform(0.0, 2.0 * math.pi, size=int(np.count_nonzero(in_nec))).astype(np.float32)
            rad = rng.uniform(3.8, 9.2, size=ang.size).astype(np.float32)
            idx_n = n_desmo + np.flatnonzero(in_nec)
            x_st[idx_n] = cx + rad * np.cos(ang)
            y_st[idx_n] = cy + rad * np.sin(ang)
        self.x[sl] = x_st
        self.y[sl] = y_st
        self.agent_type[sl] = AGENT_STROMAL

        # Clamp all active coordinates cleanly into domain interior
        np.clip(self.x[:total], 0.05, DOMAIN_SIZE_MM - 0.05, out=self.x[:total])
        np.clip(self.y[:total], 0.05, DOMAIN_SIZE_MM - 0.05, out=self.y[:total])

        # Compute initial density grids
        self._update_density_grids()

        # Initialize subtle smooth physiological tissue heterogeneity
        raw_noise = rng.normal(0.0, 0.08, size=(GRID_SIZE, GRID_SIZE)).astype(np.float32)
        self._smooth_2d(raw_noise, self._tissue_vasc_noise, passes=3)
        self._tissue_ecm_base = np.clip(
            np.float32(3.0) + np.float32(3.0) * self._tissue_vasc_noise,
            2.4,
            3.6,
        ).astype(np.float32)

        # Initialize vascular map: peripheral perfusion, collapsed/hypovascular core
        r0 = self._grid_r0
        v_init = np.float32(0.88) / (
            np.float32(1.0) + np.exp(-(r0 - np.float32(2.95)) / np.float32(0.42))
        )
        v_init = np.clip(v_init + self._tissue_vasc_noise, 0.004, 0.96).astype(np.float32)
        self.vascular[...] = v_init

        # Initialize oxygen near equilibrium and run short relaxation for exact balance
        o2_init = np.clip(
            np.float32(0.88) / (
                np.float32(1.0) + np.exp(-(r0 - np.float32(2.65)) / np.float32(0.55))
            ),
            0.02,
            0.95,
        ).astype(np.float32)
        self.oxygen[...] = o2_init
        for _ in range(12):
            self._step_oxygen_pde(0.05)

        # Initialize ECM stiffness (kPa): ~3.0 kPa healthy tissue, 24-30 kPa desmoplastic rim
        self._smooth_2d(self.prolif_density, self._g_prolif_sm, passes=2)
        self._smooth_2d(self.tumor_density, self._g_tumor_sm, passes=2)
        self._smooth_2d(self.stromal_density, self._g_smooth1, passes=2)
        desmo_ring = np.exp(-0.5 * ((r0 - np.float32(3.25)) / np.float32(0.68)) ** 2)
        tumor_core = np.float32(1.0) / (
            np.float32(1.0) + np.exp((r0 - np.float32(3.50)) / np.float32(0.35))
        )
        ecm_init = (
            self._tissue_ecm_base
            + np.float32(13.5) * tumor_core
            + np.float32(12.5) * desmo_ring
            + np.float32(0.45) * np.minimum(self._g_prolif_sm, np.float32(8.0))
        )
        np.clip(ecm_init, 1.5, 40.0, out=self.ecm)

        # Initialize drug concentration to zero
        self.drug.fill(0.0)

        self.last_metrics = self._compute_metrics(step_ms=0.0)

    # ------------------------------------------------------------------
    # Interactive Perturbation Controls
    # ------------------------------------------------------------------
    def trigger_perturbation(self, name: str, intensity: float = 1.0) -> None:
        """Activate or update a biophysical perturbation, or reset the simulation."""
        key = name.strip().lower()
        if key == "reset":
            self.reset()
            return
        if key not in _VALID_PERTURBATIONS:
            raise ValueError(
                f"Unknown perturbation '{name}'. Expected one of "
                f"{sorted(_VALID_PERTURBATIONS)} or 'reset'."
            )

        val = float(intensity)
        if val <= 0.0:
            self.clear_perturbation(key)
            return

        was_active = key in self.active_perturbations
        self.active_perturbations[key] = float(min(max(val, 0.0), 2.0))
        if key == "hypoxia_angiogenesis" and not was_active:
            self._angio_elapsed = 0.0
        elif key == "targeted_therapy" and not was_active:
            self._therapy_elapsed = 0.0

    def clear_perturbation(self, name: str) -> None:
        """Deactivate a specific perturbation (or 'all' perturbations)."""
        key = name.strip().lower()
        if key == "all":
            self.active_perturbations.clear()
            self._angio_elapsed = 0.0
            self._therapy_elapsed = 0.0
            return
        self.active_perturbations.pop(key, None)
        if key == "hypoxia_angiogenesis":
            self._angio_elapsed = 0.0
        elif key == "targeted_therapy":
            self._therapy_elapsed = 0.0

    def toggle_perturbation(self, name: str, intensity: float = 1.0) -> bool:
        """Toggle a perturbation on/off and return its new active state."""
        key = name.strip().lower()
        if key == "reset":
            self.reset()
            return False
        if key in self.active_perturbations:
            self.clear_perturbation(key)
            return False
        self.trigger_perturbation(key, intensity=intensity)
        return True

    # ------------------------------------------------------------------
    # Density Grid & Internal Fast PDE Helpers
    # ------------------------------------------------------------------
    def _update_density_grids(self) -> None:
        """Compute all 5 per-type density grids + total & tumor densities via one bincount."""
        n = self.n_active
        if n == 0:
            self._type_densities.fill(0.0)
            self.tumor_density.fill(0.0)
            self.density.fill(0.0)
            return

        ix = self._buf_i32_x[:n]
        iy = self._buf_i32_y[:n]
        flat = self._buf_flat[:n]
        bkey = self._buf_bkey[:n]

        np.multiply(self.x[:n], np.float32(_INV_DX), out=self._buf_f1[:n])
        np.clip(self._buf_f1[:n], 0.0, float(GRID_SIZE - 1), out=self._buf_f1[:n])
        np.copyto(ix, self._buf_f1[:n], casting="unsafe")

        np.multiply(self.y[:n], np.float32(_INV_DX), out=self._buf_f2[:n])
        np.clip(self._buf_f2[:n], 0.0, float(GRID_SIZE - 1), out=self._buf_f2[:n])
        np.copyto(iy, self._buf_f2[:n], casting="unsafe")

        np.multiply(iy, GRID_SIZE, out=flat)
        np.add(flat, ix, out=flat)

        # Single combined bincount over (type * 16384 + flat_idx)
        np.copyto(bkey, self.agent_type[:n], casting="unsafe")
        bkey *= _GRID_CELLS
        bkey += flat

        counts = np.bincount(bkey, minlength=5 * _GRID_CELLS)
        np.copyto(
            self._type_densities,
            counts.reshape(5, GRID_SIZE, GRID_SIZE),
            casting="unsafe",
        )

        # Tumor density = proliferative + hypoxic + necrotic
        np.add(self.prolif_density, self.hypoxic_density, out=self.tumor_density)
        np.add(self.tumor_density, self.necrotic_density, out=self.tumor_density)

        # Total density = tumor + tcell + stromal
        np.add(self.tumor_density, self.tcell_density, out=self.density)
        np.add(self.density, self.stromal_density, out=self.density)

    def _diffuse_inplace(
        self,
        field: np.ndarray,
        diffusion_coeff: float,
        dt: float,
    ) -> None:
        """Zero-allocation float32 internal Neumann diffusion for coupled PDEs."""
        if diffusion_coeff <= 0.0 or dt <= 0.0:
            return
        r_total = float(diffusion_coeff) * float(dt) / _CELL_AREA_MM2
        n_sub = max(1, int(math.ceil(r_total / _CFL_MAX_R)))
        r = np.float32(r_total / float(n_sub))
        four = np.float32(4.0)

        pad = self._diff_pad32
        lap = self._diff_lap32

        for _ in range(n_sub):
            pad[1:-1, 1:-1] = field
            pad[0, 1:-1] = field[0, :]
            pad[-1, 1:-1] = field[-1, :]
            pad[:, 0] = pad[:, 1]
            pad[:, -1] = pad[:, -2]

            np.add(pad[:-2, 1:-1], pad[2:, 1:-1], out=lap)
            np.add(lap, pad[1:-1, :-2], out=lap)
            np.add(lap, pad[1:-1, 2:], out=lap)
            lap -= four * field
            lap *= r
            field += lap

    def _smooth_2d(self, src: np.ndarray, dst: np.ndarray, passes: int = 1) -> None:
        """Fast separable [0.25, 0.5, 0.25] binomial smoothing on a 128x128 grid."""
        tmp = self._g_smooth2
        q = np.float32(0.25)
        h = np.float32(0.50)
        tq = np.float32(0.75)
        cur = src
        for _ in range(passes):
            # Horizontal pass -> tmp (minimized temp allocations)
            np.add(cur[:, :-2], cur[:, 2:], out=tmp[:, 1:-1])
            tmp[:, 1:-1] *= q
            tmp[:, 1:-1] += h * cur[:, 1:-1]
            tmp[:, 0] = tq * cur[:, 0] + q * cur[:, 1]
            tmp[:, -1] = tq * cur[:, -1] + q * cur[:, -2]
            # Vertical pass -> dst
            np.add(tmp[:-2, :], tmp[2:, :], out=dst[1:-1, :])
            dst[1:-1, :] *= q
            dst[1:-1, :] += h * tmp[1:-1, :]
            dst[0, :] = tq * tmp[0, :] + q * tmp[1, :]
            dst[-1, :] = tq * tmp[-1, :] + q * tmp[-2, :]
            cur = dst

    @staticmethod
    def _central_gradient(
        field: np.ndarray,
        gx: np.ndarray,
        gy: np.ndarray,
    ) -> None:
        """Compute central-difference spatial gradient (df/dx, df/dy) in mm^-1."""
        inv_2dx = np.float32(0.5 / DX_MM)
        inv_dx = np.float32(_INV_DX)

        # d/dx along axis 1
        np.subtract(field[:, 2:], field[:, :-2], out=gx[:, 1:-1])
        gx[:, 1:-1] *= inv_2dx
        np.subtract(field[:, 1], field[:, 0], out=gx[:, 0])
        gx[:, 0] *= inv_dx
        np.subtract(field[:, -1], field[:, -2], out=gx[:, -1])
        gx[:, -1] *= inv_dx

        # d/dy along axis 0
        np.subtract(field[2:, :], field[:-2, :], out=gy[1:-1, :])
        gy[1:-1, :] *= inv_2dx
        np.subtract(field[1, :], field[0, :], out=gy[0, :])
        gy[0, :] *= inv_dx
        np.subtract(field[-1, :], field[-2, :], out=gy[-1, :])
        gy[-1, :] *= inv_dx

    def _step_oxygen_pde(self, dt_days: float) -> None:
        """Advance oxygen reaction-diffusion PDE with unconditionally positive split step."""
        self._diffuse_inplace(self.oxygen, diffusion_coeff=0.55, dt=dt_days)

        dt32 = np.float32(dt_days)
        k_supply = np.float32(12.0)
        k_basal = np.float32(1.2)
        k_cons = np.float32(0.46)
        km = np.float32(0.08)

        # Local metabolic oxygen uptake (proliferative + hypoxic + mild immune/stromal)
        uptake = (
            self.prolif_density
            + np.float32(0.65) * self.hypoxic_density
            + np.float32(0.08) * self.stromal_density
            + np.float32(0.10) * self.tcell_density
        )
        source = k_supply * self.vascular
        sink_rate = source + k_basal + (k_cons * uptake) / (self.oxygen + km)

        # Patankar / semi-implicit linear update: strictly preserves O2 in [0, 1]
        self.oxygen[...] = (self.oxygen + dt32 * source) / (np.float32(1.0) + dt32 * sink_rate)
        np.clip(self.oxygen, 0.0, 1.0, out=self.oxygen)

    def _step_pde_fields(self, dt_days: float) -> None:
        """Advance vascular, oxygen, ECM stiffness, and drug PDEs and compute gradients."""
        dt32 = np.float32(dt_days)
        therapy = float(self.active_perturbations.get("targeted_therapy", 0.0))
        angio = float(self.active_perturbations.get("hypoxia_angiogenesis", 0.0))

        # Smooth key density fields once for PDE coupling and ABM taxis
        self._smooth_2d(self.density, self._g_smooth1, passes=2)
        self._smooth_2d(self.tumor_density, self._g_tumor_sm, passes=2)
        self._smooth_2d(self.prolif_density, self._g_prolif_sm, passes=1)
        self._smooth_2d(self.hypoxic_density, self._g_hyp_sm, passes=1)
        self._smooth_2d(self.tcell_density, self._g_tcell_sm, passes=1)

        # 1. Vascular perfusion PDE / remodeling
        v = self.vascular
        healthy_v = np.clip(np.float32(0.88) + self._tissue_vasc_noise, 0.65, 0.96)
        # Mechanical vessel compression & collapse inside dense solid tumor interior
        collapse = (
            np.float32(0.55)
            * np.clip((self._g_tumor_sm - np.float32(2.8)) * np.float32(0.22), 0.0, 1.0)
            * np.clip((np.float32(0.42) - self.oxygen) * np.float32(2.6), 0.0, 1.0)
        )
        # Baseline tissue vascular homeostasis strictly where tumor is sparse/cleared
        tissue_recovery = np.float32(0.28) * np.maximum(
            np.float32(0.0), np.float32(1.0) - self._g_tumor_sm * np.float32(0.60)
        ) * (healthy_v - v)
        # Mild basal angiogenic sprouting near the outer hypoxic-proliferative rim
        rim_signal = (
            np.clip(self._g_hyp_sm * np.float32(0.30), 0.0, 1.0)
            * np.clip(self._g_prolif_sm * np.float32(0.22), 0.0, 1.0)
            * np.clip((self.oxygen - np.float32(0.12)) * np.float32(5.0), 0.0, 1.0)
        )
        dv = tissue_recovery - collapse * v + np.float32(0.06) * rim_signal * (np.float32(0.70) - v)

        if angio > 0.0:
            self._angio_elapsed += dt_days
            ang32 = np.float32(angio)
            # Phase 1 (0 - 1.3 days): transient inner perfusion drop expands hypoxic shell
            if self._angio_elapsed < 1.3:
                drop_env = np.float32(math.sin(math.pi * self._angio_elapsed / 1.3))
                inner_mask = np.clip(self._g_tumor_sm * np.float32(0.28), 0.0, 1.0) * np.clip(
                    (np.float32(0.68) - self.oxygen) * np.float32(2.2), 0.0, 1.0
                )
                dv -= np.float32(1.85) * ang32 * drop_env * inner_mask * v
            # Phase 2 (> 0.65 days): VEGF angiogenic sprouting around tumor perimeter rim
            # (leaves deep anoxic core oxygen-deprived while supercharging invasive margin)
            if self._angio_elapsed > 0.65:
                ramp = np.float32(min(1.0, (self._angio_elapsed - 0.65) / 1.0))
                outer_rim = (
                    np.clip(self._g_prolif_sm * np.float32(0.28), 0.0, 1.0)
                    * np.clip((self.oxygen - np.float32(0.18)) * np.float32(4.0), 0.0, 1.0)
                    * np.clip((np.float32(0.82) - self.oxygen) * np.float32(2.5), 0.0, 1.0)
                )
                dv += np.float32(1.45) * ang32 * ramp * outer_rim * np.maximum(
                    np.float32(0.0), np.float32(0.96) - v
                )

        v += dt32 * dv
        self._diffuse_inplace(v, diffusion_coeff=0.008, dt=dt_days)
        np.clip(v, 0.004, 0.98, out=v)

        # 2. Oxygen reaction-diffusion PDE
        self._step_oxygen_pde(dt_days)

        # 3. ECM stiffness PDE (kPa in [1.5, 40.0])
        ecm = self.ecm
        self._smooth_2d(self.stromal_density, self._g_pressure, passes=1)  # temp reuse
        # Desmoplastic stiffening peaks at proliferative-stromal CAF interface
        prolif_norm = np.minimum(self._g_prolif_sm * np.float32(0.14), np.float32(1.2))
        stromal_norm = np.minimum(self._g_pressure * np.float32(0.45), np.float32(1.2))
        interface_caf = np.sqrt(prolif_norm * (stromal_norm + np.float32(0.35)))
        hyp_norm = np.minimum(self._g_hyp_sm * np.float32(0.16), np.float32(1.0))
        nec_norm = np.minimum(self.necrotic_density * np.float32(0.12), np.float32(1.0))

        angio_stiff_boost = np.float32(1.0 + 1.15 * angio)
        stiff_drive = (
            np.float32(0.42) * prolif_norm
            + np.float32(0.75) * interface_caf
            + np.float32(0.22) * hyp_norm
        ) * angio_stiff_boost

        # Target upper ceiling ~36-39 kPa under active desmoplasia
        deposition = np.float32(7.0) * stiff_drive * np.maximum(
            np.float32(0.0), (np.float32(39.0) - ecm) * np.float32(1.0 / 35.0)
        )
        # Homeostatic relaxation toward healthy tissue (~3 kPa) where tumor regresses
        relax_weight = np.float32(1.0) / (np.float32(1.0) + np.float32(0.85) * self._g_tumor_sm)
        relaxation = np.float32(0.45) * relax_weight * (ecm - self._tissue_ecm_base)
        # MMP-mediated softening in central necrotic regions
        proteolysis = np.float32(0.35) * nec_norm * np.maximum(np.float32(0.0), ecm - np.float32(8.0))

        ecm += dt32 * (deposition - relaxation - proteolysis)
        self._diffuse_inplace(ecm, diffusion_coeff=0.015, dt=dt_days)
        np.clip(ecm, 1.5, 40.0, out=ecm)

        # 4. Targeted therapy drug PDE ([0, 1])
        if therapy > 0.0:
            self._therapy_elapsed += dt_days
            self._diffuse_inplace(self.drug, diffusion_coeff=0.32, dt=dt_days)
            infuse = np.float32(4.2 * therapy) * self.vascular
            uptake_clear = (
                np.float32(0.85)
                + np.float32(0.055) * (self.prolif_density + np.float32(0.45) * self.hypoxic_density)
            )
            self.drug[...] = (self.drug + dt32 * infuse) / (
                np.float32(1.0) + dt32 * (infuse + uptake_clear)
            )
            np.clip(self.drug, 0.0, 1.0, out=self.drug)
        elif float(np.max(self.drug)) > 1e-6:
            self._diffuse_inplace(self.drug, diffusion_coeff=0.32, dt=dt_days)
            uptake_clear = (
                np.float32(0.95)
                + np.float32(0.055) * (self.prolif_density + np.float32(0.45) * self.hypoxic_density)
            )
            self.drug /= np.float32(1.0) + dt32 * uptake_clear
            np.clip(self.drug, 0.0, 1.0, out=self.drug)
        else:
            self.drug.fill(0.0)

        # 5. Compute smoothed mechanical pressure and spatial gradients for ABM
        # Excess packing pressure pushes overlapping cells smoothly outward
        np.subtract(self._g_smooth1, np.float32(2.2), out=self._g_pressure)
        np.maximum(self._g_pressure, np.float32(0.0), out=self._g_pressure)
        # Soft quadratic stiffening at high cell stacking (> 9 cells/voxel)
        self._g_pressure += np.float32(0.04) * (self._g_pressure * self._g_pressure)

        self._central_gradient(self._g_pressure, self._grad_px, self._grad_py)
        self._central_gradient(self.oxygen, self._grad_o2x, self._grad_o2y)
        self._central_gradient(self.ecm, self._grad_ecmx, self._grad_ecmy)
        self._central_gradient(self._g_tumor_sm, self._grad_tx, self._grad_ty)

    # ------------------------------------------------------------------
    # Vectorized ABM Dynamics
    # ------------------------------------------------------------------
    def _step_abm(self, dt_days: float) -> None:
        """Advance agent positions, cell cycle/division, transitions, killing, and turnover."""
        n = self.n_active
        if n == 0:
            return

        rng = self._rng
        dt32 = np.float32(dt_days)
        therapy = float(self.active_perturbations.get("targeted_therapy", 0.0))
        angio = float(self.active_perturbations.get("hypoxia_angiogenesis", 0.0))
        ic = float(self.active_perturbations.get("immune_checkpoint", 0.0))

        # Update effective ground-truth biophysical parameters
        angio_motility_boost = 1.0 + (
            1.15 * angio * min(1.0, max(0.0, (self._angio_elapsed - 0.35) / 1.2))
            if angio > 0.0
            else 0.0
        )
        self.true_D = self.base_D * angio_motility_boost
        self.true_rho = self.base_rho * (1.0 + 0.16 * angio)

        flat = self._buf_flat[:n]
        bkey = self._buf_bkey[:n]
        atypes = self.agent_type[:n]

        # Gather local scalar PDE values via fast 1D ravel lookup
        o2_loc = self._buf_f1[:n]
        drug_loc = self._buf_f2[:n]
        dens_loc = self._buf_f3[:n]
        tcell_loc = self._buf_f4[:n]

        np.take(self.oxygen.ravel(), flat, out=o2_loc)
        np.take(self.drug.ravel(), flat, out=drug_loc)
        np.take(self._g_smooth1.ravel(), flat, out=dens_loc)
        np.take(self._g_tcell_sm.ravel(), flat, out=tcell_loc)

        # ---- 1. Precombine drift velocity fields on (5, 128, 128) grid ----
        chemo_scale = 1.0 + 1.25 * angio
        p0 = np.float32(-0.015 * dt_days)
        p1 = np.float32(-0.008 * dt_days)
        p2 = np.float32(-0.0012 * dt_days)
        p3 = np.float32(-0.006 * dt_days)
        p4 = np.float32(-0.003 * dt_days)

        o2_0 = np.float32(0.32 * chemo_scale * dt_days)
        o2_1 = np.float32(0.14 * chemo_scale * dt_days)
        ecm_0 = np.float32(0.0045 * chemo_scale * dt_days)
        ecm_1 = np.float32(0.0015 * dt_days)
        ecm_4 = np.float32(0.0006 * dt_days)
        tc_3 = np.float32((0.025 + 0.24 * ic) * dt_days)

        dx_g = self._drift_x
        dy_g = self._drift_y

        # Proliferative (0)
        dx_g[0] = p0 * self._grad_px + o2_0 * self._grad_o2x + ecm_0 * self._grad_ecmx
        dy_g[0] = p0 * self._grad_py + o2_0 * self._grad_o2y + ecm_0 * self._grad_ecmy
        # Hypoxic (1)
        dx_g[1] = p1 * self._grad_px + o2_1 * self._grad_o2x + ecm_1 * self._grad_ecmx
        dy_g[1] = p1 * self._grad_py + o2_1 * self._grad_o2y + ecm_1 * self._grad_ecmy
        # Necrotic (2)
        np.multiply(self._grad_px, p2, out=dx_g[2])
        np.multiply(self._grad_py, p2, out=dy_g[2])
        # T-cell (3)
        dx_g[3] = p3 * self._grad_px + tc_3 * self._grad_tx
        dy_g[3] = p3 * self._grad_py + tc_3 * self._grad_ty
        # Stromal (4)
        dx_g[4] = p4 * self._grad_px + ecm_4 * self._grad_ecmx
        dy_g[4] = p4 * self._grad_py + ecm_4 * self._grad_ecmy

        # ---- 2. Vectorized Position Update (2 gathers instead of 13!) ----
        sigma_tumor = math.sqrt(2.0 * self.true_D * dt_days)
        sigma_tcell = math.sqrt(2.0 * (0.11 + 0.14 * ic) * dt_days)
        sigma_stromal = math.sqrt(2.0 * 0.0018 * dt_days)

        self._lut_brownian[AGENT_PROLIFERATIVE] = np.float32(sigma_tumor)
        self._lut_brownian[AGENT_HYPOXIC] = np.float32(0.55 * sigma_tumor)
        self._lut_brownian[AGENT_NECROTIC] = np.float32(0.08 * sigma_tumor)
        self._lut_brownian[AGENT_TCELL] = np.float32(sigma_tcell)
        self._lut_brownian[AGENT_STROMAL] = np.float32(sigma_stromal)

        rx = self._buf_rx[:n]
        ry = self._buf_ry[:n]
        tmp = self._buf_u1[:n]  # scratch before uniform draw
        rng.standard_normal(dtype=np.float32, out=rx)
        rng.standard_normal(dtype=np.float32, out=ry)

        np.take(self._lut_brownian, atypes, out=tmp)
        rx *= tmp
        ry *= tmp

        np.take(dx_g.ravel(), bkey, out=tmp)
        rx += tmp
        np.take(dy_g.ravel(), bkey, out=tmp)
        ry += tmp

        max_disp = np.float32(0.45 * DX_MM)
        np.clip(rx, -max_disp, max_disp, out=rx)
        np.clip(ry, -max_disp, max_disp, out=ry)

        self.x[:n] += rx
        self.y[:n] += ry
        np.clip(self.x[:n], 0.05, DOMAIN_SIZE_MM - 0.05, out=self.x[:n])
        np.clip(self.y[:n], 0.05, DOMAIN_SIZE_MM - 0.05, out=self.y[:n])

        # ---- 3. Stochastic Uniform Draws (2 arrays, float32, zero alloc) ----
        u1 = self._buf_u1[:n]
        u2 = self._buf_u2[:n]
        rng.random(dtype=np.float32, out=u1)
        rng.random(dtype=np.float32, out=u2)

        is_prolif = atypes == AGENT_PROLIFERATIVE
        is_hyp = atypes == AGENT_HYPOXIC

        # ---- 4. Cell Cycle Advancement & Proliferation (proliferative cells) ----
        # crowding_factor: strong contact inhibition inside dense untreated tumor (~0.30 at dens=9),
        # with strong competitive release (~1.80 at dens<=1.5) when therapy clears sensitive neighbors!
        crowding = self._buf_rx[:n]  # reuse scratch buffer
        np.multiply(dens_loc, np.float32(-0.18), out=crowding)
        crowding += np.float32(1.92)
        np.clip(crowding, 0.04, 1.92, out=crowding)

        o2_monod = self._buf_ry[:n]
        np.add(o2_loc, np.float32(0.18), out=o2_monod)
        np.divide(o2_loc, o2_monod, out=o2_monod)

        crowding *= o2_monod
        crowding *= np.float32(self.true_rho * dt_days)
        # Advance cell_cycle strictly for proliferative cells
        self.cell_cycle[:n] += crowding * is_prolif

        div_mask = is_prolif & (self.cell_cycle[:n] >= np.float32(1.0))
        div_idx = np.flatnonzero(div_mask)
        n_div = int(div_idx.size)
        if n_div > 0:
            # Reset parent cell cycles regardless of cap so they don't stay stuck >= 1
            self.cell_cycle[div_idx] -= np.float32(1.0)
            free_slots = self.max_agents - n
            if free_slots > 0:
                if n_div > free_slots:
                    div_idx = rng.choice(div_idx, size=free_slots, replace=False)
                    n_div = free_slots
                sl_new = slice(n, n + n_div)
                ang = rng.uniform(0.0, 2.0 * math.pi, size=n_div).astype(np.float32)
                sep = np.float32(0.045)
                self.x[sl_new] = np.clip(
                    self.x[div_idx] + sep * np.cos(ang), 0.05, DOMAIN_SIZE_MM - 0.05
                )
                self.y[sl_new] = np.clip(
                    self.y[div_idx] + sep * np.sin(ang), 0.05, DOMAIN_SIZE_MM - 0.05
                )
                self.agent_type[sl_new] = AGENT_PROLIFERATIVE
                # Inherit resistance + small Gaussian mutation (std = 0.04, clipped [0, 1])
                mut = rng.normal(0.0, 0.04, size=n_div).astype(np.float32)
                self.resistance[sl_new] = np.clip(self.resistance[div_idx] + mut, 0.0, 1.0)
                self.cell_cycle[sl_new] = rng.uniform(0.0, 0.15, size=n_div).astype(np.float32)
                self.necrotic_age[sl_new] = np.float32(0.0)
                self.alive[sl_new] = True
                self.n_active += n_div

        # Note: transitions and killing act on pre-division slice [:n] (newborn daughters start fresh)
        # ---- 4. Oxygen-Driven Microenvironment State Transitions ----
        # Proliferative -> Hypoxic when local oxygen < 0.25
        p_to_h = is_prolif & (o2_loc < np.float32(0.25)) & (u1 < np.float32(min(1.0, 6.0 * dt_days)))
        # Hypoxic -> Proliferative when local oxygen > 0.34
        h_to_p = is_hyp & (o2_loc > np.float32(0.34)) & (u1 < np.float32(min(1.0, 5.5 * dt_days)))
        # Hypoxic -> Necrotic when local oxygen < 0.08
        h_to_n = is_hyp & (o2_loc < np.float32(0.08)) & (u1 < np.float32(min(1.0, 3.0 * dt_days)))

        if np.any(p_to_h):
            atypes[p_to_h] = AGENT_HYPOXIC
        if np.any(h_to_p):
            atypes[h_to_p] = AGENT_PROLIFERATIVE
            self.cell_cycle[:n][h_to_p] = np.float32(0.15)
        if np.any(h_to_n):
            atypes[h_to_n] = AGENT_NECROTIC
            self.necrotic_age[:n][h_to_n] = np.float32(0.0)

        # ---- 5. Targeted Therapy Drug Killing (clonal selection & rebound) ----
        if therapy > 0.0 or float(np.max(drug_loc)) > 0.02:
            # Sensitive proliferative cells die rapidly: p_kill ~ drug * (1 - resistance)^2
            sens = np.float32(1.0) - self.resistance[:n]
            sens_sq = sens * sens
            kill_rate = np.float32(3.1) * drug_loc * sens_sq
            # Hypoxic cells are ~4x less susceptible to cycle-dependent targeted therapy
            eff_kill = np.where(
                atypes == AGENT_PROLIFERATIVE,
                kill_rate,
                np.where(atypes == AGENT_HYPOXIC, np.float32(0.25) * kill_rate, np.float32(0.0)),
            )
            p_kill = np.float32(1.0) - np.exp(-dt32 * eff_kill)
            killed_drug = (eff_kill > np.float32(0.0)) & (u2 < p_kill)
            if np.any(killed_drug):
                atypes[killed_drug] = AGENT_NECROTIC
                self.necrotic_age[:n][killed_drug] = np.float32(0.0)

        # ---- 6. Contact-Dependent T-cell Tumor Lysis ----
        # Weak basal immune surveillance + strong checkpoint-unleashed cytotoxic lysis
        lysis_gain = 0.03 + 2.4 * ic
        is_viable_tumor = (atypes == AGENT_PROLIFERATIVE) | (atypes == AGENT_HYPOXIC)
        cand_tc = is_viable_tumor & (tcell_loc > np.float32(0.30))
        if np.any(cand_tc):
            tc_idx = np.flatnonzero(cand_tc)
            tc_d = tcell_loc[tc_idx]
            lysis_rate = np.float32(lysis_gain) * (tc_d / (tc_d + np.float32(1.4)))
            p_lysis = np.float32(1.0) - np.exp(-dt32 * lysis_rate)
            u_tc = rng.random(tc_idx.size, dtype=np.float32)
            killed_sub = tc_idx[u_tc < p_lysis]
            if killed_sub.size > 0:
                atypes[killed_sub] = AGENT_NECROTIC
                self.necrotic_age[killed_sub] = np.float32(0.0)

        # ---- 7. Necrotic Dwell Aging & Phagocytic Clearance ----
        n_cur = self.n_active
        nec_idx_cur = np.flatnonzero(self.agent_type[:n_cur] == AGENT_NECROTIC)
        if nec_idx_cur.size > 0:
            self.necrotic_age[nec_idx_cur] += dt32

        # Peripheral/vascularized necrotic debris clears faster (dwell ~0.55 day) than
        # deep anoxic core necrosis (dwell ~6.5 days) so central core persists naturally.
        nec_pre = np.flatnonzero(self.agent_type[:n] == AGENT_NECROTIC)
        if nec_pre.size > 0:
            o2_nec = o2_loc[nec_pre]
            well_perf = o2_nec > np.float32(0.13)
            dwell_t = np.where(well_perf, np.float32(0.55), np.float32(6.5))
            c_prob = np.where(
                well_perf,
                np.float32(min(1.0, 3.4 * dt_days)),
                np.float32(min(1.0, 0.04 * dt_days)),
            )
            u_nec = rng.random(nec_pre.size, dtype=np.float32)
            cleared_idx = nec_pre[(self.necrotic_age[nec_pre] >= dwell_t) & (u_nec < c_prob)]
            if cleared_idx.size > 0:
                keep = self._buf_keep[:n_cur]
                keep.fill(True)
                keep[cleared_idx] = False
                self._compact_agents(keep)

        # ---- 8. Immune Checkpoint T-cell Recruitment ----
        tcell_cap = min(8_500, 3_000 + int(round(4_200 * ic))) if ic > 0.0 else 4_500
        if ic > 0.0:
            tcell_count = int(np.count_nonzero(self.agent_type[: self.n_active] == AGENT_TCELL))
            if tcell_count < tcell_cap and self.n_active < self.max_agents:
                n_recruit = min(
                    int(round(1_200.0 * ic * dt_days)),
                    tcell_cap - tcell_count,
                    self.max_agents - self.n_active,
                )
                if n_recruit > 0:
                    self._spawn_peritumoral_agents(n_recruit, AGENT_TCELL, r_min=3.4, r_max=7.2)

        # ---- 9. Homeostatic Population Floor (>= 25,400 active agents always) ----
        min_active_floor = 25_400
        if self.n_active < min_active_floor:
            deficit = min(min_active_floor - self.n_active, self.max_agents - self.n_active)
            if deficit > 0:
                # Replenish tissue-remodeling stromal fibroblasts + patrolling immune cells
                tcell_now = int(np.count_nonzero(self.agent_type[: self.n_active] == AGENT_TCELL))
                t_room = max(0, tcell_cap - tcell_now)
                t_frac = 0.45 if ic > 0.0 else 0.25
                n_add_tc = min(int(round(deficit * t_frac)), t_room)
                n_add_st = deficit - n_add_tc
                if n_add_tc > 0:
                    self._spawn_peritumoral_agents(n_add_tc, AGENT_TCELL, r_min=3.2, r_max=8.5)
                if n_add_st > 0:
                    self._spawn_domain_agents(n_add_st, AGENT_STROMAL)

    def _compact_agents(self, keep_mask: np.ndarray) -> None:
        """Compact active SoA prefix in place using preallocated scratch buffers."""
        n = self.n_active
        n_keep = int(np.count_nonzero(keep_mask))
        if n_keep == n:
            return
        if n_keep == 0:
            self.alive[:n] = False
            self.n_active = 0
            return

        # Zero-allocation compression via preallocated buffers
        fbuf = self._buf_f1[:n_keep]
        np.compress(keep_mask, self.x[:n], out=fbuf)
        self.x[:n_keep] = fbuf

        np.compress(keep_mask, self.y[:n], out=fbuf)
        self.y[:n_keep] = fbuf

        np.compress(keep_mask, self.resistance[:n], out=fbuf)
        self.resistance[:n_keep] = fbuf

        np.compress(keep_mask, self.cell_cycle[:n], out=fbuf)
        self.cell_cycle[:n_keep] = fbuf

        np.compress(keep_mask, self.necrotic_age[:n], out=fbuf)
        self.necrotic_age[:n_keep] = fbuf

        ubuf = self._buf_u8[:n_keep]
        np.compress(keep_mask, self.agent_type[:n], out=ubuf)
        self.agent_type[:n_keep] = ubuf

        self.alive[n_keep:n] = False
        self.n_active = n_keep

    def _spawn_peritumoral_agents(
        self,
        count: int,
        agent_type: int,
        r_min: float,
        r_max: float,
    ) -> None:
        """Append ``count`` agents in a peritumoral annulus around current centroid."""
        n = self.n_active
        count = min(count, self.max_agents - n)
        if count <= 0:
            return
        rng = self._rng
        cx, cy = self.tumor_centroid
        sl = slice(n, n + count)
        ang = rng.uniform(0.0, 2.0 * math.pi, size=count).astype(np.float32)
        u = rng.random(count, dtype=np.float32)
        rad = np.sqrt(np.float32(r_min * r_min) + u * np.float32(r_max * r_max - r_min * r_min))
        self.x[sl] = np.clip(np.float32(cx) + rad * np.cos(ang), 0.1, DOMAIN_SIZE_MM - 0.1)
        self.y[sl] = np.clip(np.float32(cy) + rad * np.sin(ang), 0.1, DOMAIN_SIZE_MM - 0.1)
        self.agent_type[sl] = np.uint8(agent_type)
        self.resistance[sl] = np.float32(0.0)
        self.cell_cycle[sl] = np.float32(0.0)
        self.necrotic_age[sl] = np.float32(0.0)
        self.alive[sl] = True
        self.n_active = n + count

    def _spawn_domain_agents(self, count: int, agent_type: int) -> None:
        """Append ``count`` homeostatic tissue agents distributed across the 20x20 mm domain."""
        n = self.n_active
        count = min(count, self.max_agents - n)
        if count <= 0:
            return
        rng = self._rng
        sl = slice(n, n + count)
        self.x[sl] = rng.uniform(0.2, DOMAIN_SIZE_MM - 0.2, size=count).astype(np.float32)
        self.y[sl] = rng.uniform(0.2, DOMAIN_SIZE_MM - 0.2, size=count).astype(np.float32)
        self.agent_type[sl] = np.uint8(agent_type)
        self.resistance[sl] = np.float32(0.0)
        self.cell_cycle[sl] = np.float32(0.0)
        self.necrotic_age[sl] = np.float32(0.0)
        self.alive[sl] = True
        self.n_active = n + count

    # ------------------------------------------------------------------
    # Step & Metrics
    # ------------------------------------------------------------------
    def step(self, dt_days: float = 0.05) -> SimulationMetrics:
        """Advance the coupled ABM + PDE simulation by ``dt_days`` and return metrics."""
        t0 = time.perf_counter()

        # 1. Advance 4 coupled PDE fields + compute spatial gradients
        #    (density grids and _buf_flat are kept synchronized at end of reset/step)
        self._step_pde_fields(dt_days)

        # 2. Advance vectorized ABM biophysical dynamics
        self._step_abm(dt_days)

        # 3. Refresh density grids and voxel indices for next step & sensor accessors
        self._update_density_grids()

        self.step_count += 1
        self.sim_time_days += float(dt_days)

        metrics = self._compute_metrics(step_ms=0.0)
        metrics.step_ms = (time.perf_counter() - t0) * 1000.0
        self.last_metrics = metrics
        return metrics

    def _compute_metrics(self, step_ms: float) -> SimulationMetrics:
        """Extract exact ground-truth ``SimulationMetrics`` from current state."""
        n = self.n_active
        atypes = self.agent_type[:n]

        # Fast exact counts directly from the already-computed per-type density grids
        n_prolif = int(round(float(np.sum(self.prolif_density))))
        n_hyp = int(round(float(np.sum(self.hypoxic_density))))
        n_nec = int(round(float(np.sum(self.necrotic_density))))
        n_tcell = int(round(float(np.sum(self.tcell_density))))
        n_stromal = int(round(float(np.sum(self.stromal_density))))

        counts: Dict[str, int] = {
            AGENT_TYPE_NAMES[AGENT_PROLIFERATIVE]: n_prolif,
            AGENT_TYPE_NAMES[AGENT_HYPOXIC]: n_hyp,
            AGENT_TYPE_NAMES[AGENT_NECROTIC]: n_nec,
            AGENT_TYPE_NAMES[AGENT_TCELL]: n_tcell,
            AGENT_TYPE_NAMES[AGENT_STROMAL]: n_stromal,
        }
        tumor_cell_count = n_prolif + n_hyp + n_nec

        # Viable tumor resistance statistics (falls back to all tumor if viable == 0)
        viable_mask = (atypes == AGENT_PROLIFERATIVE) | (atypes == AGENT_HYPOXIC)
        viable_count = n_prolif + n_hyp
        if viable_count > 0:
            res_viable = self.resistance[:n][viable_mask]
            mean_resistance = float(np.mean(res_viable))
            resistant_fraction = float(np.count_nonzero(res_viable >= np.float32(0.5))) / float(
                viable_count
            )
        elif tumor_cell_count > 0:
            tumor_mask = atypes <= AGENT_NECROTIC
            res_t = self.resistance[:n][tumor_mask]
            mean_resistance = float(np.mean(res_t))
            resistant_fraction = float(np.count_nonzero(res_t >= np.float32(0.5))) / float(
                tumor_cell_count
            )
        else:
            mean_resistance = 0.0
            resistant_fraction = 0.0

        # Tumor centroid from tumor density grid (O(16384), smooth & stable)
        tumor_sum = float(np.sum(self.tumor_density))
        if tumor_sum > 0.0:
            inv_tsum = 1.0 / tumor_sum
            cx = float(np.sum(self.tumor_density * self._grid_xx)) * inv_tsum
            cy = float(np.sum(self.tumor_density * self._grid_yy)) * inv_tsum
            self.tumor_centroid = (cx, cy)
        else:
            cx, cy = self.tumor_centroid

        # Smooth density-saturated equivalent tumor area, radius, and spherical volume
        # Saturated occupancy >= ~5.5 cells/voxel -> 1.0, giving smooth shrinkage & rebound
        occ = np.minimum(self.tumor_density * np.float32(0.18), np.float32(1.0))
        tumor_area_mm2 = float(np.sum(occ)) * _CELL_AREA_MM2
        tumor_radius_mm = math.sqrt(tumor_area_mm2 / math.pi) if tumor_area_mm2 > 0.0 else 0.0
        tumor_volume_mm3 = (4.0 / 3.0) * math.pi * (tumor_radius_mm ** 3)

        # Invasion front: 95th-percentile radial distance of proliferative cells via O(N) partition
        if n_prolif > 0:
            pmask = atypes == AGENT_PROLIFERATIVE
            dx_p = self.x[:n][pmask] - np.float32(cx)
            dy_p = self.y[:n][pmask] - np.float32(cy)
            r2_p = dx_p * dx_p + dy_p * dy_p
            k95 = min(r2_p.size - 1, int(0.95 * (r2_p.size - 1)))
            r2_95 = float(np.partition(r2_p, k95)[k95])
            invasion_front_mm = math.sqrt(max(0.0, r2_95))
        else:
            invasion_front_mm = tumor_radius_mm

        # Mean oxygen experienced by viable tumor cells (fallback to total tumor density)
        viable_grid = self.prolif_density + self.hypoxic_density
        viable_grid_sum = float(np.sum(viable_grid))
        if viable_grid_sum > 0.0:
            mean_oxygen_tumor = float(np.sum(self.oxygen * viable_grid)) / viable_grid_sum
        elif tumor_sum > 0.0:
            mean_oxygen_tumor = float(np.sum(self.oxygen * self.tumor_density)) / tumor_sum
        else:
            mean_oxygen_tumor = float(np.mean(self.oxygen))

        mean_ecm_kpa = float(np.mean(self.ecm))
        peak_ecm_kpa = float(np.max(self.ecm))
        mean_drug = float(np.mean(self.drug))

        return SimulationMetrics(
            step=self.step_count,
            sim_time_days=self.sim_time_days,
            step_ms=step_ms,
            total_agents=n,
            counts=counts,
            tumor_cell_count=tumor_cell_count,
            resistant_fraction=resistant_fraction,
            mean_resistance=mean_resistance,
            tumor_radius_mm=tumor_radius_mm,
            tumor_area_mm2=tumor_area_mm2,
            tumor_volume_mm3=tumor_volume_mm3,
            invasion_front_mm=invasion_front_mm,
            mean_oxygen_tumor=mean_oxygen_tumor,
            mean_ecm_kpa=mean_ecm_kpa,
            peak_ecm_kpa=peak_ecm_kpa,
            mean_drug=mean_drug,
            true_rho=self.true_rho,
            true_D=self.true_D,
            active_perturbations=dict(self.active_perturbations),
        )

    def get_current_metrics(self) -> SimulationMetrics:
        """Return the latest ``SimulationMetrics`` without advancing the simulation."""
        if self.last_metrics is None:
            self.last_metrics = self._compute_metrics(step_ms=0.0)
        return self.last_metrics

    # ------------------------------------------------------------------
    # Binary Packing & Zero-Copy Density Grid Accessors
    # ------------------------------------------------------------------
    def pack_agents_binary(self) -> bytes:
        """Pack active agents into compact ``n_active * 6`` bytes for WebGL2 streaming.

        Binary record layout (little-endian, 6 bytes per agent):
            ``uint16 x_u16`` (mapped from ``[0, DOMAIN_SIZE_MM]`` to ``[0, 65535]``),
            ``uint16 y_u16`` (mapped from ``[0, DOMAIN_SIZE_MM]`` to ``[0, 65535]``),
            ``uint8 agent_type``,
            ``uint8 resistance_u8`` (mapped from ``[0, 1]`` to ``[0, 255]``).
        """
        n = self.n_active
        if n == 0:
            return b""

        buf = self._pack_buf[:n]
        pos_scale = np.float32(65535.0 / DOMAIN_SIZE_MM)
        tmp = self._buf_f1[:n]

        np.multiply(self.x[:n], pos_scale, out=tmp)
        np.clip(tmp, 0.0, 65535.0, out=tmp)
        np.copyto(buf["x"], tmp, casting="unsafe")

        np.multiply(self.y[:n], pos_scale, out=tmp)
        np.clip(tmp, 0.0, 65535.0, out=tmp)
        np.copyto(buf["y"], tmp, casting="unsafe")

        buf["t"] = self.agent_type[:n]

        np.multiply(self.resistance[:n], np.float32(255.0), out=tmp)
        np.clip(tmp, 0.0, 255.0, out=tmp)
        np.copyto(buf["r"], tmp, casting="unsafe")

        return buf.tobytes()

    def pack_fields_uint8(self, downsample: int = 64) -> Dict[str, bytes]:
        """Downsample ``oxygen``, ``ecm``, and ``drug`` fields to ``uint8`` texture bytes."""
        ds = int(downsample)
        if ds <= 0 or ds > GRID_SIZE:
            raise ValueError(f"downsample must be in [1, {GRID_SIZE}], got {downsample}")

        def _ds_field(arr: np.ndarray) -> np.ndarray:
            if ds == GRID_SIZE:
                return arr
            if GRID_SIZE % ds == 0:
                k = GRID_SIZE // ds
                return arr.reshape(ds, k, ds, k).mean(axis=(1, 3))
            idx = np.linspace(0, GRID_SIZE - 1, ds).astype(np.int32)
            return arr[np.ix_(idx, idx)]

        o2_u8 = np.clip(_ds_field(self.oxygen) * np.float32(255.0), 0.0, 255.0).astype(np.uint8)
        ecm_u8 = np.clip(_ds_field(self.ecm) * np.float32(255.0 / 40.0), 0.0, 255.0).astype(
            np.uint8
        )
        drug_u8 = np.clip(_ds_field(self.drug) * np.float32(255.0), 0.0, 255.0).astype(np.uint8)

        return {
            "oxygen": o2_u8.tobytes(),
            "ecm": ecm_u8.tobytes(),
            "drug": drug_u8.tobytes(),
        }

    def get_tumor_density_grid(self) -> np.ndarray:
        """Return precomputed 128x128 float32 total tumor cell density grid."""
        return self.tumor_density

    def get_proliferative_density_grid(self) -> np.ndarray:
        """Return precomputed 128x128 float32 proliferative cell density grid."""
        return self.prolif_density

    def get_necrotic_density_grid(self) -> np.ndarray:
        """Return precomputed 128x128 float32 necrotic cell density grid."""
        return self.necrotic_density
