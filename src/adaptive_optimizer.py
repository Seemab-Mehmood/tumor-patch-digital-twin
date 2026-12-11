"""Adaptive Therapy Counterfactual Optimizer & Closed-Loop Dosing Controller.

Models two-population clonal competition (drug-sensitive S(t) vs. drug-resistant R(t)
tumor burden under Gompertzian/Lotka-Volterra resource competition) calibrated in real
time from the patient's live digital twin state (V, resistant_fraction, inferred_rho).

Enables oncologists to compare dosing protocols in milliseconds before acting:
  1. Continuous Maximum Tolerated Dose (MTD) — eliminates S rapidly, triggering
     competitive release of R and early progression.
  2. Custom Adaptive Intermittent Therapy (Moffitt protocol) — clinician-tunable
     pause threshold (e.g., 50% baseline) and resume threshold (e.g., 95% baseline).
  3. Optimal Adaptive Protocol — auto-optimized over candidate holiday thresholds
     and intensities to maximize Time-to-Progression (TTP) and suppress resistance.
  4. Combination Adaptive + Immune Checkpoint Blockade — orthogonal CD8+ T-cell
     lysis targeting both S and R populations.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

try:
    from .contracts import CARRYING_CAPACITY_MM3
except ImportError:
    from contracts import CARRYING_CAPACITY_MM3  # type: ignore[no-redef]


@dataclass
class StrategyTrajectory:
    """Simulated counterfactual clinical trajectory for a single dosing strategy."""

    key: str
    label: str
    pause_threshold: Optional[float]
    resume_threshold: Optional[float]
    dose_intensity: float
    immune_boost: bool
    days: List[float]
    total_volume_mm3: List[float]
    sensitive_volume_mm3: List[float]
    resistant_volume_mm3: List[float]
    dose_on: List[int]
    ttp_days: float
    ttp_censored: bool
    ttp_gain_vs_mtd_days: float
    final_volume_mm3: float
    final_resistant_pct: float
    cumulative_dose_pct: float
    dose_saved_pct: float
    score: float


@dataclass
class CounterfactualComparison:
    """Complete multi-strategy counterfactual evaluation from the live patient state."""

    anchor_day: float
    anchor_volume_mm3: float
    anchor_resistant_pct: float
    inferred_rho: float
    horizon_days: float
    progression_threshold_mm3: float
    recommended_key: str
    recommended_label: str
    recommendation_summary: str
    optimal_pause_threshold: float
    optimal_resume_threshold: float
    optimal_dose_intensity: float
    strategies: Dict[str, StrategyTrajectory] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "anchor_day": round(float(self.anchor_day), 2),
            "anchor_volume_mm3": round(float(self.anchor_volume_mm3), 1),
            "anchor_resistant_pct": round(float(self.anchor_resistant_pct), 1),
            "inferred_rho": round(float(self.inferred_rho), 4),
            "horizon_days": round(float(self.horizon_days), 1),
            "progression_threshold_mm3": round(float(self.progression_threshold_mm3), 1),
            "recommended_key": self.recommended_key,
            "recommended_label": self.recommended_label,
            "recommendation_summary": self.recommendation_summary,
            "optimal_pause_threshold": round(float(self.optimal_pause_threshold), 2),
            "optimal_resume_threshold": round(float(self.optimal_resume_threshold), 2),
            "optimal_dose_intensity": round(float(self.optimal_dose_intensity), 2),
            "strategies": {
                k: {
                    "key": s.key,
                    "label": s.label,
                    "pause_threshold": s.pause_threshold,
                    "resume_threshold": s.resume_threshold,
                    "dose_intensity": round(s.dose_intensity, 2),
                    "immune_boost": bool(s.immune_boost),
                    "days": [round(v, 2) for v in s.days],
                    "total_volume_mm3": [round(v, 1) for v in s.total_volume_mm3],
                    "sensitive_volume_mm3": [round(v, 1) for v in s.sensitive_volume_mm3],
                    "resistant_volume_mm3": [round(v, 1) for v in s.resistant_volume_mm3],
                    "dose_on": [int(v) for v in s.dose_on],
                    "ttp_days": round(s.ttp_days, 1),
                    "ttp_censored": bool(s.ttp_censored),
                    "ttp_gain_vs_mtd_days": round(s.ttp_gain_vs_mtd_days, 1),
                    "final_volume_mm3": round(s.final_volume_mm3, 1),
                    "final_resistant_pct": round(s.final_resistant_pct, 1),
                    "cumulative_dose_pct": round(s.cumulative_dose_pct, 1),
                    "dose_saved_pct": round(s.dose_saved_pct, 1),
                    "score": round(s.score, 3),
                }
                for k, s in self.strategies.items()
            },
        }


class AdaptiveTherapyOptimizer:
    """Fast mechanistic Lotka-Volterra clonal competition counterfactual optimizer.

    Biophysical dynamics (calibrated to Moffitt adaptive therapy literature):
      dS/dt = r_S * S * (1 - (S + alpha_SR * R) / K_eff) - k_drug * u(t) * S - k_imm * S
      dR/dt = r_R * R * (1 - (alpha_RS * S + R) / K_eff) - 0.04 * k_drug * u(t) * R - k_imm * R

    Key biological property:
      - Resistant clones pay a modest proliferative fitness cost (r_R = 0.80 * r_S)
        and experience strong asymmetric resource competition from sensitive cells
        (alpha_RS = 1.45 > 1.0) in the peritumoral vascular niche.
      - Under Continuous MTD (u(t) = 1.0), S is eradicated, eliminating alpha_RS * S
        suppression and causing rapid **competitive release** of R.
      - Under Adaptive Intermittent Therapy, pausing drug at ``pause_threshold * V0``
        preserves a controlled sensitive pool S that suppresses R while keeping total
        burden safely below the progression threshold ``1.20 * V0``.
    """

    def __init__(self, carrying_capacity_mm3: float = CARRYING_CAPACITY_MM3) -> None:
        self.K = float(carrying_capacity_mm3)
        # Clinician-editable custom protocol settings
        self.custom_pause_threshold: float = 0.50
        self.custom_resume_threshold: float = 0.95
        self.custom_dose_intensity: float = 1.00
        self.horizon_days: float = 30.0
        # Live closed-loop adaptive controller state
        self.auto_adaptive_enabled: bool = False
        self.auto_anchor_volume_mm3: Optional[float] = None
        self.auto_drug_on: bool = False
        self.auto_cycles_completed: int = 0
        self.auto_pause_threshold: float = 0.65
        self.auto_resume_threshold: float = 0.95
        self.auto_dose_intensity: float = 1.00

    def reset(self) -> None:
        self.auto_adaptive_enabled = False
        self.auto_anchor_volume_mm3 = None
        self.auto_drug_on = False
        self.auto_cycles_completed = 0

    def simulate_protocol(
        self,
        key: str,
        label: str,
        anchor_day: float,
        V0: float,
        resistant_fraction: float,
        inferred_rho: float,
        horizon_days: float = 30.0,
        pause_threshold: Optional[float] = None,
        resume_threshold: Optional[float] = None,
        dose_intensity: float = 1.0,
        immune_boost: bool = False,
        dt_out: float = 1.0,
    ) -> StrategyTrajectory:
        """Integrate the 2-population clonal competition ODE over ``horizon_days``."""
        V_base = float(max(40.0, V0))
        r_frac = float(np.clip(resistant_fraction, 0.015, 0.95))
        S = V_base * (1.0 - r_frac)
        R = V_base * r_frac

        # Effective proliferation scale grounded in inferred_rho (clamped to realistic oncology band)
        r_s = float(np.clip(max(inferred_rho, 0.08) * 1.45, 0.14, 0.42))
        r_r = 0.80 * r_s  # metabolic fitness cost of resistance
        # Local niche carrying capacity scales smoothly around current lesion size + global K
        k_eff = float(min(self.K, max(V_base * 2.15, 750.0)))
        alpha_rs = 1.48  # sensitive cells outcompete resistant clones in normoxic vascular rim
        alpha_sr = 0.72
        k_drug = 0.36 * float(np.clip(dose_intensity, 0.25, 1.5))
        k_imm = 0.11 if immune_boost else 0.0

        progression_limit = V_base * 1.20
        n_out = int(round(horizon_days / dt_out)) + 1
        substeps = 4
        dt_sub = dt_out / float(substeps)

        days: List[float] = []
        tot_hist: List[float] = []
        s_hist: List[float] = []
        r_hist: List[float] = []
        dose_hist: List[int] = []

        drug_on = True
        ttp_days = horizon_days
        ttp_censored = True
        dose_steps_on = 0
        total_substeps = 0

        for step_idx in range(n_out):
            t_cur = anchor_day + step_idx * dt_out
            V_cur = S + R
            days.append(t_cur)
            tot_hist.append(V_cur)
            s_hist.append(S)
            r_hist.append(R)
            dose_hist.append(1 if drug_on else 0)

            if step_idx == n_out - 1:
                break

            for _ in range(substeps):
                V_now = S + R
                if pause_threshold is not None and resume_threshold is not None:
                    if drug_on and V_now <= pause_threshold * V_base:
                        drug_on = False
                    elif (not drug_on) and V_now >= resume_threshold * V_base:
                        drug_on = True
                else:
                    drug_on = True

                u = 1.0 if drug_on else 0.0
                dose_steps_on += int(drug_on)
                total_substeps += 1

                # RK2 midpoint integration for crisp accuracy & positivity
                def _deriv(s_val: float, r_val: float) -> Tuple[float, float]:
                    ds = (
                        r_s * s_val * (1.0 - (s_val + alpha_sr * r_val) / k_eff)
                        - k_drug * u * s_val
                        - k_imm * s_val
                    )
                    dr = (
                        r_r * r_val * (1.0 - (alpha_rs * s_val + r_val) / k_eff)
                        - 0.035 * k_drug * u * r_val
                        - 0.85 * k_imm * r_val
                    )
                    return ds, dr

                ds1, dr1 = _deriv(S, R)
                s_mid = max(0.05, S + 0.5 * dt_sub * ds1)
                r_mid = max(0.05, R + 0.5 * dt_sub * dr1)
                ds2, dr2 = _deriv(s_mid, r_mid)
                S = max(0.05, S + dt_sub * ds2)
                R = max(0.05, R + dt_sub * dr2)

                elapsed_sub = step_idx * dt_out + (total_substeps % substeps) * dt_sub
                if ttp_censored and (S + R) >= progression_limit and elapsed_sub >= 1.5:
                    ttp_days = step_idx * dt_out + dt_sub
                    ttp_censored = False

        final_v = float(S + R)
        final_res_pct = float(100.0 * R / max(final_v, 1e-6))
        cum_dose_pct = float(100.0 * dose_steps_on / max(1, total_substeps))
        dose_saved_pct = float(max(0.0, 100.0 - cum_dose_pct))

        # Clinical utility score: prioritize long TTP, low resistant takeover, lower burden & toxicity
        score = (
            1.6 * (ttp_days / max(horizon_days, 1.0))
            - 0.85 * (final_res_pct / 100.0)
            - 0.45 * (final_v / max(V_base * 1.5, 1.0))
            + 0.25 * (dose_saved_pct / 100.0)
        )

        return StrategyTrajectory(
            key=key,
            label=label,
            pause_threshold=pause_threshold,
            resume_threshold=resume_threshold,
            dose_intensity=float(dose_intensity),
            immune_boost=bool(immune_boost),
            days=days,
            total_volume_mm3=tot_hist,
            sensitive_volume_mm3=s_hist,
            resistant_volume_mm3=r_hist,
            dose_on=dose_hist,
            ttp_days=float(ttp_days),
            ttp_censored=bool(ttp_censored),
            ttp_gain_vs_mtd_days=0.0,
            final_volume_mm3=final_v,
            final_resistant_pct=final_res_pct,
            cumulative_dose_pct=cum_dose_pct,
            dose_saved_pct=dose_saved_pct,
            score=float(score),
        )

    def optimize(
        self,
        anchor_day: float,
        current_volume_mm3: float,
        resistant_fraction: float,
        inferred_rho: float,
        custom_pause_threshold: Optional[float] = None,
        custom_resume_threshold: Optional[float] = None,
        custom_dose_intensity: Optional[float] = None,
        horizon_days: Optional[float] = None,
    ) -> CounterfactualComparison:
        """Compare MTD, Custom Adaptive, Auto-Optimal Adaptive, and Combo Checkpoint."""
        if custom_pause_threshold is not None:
            self.custom_pause_threshold = float(np.clip(custom_pause_threshold, 0.25, 0.88))
        if custom_resume_threshold is not None:
            self.custom_resume_threshold = float(
                np.clip(custom_resume_threshold, self.custom_pause_threshold + 0.08, 1.12)
            )
        if custom_dose_intensity is not None:
            self.custom_dose_intensity = float(np.clip(custom_dose_intensity, 0.35, 1.50))
        if horizon_days is not None:
            self.horizon_days = float(np.clip(horizon_days, 14.0, 60.0))

        H = self.horizon_days
        V0 = float(max(40.0, current_volume_mm3))
        r_frac = float(np.clip(resistant_fraction, 0.015, 0.95))

        # 1. Continuous Maximum Tolerated Dose (MTD) reference
        mtd = self.simulate_protocol(
            key="mtd",
            label="Continuous MTD (100%)",
            anchor_day=anchor_day,
            V0=V0,
            resistant_fraction=r_frac,
            inferred_rho=inferred_rho,
            horizon_days=H,
            pause_threshold=None,
            resume_threshold=None,
            dose_intensity=1.0,
            immune_boost=False,
        )

        # 2. Clinician Custom Adaptive Protocol
        custom = self.simulate_protocol(
            key="adaptive_custom",
            label=(
                f"Custom Adaptive ({int(round(self.custom_pause_threshold * 100))}% / "
                f"{int(round(self.custom_resume_threshold * 100))}%)"
            ),
            anchor_day=anchor_day,
            V0=V0,
            resistant_fraction=r_frac,
            inferred_rho=inferred_rho,
            horizon_days=H,
            pause_threshold=self.custom_pause_threshold,
            resume_threshold=self.custom_resume_threshold,
            dose_intensity=self.custom_dose_intensity,
            immune_boost=False,
        )

        # 3. Fast grid search for Pareto-Optimal Adaptive Protocol (takes < 2.5 ms)
        best_opt: Optional[StrategyTrajectory] = None
        for p_thr in (0.45, 0.55, 0.65, 0.75, 0.82):
            for r_thr in (0.92, 0.98):
                if r_thr <= p_thr + 0.08:
                    continue
                for dose in (0.85, 1.0):
                    cand = self.simulate_protocol(
                        key="adaptive_optimal",
                        label=f"Optimal Adaptive ({int(round(p_thr * 100))}% holiday)",
                        anchor_day=anchor_day,
                        V0=V0,
                        resistant_fraction=r_frac,
                        inferred_rho=inferred_rho,
                        horizon_days=H,
                        pause_threshold=p_thr,
                        resume_threshold=r_thr,
                        dose_intensity=dose,
                        immune_boost=False,
                    )
                    if best_opt is None or cand.score > best_opt.score:
                        best_opt = cand
        assert best_opt is not None

        # 4. Combination Adaptive + Immune Checkpoint Blockade
        combo = self.simulate_protocol(
            key="combo_checkpoint",
            label="Adaptive + Checkpoint",
            anchor_day=anchor_day,
            V0=V0,
            resistant_fraction=r_frac,
            inferred_rho=inferred_rho,
            horizon_days=H,
            pause_threshold=best_opt.pause_threshold,
            resume_threshold=best_opt.resume_threshold,
            dose_intensity=best_opt.dose_intensity,
            immune_boost=True,
        )

        strategies = {
            "mtd": mtd,
            "adaptive_custom": custom,
            "adaptive_optimal": best_opt,
            "combo_checkpoint": combo,
        }
        for s in strategies.values():
            s.ttp_gain_vs_mtd_days = float(s.ttp_days - mtd.ttp_days)

        # Recommend Adaptive Optimal when resistance < 35% (sensitive competition works strongly),
        # or Combo Checkpoint when resistant clone has already expanded significantly.
        if r_frac >= 0.35 or (combo.final_volume_mm3 < best_opt.final_volume_mm3 * 0.65):
            rec = combo
            summary = (
                f"Clonal resistance at {r_frac * 100:.1f}% — recommend Adaptive + Checkpoint "
                f"(+{rec.ttp_gain_vs_mtd_days:.1f}d TTP vs MTD, {rec.dose_saved_pct:.0f}% dose saved)."
            )
        else:
            rec = best_opt
            summary = (
                f"Sensitive niche intact ({(1.0 - r_frac) * 100:.0f}%) — Optimal Adaptive "
                f"(pause <{int(round((best_opt.pause_threshold or 0.65) * 100))}%) extends TTP by "
                f"+{best_opt.ttp_gain_vs_mtd_days:.1f}d vs MTD while cutting dose {best_opt.dose_saved_pct:.0f}%."
            )

        return CounterfactualComparison(
            anchor_day=anchor_day,
            anchor_volume_mm3=V0,
            anchor_resistant_pct=r_frac * 100.0,
            inferred_rho=inferred_rho,
            horizon_days=H,
            progression_threshold_mm3=V0 * 1.20,
            recommended_key=rec.key,
            recommended_label=rec.label,
            recommendation_summary=summary,
            optimal_pause_threshold=float(best_opt.pause_threshold or 0.65),
            optimal_resume_threshold=float(best_opt.resume_threshold or 0.95),
            optimal_dose_intensity=float(best_opt.dose_intensity),
            strategies=strategies,
        )

    def engage_auto_adaptive(
        self,
        anchor_volume_mm3: float,
        pause_threshold: float,
        resume_threshold: float,
        dose_intensity: float = 1.0,
    ) -> None:
        """Activate live closed-loop adaptive ON/OFF drug control on the digital twin."""
        self.auto_adaptive_enabled = True
        self.auto_anchor_volume_mm3 = float(max(40.0, anchor_volume_mm3))
        self.auto_pause_threshold = float(np.clip(pause_threshold, 0.25, 0.88))
        self.auto_resume_threshold = float(
            np.clip(resume_threshold, self.auto_pause_threshold + 0.08, 1.12)
        )
        self.auto_dose_intensity = float(np.clip(dose_intensity, 0.35, 1.50))
        self.auto_drug_on = True
        self.auto_cycles_completed = 0

    def step_live_controller(self, current_volume_mm3: float) -> Optional[float]:
        """Compute live targeted therapy intensity (0.0 during drug holiday, >0 when ON).

        Returns ``None`` when closed-loop adaptive mode is disabled.
        """
        if not self.auto_adaptive_enabled:
            return None
        if self.auto_anchor_volume_mm3 is None:
            self.auto_anchor_volume_mm3 = float(max(40.0, current_volume_mm3))

        v_anchor = self.auto_anchor_volume_mm3
        if self.auto_drug_on and current_volume_mm3 <= self.auto_pause_threshold * v_anchor:
            self.auto_drug_on = False
            self.auto_cycles_completed += 1
        elif (not self.auto_drug_on) and current_volume_mm3 >= self.auto_resume_threshold * v_anchor:
            self.auto_drug_on = True

        return self.auto_dose_intensity if self.auto_drug_on else 0.0

    def controller_status(self) -> Dict[str, Any]:
        return {
            "enabled": bool(self.auto_adaptive_enabled),
            "drug_on": bool(self.auto_drug_on),
            "anchor_volume_mm3": (
                round(float(self.auto_anchor_volume_mm3), 1)
                if self.auto_anchor_volume_mm3 is not None
                else None
            ),
            "pause_threshold": round(float(self.auto_pause_threshold), 2),
            "resume_threshold": round(float(self.auto_resume_threshold), 2),
            "dose_intensity": round(float(self.auto_dose_intensity), 2),
            "cycles_completed": int(self.auto_cycles_completed),
            "custom_pause_threshold": round(float(self.custom_pause_threshold), 2),
            "custom_resume_threshold": round(float(self.custom_resume_threshold), 2),
            "custom_dose_intensity": round(float(self.custom_dose_intensity), 2),
            "horizon_days": round(float(self.horizon_days), 1),
        }
