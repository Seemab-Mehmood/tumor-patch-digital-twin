"""Live Wearable Tumor Patch Scan & Predictive Digital Twin — Streamlit Community Cloud App.

Per-user isolated real-time oncology digital twin combining:
- 25,000+ vectorized cellular ABM + coupled 128x128 reaction-diffusion PDE engine
- 64-channel wearable ultrasound elastography + bio-impedance forward sensor
- Real hardware BLE/Serial ingestion simulator (AD5940 EIS + optical StO2 + 3-axis IMU NLMS)
- Hybrid Gompertzian / Fisher-KPP online parameter estimator (EKF + NLS) with 14d 95% CI
- Real-time Adaptive Therapy Counterfactual Optimizer (Continuous MTD vs Adaptive vs Combo)
"""

from __future__ import annotations

import base64
from collections import deque
import io
import time
from typing import Any, Deque, Dict, List

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components

from src.adaptive_optimizer import AdaptiveTherapyOptimizer, CounterfactualComparison
from src.contracts import PatchReading, PredictionState, SimulationMetrics
from src.hardware_ingest import (
    HardwareIngestionEngine,
    pack_ble_packet,
)
from src.patch_sensor import WearablePatchSensor
from src.predictor import BiophysicalPredictor
from src.sim_engine import TumorMicroenvironmentSim


st.set_page_config(
    page_title="Live Wearable Tumor Patch Scan & Predictive Digital Twin",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Dark Clinical Biophysics Styling
st.markdown(
    """
    <style>
      .block-container {
        max-width: 100% !important;
        padding: 1.2rem 1.4rem 1.4rem 1.4rem !important;
      }
      .stApp {
        background: radial-gradient(circle at 18% 0%, #0d1a33 0%, #060a12 60%);
        color: #e6f0ff;
      }
      section[data-testid="stSidebar"] {
        background: #09101e;
        border-right: 1px solid #1c2b47;
      }
      div[data-testid="stMetric"] {
        background: #0b1222;
        border: 1px solid #1c2b47;
        border-radius: 8px;
        padding: 7px 10px;
      }
      div[data-testid="stMetricLabel"] {
        font-size: 10.5px !important;
        color: #8ea4c8 !important;
        text-transform: uppercase;
        letter-spacing: 0.05em;
      }
      div[data-testid="stMetricValue"] {
        font-family: Consolas, "JetBrains Mono", monospace;
        font-size: 16px !important;
        color: #00e5ff !important;
      }
      .kpi-grid-4 {
        display: grid;
        grid-template-columns: repeat(4, minmax(0, 1fr));
        gap: 7px;
        margin-bottom: 8px;
      }
      .kpi-card {
        background: #0b1222;
        border: 1px solid #1c2b47;
        border-radius: 7px;
        padding: 7px 9px;
      }
      .kpi-lbl {
        font-size: 9.5px;
        font-weight: 700;
        color: #8ea4c8;
        letter-spacing: 0.06em;
        text-transform: uppercase;
      }
      .kpi-num {
        font-family: Consolas, monospace;
        font-size: 15px;
        font-weight: 700;
        color: #00e5ff;
        margin-top: 2px;
      }
      .kpi-sub {
        font-family: Consolas, monospace;
        font-size: 10px;
        color: #7c93b8;
      }
      .twin-banner {
        display: flex;
        align-items: center;
        justify-content: space-between;
        padding: 10px 14px;
        border-radius: 9px;
        background: linear-gradient(90deg, #0d1629 0%, #0a1220 100%);
        border: 1px solid #1c2b47;
        margin-bottom: 10px;
      }
      .alert-pill {
        padding: 5px 12px;
        border-radius: 6px;
        font-family: Consolas, monospace;
        font-size: 12px;
        font-weight: 700;
      }
      .alert-nominal {
        background: rgba(16, 185, 129, 0.14);
        border: 1px solid rgba(16, 185, 129, 0.5);
        color: #34d399;
      }
      .alert-watch {
        background: rgba(245, 158, 11, 0.16);
        border: 1px solid rgba(245, 158, 11, 0.65);
        color: #fbbf24;
      }
      .alert-critical {
        background: rgba(255, 51, 102, 0.2);
        border: 1px solid rgba(255, 51, 102, 0.85);
        color: #ff6b8f;
      }
      .panel-hdr {
        font-size: 12px;
        font-weight: 700;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        color: #e6f0ff;
        padding: 6px 10px;
        background: #0c1426;
        border: 1px solid #1c2b47;
        border-radius: 7px;
        margin-bottom: 6px;
      }
      .panel-tag {
        display: inline-block;
        padding: 1px 6px;
        margin-right: 6px;
        border-radius: 4px;
        background: rgba(0, 229, 255, 0.16);
        border: 1px solid rgba(0, 229, 255, 0.45);
        color: #00e5ff;
        font-family: Consolas, monospace;
      }
    </style>
    """,
    unsafe_allow_html=True,
)


class SessionDigitalTwin:
    """Isolated per-visitor simulation, sensor, hardware, and optimizer state."""

    def __init__(self) -> None:
        self.sim = TumorMicroenvironmentSim()
        self.sensor = WearablePatchSensor()
        self.predictor = BiophysicalPredictor()
        self.hardware = HardwareIngestionEngine()
        self.optimizer = AdaptiveTherapyOptimizer()
        self.history: Deque[Dict[str, Any]] = deque(maxlen=600)
        self.t0_wall: float = time.perf_counter()
        self.sim_speed: float = 1.5
        self.filter_enabled: bool = True
        self.noise_scale: float = 1.0
        self.overlay_mode: str = "oxygen"
        self.last_wire_hex: str = ""

        self.latest_metrics: SimulationMetrics = self.sim.get_current_metrics()
        self.latest_reading: PatchReading = self._scan(self.latest_metrics, 0.0)
        self.latest_prediction: PredictionState = self.predictor.update(
            self.latest_reading, active_perturbations=self.latest_metrics.active_perturbations
        )
        self._step_hw(self.latest_metrics, 0.0)
        self.latest_cf: CounterfactualComparison = self._run_cf()
        self._append_history()
        # Advance a few warm-up ticks so charts show rich curves on first load
        self.advance(6)

    def _scan(self, m: SimulationMetrics, wall_s: float) -> PatchReading:
        return self.sensor.scan(
            ecm_grid=self.sim.ecm,
            tumor_density=self.sim.get_tumor_density_grid(),
            prolif_density=self.sim.get_proliferative_density_grid(),
            necrotic_density=self.sim.get_necrotic_density_grid(),
            oxygen_grid=self.sim.oxygen,
            sim_time_days=m.sim_time_days,
            wall_time_s=wall_s,
            true_volume_mm3=m.tumor_volume_mm3,
            true_radius_mm=m.tumor_radius_mm,
            true_invasion_front_mm=m.invasion_front_mm,
        )

    def _step_hw(self, m: SimulationMetrics, wall_s: float) -> None:
        c = m.counts
        tot_t = max(1, c.get("proliferative", 0) + c.get("hypoxic", 0) + c.get("necrotic", 0))
        self.hardware.step_if_simulated(
            wall_time_s=wall_s,
            mean_oxygen=float(m.mean_oxygen_tumor),
            mean_ecm_kpa=float(m.mean_ecm_kpa),
            prolif_fraction=float(c.get("proliferative", 0)) / float(tot_t),
            necrotic_fraction=float(c.get("necrotic", 0)) / float(tot_t),
        )

    def _run_cf(self) -> CounterfactualComparison:
        m = self.latest_metrics
        p = self.latest_prediction
        return self.optimizer.optimize(
            anchor_day=float(m.sim_time_days),
            current_volume_mm3=max(40.0, float(self.latest_reading.filtered_volume_mm3)),
            resistant_fraction=float(m.resistant_fraction),
            inferred_rho=float(p.inferred_rho),
        )

    def _append_history(self) -> None:
        m = self.latest_metrics
        r = self.latest_reading
        p = self.latest_prediction
        hw = self.hardware.to_dict()
        f14 = p.forecast_volume_mm3[-1] if p.forecast_volume_mm3 else p.fitted_volume_mm3
        self.history.append(
            {
                "step": int(m.step),
                "sim_time_days": round(float(m.sim_time_days), 3),
                "total_agents": int(m.total_agents),
                "proliferative": int(m.counts.get("proliferative", 0)),
                "hypoxic": int(m.counts.get("hypoxic", 0)),
                "necrotic": int(m.counts.get("necrotic", 0)),
                "tcell": int(m.counts.get("tcell", 0)),
                "stromal": int(m.counts.get("stromal", 0)),
                "resistant_fraction": round(float(m.resistant_fraction), 4),
                "true_volume_mm3": round(float(m.tumor_volume_mm3), 2),
                "raw_volume_mm3": round(float(r.raw_volume_mm3), 2),
                "filtered_volume_mm3": round(float(r.filtered_volume_mm3), 2),
                "fitted_volume_mm3": round(float(p.fitted_volume_mm3), 2),
                "expected_tx_volume_mm3": p.expected_therapy_volume_mm3,
                "raw_phase_deg": round(float(r.raw_phase_angle_deg), 3),
                "filtered_phase_deg": round(float(r.filtered_phase_angle_deg), 3),
                "dv_dt_mm3_day": round(float(r.dv_dt_mm3_day), 2),
                "delta_e_kpa": round(float(r.delta_e_kpa), 2),
                "delta_phi_deg": round(float(r.delta_phi_deg), 3),
                "front_v_mm_day": round(float(r.invasion_front_velocity_mm_day), 3),
                "inferred_rho": round(float(p.inferred_rho), 4),
                "inferred_D": round(float(p.inferred_D), 4),
                "forecast_14d_mm3": round(float(f14), 2),
                "hw_sto2_pct": round(float(hw.get("clean_sto2_pct", 75.0)), 2),
                "hw_imu_rej_db": round(float(hw.get("motion_rejection_db", 0.0)), 2),
                "alert_severity": str(p.alert.severity),
                "step_ms": round(float(m.step_ms), 2),
            }
        )

    def advance(self, n_steps: int = 1) -> None:
        dt_days = float(np.clip(0.05 * self.sim_speed, 0.025, 0.15))
        for _ in range(max(1, int(n_steps))):
            if self.optimizer.auto_adaptive_enabled:
                dose = self.optimizer.step_live_controller(
                    float(self.latest_reading.filtered_volume_mm3)
                )
                if dose is not None:
                    self.sim.trigger_perturbation("targeted_therapy", intensity=dose)

            wall_s = time.perf_counter() - self.t0_wall
            m = self.sim.step(dt_days=dt_days)
            r = self._scan(m, wall_s)
            p = self.predictor.update(r, active_perturbations=m.active_perturbations)
            self.latest_metrics = m
            self.latest_reading = r
            self.latest_prediction = p
            self._step_hw(m, wall_s)
            self._append_history()
        self.latest_cf = self._run_cf()

    def inject_binary_ble_test(self) -> Dict[str, Any]:
        wall_s = time.perf_counter() - self.t0_wall
        m = self.latest_metrics
        pkt = self.hardware.simulator.generate_packet(
            wall_time_s=wall_s,
            mean_oxygen=float(m.mean_oxygen_tumor),
            mean_ecm_kpa=float(m.mean_ecm_kpa),
            prolif_fraction=0.58,
            necrotic_fraction=0.14,
        )
        pkt.device_id = "AD5940-BLE-LIVE"
        pkt.transport = "BLE_GATT"
        pkt.simulated = False
        wire = pack_ble_packet(pkt)
        self.last_wire_hex = wire.hex().upper()
        self.hardware.ingest_binary(
            wire, device_id=pkt.device_id, transport=pkt.transport, external=True
        )
        return self.hardware.to_dict()

    def reset(self) -> None:
        self.sim.reset()
        self.sensor.reset()
        self.sensor.set_config(filter_enabled=self.filter_enabled, noise_scale=self.noise_scale)
        self.predictor.reset()
        self.hardware.reset()
        self.optimizer.reset()
        self.history.clear()
        self.t0_wall = time.perf_counter()
        self.latest_metrics = self.sim.get_current_metrics()
        self.latest_reading = self._scan(self.latest_metrics, 0.0)
        self.latest_prediction = self.predictor.update(
            self.latest_reading, active_perturbations=self.latest_metrics.active_perturbations
        )
        self._step_hw(self.latest_metrics, 0.0)
        self._append_history()
        self.advance(5)


def _get_twin() -> SessionDigitalTwin:
    if "digital_twin" not in st.session_state:
        st.session_state["digital_twin"] = SessionDigitalTwin()
    return st.session_state["digital_twin"]


def _render_microenv_canvas(twin: SessionDigitalTwin) -> None:
    """Render all 25,000+ agents + 64x64 PDE field inside a fast hardware-accelerated HTML5 Canvas."""
    agents_b64 = base64.b64encode(twin.sim.pack_agents_binary()).decode("ascii")
    fields = twin.sim.pack_fields_uint8(downsample=64)
    field_key = twin.overlay_mode if twin.overlay_mode in fields else "oxygen"
    field_b64 = base64.b64encode(fields[field_key]).decode("ascii")
    m = twin.latest_metrics
    c = m.counts
    res_pct = m.resistant_fraction * 100.0

    html = f"""
    <div style="background:#050912;border:1px solid #24385c;border-radius:8px;padding:8px;font-family:Consolas,monospace;color:#e6f0ff;">
      <div style="display:flex;justify-content:space-between;align-items:center;font-size:11px;margin-bottom:6px;">
        <span style="color:#00e5ff;font-weight:700;">64-CH EPIDERMAL PATCH (y=0 mm) &bull; {field_key.upper()} PDE</span>
        <span style="color:#f0abfc;">RES CLONES {res_pct:.1f}% &bull; {m.total_agents:,} AGENTS</span>
      </div>
      <div style="display:flex;justify-content:center;">
        <canvas id="microCanvas" width="440" height="440" style="width:100%;max-width:440px;aspect-ratio:1/1;border-radius:6px;border:1px solid #1e3254;background:#04070d;"></canvas>
      </div>
      <div style="display:flex;flex-wrap:wrap;justify-content:space-between;gap:6px;margin-top:6px;font-size:11px;color:#9cb3d6;">
        <span><b style="color:#ff3366;">&#9679;</b> Prolif {c.get('proliferative',0):,}</span>
        <span><b style="color:#eb7aff;">&#9679;</b> Res {res_pct:.1f}%</span>
        <span><b style="color:#f59e0b;">&#9679;</b> Hypoxic {c.get('hypoxic',0):,}</span>
        <span><b style="color:#64748b;">&#9679;</b> Necrotic {c.get('necrotic',0):,}</span>
        <span><b style="color:#00e5ff;">&#9679;</b> T-Cell {c.get('tcell',0):,}</span>
        <span><b style="color:#7c3aed;">&#9679;</b> Stromal {c.get('stromal',0):,}</span>
      </div>
    </div>
    <script>
      (function() {{
        const canvas = document.getElementById('microCanvas');
        const ctx = canvas.getContext('2d');
        const W = canvas.width, H = canvas.height;
        function decodeB64(b64) {{
          const bin = atob(b64);
          const out = new Uint8Array(bin.length);
          for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
          return out;
        }}
        const field = decodeB64("{field_b64}");
        const agents = decodeB64("{agents_b64}");
        const mode = "{field_key}";

        // Draw 64x64 PDE field smoothly onto offscreen canvas then scale up
        const off = document.createElement('canvas');
        off.width = 64; off.height = 64;
        const octx = off.getContext('2d');
        const img = octx.createImageData(64, 64);
        for (let i = 0; i < 4096; i++) {{
          const v = field[i] / 255.0;
          let r = 8, g = 14, b = 30;
          if (mode === "ecm") {{
            r = Math.round(14 + 235 * Math.pow(v, 0.85));
            g = Math.round(10 + 145 * Math.pow(v, 1.4));
            b = Math.round(35 + 155 * Math.sin(v * Math.PI));
          }} else if (mode === "drug") {{
            r = Math.round(8 + 90 * v);
            g = Math.round(18 + 210 * v);
            b = Math.round(28 + 165 * v);
          }} else {{
            r = Math.round(8 + 18 * v);
            g = Math.round(14 + 125 * v);
            b = Math.round(26 + 150 * v);
          }}
          img.data[i*4] = r; img.data[i*4+1] = g; img.data[i*4+2] = b; img.data[i*4+3] = 255;
        }}
        octx.putImageData(img, 0, 0);
        ctx.imageSmoothingEnabled = true;
        ctx.drawImage(off, 0, 0, W, H);

        // Draw 25,000+ agents directly into ImageData for ultra-fast single blit
        const frame = ctx.getImageData(0, 0, W, H);
        const data = frame.data;
        const view = new DataView(agents.buffer);
        const n = Math.floor(agents.byteLength / 6);
        for (let i = 0; i < n; i++) {{
          const offB = i * 6;
          const x = Math.min(W - 2, Math.max(1, Math.round((view.getUint16(offB, true) / 65535.0) * (W - 1))));
          const y = Math.min(H - 2, Math.max(1, Math.round((view.getUint16(offB + 2, true) / 65535.0) * (H - 1))));
          const typ = agents[offB + 4];
          const res = agents[offB + 5] / 255.0;
          let cr = 255, cg = 51, cb = 102, alpha = 0.85, rad = 1;
          if (typ === 0) {{
            const t = Math.max(0, Math.min(1, (res - 0.35) / 0.55));
            cr = Math.round(255 * (1 - t) + 236 * t);
            cg = Math.round(51 * (1 - t) + 112 * t);
            cb = Math.round(102 * (1 - t) + 255 * t);
            alpha = 0.82;
          }} else if (typ === 1) {{
            cr = 245; cg = 158; cb = 11; alpha = 0.85;
          }} else if (typ === 2) {{
            cr = 100; cg = 116; cb = 139; alpha = 0.72;
          }} else if (typ === 3) {{
            cr = 0; cg = 229; cb = 255; alpha = 0.92;
          }} else {{
            cr = 124; cg = 58; cb = 237; alpha = 0.28; rad = 0;
          }}
          for (let dy = -rad; dy <= rad; dy++) {{
            for (let dx = -rad; dx <= rad; dx++) {{
              if (rad === 1 && dx !== 0 && dy !== 0) continue;
              const idx = ((y + dy) * W + (x + dx)) * 4;
              data[idx] = Math.round(data[idx] * (1 - alpha) + cr * alpha);
              data[idx+1] = Math.round(data[idx+1] * (1 - alpha) + cg * alpha);
              data[idx+2] = Math.round(data[idx+2] * (1 - alpha) + cb * alpha);
            }}
          }}
        }}
        ctx.putImageData(frame, 0, 0);

        // Epidermal transducer strip along top y = 0
        ctx.fillStyle = "rgba(0, 229, 255, 0.75)";
        for (let k = 0; k < 64; k++) {{
          const px = (k + 0.5) * (W / 64.0);
          ctx.fillRect(px - 1.5, 1, 3, 5);
        }}
      }})();
    </script>
    """
    components.html(html, height=520, scrolling=False)


def _plot_patch_scan(r: PatchReading) -> go.Figure:
    fig = go.Figure()
    x = list(r.x_positions_mm)
    base = list(r.baseline_stiffness_profile_kpa)
    live = list(r.live_stiffness_profile_kpa)

    fig.add_trace(
        go.Scatter(
            x=x,
            y=base,
            mode="lines",
            name="24h Baseline",
            line=dict(color="#7b93b8", width=1.8, dash="dash"),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=x,
            y=live,
            mode="lines",
            name="Live Patch Scan",
            line=dict(color="#10b981", width=2.4),
            fill="tonexty",
            fillcolor="rgba(255, 51, 102, 0.22)",
        )
    )
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#070c17",
        plot_bgcolor="#070c17",
        height=240,
        margin=dict(l=40, r=14, t=48, b=34),
        title=dict(text="64-Ch Ultrasound Elastography (0–20 mm)", y=0.96, font=dict(size=12, color="#9cb3d6")),
        xaxis=dict(title="Lateral Position (mm)", gridcolor="#17243d"),
        yaxis=dict(title="Stiffness (kPa)", gridcolor="#17243d"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, font=dict(size=10)),
    )
    return fig


def _plot_eis_spectrum(hw: Dict[str, Any]) -> go.Figure:
    freqs = hw.get("eis_frequencies_khz", [5, 15, 50, 100, 250])
    mag = hw.get("eis_mag_ohm", [520, 486, 442, 407, 376])
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=freqs,
            y=mag,
            mode="lines+markers",
            name="|Z(f)| AD5940",
            line=dict(color="#00e5ff", width=2.2),
            marker=dict(size=6, color="#c084fc"),
        )
    )
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#070c17",
        plot_bgcolor="#070c17",
        height=185,
        margin=dict(l=42, r=14, t=26, b=32),
        title=dict(text="AD5940 Multi-Frequency EIS Spectrum (5–250 kHz)", font=dict(size=12, color="#9cb3d6")),
        xaxis=dict(title="Frequency (kHz)", type="log", gridcolor="#17243d"),
        yaxis=dict(title="|Z| (Ω)", gridcolor="#17243d"),
        showlegend=False,
    )
    return fig


def _plot_forecast_and_counterfactuals(
    twin: SessionDigitalTwin,
    show_counterfactuals: bool = True,
) -> go.Figure:
    hist = list(twin.history)
    p = twin.latest_prediction
    cf = twin.latest_cf

    fig = go.Figure()
    if hist:
        ht = [row["sim_time_days"] for row in hist]
        fig.add_trace(
            go.Scatter(
                x=ht,
                y=[row["raw_volume_mm3"] for row in hist],
                mode="markers",
                name="Raw Patch",
                marker=dict(size=4, color="rgba(148,163,184,0.5)"),
            )
        )
        fig.add_trace(
            go.Scatter(
                x=ht,
                y=[row["filtered_volume_mm3"] for row in hist],
                mode="lines",
                name="Filtered Burden",
                line=dict(color="#00e5ff", width=2.5),
            )
        )
        exp_t = [row["sim_time_days"] for row in hist if row["expected_tx_volume_mm3"] is not None]
        exp_v = [row["expected_tx_volume_mm3"] for row in hist if row["expected_tx_volume_mm3"] is not None]
        if exp_t:
            fig.add_trace(
                go.Scatter(
                    x=exp_t,
                    y=exp_v,
                    mode="lines",
                    name="Expected Drug-Sensitive",
                    line=dict(color="#f59e0b", width=1.8, dash="dash"),
                )
            )

    if p.forecast_days:
        fig.add_trace(
            go.Scatter(
                x=p.forecast_days + p.forecast_days[::-1],
                y=p.forecast_upper_95 + p.forecast_lower_95[::-1],
                fill="toself",
                fillcolor="rgba(16, 185, 129, 0.16)",
                line=dict(color="rgba(16,185,129,0.0)"),
                name="95% Forecast CI",
                hoverinfo="skip",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=p.forecast_days,
                y=p.forecast_volume_mm3,
                mode="lines",
                name="14d Biophysical Forecast",
                line=dict(color="#10b981", width=2.3, dash="dash"),
            )
        )

    if show_counterfactuals and cf and cf.strategies:
        styles = {
            "mtd": dict(color="#ff3366", width=2.0, dash="dash"),
            "adaptive_custom": dict(color="#f59e0b", width=1.8, dash="dot"),
            "adaptive_optimal": dict(color="#c084fc", width=2.5),
            "combo_checkpoint": dict(color="#38bdf8", width=2.0, dash="dashdot"),
        }
        for key in ("mtd", "adaptive_custom", "adaptive_optimal", "combo_checkpoint"):
            s = cf.strategies.get(key)
            if s:
                fig.add_trace(
                    go.Scatter(
                        x=s.days,
                        y=s.total_volume_mm3,
                        mode="lines",
                        name=s.label,
                        line=styles[key],
                    )
                )

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#070c17",
        plot_bgcolor="#070c17",
        height=315,
        margin=dict(l=46, r=14, t=28, b=36),
        title=dict(
            text="Tumor Burden Trajectory (mm³) • 14-Day QMC Forecast & Adaptive Therapy Counterfactuals",
            font=dict(size=12, color="#9cb3d6"),
        ),
        xaxis=dict(title="Clinical Time (Days)", gridcolor="#17243d"),
        yaxis=dict(title="Tumor Volume (mm³)", gridcolor="#17243d", rangemode="tozero"),
        legend=dict(orientation="h", yanchor="top", y=-0.22, xanchor="left", x=0, font=dict(size=10)),
    )
    return fig


def main() -> None:
    twin = _get_twin()

    # ---------------- SIDEBAR: CONTROL & PERTURBATION DECK (PANEL D) ----------------
    with st.sidebar:
        st.markdown("### 🎛️ Control & Perturbation Deck")
        live_stream = st.toggle("Live Real-Time Streaming", value=False, help="Continuously advances the 25,000+ cell ABM & wearable patch.")
        c_step1, c_step2 = st.columns(2)
        if c_step1.button("▶ Step +5", use_container_width=True):
            twin.advance(5)
        if c_step2.button("⏩ Step +25", use_container_width=True):
            twin.advance(25)

        st.divider()
        st.markdown("**Biophysical Perturbation Protocols**")
        active_p = twin.sim.active_perturbations

        tx_on = active_p.get("targeted_therapy", 0.0) > 0.0
        if st.button(
            f"{'🟢 ACTIVE' if tx_on else '⚪ IDLE'} — Administer Targeted Therapy",
            use_container_width=True,
        ):
            twin.optimizer.auto_adaptive_enabled = False
            twin.sim.trigger_perturbation("targeted_therapy", 0.0 if tx_on else 1.0)
            twin.advance(1)

        hyp_on = active_p.get("hypoxia_angiogenesis", 0.0) > 0.0
        if st.button(
            f"{'🟠 ACTIVE' if hyp_on else '⚪ IDLE'} — Induce Hypoxia / Angiogenesis",
            use_container_width=True,
        ):
            twin.sim.trigger_perturbation("hypoxia_angiogenesis", 0.0 if hyp_on else 1.0)
            twin.advance(1)

        imm_on = active_p.get("immune_checkpoint", 0.0) > 0.0
        if st.button(
            f"{'🔵 ACTIVE' if imm_on else '⚪ IDLE'} — Immune Checkpoint Blockade",
            use_container_width=True,
        ):
            twin.sim.trigger_perturbation("immune_checkpoint", 0.0 if imm_on else 1.0)
            twin.advance(1)

        st.divider()
        st.markdown("**Acquisition & Sensor Signal Chain**")
        twin.sim_speed = st.slider("Simulation Speed (×)", 0.5, 4.0, float(twin.sim_speed), 0.25)
        twin.noise_scale = st.slider("Physiological Artifact Noise", 0.0, 2.0, float(twin.noise_scale), 0.1)
        twin.filter_enabled = st.toggle("Adaptive Kalman + SavGol Filter", value=bool(twin.filter_enabled))
        twin.sensor.set_config(filter_enabled=twin.filter_enabled, noise_scale=twin.noise_scale)
        twin.overlay_mode = st.radio(
            "PDE Field Overlay Layer",
            options=["oxygen", "ecm", "drug"],
            format_func=lambda x: {"oxygen": "Oxygen + Contours", "ecm": "ECM Stiffness (kPa)", "drug": "Drug Diffusion"}[x],
            horizontal=False,
        )

        st.divider()
        c_rst, c_csv = st.columns(2)
        if c_rst.button("↻ Reset Twin", use_container_width=True):
            twin.reset()
            st.rerun()

        df_export = pd.DataFrame(list(twin.history))
        csv_buf = io.StringIO()
        df_export.to_csv(csv_buf, index=False)
        c_csv.download_button(
            "⬇ Export CSV",
            data=csv_buf.getvalue(),
            file_name="tumor_patch_telemetry.csv",
            mime="text/csv",
            use_container_width=True,
        )

    # ---------------- LIVE STREAMING BODY (FRAGMENT WHEN STREAMING) ----------------
    def _render_dashboard_body() -> None:
        if live_stream:
            twin.advance(2)

        m = twin.latest_metrics
        r = twin.latest_reading
        p = twin.latest_prediction
        hw = twin.hardware.to_dict()
        cf = twin.latest_cf
        alert = p.alert
        sev = alert.severity.upper()
        pill_cls = "alert-critical" if sev == "CRITICAL" else "alert-watch" if sev == "WATCH" else "alert-nominal"

        # Header Telemetry Banner
        st.markdown(
            f"""
            <div class="twin-banner">
              <div>
                <div style="font-size:16px;font-weight:800;letter-spacing:0.08em;color:#e6f0ff;">
                  TUMOR PATCH SCAN &mdash; WEARABLE BIOPHYSICS DIGITAL TWIN
                </div>
                <div style="font-family:Consolas,monospace;font-size:11.5px;color:#8ea4c8;margin-top:2px;">
                  CLOCK <b style="color:#00e5ff;">DAY {m.sim_time_days:04.1f} | {m.sim_time_days*24:.1f}h</b>
                  &nbsp;&bull;&nbsp; CELLS <b style="color:#e6f0ff;">{m.total_agents:,} AGENTS</b>
                  &nbsp;&bull;&nbsp; STEP <b style="color:#10b981;">{m.step_ms:.1f} ms</b>
                  &nbsp;&bull;&nbsp; HW <b style="color:#c084fc;">{hw.get('source_mode','BLE_SIM')}</b>
                </div>
              </div>
              <div class="alert-pill {pill_cls}">
                {sev} ({alert.divergence_sigma:+.2f}&sigma;)
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Top Row: Panel A (Microenvironment) + Panel B (Wearable Patch & Hardware)
        col_a, col_b = st.columns([1.02, 1.18], gap="medium")

        with col_a:
            st.markdown(
                '<div class="panel-hdr"><span class="panel-tag">A</span>Live Cellular Microenvironment (25,000+ Agents + PDE)</div>',
                unsafe_allow_html=True,
            )
            _render_microenv_canvas(twin)

        with col_b:
            st.markdown(
                '<div class="panel-hdr"><span class="panel-tag">B</span>Wearable Patch Telemetry, Live Diff &amp; BLE/Serial AD5940 + StO&#8322; + IMU</div>',
                unsafe_allow_html=True,
            )
            st.markdown(
                f"""
                <div class="kpi-grid-4">
                  <div class="kpi-card"><div class="kpi-lbl">dV/dt Growth</div><div class="kpi-num">{r.dv_dt_mm3_day:+.1f}</div><div class="kpi-sub">mm&sup3;/day</div></div>
                  <div class="kpi-card"><div class="kpi-lbl">&Delta;E Stiffness</div><div class="kpi-num">{r.delta_e_kpa:+.2f}</div><div class="kpi-sub">kPa vs 24h</div></div>
                  <div class="kpi-card"><div class="kpi-lbl">&Delta;&phi; Phase Angle</div><div class="kpi-num">{r.delta_phi_deg:+.2f}&deg;</div><div class="kpi-sub">EIS delta</div></div>
                  <div class="kpi-card"><div class="kpi-lbl">Invasion Front v</div><div class="kpi-num">{r.invasion_front_velocity_mm_day:+.3f}</div><div class="kpi-sub">mm/day</div></div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            st.plotly_chart(_plot_patch_scan(r), use_container_width=True, key="chart_patch_scan")

            # Hardware Ingestion Sub-Panel (AD5940 EIS + Optical StO2 + IMU NLMS)
            st.markdown(
                f"""
                <div class="kpi-grid-4">
                  <div class="kpi-card"><div class="kpi-lbl">AD5940 50kHz &phi;</div><div class="kpi-num">{hw.get('clean_phase_50khz_deg',0):.2f}&deg;</div><div class="kpi-sub">Raw {hw.get('raw_phase_50khz_deg',0):.2f}&deg;</div></div>
                  <div class="kpi-card"><div class="kpi-lbl">Optical StO&#8322;</div><div class="kpi-num">{hw.get('clean_sto2_pct',75):.1f}%</div><div class="kpi-sub">PI {hw.get('perfusion_index_pct',3):.1f}%</div></div>
                  <div class="kpi-card"><div class="kpi-lbl">IMU NLMS Rej</div><div class="kpi-num">+{hw.get('motion_rejection_db',0):.1f} dB</div><div class="kpi-sub">{hw.get('imu_motion_g',0):.2f}g dyn</div></div>
                  <div class="kpi-card"><div class="kpi-lbl">Electrode QA</div><div class="kpi-num">{hw.get('contact_status','GOOD')}</div><div class="kpi-sub">{hw.get('contact_impedance_ohm',500):.0f} &Omega;</div></div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        # Bottom Row: Panel C (Predictive Fit + Counterfactuals) + Interactive Optimizer & Hardware Controls
        col_c, col_d = st.columns([1.28, 0.92], gap="medium")

        with col_c:
            st.markdown(
                '<div class="panel-hdr"><span class="panel-tag">C</span>Predictive Trajectory, Biophysical Fit &amp; Adaptive Therapy Counterfactuals</div>',
                unsafe_allow_html=True,
            )
            f14 = p.forecast_volume_mm3[-1] if p.forecast_volume_mm3 else p.fitted_volume_mm3
            st.markdown(
                f"""
                <div class="kpi-grid-4">
                  <div class="kpi-card"><div class="kpi-lbl">&rho; Proliferation</div><div class="kpi-num">{p.inferred_rho:.3f}</div><div class="kpi-sub">&plusmn;{p.rho_std:.3f} d<sup>-1</sup></div></div>
                  <div class="kpi-card"><div class="kpi-lbl">D Diffusion</div><div class="kpi-num">{p.inferred_D:.3f}</div><div class="kpi-sub">&plusmn;{p.D_std:.3f} mm&sup2;/d</div></div>
                  <div class="kpi-card"><div class="kpi-lbl">14-Day Forecast</div><div class="kpi-num">{f14:.1f}</div><div class="kpi-sub">mm&sup3; (QMC)</div></div>
                  <div class="kpi-card"><div class="kpi-lbl">Model Fit RMSE</div><div class="kpi-num">{p.fit_rmse_mm3:.1f}</div><div class="kpi-sub">mm&sup3; fit</div></div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            show_cf = st.checkbox("Overlay Counterfactual Dosing Strategies (MTD vs Adaptive vs Combo)", value=True)
            st.plotly_chart(
                _plot_forecast_and_counterfactuals(twin, show_counterfactuals=show_cf),
                use_container_width=True,
                key="chart_forecast_cf",
            )
            st.caption(f"Alert Status: {alert.message}")

        with col_d:
            st.markdown(
                '<div class="panel-hdr"><span class="panel-tag">D</span>Adaptive Therapy Optimizer &amp; BLE/Serial Hardware Bridge</div>',
                unsafe_allow_html=True,
            )
            tab_opt, tab_hw = st.tabs(["🧬 Adaptive Counterfactual Optimizer", "📡 BLE/Serial AD5940 + StO₂ + IMU"])

            with tab_opt:
                st.info(cf.recommendation_summary)
                s1, s2, s3 = st.columns(3)
                pause_pct = s1.slider("Pause Threshold (%)", 30, 85, int(round(twin.optimizer.custom_pause_threshold * 100)), 5)
                resume_pct = s2.slider("Resume Threshold (%)", 70, 105, int(round(twin.optimizer.custom_resume_threshold * 100)), 5)
                dose_pct = s3.slider("Dose Intensity (%)", 40, 140, int(round(twin.optimizer.custom_dose_intensity * 100)), 10)

                if (
                    abs(pause_pct / 100.0 - twin.optimizer.custom_pause_threshold) > 1e-4
                    or abs(resume_pct / 100.0 - twin.optimizer.custom_resume_threshold) > 1e-4
                    or abs(dose_pct / 100.0 - twin.optimizer.custom_dose_intensity) > 1e-4
                ):
                    twin.latest_cf = twin.optimizer.optimize(
                        anchor_day=float(m.sim_time_days),
                        current_volume_mm3=max(40.0, float(r.filtered_volume_mm3)),
                        resistant_fraction=float(m.resistant_fraction),
                        inferred_rho=float(p.inferred_rho),
                        custom_pause_threshold=pause_pct / 100.0,
                        custom_resume_threshold=resume_pct / 100.0,
                        custom_dose_intensity=dose_pct / 100.0,
                    )
                    cf = twin.latest_cf

                rows: List[Dict[str, Any]] = []
                for k in ("mtd", "adaptive_custom", "adaptive_optimal", "combo_checkpoint"):
                    s = cf.strategies.get(k)
                    if not s:
                        continue
                    rows.append(
                        {
                            "Strategy": ("★ " if k == cf.recommended_key else "") + s.label,
                            "TTP": f">{s.ttp_days:.0f}d" if s.ttp_censored else f"{s.ttp_days:.1f}d",
                            "Gain vs MTD": "base" if k == "mtd" else f"{s.ttp_gain_vs_mtd_days:+.1f}d",
                            "30d Res %": f"{s.final_resistant_pct:.1f}%",
                            "Dose Saved": f"{s.dose_saved_pct:.0f}%",
                        }
                    )
                st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)

                b1, b2, b3 = st.columns(3)
                if b1.button("▶ Engage Optimal", use_container_width=True):
                    twin.optimizer.engage_auto_adaptive(
                        anchor_volume_mm3=float(r.filtered_volume_mm3),
                        pause_threshold=cf.optimal_pause_threshold,
                        resume_threshold=cf.optimal_resume_threshold,
                        dose_intensity=cf.optimal_dose_intensity,
                    )
                    twin.sim.trigger_perturbation("targeted_therapy", intensity=cf.optimal_dose_intensity)
                    twin.advance(2)
                    st.rerun()
                if b2.button("⚡ Combo + Imm", use_container_width=True):
                    twin.optimizer.engage_auto_adaptive(
                        anchor_volume_mm3=float(r.filtered_volume_mm3),
                        pause_threshold=cf.optimal_pause_threshold,
                        resume_threshold=cf.optimal_resume_threshold,
                        dose_intensity=cf.optimal_dose_intensity,
                    )
                    twin.sim.trigger_perturbation("targeted_therapy", intensity=cf.optimal_dose_intensity)
                    twin.sim.trigger_perturbation("immune_checkpoint", intensity=1.0)
                    twin.advance(2)
                    st.rerun()
                if b3.button("⏹ Stop Loop", use_container_width=True):
                    twin.optimizer.auto_adaptive_enabled = False
                    twin.sim.trigger_perturbation("targeted_therapy", intensity=0.0)
                    st.rerun()

                ctrl = twin.optimizer.controller_status()
                if ctrl["enabled"]:
                    state_str = "DRUG INFUSING" if ctrl["drug_on"] else "DRUG HOLIDAY (SENSITIVE COMPETITION)"
                    st.success(f"Closed-Loop Adaptive Active: {state_str} | Completed Cycles: {ctrl['cycles_completed']}")

            with tab_hw:
                st.plotly_chart(_plot_eis_spectrum(hw), use_container_width=True, key="chart_eis_spec")
                hc1, hc2 = st.columns(2)
                sim_en = hc1.toggle("BLE/Serial Patch Simulator", value=bool(hw.get("simulator_enabled", True)))
                nlms_en = hc2.toggle("IMU NLMS Motion Canceller", value=bool(hw.get("motion_canceller_enabled", True)))
                hb1, hb2, hb3 = st.columns(3)
                burst = hb1.checkbox("Ambulatory Motion Burst", value=bool(hw.get("motion_burst_active", False)))
                peel = hb2.checkbox("Electrode Peel-Off Fault", value=bool(hw.get("peel_off_fault", False)))
                twin.hardware.set_simulator_config(
                    enabled=sim_en,
                    motion_canceller_enabled=nlms_en,
                    motion_burst=burst,
                    peel_off_fault=peel,
                )
                if hb3.button("📦 Inject CRC-16 Frame", use_container_width=True):
                    twin.inject_binary_ble_test()
                    st.rerun()

                if twin.last_wire_hex:
                    st.code(f"80-Byte BLE GATT Frame (Sync 0xAA55 + CRC-16 OK):\n{twin.last_wire_hex[:80]}...", language="text")
                st.caption(
                    f"Device: {hw.get('device_id')} | Packets: {hw.get('packet_count',0)} | CRC Errors: {hw.get('crc_errors',0)} | "
                    f"Battery: {hw.get('battery_pct',95)}% | FastAPI Ingress: POST /api/ingest/hardware & WS /ws/hardware"
                )

    # Use Streamlit native fragment auto-refresh when live streaming is enabled
    if live_stream and hasattr(st, "fragment"):
        @st.fragment(run_every="0.9s")
        def _live_fragment() -> None:
            _render_dashboard_body()

        _live_fragment()
    else:
        _render_dashboard_body()


if __name__ == "__main__":
    main()
