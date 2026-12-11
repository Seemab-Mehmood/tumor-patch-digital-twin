# Live Wearable Tumor Patch Scan & Predictive Digital Twin

A real-time biophysical digital twin coupling a **25,000+ agent vectorized tumor microenvironment simulation** with a **multi-modal epidermal wearable patch sensor**, **real hardware BLE/Serial ingestion bridge (AD5940 EIS + optical StO₂ + 3-axis IMU motion cancellation)**, **online biophysical parameter estimation (Gompertzian + Fisher-KPP)**, and an **Adaptive Therapy Counterfactual Optimizer**.

---

## Core Architecture

1. **Vectorized Cellular Microenvironment Engine (`src/sim_engine.py`)**
   - Preallocated `float32`/`uint8` Structure-of-Arrays (SoA) ABM supporting **26,000–40,000 simultaneous agents** (proliferative tumor cells with continuous heritable drug resistance, hypoxic core, necrotic core, cytotoxic CD8+ T-cells, and stromal/ECM nodes).
   - Coupled to a `128×128` 2D reaction-diffusion PDE grid (`oxygen`, `ecm` stiffness in kPa, `drug`, `vascular`, `density`) solved with a mass-conserving zero-flux Neumann finite-difference stencil (`< 5.4e-9` relative mass error, **~7.5 ms median step latency**).
   - Interactive perturbations: **Targeted Therapy** (drives real clonal selection), **Hypoxia / Angiogenesis**, and **Immune Checkpoint Blockade**.

2. **Wearable Patch Forward Sensor & Live Delta Processor (`src/patch_sensor.py`)**
   - 64-channel skin-surface forward physics model combining depth-attenuated ultrasonic acoustic backscatter/elastography and multi-frequency Cole-Cole bio-impedance spectroscopy.
   - Injects respiratory motion drift, Ornstein-Uhlenbeck skin hydration variance, and thermal noise; filters telemetry with an innovation-adaptive Kalman filter + spatial Savitzky-Golay filter.
   - Computes 4 real-time differential biomarkers vs. rolling 24-hour baseline: `dV/dt`, `ΔE` (kPa), `Δφ` (deg), and spatial invasion front velocity.

3. **Real Hardware Ingestion API & BLE/Serial Patch Simulator (`src/hardware_ingest.py`, `tools/ble_serial_simulator.py`)**
   - 80-byte CRC-16/CCITT protected binary BLE GATT / USB-Serial packet protocol (`0xAA55` sync header).
   - Decodes **Analog Devices AD5940 multi-frequency EIS** (`5–250 kHz`) with electrode peel-off QA, **optical NIRS/DOSI tissue oxygenation (`StO₂`, 660/850 nm)**, and **3-axis MEMS IMU** driving a real-time **NLMS Adaptive Motion Canceller**.
   - Live REST (`POST /api/ingest/hardware`) and WebSocket (`WS /ws/hardware`) ingress plus built-in & CLI hardware simulators.

4. **Biophysical Predictor & Adaptive Therapy Counterfactual Optimizer (`src/predictor.py`, `src/adaptive_optimizer.py`)**
   - Hybrid Gompertzian + Fisher-Kolmogorov (`v = 2√(Dρ)`) online 4-state EKF + nonlinear least-squares estimator (`<= 3.3%` error on `ρ` and `D` from noisy telemetry) with rolling 14-day 95% confidence intervals and automated Resistance Divergence Alerts.
   - Real-time Lotka-Volterra clonal competition counterfactual optimizer comparing **Continuous MTD**, **Custom Adaptive**, **Pareto-Optimal Adaptive**, and **Adaptive + Immune Checkpoint Blockade**, with one-click closed-loop adaptive ON/OFF drug control.

---

## Quick Start

### Option A — Streamlit Community Cloud / Local Streamlit Dashboard
```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```

### Option B — Full WebGL2 + Binary WebSocket FastAPI Cockpit (20+ FPS)
```bash
pip install -r requirements.txt
uvicorn src.app:app --host 127.0.0.1 --port 8000
# Open http://127.0.0.1:8000
```

### Option C — Stream Simulated External BLE/Serial AD5940 Hardware Packets
```bash
python tools/ble_serial_simulator.py --url http://127.0.0.1:8000 --hz 10 --burst
```

### Automated Verification Suite
```bash
pytest -v
```
