/* ============================================================================
   Live Wearable Tumor Patch Scan & Predictive Digital Twin — Dashboard Engine
   Zero CDN Dependencies | Binary WebSocket -> WebGL2 GPU + High-DPI Canvas 2D
   ============================================================================ */

(() => {
  "use strict";

  const MAX_AGENTS_CAPACITY = 40000;
  const FIELD_SIZE = 64;
  const DOMAIN_MM = 20.0;
  const OVERLAY_MODE_MAP = {
    oxygen: 0,
    ecm: 1,
    drug: 2,
    composite: 3,
  };

  // --------------------------------------------------------------------------
  // DOM References
  // --------------------------------------------------------------------------
  const dom = {
    connPill: document.getElementById("conn-pill"),
    connText: document.getElementById("conn-text"),
    clockReadout: document.getElementById("clock-readout"),
    hdrAgents: document.getElementById("hdr-agents"),
    hdrLatency: document.getElementById("hdr-latency"),
    hdrFps: document.getElementById("hdr-fps"),
    alertBanner: document.getElementById("alert-banner"),
    alertSeverity: document.getElementById("alert-severity"),
    alertMeta: document.getElementById("alert-meta"),

    // Panel A
    pdeModeBadge: document.getElementById("pde-mode-badge"),
    microenvMeta: document.getElementById("microenv-meta"),
    resistantBadge: document.getElementById("resistant-badge"),
    webglCanvas: document.getElementById("webgl-microenv"),
    hudCanvas: document.getElementById("microenv-hud"),
    cbarMax: document.getElementById("cbar-max"),
    cbarMin: document.getElementById("cbar-min"),
    cbarLabel: document.getElementById("cbar-label"),
    cbarGradient: document.getElementById("cbar-gradient"),
    cntProlif: document.getElementById("cnt-prolif"),
    cntResPct: document.getElementById("cnt-res-pct"),
    cntHyp: document.getElementById("cnt-hyp"),
    cntNec: document.getElementById("cnt-nec"),
    cntTcell: document.getElementById("cnt-tcell"),
    cntStromal: document.getElementById("cnt-stromal"),

    // Panel B
    patchBaselineAge: document.getElementById("patch-baseline-age"),
    patchFilterBadge: document.getElementById("patch-filter-badge"),
    kpiDvdt: document.getElementById("kpi-dvdt"),
    kpiDeltaE: document.getElementById("kpi-delta-e"),
    kpiDeltaPhi: document.getElementById("kpi-delta-phi"),
    kpiFrontV: document.getElementById("kpi-front-v"),
    hwSourcePill: document.getElementById("hw-source-pill"),
    hwPhi50: document.getElementById("hw-phi50"),
    hwSto2: document.getElementById("hw-sto2"),
    hwImuRej: document.getElementById("hw-imu-rej"),
    hwContactBadge: document.getElementById("hw-contact-badge"),
    patchProfileCanvas: document.getElementById("canvas-patch-profile"),
    phaseStripCanvas: document.getElementById("canvas-phase-strip"),
    phaseLiveReadout: document.getElementById("phase-live-readout"),

    // Panel C
    btnToggleCfOverlay: document.getElementById("btn-toggle-cf-overlay"),
    paramRho: document.getElementById("param-rho"),
    paramRhoStd: document.getElementById("param-rho-std"),
    paramD: document.getElementById("param-d"),
    paramDStd: document.getElementById("param-d-std"),
    paramF14: document.getElementById("param-f14"),
    paramRmse: document.getElementById("param-rmse"),
    forecastAlertBar: document.getElementById("forecast-alert-bar"),
    forecastAlertMsg: document.getElementById("forecast-alert-msg"),
    forecastCanvas: document.getElementById("canvas-forecast"),

    // Panel D
    deckTabs: Array.from(document.querySelectorAll(".deck-tab")),
    deckPanes: {
      protocols: document.getElementById("tab-protocols"),
      adaptive: document.getElementById("tab-adaptive"),
      hardware: document.getElementById("tab-hardware"),
    },
    activePertCount: document.getElementById("active-pert-count"),
    perturbButtons: Array.from(document.querySelectorAll(".perturb-btn")),
    btnPlayPause: document.getElementById("btn-play-pause"),
    playPauseIcon: document.getElementById("play-pause-icon"),
    playPauseLabel: document.getElementById("play-pause-label"),
    btnReset: document.getElementById("btn-reset"),
    btnExportCsv: document.getElementById("btn-export-csv"),
    sliderHz: document.getElementById("slider-hz"),
    valHz: document.getElementById("val-hz"),
    sliderSpeed: document.getElementById("slider-speed"),
    valSpeed: document.getElementById("val-speed"),
    sliderNoise: document.getElementById("slider-noise"),
    valNoise: document.getElementById("val-noise"),
    toggleFilter: document.getElementById("toggle-filter"),
    valFilter: document.getElementById("val-filter"),
    overlayButtons: Array.from(document.querySelectorAll(".seg-btn[data-overlay]")),

    // Adaptive Counterfactual controls
    cfLoopBadge: document.getElementById("cf-loop-badge"),
    cfRecText: document.getElementById("cf-rec-text"),
    cfTableBody: document.getElementById("cf-table-body"),
    sliderCfPause: document.getElementById("slider-cf-pause"),
    valCfPause: document.getElementById("val-cf-pause"),
    sliderCfResume: document.getElementById("slider-cf-resume"),
    valCfResume: document.getElementById("val-cf-resume"),
    sliderCfDose: document.getElementById("slider-cf-dose"),
    valCfDose: document.getElementById("val-cf-dose"),
    btnApplyOptimal: document.getElementById("btn-apply-optimal"),
    btnApplyCombo: document.getElementById("btn-apply-combo"),
    btnStopAdaptive: document.getElementById("btn-stop-adaptive"),

    // Hardware BLE/Serial controls
    hwTabEis: document.getElementById("hw-tab-eis"),
    hwTabContact: document.getElementById("hw-tab-contact"),
    hwTabSto2: document.getElementById("hw-tab-sto2"),
    hwTabPerf: document.getElementById("hw-tab-perf"),
    hwTabImu: document.getElementById("hw-tab-imu"),
    hwTabXyz: document.getElementById("hw-tab-xyz"),
    toggleHwSim: document.getElementById("toggle-hw-sim"),
    toggleHwNlms: document.getElementById("toggle-hw-nlms"),
    btnHwBurst: document.getElementById("btn-hw-burst"),
    btnHwPeel: document.getElementById("btn-hw-peel"),
    btnHwInject: document.getElementById("btn-hw-inject"),
  };

  // --------------------------------------------------------------------------
  // Application State
  // --------------------------------------------------------------------------
  const state = {
    connected: false,
    latestJson: null,
    nAgents: 0,
    overlayMode: "oxygen",
    running: true,
    showCounterfactuals: true,
    hwBurst: false,
    hwPeel: false,
    activePerturbations: {},
    chartsDirty: true,
    webglDirty: true,
    userDraggingSlider: {
      hz: false,
      speed: false,
      noise: false,
      cfPause: false,
      cfResume: false,
      cfDose: false,
    },
    ws: null,
    reconnectDelayMs: 1000,
    textDecoder: new TextDecoder("utf-8"),
    animTimeSec: 0,
    lastStep: -1,
    phaseStrip: {
      raw: [],
      filt: [],
    },
  };

  // --------------------------------------------------------------------------
  // Formatting Helpers
  // --------------------------------------------------------------------------
  function fmtSigned(val, digits = 2) {
    const n = Number(val);
    if (!Number.isFinite(n)) return "0.00";
    const sign = n >= 0 ? "+" : "";
    return `${sign}${n.toFixed(digits)}`;
  }

  function fmtInt(val) {
    const n = Math.round(Number(val) || 0);
    return n.toLocaleString("en-US");
  }

  function resizeCanvasHiDPI(canvas) {
    const rect = canvas.getBoundingClientRect();
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.max(1, Math.round(rect.width * dpr));
    const h = Math.max(1, Math.round(rect.height * dpr));
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w;
      canvas.height = h;
      return true;
    }
    return false;
  }

  // --------------------------------------------------------------------------
  // WebGL2 Microenvironment Renderer (Pass 1: PDE Fields, Pass 2: 40k Agents)
  // --------------------------------------------------------------------------
  class MicroenvironmentWebGL2 {
    constructor(canvas) {
      this.canvas = canvas;
      this.gl = canvas.getContext("webgl2", {
        alpha: false,
        antialias: true,
        depth: false,
        stencil: false,
        preserveDrawingBuffer: false,
        powerPreference: "high-performance",
      });
      this.ready = false;
      this.agentCount = 0;
      this.fieldSize = FIELD_SIZE;

      if (!this.gl) {
        console.warn("WebGL2 unavailable; falling back to Canvas 2D.");
        return;
      }
      this._initResources();
    }

    _compileShader(type, src) {
      const gl = this.gl;
      const shader = gl.createShader(type);
      gl.shaderSource(shader, src);
      gl.compileShader(shader);
      if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
        const info = gl.getShaderInfoLog(shader);
        gl.deleteShader(shader);
        throw new Error(`Shader compile error: ${info}`);
      }
      return shader;
    }

    _linkProgram(vsSrc, fsSrc) {
      const gl = this.gl;
      const vs = this._compileShader(gl.VERTEX_SHADER, vsSrc);
      const fs = this._compileShader(gl.FRAGMENT_SHADER, fsSrc);
      const prog = gl.createProgram();
      gl.attachShader(prog, vs);
      gl.attachShader(prog, fs);
      gl.linkProgram(prog);
      gl.deleteShader(vs);
      gl.deleteShader(fs);
      if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
        const info = gl.getProgramInfoLog(prog);
        gl.deleteProgram(prog);
        throw new Error(`Program link error: ${info}`);
      }
      return prog;
    }

    _createFieldTexture() {
      const gl = this.gl;
      const tex = gl.createTexture();
      gl.bindTexture(gl.TEXTURE_2D, tex);
      gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      const empty = new Uint8Array(FIELD_SIZE * FIELD_SIZE);
      gl.texImage2D(
        gl.TEXTURE_2D,
        0,
        gl.R8,
        FIELD_SIZE,
        FIELD_SIZE,
        0,
        gl.RED,
        gl.UNSIGNED_BYTE,
        empty
      );
      return tex;
    }

    _initResources() {
      const gl = this.gl;

      // Pass 1: PDE field + iso-contours + subtle mm grid
      const fieldVS = `#version 300 es
        precision highp float;
        layout(location = 0) in vec2 a_pos;
        out vec2 v_uv;
        void main() {
          v_uv = vec2(a_pos.x * 0.5 + 0.5, 0.5 - a_pos.y * 0.5);
          gl_Position = vec4(a_pos, 0.0, 1.0);
        }
      `;

      const fieldFS = `#version 300 es
        precision highp float;
        in vec2 v_uv;
        uniform sampler2D u_o2Tex;
        uniform sampler2D u_ecmTex;
        uniform sampler2D u_drugTex;
        uniform int u_mode;
        out vec4 outColor;

        float isoLine(float val, float level, float pxWidth) {
          float fw = max(fwidth(val), 0.0025);
          return 1.0 - smoothstep(0.0, fw * pxWidth, abs(val - level));
        }

        vec3 oxygenPalette(float v) {
          vec3 c0 = vec3(0.025, 0.035, 0.085);
          vec3 c1 = vec3(0.045, 0.115, 0.245);
          vec3 c2 = vec3(0.035, 0.300, 0.410);
          vec3 c3 = vec3(0.030, 0.520, 0.620);
          if (v < 0.25) return mix(c0, c1, v / 0.25);
          if (v < 0.62) return mix(c1, c2, (v - 0.25) / 0.37);
          return mix(c2, c3, clamp((v - 0.62) / 0.38, 0.0, 1.0));
        }

        vec3 ecmPalette(float v) {
          vec3 c0 = vec3(0.030, 0.030, 0.075);
          vec3 c1 = vec3(0.195, 0.085, 0.370);
          vec3 c2 = vec3(0.560, 0.130, 0.520);
          vec3 c3 = vec3(0.910, 0.360, 0.180);
          vec3 c4 = vec3(0.995, 0.870, 0.450);
          if (v < 0.24) return mix(c0, c1, v / 0.24);
          if (v < 0.50) return mix(c1, c2, (v - 0.24) / 0.26);
          if (v < 0.78) return mix(c2, c3, (v - 0.50) / 0.28);
          return mix(c3, c4, clamp((v - 0.78) / 0.22, 0.0, 1.0));
        }

        vec3 drugPalette(float v) {
          vec3 c0 = vec3(0.025, 0.045, 0.085);
          vec3 c1 = vec3(0.025, 0.240, 0.320);
          vec3 c2 = vec3(0.060, 0.640, 0.490);
          vec3 c3 = vec3(0.450, 0.960, 0.780);
          if (v < 0.25) return mix(c0, c1, v / 0.25);
          if (v < 0.65) return mix(c1, c2, (v - 0.25) / 0.40);
          return mix(c2, c3, clamp((v - 0.65) / 0.35, 0.0, 1.0));
        }

        void main() {
          float o2 = texture(u_o2Tex, v_uv).r;
          float ecm = texture(u_ecmTex, v_uv).r;
          float drug = texture(u_drugTex, v_uv).r;
          vec3 col;

          if (u_mode == 1) {
            // ECM Stiffness thermal magma-violet map
            col = ecmPalette(ecm) * 0.82;
            float l1 = isoLine(ecm, 0.25, 1.25);
            float l2 = isoLine(ecm, 0.50, 1.35);
            float l3 = isoLine(ecm, 0.75, 1.50);
            col += vec3(0.92, 0.55, 1.0) * l1 * 0.28;
            col += vec3(1.0, 0.68, 0.32) * l2 * 0.42;
            col += vec3(1.0, 0.95, 0.70) * l3 * 0.52;
          } else if (u_mode == 2) {
            // Drug diffusion plume with faint O2 anatomical context
            vec3 baseCtx = oxygenPalette(o2) * 0.28;
            vec3 plume = drugPalette(drug);
            float drugVis = smoothstep(0.02, 0.85, drug);
            col = mix(baseCtx, plume * 0.85, clamp(drugVis * 1.15, 0.0, 1.0));
            float d1 = isoLine(drug, 0.15, 1.35);
            float d2 = isoLine(drug, 0.40, 1.40);
            float d3 = isoLine(drug, 0.70, 1.50);
            col += vec3(0.0, 0.92, 0.80) * d1 * 0.38;
            col += vec3(0.28, 1.0, 0.74) * d2 * 0.48;
            col += vec3(0.75, 1.0, 0.90) * d3 * 0.55;
          } else {
            // Oxygen + glowing biophysical iso-contours (+ subtle drug glow if infused)
            col = oxygenPalette(o2) * 0.68;
            float cNec = isoLine(o2, 0.09, 1.35);
            float cHyp = isoLine(o2, 0.25, 1.55);
            float cMid = isoLine(o2, 0.50, 1.25);
            float cHi  = isoLine(o2, 0.75, 1.15);
            col += vec3(1.0, 0.34, 0.46) * cNec * 0.42;
            col += vec3(0.98, 0.66, 0.12) * cHyp * 0.52;
            col += vec3(0.0, 0.88, 1.0) * cMid * 0.38;
            col += vec3(0.15, 0.95, 1.0) * cHi * 0.26;
            if (drug > 0.04) {
              col += vec3(0.06, 0.55, 0.42) * smoothstep(0.04, 0.75, drug) * 0.22;
            }
          }

          // Subtle 2 mm biophysical coordinate grid
          vec2 g = v_uv * 10.0;
          vec2 gridDist = abs(fract(g - 0.5) - 0.5) / max(fwidth(g), vec2(0.002));
          float gridLine = 1.0 - min(min(gridDist.x, gridDist.y), 1.0);
          col += vec3(0.16, 0.32, 0.52) * gridLine * 0.12;

          outColor = vec4(clamp(col, 0.0, 1.0), 1.0);
        }
      `;

      // Pass 2: Single draw-call WebGL2 point-sprite agents directly from binary buffer
      const agentVS = `#version 300 es
        precision highp float;
        layout(location = 0) in vec2 a_pos;      // uint16 normalized [0, 1]
        layout(location = 1) in uint a_type;     // uint8 [0..4]
        layout(location = 2) in float a_resist;  // uint8 normalized [0, 1]
        uniform float u_pointScale;
        out vec4 v_color;
        out float v_glow;

        void main() {
          float cx = a_pos.x * 2.0 - 1.0;
          float cy = 1.0 - a_pos.y * 2.0; // y = 0 at top epidermal patch
          gl_Position = vec4(cx, cy, 0.0, 1.0);

          float sz = 2.6;
          v_glow = 0.25;

          if (a_type == 0u) {
            // Proliferative: crimson #ff3366 -> electric orchid-magenta with clonal resistance
            vec3 sensCol = vec3(1.00, 0.20, 0.40);
            vec3 midRes  = vec3(0.96, 0.28, 0.84);
            vec3 hiRes   = vec3(0.92, 0.48, 1.00);
            float rLo = smoothstep(0.28, 0.65, a_resist);
            float rHi = smoothstep(0.60, 0.94, a_resist);
            vec3 rgb = mix(sensCol, midRes, rLo);
            rgb = mix(rgb, hiRes, rHi);
            v_color = vec4(rgb, 0.78);
            sz = mix(2.15, 2.65, rHi);
            v_glow = mix(0.20, 0.46, rHi);
          } else if (a_type == 1u) {
            // Hypoxic: #f59e0b
            v_color = vec4(0.96, 0.62, 0.04, 0.86);
            sz = 2.45;
            v_glow = 0.22;
          } else if (a_type == 2u) {
            // Necrotic: #64748b
            v_color = vec4(0.39, 0.46, 0.56, 0.68);
            sz = 2.25;
            v_glow = 0.05;
          } else if (a_type == 3u) {
            // Cytotoxic T-Cells: luminous cyan #00e5ff
            v_color = vec4(0.00, 0.90, 1.00, 0.95);
            sz = 3.05;
            v_glow = 0.85;
          } else {
            // Stromal / ECM scaffold: subtle translucent violet #7c3aed
            v_color = vec4(0.49, 0.23, 0.93, 0.24);
            sz = 2.05;
            v_glow = 0.08;
          }

          gl_PointSize = max(1.6, sz * u_pointScale);
        }
      `;

      const agentFS = `#version 300 es
        precision highp float;
        in vec4 v_color;
        in float v_glow;
        out vec4 outColor;

        void main() {
          vec2 p = gl_PointCoord - vec2(0.5);
          float r2 = dot(p, p);
          if (r2 > 0.25) discard;
          float r = sqrt(r2) * 2.0;
          float edge = 1.0 - smoothstep(0.56, 1.0, r);
          float core = exp(-r * r * 3.8) * (0.20 + 0.48 * v_glow);
          vec3 col = min(v_color.rgb + vec3(core), vec3(1.0));
          outColor = vec4(col, v_color.a * edge);
        }
      `;

      this.fieldProg = this._linkProgram(fieldVS, fieldFS);
      this.agentProg = this._linkProgram(agentVS, agentFS);

      // Field quad VAO
      this.quadVao = gl.createVertexArray();
      gl.bindVertexArray(this.quadVao);
      const quadBuf = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, quadBuf);
      gl.bufferData(
        gl.ARRAY_BUFFER,
        new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]),
        gl.STATIC_DRAW
      );
      gl.enableVertexAttribArray(0);
      gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);

      // Field textures
      this.o2Tex = this._createFieldTexture();
      this.ecmTex = this._createFieldTexture();
      this.drugTex = this._createFieldTexture();

      this.uO2 = gl.getUniformLocation(this.fieldProg, "u_o2Tex");
      this.uEcm = gl.getUniformLocation(this.fieldProg, "u_ecmTex");
      this.uDrug = gl.getUniformLocation(this.fieldProg, "u_drugTex");
      this.uMode = gl.getUniformLocation(this.fieldProg, "u_mode");

      // Agent VAO + preallocated 40k * 6-byte GPU buffer
      this.agentVao = gl.createVertexArray();
      gl.bindVertexArray(this.agentVao);
      this.agentBuf = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, this.agentBuf);
      gl.bufferData(gl.ARRAY_BUFFER, MAX_AGENTS_CAPACITY * 6, gl.DYNAMIC_DRAW);

      // Interleaved 6-byte struct: <uint16 x, uint16 y, uint8 type, uint8 resistance>
      gl.enableVertexAttribArray(0);
      gl.vertexAttribPointer(0, 2, gl.UNSIGNED_SHORT, true, 6, 0);
      gl.enableVertexAttribArray(1);
      gl.vertexAttribIPointer(1, 1, gl.UNSIGNED_BYTE, 6, 4);
      gl.enableVertexAttribArray(2);
      gl.vertexAttribPointer(2, 1, gl.UNSIGNED_BYTE, true, 6, 5);

      gl.bindVertexArray(null);

      this.uPointScale = gl.getUniformLocation(this.agentProg, "u_pointScale");
      this.ready = true;
    }

    uploadFrame(agentBytes, nAgents, fieldSize, o2Bytes, ecmBytes, drugBytes) {
      if (!this.ready) return;
      const gl = this.gl;

      const count = Math.min(nAgents, MAX_AGENTS_CAPACITY);
      this.agentCount = count;
      if (count > 0) {
        gl.bindBuffer(gl.ARRAY_BUFFER, this.agentBuf);
        gl.bufferSubData(gl.ARRAY_BUFFER, 0, agentBytes.subarray(0, count * 6));
      }

      gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
      const texList = [
        [this.o2Tex, o2Bytes],
        [this.ecmTex, ecmBytes],
        [this.drugTex, drugBytes],
      ];
      for (let i = 0; i < texList.length; i++) {
        gl.bindTexture(gl.TEXTURE_2D, texList[i][0]);
        if (fieldSize !== this.fieldSize) {
          gl.texImage2D(
            gl.TEXTURE_2D,
            0,
            gl.R8,
            fieldSize,
            fieldSize,
            0,
            gl.RED,
            gl.UNSIGNED_BYTE,
            texList[i][1]
          );
        } else {
          gl.texSubImage2D(
            gl.TEXTURE_2D,
            0,
            0,
            0,
            fieldSize,
            fieldSize,
            gl.RED,
            gl.UNSIGNED_BYTE,
            texList[i][1]
          );
        }
      }
      this.fieldSize = fieldSize;
    }

    render(modeName) {
      if (!this.ready) return;
      const gl = this.gl;
      resizeCanvasHiDPI(this.canvas);
      const w = this.canvas.width;
      const h = this.canvas.height;
      gl.viewport(0, 0, w, h);

      gl.disable(gl.BLEND);
      gl.useProgram(this.fieldProg);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, this.o2Tex);
      gl.uniform1i(this.uO2, 0);

      gl.activeTexture(gl.TEXTURE1);
      gl.bindTexture(gl.TEXTURE_2D, this.ecmTex);
      gl.uniform1i(this.uEcm, 1);

      gl.activeTexture(gl.TEXTURE2);
      gl.bindTexture(gl.TEXTURE_2D, this.drugTex);
      gl.uniform1i(this.uDrug, 2);

      const modeIdx = OVERLAY_MODE_MAP[modeName] !== undefined ? OVERLAY_MODE_MAP[modeName] : 0;
      gl.uniform1i(this.uMode, modeIdx);

      gl.bindVertexArray(this.quadVao);
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);

      if (this.agentCount > 0) {
        gl.enable(gl.BLEND);
        gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
        gl.useProgram(this.agentProg);
        const pointScale = Math.max(0.85, Math.min(2.4, w / 340.0));
        gl.uniform1f(this.uPointScale, pointScale);
        gl.bindVertexArray(this.agentVao);
        gl.drawArrays(gl.POINTS, 0, this.agentCount);
      }
      gl.bindVertexArray(null);
    }
  }

  const webglRenderer = new MicroenvironmentWebGL2(dom.webglCanvas);

  // --------------------------------------------------------------------------
  // Panel A HUD Overlay: Top Epidermal 64-ch Patch Strip + Scan Pulses + Scale
  // --------------------------------------------------------------------------
  function drawMicroenvHud(timeSec) {
    const canvas = dom.hudCanvas;
    resizeCanvasHiDPI(canvas);
    const ctx = canvas.getContext("2d");
    const w = canvas.width;
    const h = canvas.height;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);

    ctx.clearRect(0, 0, w, h);

    const patchH = Math.round(13 * dpr);
    const numElements = 64;
    const elemW = w / numElements;

    // Sweeping ultrasonic beam center along the 64-element epidermal patch (y = 0)
    const sweepPos = (Math.sin(timeSec * 1.45) * 0.5 + 0.5) * (numElements - 1);
    const sweepX = (sweepPos + 0.5) * elemW;

    // Downward ultrasonic acoustic beam fan cone
    const coneDepth = Math.min(h * 0.28, 120 * dpr);
    const coneHalfW = Math.max(26 * dpr, w * 0.14);
    const grad = ctx.createLinearGradient(sweepX, patchH, sweepX, patchH + coneDepth);
    grad.addColorStop(0, "rgba(0, 229, 255, 0.24)");
    grad.addColorStop(0.5, "rgba(0, 229, 255, 0.06)");
    grad.addColorStop(1, "rgba(0, 229, 255, 0.0)");

    ctx.save();
    ctx.beginPath();
    ctx.moveTo(sweepX - 5 * dpr, patchH);
    ctx.lineTo(sweepX + 5 * dpr, patchH);
    ctx.lineTo(sweepX + coneHalfW, patchH + coneDepth);
    ctx.lineTo(sweepX - coneHalfW, patchH + coneDepth);
    ctx.closePath();
    ctx.fillStyle = grad;
    ctx.fill();

    // Propagating ultrasonic wave arcs beneath active element
    for (let k = 0; k < 3; k++) {
      const phase = (timeSec * 1.2 + k / 3) % 1.0;
      const radius = (8 + phase * 62) * dpr;
      const alpha = (1.0 - phase) * 0.32;
      ctx.beginPath();
      ctx.arc(sweepX, patchH, radius, Math.PI * 0.18, Math.PI * 0.82);
      ctx.strokeStyle = `rgba(0, 229, 255, ${alpha.toFixed(3)})`;
      ctx.lineWidth = 1.2 * dpr;
      ctx.stroke();
    }

    // Epidermal wearable patch housing bar along y = 0
    ctx.fillStyle = "rgba(6, 11, 22, 0.88)";
    ctx.fillRect(0, 0, w, patchH);
    ctx.strokeStyle = "rgba(0, 229, 255, 0.45)";
    ctx.lineWidth = 1 * dpr;
    ctx.beginPath();
    ctx.moveTo(0, patchH);
    ctx.lineTo(w, patchH);
    ctx.stroke();

    // 64 piezo/EIS transducer pads with active scan highlight
    const padY = Math.round(3 * dpr);
    const padH = Math.max(3, Math.round(5 * dpr));
    for (let i = 0; i < numElements; i++) {
      const dist = Math.abs(i - sweepPos);
      const energy = Math.exp(-(dist * dist) / 14.0);
      const x0 = i * elemW + 0.5 * dpr;
      const pw = Math.max(1, elemW - 1.0 * dpr);
      if (energy > 0.15) {
        ctx.fillStyle = `rgba(0, 229, 255, ${(0.35 + 0.65 * energy).toFixed(2)})`;
      } else {
        ctx.fillStyle = "rgba(100, 128, 170, 0.38)";
      }
      ctx.fillRect(x0, padY, pw, padH);
    }

    // Compact patch label + spatial 2 mm scale bar
    ctx.font = `600 ${Math.round(8.5 * dpr)}px Consolas, monospace`;
    ctx.fillStyle = "rgba(210, 238, 255, 0.82)";
    ctx.textBaseline = "top";
    ctx.fillText("64-CH EPIDERMAL PATCH (y=0 mm)", 6 * dpr, patchH + 4 * dpr);

    // Bottom-left 2 mm physical scale bar (2 mm = 10% of 20 mm domain)
    const barPx = w * (2.0 / DOMAIN_MM);
    const bx = 9 * dpr;
    const by = h - 10 * dpr;
    ctx.fillStyle = "rgba(6, 10, 18, 0.72)";
    ctx.fillRect(bx - 4 * dpr, by - 13 * dpr, barPx + 8 * dpr, 18 * dpr);
    ctx.strokeStyle = "#e6f0ff";
    ctx.lineWidth = 1.6 * dpr;
    ctx.beginPath();
    ctx.moveTo(bx, by);
    ctx.lineTo(bx + barPx, by);
    ctx.moveTo(bx, by - 3 * dpr);
    ctx.lineTo(bx, by + 2 * dpr);
    ctx.moveTo(bx + barPx, by - 3 * dpr);
    ctx.lineTo(bx + barPx, by + 2 * dpr);
    ctx.stroke();

    ctx.fillStyle = "#e6f0ff";
    ctx.textBaseline = "bottom";
    ctx.fillText("2.0 mm", bx + 2 * dpr, by - 3 * dpr);
    ctx.restore();
  }

  // --------------------------------------------------------------------------
  // Panel B Chart 1: Dual-Overlay Spatial Stiffness Scan & Shaded Diff Polygons
  // --------------------------------------------------------------------------
  function drawPatchProfileChart(patch) {
    const canvas = dom.patchProfileCanvas;
    resizeCanvasHiDPI(canvas);
    const ctx = canvas.getContext("2d");
    const w = canvas.width;
    const h = canvas.height;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);

    ctx.clearRect(0, 0, w, h);
    if (!patch || !patch.x_mm || patch.x_mm.length < 2) return;

    const xArr = patch.x_mm;
    const baseArr = patch.baseline_stiffness;
    const liveArr = patch.live_stiffness;
    const rawArr = patch.raw_stiffness;
    const diffArr = patch.diff_stiffness;
    const n = xArr.length;

    const padL = Math.round(38 * dpr);
    const padR = Math.round(12 * dpr);
    const padT = Math.round(10 * dpr);
    const padB = Math.round(22 * dpr);
    const plotW = Math.max(10, w - padL - padR);
    const plotH = Math.max(10, h - padT - padB);

    let yMax = 24.0;
    for (let i = 0; i < n; i++) {
      const m = Math.max(baseArr[i], liveArr[i], rawArr ? rawArr[i] : 0);
      if (m > yMax) yMax = m;
    }
    yMax = Math.ceil((yMax + 2.5) / 5.0) * 5.0;
    const yMin = 0.0;

    const xToPx = (xMm) => padL + (xMm / DOMAIN_MM) * plotW;
    const yToPx = (v) => padT + (1.0 - (v - yMin) / (yMax - yMin)) * plotH;

    // Horizontal grid & Y-axis labels (kPa)
    ctx.save();
    ctx.font = `500 ${Math.round(9.5 * dpr)}px Consolas, monospace`;
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    const yTicks = 4;
    for (let t = 0; t <= yTicks; t++) {
      const val = yMin + ((yMax - yMin) * t) / yTicks;
      const py = yToPx(val);
      ctx.strokeStyle = "rgba(41, 64, 105, 0.38)";
      ctx.lineWidth = 1 * dpr;
      ctx.beginPath();
      ctx.moveTo(padL, py);
      ctx.lineTo(w - padR, py);
      ctx.stroke();

      ctx.fillStyle = "#7e95b8";
      ctx.fillText(val.toFixed(0), padL - 5 * dpr, py);
    }

    // X-axis labels (0, 5, 10, 15, 20 mm)
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    for (let mm = 0; mm <= 20; mm += 5) {
      const px = xToPx(mm);
      ctx.strokeStyle = "rgba(41, 64, 105, 0.25)";
      ctx.beginPath();
      ctx.moveTo(px, padT);
      ctx.lineTo(px, padT + plotH);
      ctx.stroke();
      ctx.fillStyle = "#7e95b8";
      ctx.fillText(`${mm}mm`, px, padT + plotH + 4 * dpr);
    }

    // Y-axis unit tag
    ctx.textAlign = "left";
    ctx.textBaseline = "top";
    ctx.fillStyle = "#5f759a";
    ctx.fillText("kPa", 4 * dpr, padT);

    // Automatically shaded diff polygons between live_stiffness and baseline_stiffness
    for (let i = 0; i < n - 1; i++) {
      const x0 = xArr[i];
      const x1 = xArr[i + 1];
      const b0 = baseArr[i];
      const b1 = baseArr[i + 1];
      const l0 = liveArr[i];
      const l1 = liveArr[i + 1];
      const d0 = l0 - b0;
      const d1 = l1 - b1;

      const fillTrapezoid = (xa, xb, ba, bb, la, lb, isPos) => {
        ctx.beginPath();
        ctx.moveTo(xToPx(xa), yToPx(la));
        ctx.lineTo(xToPx(xb), yToPx(lb));
        ctx.lineTo(xToPx(xb), yToPx(bb));
        ctx.lineTo(xToPx(xa), yToPx(ba));
        ctx.closePath();
        ctx.fillStyle = isPos
          ? "rgba(255, 51, 102, 0.34)"
          : "rgba(0, 229, 255, 0.16)";
        ctx.fill();
      };

      if (d0 * d1 < 0) {
        const frac = Math.abs(d0) / (Math.abs(d0) + Math.abs(d1));
        const xm = x0 + frac * (x1 - x0);
        const bm = b0 + frac * (b1 - b0);
        fillTrapezoid(x0, xm, b0, bm, l0, bm, d0 > 0);
        fillTrapezoid(xm, x1, bm, b1, bm, l1, d1 > 0);
      } else if (Math.abs(d0) > 0.02 || Math.abs(d1) > 0.02) {
        fillTrapezoid(x0, x1, b0, b1, l0, l1, d0 + d1 > 0);
      }
    }

    // Optional faint raw stiffness trace when filter is ON so smoothing effect is visible
    if (patch.filter_enabled && rawArr && rawArr.length === n) {
      ctx.beginPath();
      for (let i = 0; i < n; i++) {
        const px = xToPx(xArr[i]);
        const py = yToPx(rawArr[i]);
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.strokeStyle = "rgba(245, 158, 11, 0.28)";
      ctx.lineWidth = 1.0 * dpr;
      ctx.stroke();
    }

    // 24h Baseline Scan (dashed cyan-slate)
    ctx.beginPath();
    ctx.setLineDash([5 * dpr, 4 * dpr]);
    for (let i = 0; i < n; i++) {
      const px = xToPx(xArr[i]);
      const py = yToPx(baseArr[i]);
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    }
    ctx.strokeStyle = "#8aa5cc";
    ctx.lineWidth = 1.6 * dpr;
    ctx.stroke();
    ctx.setLineDash([]);

    // Live Patch Scan (solid luminous emerald / amber when unfiltered)
    ctx.beginPath();
    for (let i = 0; i < n; i++) {
      const px = xToPx(xArr[i]);
      const py = yToPx(liveArr[i]);
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    }
    ctx.strokeStyle = patch.filter_enabled ? "#10b981" : "#f59e0b";
    ctx.lineWidth = 2.2 * dpr;
    ctx.shadowColor = patch.filter_enabled
      ? "rgba(16, 185, 129, 0.55)"
      : "rgba(245, 158, 11, 0.55)";
    ctx.shadowBlur = 7 * dpr;
    ctx.stroke();
    ctx.shadowBlur = 0;

    // Annotate peak ΔE marker (prefer largest positive stiffening, else largest magnitude)
    let peakIdx = 0;
    let maxPosDiff = -Infinity;
    let absIdx = 0;
    let maxAbsDiff = -1;
    for (let i = 0; i < n; i++) {
      const d = diffArr ? diffArr[i] : liveArr[i] - baseArr[i];
      if (d > maxPosDiff) {
        maxPosDiff = d;
        peakIdx = i;
      }
      if (Math.abs(d) > maxAbsDiff) {
        maxAbsDiff = Math.abs(d);
        absIdx = i;
      }
    }
    const chosenIdx = maxPosDiff > 0.25 ? peakIdx : absIdx;
    const peakDiff = diffArr ? diffArr[chosenIdx] : liveArr[chosenIdx] - baseArr[chosenIdx];

    if (Math.abs(peakDiff) >= 0.15) {
      const mx = xToPx(xArr[chosenIdx]);
      const myLive = yToPx(liveArr[chosenIdx]);
      const myBase = yToPx(baseArr[chosenIdx]);
      const isPos = peakDiff >= 0;
      const accent = isPos ? "#ff3366" : "#00e5ff";

      // Vertical diff connector stem
      ctx.strokeStyle = accent;
      ctx.lineWidth = 1.3 * dpr;
      ctx.beginPath();
      ctx.moveTo(mx, myBase);
      ctx.lineTo(mx, myLive);
      ctx.stroke();

      // Peak marker dot
      ctx.fillStyle = accent;
      ctx.beginPath();
      ctx.arc(mx, myLive, 3.6 * dpr, 0, Math.PI * 2);
      ctx.fill();

      // Callout pill
      const label = `Peak \u0394E ${fmtSigned(peakDiff, 1)} kPa`;
      ctx.font = `700 ${Math.round(9.5 * dpr)}px Consolas, monospace`;
      const textW = ctx.measureText(label).width;
      const boxW = textW + 10 * dpr;
      const boxH = 16 * dpr;
      let bx = mx + 7 * dpr;
      if (bx + boxW > w - padR) bx = mx - boxW - 7 * dpr;
      let by = Math.max(padT + 2 * dpr, myLive - boxH * 0.5);
      if (by + boxH > padT + plotH - 2 * dpr) by = padT + plotH - boxH - 2 * dpr;

      ctx.fillStyle = "rgba(8, 14, 26, 0.9)";
      ctx.strokeStyle = accent;
      ctx.lineWidth = 1 * dpr;
      ctx.beginPath();
      ctx.rect(bx, by, boxW, boxH);
      ctx.fill();
      ctx.stroke();

      ctx.fillStyle = isPos ? "#ff8aa8" : "#7ef2ff";
      ctx.textAlign = "left";
      ctx.textBaseline = "middle";
      ctx.fillText(label, bx + 5 * dpr, by + boxH * 0.5);
    }

    ctx.restore();
  }

  // --------------------------------------------------------------------------
  // Panel B Chart 2: Live Bio-Impedance Phase Angle (Raw vs Filtered Strip)
  // --------------------------------------------------------------------------
  function drawPhaseAngleStrip(history, patch) {
    const canvas = dom.phaseStripCanvas;
    resizeCanvasHiDPI(canvas);
    const ctx = canvas.getContext("2d");
    const w = canvas.width;
    const h = canvas.height;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);

    ctx.clearRect(0, 0, w, h);
    const rawPhi =
      state.phaseStrip.raw.length >= 2
        ? state.phaseStrip.raw
        : history && history.raw_phi
        ? history.raw_phi.slice(-60)
        : [];
    const filtPhi =
      state.phaseStrip.filt.length >= 2
        ? state.phaseStrip.filt
        : history && history.filt_phi
        ? history.filt_phi.slice(-60)
        : [];
    const sliceCount = Math.min(rawPhi.length, filtPhi.length);
    if (sliceCount < 2) return;

    const padL = Math.round(38 * dpr);
    const padR = Math.round(12 * dpr);
    const padT = Math.round(8 * dpr);
    const padB = Math.round(14 * dpr);
    const plotW = Math.max(10, w - padL - padR);
    const plotH = Math.max(10, h - padT - padB);

    let yMin = Infinity;
    let yMax = -Infinity;
    for (let i = 0; i < sliceCount; i++) {
      yMin = Math.min(yMin, rawPhi[i], filtPhi[i]);
      yMax = Math.max(yMax, rawPhi[i], filtPhi[i]);
    }
    const span = Math.max(1.2, yMax - yMin);
    yMin = Math.max(0.5, yMin - span * 0.25);
    yMax = yMax + span * 0.25;

    const xToPx = (i) => padL + (i / Math.max(1, sliceCount - 1)) * plotW;
    const yToPx = (v) => padT + (1.0 - (v - yMin) / (yMax - yMin)) * plotH;

    ctx.save();
    ctx.font = `500 ${Math.round(9 * dpr)}px Consolas, monospace`;
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";

    for (let k = 0; k <= 2; k++) {
      const val = yMin + ((yMax - yMin) * k) / 2;
      const py = yToPx(val);
      ctx.strokeStyle = "rgba(41, 64, 105, 0.32)";
      ctx.lineWidth = 1 * dpr;
      ctx.beginPath();
      ctx.moveTo(padL, py);
      ctx.lineTo(w - padR, py);
      ctx.stroke();
      ctx.fillStyle = "#7e95b8";
      ctx.fillText(`${val.toFixed(1)}\u00b0`, padL - 4 * dpr, py);
    }

    // Raw noisy phase angle trace (amber/rose translucent dashed)
    ctx.beginPath();
    ctx.setLineDash([3 * dpr, 2 * dpr]);
    for (let i = 0; i < sliceCount; i++) {
      const px = xToPx(i);
      const py = yToPx(rawPhi[i]);
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    }
    ctx.strokeStyle = patch && !patch.filter_enabled
      ? "rgba(245, 158, 11, 0.92)"
      : "rgba(245, 158, 11, 0.55)";
    ctx.lineWidth = (patch && !patch.filter_enabled ? 1.8 : 1.25) * dpr;
    ctx.stroke();
    ctx.setLineDash([]);

    // Active filtered (or raw when filter OFF) phase angle trace
    ctx.beginPath();
    for (let i = 0; i < sliceCount; i++) {
      const px = xToPx(i);
      const py = yToPx(filtPhi[i]);
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    }
    const lineColor = patch && patch.filter_enabled ? "#00e5ff" : "#ff3366";
    ctx.strokeStyle = lineColor;
    ctx.lineWidth = 2.0 * dpr;
    ctx.shadowColor = patch && patch.filter_enabled
      ? "rgba(0, 229, 255, 0.55)"
      : "rgba(255, 51, 102, 0.55)";
    ctx.shadowBlur = 6 * dpr;
    ctx.stroke();
    ctx.shadowBlur = 0;

    // Live endpoint dot
    const lastX = xToPx(sliceCount - 1);
    const lastY = yToPx(filtPhi[sliceCount - 1]);
    ctx.fillStyle = lineColor;
    ctx.beginPath();
    ctx.arc(lastX, lastY, 3 * dpr, 0, Math.PI * 2);
    ctx.fill();

    // Subtle footer hint
    ctx.textAlign = "right";
    ctx.textBaseline = "bottom";
    ctx.fillStyle = "#5f759a";
    const resp = patch ? fmtSigned(patch.respiratory_artifact, 2) : "0.00";
    ctx.fillText(`RESP DRIFT ${resp}`, w - padR, h - 2 * dpr);
    ctx.restore();
  }

  // --------------------------------------------------------------------------
  // Panel C: Predictive Trajectory, 95% CI Ribbon, Therapy Envelope & Divergence
  // --------------------------------------------------------------------------
  function drawForecastChart(history, prediction, metrics, counterfactual) {
    const canvas = dom.forecastCanvas;
    resizeCanvasHiDPI(canvas);
    const ctx = canvas.getContext("2d");
    const w = canvas.width;
    const h = canvas.height;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);

    ctx.clearRect(0, 0, w, h);
    if (!history || !history.t || history.t.length === 0 || !prediction) return;

    const ht = history.t;
    const hRaw = history.raw_vol;
    const hFilt = history.filt_vol;
    const hFit = history.fit_vol;
    const hExpTx = history.exp_tx_vol;
    const nh = ht.length;

    const fDays = prediction.forecast_days || [];
    const fVol = prediction.forecast_volume || [];
    const fLow = prediction.forecast_lower_95 || [];
    const fHigh = prediction.forecast_upper_95 || [];
    const nf = fDays.length;

    const cfStrats = (state.showCounterfactuals && counterfactual && counterfactual.strategies) || null;

    const tNow = ht[nh - 1];
    const tMin = Math.min(0, ht[0]);
    let tMaxForecast = nf > 0 ? fDays[nf - 1] : tNow + 14.0;
    if (cfStrats && cfStrats.mtd && cfStrats.mtd.days && cfStrats.mtd.days.length > 0) {
      tMaxForecast = Math.max(tMaxForecast, cfStrats.mtd.days[cfStrats.mtd.days.length - 1]);
    }
    const tMax = Math.max(tNow + 14.0, tMaxForecast);

    // Compute Y range smoothly across history + forecast + 95% CI + counterfactuals
    let yMax = 250.0;
    for (let i = 0; i < nh; i++) {
      yMax = Math.max(yMax, hRaw[i] || 0, hFilt[i] || 0, hFit[i] || 0, hExpTx[i] || 0);
    }
    for (let i = 0; i < nf; i++) {
      const hi = Math.min(fHigh[i] || 0, 5200);
      yMax = Math.max(yMax, fVol[i] || 0, hi);
    }
    if (cfStrats) {
      ["mtd", "adaptive_custom", "adaptive_optimal", "combo_checkpoint"].forEach((k) => {
        const s = cfStrats[k];
        if (s && s.total_volume_mm3) {
          for (let i = 0; i < s.total_volume_mm3.length; i++) {
            yMax = Math.max(yMax, Math.min(s.total_volume_mm3[i] || 0, 5200));
          }
        }
      });
    }
    const yStep = yMax > 2000 ? 500 : yMax > 800 ? 200 : yMax > 350 ? 100 : 50;
    yMax = Math.ceil((yMax * 1.12) / yStep) * yStep;
    const yMin = 0.0;

    const padL = Math.round(44 * dpr);
    const padR = Math.round(14 * dpr);
    const padT = Math.round(10 * dpr);
    const padB = Math.round(22 * dpr);
    const plotW = Math.max(10, w - padL - padR);
    const plotH = Math.max(10, h - padT - padB);

    const xToPx = (day) => padL + ((day - tMin) / Math.max(1e-4, tMax - tMin)) * plotW;
    const yToPx = (vol) => padT + (1.0 - Math.max(0, Math.min(1, (vol - yMin) / (yMax - yMin)))) * plotH;

    ctx.save();

    // Forecast zone subtle dark tint right of t_now
    const nowPx = xToPx(tNow);
    ctx.fillStyle = "rgba(16, 185, 129, 0.035)";
    ctx.fillRect(nowPx, padT, w - padR - nowPx, plotH);

    // Grid lines + Y-axis labels
    ctx.font = `500 ${Math.round(9.5 * dpr)}px Consolas, monospace`;
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    const yTicks = 4;
    for (let k = 0; k <= yTicks; k++) {
      const val = yMin + ((yMax - yMin) * k) / yTicks;
      const py = yToPx(val);
      ctx.strokeStyle = "rgba(41, 64, 105, 0.36)";
      ctx.lineWidth = 1 * dpr;
      ctx.beginPath();
      ctx.moveTo(padL, py);
      ctx.lineTo(w - padR, py);
      ctx.stroke();

      ctx.fillStyle = "#7e95b8";
      ctx.fillText(Math.round(val).toString(), padL - 5 * dpr, py);
    }

    // X-axis day ticks
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    const spanDays = tMax - tMin;
    const dStep = spanDays > 40 ? 10 : spanDays > 20 ? 5 : 4;
    for (let d = 0; d <= tMax + 0.01; d += dStep) {
      const px = xToPx(d);
      if (px < padL - 2 || px > w - padR + 2) continue;
      ctx.strokeStyle = "rgba(41, 64, 105, 0.25)";
      ctx.beginPath();
      ctx.moveTo(px, padT);
      ctx.lineTo(px, padT + plotH);
      ctx.stroke();
      ctx.fillStyle = "#7e95b8";
      ctx.fillText(`D${Math.round(d)}`, px, padT + plotH + 4 * dpr);
    }

    // Vertical NOW divider line
    ctx.strokeStyle = "rgba(0, 229, 255, 0.45)";
    ctx.lineWidth = 1.2 * dpr;
    ctx.setLineDash([3 * dpr, 3 * dpr]);
    ctx.beginPath();
    ctx.moveTo(nowPx, padT);
    ctx.lineTo(nowPx, padT + plotH);
    ctx.stroke();
    ctx.setLineDash([]);

    ctx.fillStyle = "rgba(0, 229, 255, 0.85)";
    ctx.textAlign = "left";
    ctx.textBaseline = "top";
    ctx.fillText("NOW", Math.min(nowPx + 4 * dpr, w - padR - 26 * dpr), padT + 2 * dpr);

    const alert = prediction.alert || { severity: "NOMINAL", active: false };
    const isCritical = alert.severity === "CRITICAL";
    const isWatch = alert.severity === "WATCH";

    // 1. Crimson Resistance Divergence Highlight whenever live volume rebounds above expected therapy
    for (let i = 0; i < nh - 1; i++) {
      const e0 = hExpTx[i];
      const e1 = hExpTx[i + 1];
      if (e0 === null || e0 === undefined || e1 === null || e1 === undefined) continue;
      const v0 = hFilt[i];
      const v1 = hFilt[i + 1];
      if (v0 > e0 || v1 > e1) {
        ctx.beginPath();
        ctx.moveTo(xToPx(ht[i]), yToPx(Math.max(v0, e0)));
        ctx.lineTo(xToPx(ht[i + 1]), yToPx(Math.max(v1, e1)));
        ctx.lineTo(xToPx(ht[i + 1]), yToPx(e1));
        ctx.lineTo(xToPx(ht[i]), yToPx(e0));
        ctx.closePath();
        ctx.fillStyle = isCritical
          ? "rgba(255, 51, 102, 0.34)"
          : "rgba(245, 158, 11, 0.22)";
        ctx.fill();
      }
    }

    // 2. 95% Confidence Interval Translucent Ribbon
    if (nf > 1) {
      ctx.beginPath();
      for (let i = 0; i < nf; i++) {
        const px = xToPx(fDays[i]);
        const py = yToPx(fHigh[i]);
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      for (let i = nf - 1; i >= 0; i--) {
        ctx.lineTo(xToPx(fDays[i]), yToPx(fLow[i]));
      }
      ctx.closePath();
      ctx.fillStyle = isCritical
        ? "rgba(255, 51, 153, 0.16)"
        : "rgba(16, 185, 129, 0.16)";
      ctx.fill();

      // Subtle CI boundary strokes
      ctx.strokeStyle = isCritical
        ? "rgba(255, 51, 153, 0.38)"
        : "rgba(16, 185, 129, 0.35)";
      ctx.lineWidth = 1.0 * dpr;
      ctx.beginPath();
      for (let i = 0; i < nf; i++) {
        const px = xToPx(fDays[i]);
        const py = yToPx(fHigh[i]);
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.stroke();
      ctx.beginPath();
      for (let i = 0; i < nf; i++) {
        const px = xToPx(fDays[i]);
        const py = yToPx(fLow[i]);
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.stroke();
    }

    // 3. Noisy Raw Patch Readings (subtle scatter dots)
    ctx.fillStyle = "rgba(148, 163, 184, 0.48)";
    const dotR = 1.8 * dpr;
    for (let i = 0; i < nh; i++) {
      ctx.beginPath();
      ctx.arc(xToPx(ht[i]), yToPx(hRaw[i]), dotR, 0, Math.PI * 2);
      ctx.fill();
    }

    // 4. Expected Therapy Response Curve (dashed amber/rose reference when therapy active)
    let hasExpTx = false;
    ctx.beginPath();
    ctx.setLineDash([5 * dpr, 4 * dpr]);
    let penDown = false;
    let lastExpDay = null;
    let lastExpVal = null;
    for (let i = 0; i < nh; i++) {
      const ev = hExpTx[i];
      if (ev !== null && ev !== undefined) {
        hasExpTx = true;
        lastExpDay = ht[i];
        lastExpVal = ev;
        const px = xToPx(ht[i]);
        const py = yToPx(ev);
        if (!penDown) {
          ctx.moveTo(px, py);
          penDown = true;
        } else {
          ctx.lineTo(px, py);
        }
      } else {
        penDown = false;
      }
    }
    // Continue expected therapy regression reference forward into forecast horizon if active
    const perts = (metrics && metrics.active_perturbations) || {};
    const kappa =
      0.14 * (perts.targeted_therapy || 0) + 0.10 * (perts.immune_checkpoint || 0);
    if (hasExpTx && kappa > 0 && lastExpDay !== null && lastExpVal !== null && nf > 1) {
      for (let i = 1; i < nf; i++) {
        const dt = Math.max(0, fDays[i] - lastExpDay);
        const projExp = lastExpVal * Math.exp(-kappa * dt);
        ctx.lineTo(xToPx(fDays[i]), yToPx(projExp));
      }
    }
    if (hasExpTx) {
      ctx.strokeStyle = isCritical ? "#ff6b8f" : "#f59e0b";
      ctx.lineWidth = 1.7 * dpr;
      ctx.stroke();
    }
    ctx.setLineDash([]);

    // 5. Fitted Biophysical Model Curve over observed history
    if (nh > 1) {
      ctx.beginPath();
      for (let i = 0; i < nh; i++) {
        const px = xToPx(ht[i]);
        const py = yToPx(hFit[i]);
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.strokeStyle = "rgba(139, 92, 246, 0.72)";
      ctx.lineWidth = 1.5 * dpr;
      ctx.stroke();
    }

    // 6. Filtered Actual Tumor Burden (solid electric cyan line)
    if (nh > 1) {
      ctx.beginPath();
      for (let i = 0; i < nh; i++) {
        const px = xToPx(ht[i]);
        const py = yToPx(hFilt[i]);
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.strokeStyle = "#00e5ff";
      ctx.lineWidth = 2.3 * dpr;
      ctx.shadowColor = "rgba(0, 229, 255, 0.55)";
      ctx.shadowBlur = 7 * dpr;
      ctx.stroke();
      ctx.shadowBlur = 0;
    }

    // 7. Rolling 14-Day Forecast Trajectory (glowing emerald/magenta dashed projection)
    if (nf > 1) {
      const fColor = isCritical ? "#ff44aa" : "#10b981";
      ctx.beginPath();
      ctx.setLineDash([6 * dpr, 4 * dpr]);
      for (let i = 0; i < nf; i++) {
        const px = xToPx(fDays[i]);
        const py = yToPx(fVol[i]);
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.strokeStyle = fColor;
      ctx.lineWidth = 2.3 * dpr;
      ctx.shadowColor = isCritical
        ? "rgba(255, 68, 170, 0.65)"
        : "rgba(16, 185, 129, 0.65)";
      ctx.shadowBlur = 8 * dpr;
      ctx.stroke();
      ctx.shadowBlur = 0;
      ctx.setLineDash([]);

      // Endpoint forecast callout
      const endX = xToPx(fDays[nf - 1]);
      const endY = yToPx(fVol[nf - 1]);
      ctx.fillStyle = fColor;
      ctx.beginPath();
      ctx.arc(endX, endY, 3.3 * dpr, 0, Math.PI * 2);
      ctx.fill();
    }

    // 7b. Adaptive Therapy Counterfactual Strategy Overlays
    if (cfStrats) {
      const drawStrat = (s, color, width, dash) => {
        if (!s || !s.days || s.days.length < 2) return;
        ctx.beginPath();
        ctx.setLineDash(dash.map((v) => v * dpr));
        for (let i = 0; i < s.days.length; i++) {
          const px = xToPx(s.days[i]);
          const py = yToPx(s.total_volume_mm3[i]);
          if (i === 0) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
        }
        ctx.strokeStyle = color;
        ctx.lineWidth = width * dpr;
        ctx.stroke();
        ctx.setLineDash([]);
      };
      drawStrat(cfStrats.mtd, "#ff3366", 1.7, [5, 3]);
      drawStrat(cfStrats.adaptive_custom, "rgba(245, 158, 11, 0.85)", 1.4, [2, 3]);
      drawStrat(cfStrats.adaptive_optimal, "#c084fc", 2.1, []);
      drawStrat(cfStrats.combo_checkpoint, "rgba(56, 189, 248, 0.8)", 1.5, [6, 3]);
    }

    // 8. Live Cursor Marker & Resistance Divergence Beacon
    const curX = xToPx(tNow);
    const curY = yToPx(hFilt[nh - 1]);
    if (isCritical || isWatch) {
      const beaconColor = isCritical ? "#ff3366" : "#f59e0b";
      ctx.beginPath();
      ctx.arc(curX, curY, 7.5 * dpr, 0, Math.PI * 2);
      ctx.fillStyle = isCritical
        ? "rgba(255, 51, 102, 0.28)"
        : "rgba(245, 158, 11, 0.28)";
      ctx.fill();
      ctx.strokeStyle = beaconColor;
      ctx.lineWidth = 1.6 * dpr;
      ctx.stroke();
    }
    ctx.fillStyle = "#00e5ff";
    ctx.beginPath();
    ctx.arc(curX, curY, 3.6 * dpr, 0, Math.PI * 2);
    ctx.fill();

    ctx.restore();
  }

  // --------------------------------------------------------------------------
  // DOM Telemetry Synchronization
  // --------------------------------------------------------------------------
  function updateColorbar(mode) {
    dom.cbarGradient.className = `cbar-track mode-${mode === "ecm" ? "ecm" : mode === "drug" ? "drug" : "oxygen"}`;
    if (mode === "ecm") {
      dom.pdeModeBadge.textContent = "ECM STIFFNESS (kPa)";
      dom.pdeModeBadge.className = "micro-badge violet";
      dom.cbarMax.textContent = "40";
      dom.cbarMin.textContent = "1.5";
      dom.cbarLabel.textContent = "kPa";
    } else if (mode === "drug") {
      dom.pdeModeBadge.textContent = "DRUG DIFFUSION";
      dom.pdeModeBadge.className = "micro-badge emerald";
      dom.cbarMax.textContent = "1.0";
      dom.cbarMin.textContent = "0.0";
      dom.cbarLabel.textContent = "DRUG";
    } else {
      dom.pdeModeBadge.textContent = "OXYGEN + CONTOURS";
      dom.pdeModeBadge.className = "micro-badge cyan";
      dom.cbarMax.textContent = "1.0";
      dom.cbarMin.textContent = "0.0";
      dom.cbarLabel.textContent = "O\u2082";
    }
  }

  function updateUI(payload) {
    const { metrics, patch, prediction, config } = payload;

    // Connection / transport status pill
    if (!state.connected) {
      dom.connPill.className = "status-pill connecting";
      dom.connText.textContent = "RECONNECTING";
    } else if (config && !config.running) {
      dom.connPill.className = "status-pill paused";
      dom.connText.textContent = "PAUSED";
    } else {
      dom.connPill.className = "status-pill live";
      dom.connText.textContent = "LIVE STREAM";
    }

    // Header clock & telemetry chips
    const days = Number(metrics.sim_time_days) || 0;
    const hours = days * 24.0;
    dom.clockReadout.innerHTML = `DAY ${days.toFixed(1).padStart(4, "0")} <span class="sep">|</span> ${hours.toFixed(1)}h`;
    dom.hdrAgents.textContent = `${fmtInt(metrics.total_agents)} AGENTS`;

    const stepMs = Number(metrics.step_ms) || 0;
    dom.hdrLatency.textContent = `${stepMs.toFixed(1)} ms`;
    dom.hdrLatency.className =
      "mono-val " + (stepMs < 50 ? "lat-good" : stepMs < 85 ? "lat-warn" : "lat-bad");
    dom.hdrFps.textContent = `${Math.round(Number(metrics.fps) || 0)} FPS`;

    // Resistance / divergence alert banner + Panel C alert sub-bar
    const alert = (prediction && prediction.alert) || {
      severity: "NOMINAL",
      divergence_sigma: 0,
      message: "Tumor response within predicted biophysical envelope.",
    };
    const sev = (alert.severity || "NOMINAL").toUpperCase();
    const sigmaStr = `${fmtSigned(alert.divergence_sigma, 2)}\u03c3`;
    if (sev === "CRITICAL") {
      dom.alertBanner.className = "alert-banner critical";
      dom.alertSeverity.textContent = "CRITICAL RESISTANCE DIVERGENCE";
      dom.alertMeta.textContent = `${sigmaStr} \u2022 REBOUND DETECTED`;
      dom.forecastAlertBar.className = "forecast-alert-bar critical";
    } else if (sev === "WATCH") {
      dom.alertBanner.className = "alert-banner watch";
      dom.alertSeverity.textContent = "WATCH: THERAPEUTIC DIVERGENCE";
      dom.alertMeta.textContent = `${sigmaStr} \u2022 ABOVE ENVELOPE`;
      dom.forecastAlertBar.className = "forecast-alert-bar watch";
    } else {
      dom.alertBanner.className = "alert-banner nominal";
      dom.alertSeverity.textContent = "NOMINAL";
      dom.alertMeta.textContent = `${sigmaStr} \u2022 WITHIN ENVELOPE`;
      dom.forecastAlertBar.className = "forecast-alert-bar nominal";
    }
    dom.alertBanner.title = alert.message || "";
    dom.forecastAlertMsg.textContent = alert.message || "";

    // Panel A metrics & cell counts
    const counts = metrics.counts || {};
    const resPct = (Number(metrics.resistant_fraction) || 0) * 100.0;
    dom.cntProlif.textContent = fmtInt(counts.proliferative);
    dom.cntResPct.textContent = `${resPct.toFixed(1)}%`;
    dom.cntHyp.textContent = fmtInt(counts.hypoxic);
    dom.cntNec.textContent = fmtInt(counts.necrotic);
    dom.cntTcell.textContent = fmtInt(counts.tcell);
    dom.cntStromal.textContent = fmtInt(counts.stromal);
    dom.resistantBadge.textContent = `RES CLONES ${resPct.toFixed(1)}%`;
    dom.resistantBadge.className =
      "micro-badge " + (resPct >= 25.0 ? "rose" : "magenta");
    dom.microenvMeta.textContent = `O\u2082 ${(Number(metrics.mean_oxygen_tumor) || 0).toFixed(2)} \u2022 ECM ${(Number(metrics.mean_ecm_kpa) || 0).toFixed(1)} kPa`;

    // Panel B differential biomarkers
    if (patch) {
      dom.patchBaselineAge.textContent = `BASELINE \u0394t ${(Number(patch.baseline_age_hours) || 0).toFixed(1)}h`;
      dom.patchFilterBadge.textContent = patch.filter_enabled
        ? "KALMAN+SAVGOL ON"
        : "RAW UNFILTERED";
      dom.patchFilterBadge.className =
        "micro-badge " + (patch.filter_enabled ? "emerald" : "amber");

      const dvdt = Number(patch.dv_dt) || 0;
      dom.kpiDvdt.textContent = fmtSigned(dvdt, 1);
      dom.kpiDvdt.className =
        "kpi-val mono-val " + (dvdt > 12 ? "pos-warn" : dvdt < -2 ? "neg-good" : "neutral-cyan");

      const de = Number(patch.delta_e_kpa) || 0;
      dom.kpiDeltaE.textContent = fmtSigned(de, 2);
      dom.kpiDeltaE.className =
        "kpi-val mono-val " + (de > 0.6 ? "pos-amber" : de < -0.4 ? "neg-good" : "neutral-cyan");

      const dphi = Number(patch.delta_phi_deg) || 0;
      dom.kpiDeltaPhi.textContent = fmtSigned(dphi, 2);
      dom.kpiDeltaPhi.className =
        "kpi-val mono-val " + (dphi < -0.25 ? "pos-amber" : "neutral-cyan");

      const vf = Number(patch.front_velocity) || 0;
      dom.kpiFrontV.textContent = fmtSigned(vf, 3);
      dom.kpiFrontV.className =
        "kpi-val mono-val " + (vf > 0.15 ? "pos-warn" : vf < -0.02 ? "neg-good" : "neutral-cyan");

      dom.phaseLiveReadout.textContent =
        `RAW ${(Number(patch.raw_phase_angle) || 0).toFixed(2)}\u00b0 \u2022 ` +
        `${patch.filter_enabled ? "FILT" : "OUT"} ${(Number(patch.filtered_phase_angle) || 0).toFixed(2)}\u00b0`;
    }

    // Hardware AD5940 EIS + Optical StO2 + IMU NLMS telemetry sync
    const hw = payload.hardware;
    if (hw && dom.hwPhi50) {
      const modeLbl =
        hw.source_mode === "EXTERNAL_HARDWARE"
          ? "EXT HW LIVE"
          : hw.simulator_enabled
          ? "BLE SIM"
          : "SYNTHETIC";
      dom.hwSourcePill.textContent = modeLbl;
      dom.hwSourcePill.className =
        "micro-badge " +
        (hw.source_mode === "EXTERNAL_HARDWARE"
          ? "emerald"
          : hw.simulator_enabled
          ? "cyan"
          : "slate");
      dom.hwPhi50.textContent = `${(Number(hw.clean_phase_50khz_deg) || 0).toFixed(2)}\u00b0`;
      dom.hwSto2.textContent = `${(Number(hw.clean_sto2_pct) || 0).toFixed(1)}%`;
      dom.hwImuRej.textContent = `+${(Number(hw.motion_rejection_db) || 0).toFixed(1)} dB`;

      const cStat = String(hw.contact_status || "GOOD");
      dom.hwContactBadge.textContent = `QA ${cStat}`;
      dom.hwContactBadge.className =
        "micro-badge " + (cStat === "GOOD" ? "emerald" : cStat === "DEGRADED" ? "amber" : "rose");

      // Hardware Tab detailed readouts
      const r50 = hw.eis_r_ohm && hw.eis_r_ohm.length > 2 ? hw.eis_r_ohm[2] : 440;
      dom.hwTabEis.textContent = `${Math.round(r50)}\u03a9 | ${(Number(hw.clean_phase_50khz_deg) || 0).toFixed(2)}\u00b0`;
      dom.hwTabContact.textContent = `Contact: ${Math.round(Number(hw.contact_impedance_ohm) || 0)}\u03a9 (${cStat})`;
      dom.hwTabSto2.textContent = `${(Number(hw.clean_sto2_pct) || 0).toFixed(1)}%`;
      dom.hwTabPerf.textContent = `Raw ${(Number(hw.raw_sto2_pct) || 0).toFixed(1)}% \u2022 PI ${(Number(hw.perfusion_index_pct) || 0).toFixed(1)}%`;
      dom.hwTabImu.textContent = `+${(Number(hw.motion_rejection_db) || 0).toFixed(1)} dB`;
      dom.hwTabXyz.textContent = `Motion ${(Number(hw.imu_motion_g) || 0).toFixed(2)}g \u2022 Seq #${hw.last_seq || 0}`;
      dom.toggleHwSim.checked = Boolean(hw.simulator_enabled);
      dom.toggleHwNlms.checked = Boolean(hw.motion_canceller_enabled);
      state.hwBurst = Boolean(hw.motion_burst_active);
      state.hwPeel = Boolean(hw.peel_off_fault);
      dom.btnHwBurst.textContent = `Motion Burst: ${state.hwBurst ? "ON" : "OFF"}`;
      dom.btnHwBurst.classList.toggle("primary", state.hwBurst);
      dom.btnHwPeel.textContent = `Peel-Off Fault: ${state.hwPeel ? "ON" : "OFF"}`;
    }

    // Adaptive Therapy Counterfactual Optimizer sync
    const cf = payload.counterfactual;
    if (cf && cf.strategies && dom.cfTableBody) {
      dom.cfRecText.textContent = cf.recommendation_summary || "";
      const ctrl = cf.controller || {};
      if (ctrl.enabled) {
        dom.cfLoopBadge.textContent = ctrl.drug_on
          ? `LOOP: DRUG ON (C${ctrl.cycles_completed || 0})`
          : `LOOP: HOLIDAY (C${ctrl.cycles_completed || 0})`;
        dom.cfLoopBadge.className = "micro-badge " + (ctrl.drug_on ? "rose" : "emerald");
      } else {
        dom.cfLoopBadge.textContent = "LOOP OFF";
        dom.cfLoopBadge.className = "micro-badge slate";
      }

      if (!state.userDraggingSlider.cfPause && ctrl.custom_pause_threshold) {
        const pPct = Math.round(ctrl.custom_pause_threshold * 100);
        dom.sliderCfPause.value = String(pPct);
        dom.valCfPause.textContent = `${pPct}%`;
      }
      if (!state.userDraggingSlider.cfResume && ctrl.custom_resume_threshold) {
        const rPct = Math.round(ctrl.custom_resume_threshold * 100);
        dom.sliderCfResume.value = String(rPct);
        dom.valCfResume.textContent = `${rPct}%`;
      }
      if (!state.userDraggingSlider.cfDose && ctrl.custom_dose_intensity) {
        const dPct = Math.round(ctrl.custom_dose_intensity * 100);
        dom.sliderCfDose.value = String(dPct);
        dom.valCfDose.textContent = `${dPct}%`;
      }

      const order = ["mtd", "adaptive_custom", "adaptive_optimal", "combo_checkpoint"];
      let rowsHtml = "";
      order.forEach((key) => {
        const s = cf.strategies[key];
        if (!s) return;
        const isRec = key === cf.recommended_key;
        const ttpTxt = s.ttp_censored ? `>${s.ttp_days.toFixed(0)}d` : `${s.ttp_days.toFixed(1)}d`;
        const gainTxt = key === "mtd" ? "base" : `${s.ttp_gain_vs_mtd_days >= 0 ? "+" : ""}${s.ttp_gain_vs_mtd_days.toFixed(1)}d`;
        rowsHtml += `<tr class="${isRec ? "cf-rec-row" : ""}"><td>${s.label}</td><td>${ttpTxt}</td><td>${gainTxt}</td><td>${s.final_resistant_pct.toFixed(1)}%</td><td>${s.dose_saved_pct.toFixed(0)}%</td></tr>`;
      });
      dom.cfTableBody.innerHTML = rowsHtml;
    }

    // Panel C model fit badges
    if (prediction) {
      dom.paramRho.textContent = (Number(prediction.inferred_rho) || 0).toFixed(3);
      dom.paramRhoStd.textContent = `\u00b1${(Number(prediction.rho_std) || 0).toFixed(3)}`;
      dom.paramD.textContent = (Number(prediction.inferred_D) || 0).toFixed(3);
      dom.paramDStd.textContent = `\u00b1${(Number(prediction.D_std) || 0).toFixed(3)}`;
      const fVol = prediction.forecast_volume || [];
      const f14 = fVol.length > 0 ? fVol[fVol.length - 1] : prediction.fitted_volume;
      dom.paramF14.textContent = (Number(f14) || 0).toFixed(1);
      dom.paramRmse.textContent = (Number(prediction.fit_rmse) || 0).toFixed(1);
    }

    // Panel D perturbation button state synchronization
    const activePerts = metrics.active_perturbations || {};
    state.activePerturbations = activePerts;
    let activeCount = 0;
    dom.perturbButtons.forEach((btn) => {
      const key = btn.dataset.perturb;
      const isOn = (Number(activePerts[key]) || 0) > 0;
      if (isOn) activeCount++;
      btn.classList.toggle("active", isOn);
      const lbl = btn.querySelector(".pbtn-state");
      if (lbl) lbl.textContent = isOn ? "ACTIVE" : "IDLE";
    });
    if (activeCount === 0) {
      dom.activePertCount.textContent = "BASELINE HOMEOSTASIS";
      dom.activePertCount.className = "micro-badge slate";
    } else {
      dom.activePertCount.textContent = `${activeCount} PROTOCOL${activeCount > 1 ? "S" : ""} ACTIVE`;
      dom.activePertCount.className = "micro-badge rose";
    }

    // Panel D config synchronization (without clobbering active slider drag)
    if (config) {
      state.running = Boolean(config.running);
      dom.btnPlayPause.classList.toggle("paused", !state.running);
      dom.playPauseIcon.innerHTML = state.running ? "&#10074;&#10074;" : "&#9654;";
      dom.playPauseLabel.textContent = state.running ? "Pause" : "Resume";

      if (!state.userDraggingSlider.hz) {
        dom.sliderHz.value = String(Math.round(config.patch_hz));
        dom.valHz.textContent = `${Math.round(config.patch_hz)} Hz`;
      }
      if (!state.userDraggingSlider.speed) {
        dom.sliderSpeed.value = Number(config.sim_speed).toFixed(1);
        dom.valSpeed.textContent = `${Number(config.sim_speed).toFixed(1)}x`;
      }
      if (!state.userDraggingSlider.noise) {
        const pct = Math.round(Number(config.noise_scale) * 100);
        dom.sliderNoise.value = String(pct);
        dom.valNoise.textContent = `${pct}%`;
      }

      const fOn = Boolean(config.filter_enabled);
      dom.toggleFilter.checked = fOn;
      dom.valFilter.textContent = fOn ? "ON" : "OFF";
      dom.valFilter.className = `mono-val filter-state ${fOn ? "on" : "off"}`;

      if (config.overlay_mode && config.overlay_mode !== state.overlayMode) {
        state.overlayMode = config.overlay_mode;
        updateColorbar(state.overlayMode);
      }
      dom.overlayButtons.forEach((btn) => {
        btn.classList.toggle("active", btn.dataset.overlay === state.overlayMode);
      });
    }
  }

  // --------------------------------------------------------------------------
  // Compact Binary TWIN Frame Decoder
  // --------------------------------------------------------------------------
  function handleBinaryFrame(arrayBuffer) {
    if (arrayBuffer.byteLength < 16) return;
    const view = new DataView(arrayBuffer);

    // Check magic 'TWIN' (0x54, 0x57, 0x49, 0x4E)
    if (
      view.getUint8(0) !== 0x54 ||
      view.getUint8(1) !== 0x57 ||
      view.getUint8(2) !== 0x49 ||
      view.getUint8(3) !== 0x4e
    ) {
      return;
    }

    const nAgents = view.getUint32(4, true);
    const fieldSize = view.getUint32(8, true);
    const jsonLen = view.getUint32(12, true);

    const agentsOffset = 16;
    const agentsLen = nAgents * 6;
    const fieldPlaneLen = fieldSize * fieldSize;
    const fieldsOffset = agentsOffset + agentsLen;
    const jsonOffset = fieldsOffset + 3 * fieldPlaneLen;

    if (jsonOffset + jsonLen > arrayBuffer.byteLength) return;

    // Zero-copy typed array views into the WebSocket ArrayBuffer
    const agentBytes = new Uint8Array(arrayBuffer, agentsOffset, agentsLen);
    const o2Bytes = new Uint8Array(arrayBuffer, fieldsOffset, fieldPlaneLen);
    const ecmBytes = new Uint8Array(arrayBuffer, fieldsOffset + fieldPlaneLen, fieldPlaneLen);
    const drugBytes = new Uint8Array(arrayBuffer, fieldsOffset + 2 * fieldPlaneLen, fieldPlaneLen);
    const jsonBytes = new Uint8Array(arrayBuffer, jsonOffset, jsonLen);

    webglRenderer.uploadFrame(agentBytes, nAgents, fieldSize, o2Bytes, ecmBytes, drugBytes);
    state.nAgents = nAgents;
    state.webglDirty = true;

    try {
      const payload = JSON.parse(state.textDecoder.decode(jsonBytes));
      state.latestJson = payload;

      // Update live real-time bio-impedance phase-angle strip buffer (works live & paused)
      const stepNow = payload.metrics ? Number(payload.metrics.step) : 0;
      if (stepNow < state.lastStep) {
        state.phaseStrip.raw.length = 0;
        state.phaseStrip.filt.length = 0;
      } else if (
        state.phaseStrip.raw.length === 0 &&
        payload.history &&
        payload.history.raw_phi &&
        payload.history.raw_phi.length > 1
      ) {
        const seedCount = Math.min(32, payload.history.raw_phi.length);
        const s0 = payload.history.raw_phi.length - seedCount;
        for (let i = s0; i < payload.history.raw_phi.length; i++) {
          state.phaseStrip.raw.push(payload.history.raw_phi[i]);
          state.phaseStrip.filt.push(payload.history.filt_phi[i]);
        }
      }
      state.lastStep = stepNow;
      if (payload.patch) {
        state.phaseStrip.raw.push(Number(payload.patch.raw_phase_angle) || 0);
        state.phaseStrip.filt.push(Number(payload.patch.filtered_phase_angle) || 0);
        if (state.phaseStrip.raw.length > 64) {
          state.phaseStrip.raw.shift();
          state.phaseStrip.filt.shift();
        }
      }

      updateUI(payload);
      state.chartsDirty = true;
    } catch (err) {
      console.error("Failed to parse telemetry JSON payload:", err);
    }
  }

  // --------------------------------------------------------------------------
  // WebSocket Stream Connection with Auto-Reconnect
  // --------------------------------------------------------------------------
  function connectWebSocket() {
    const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
    const wsUrl = `${proto}//${window.location.host}/ws/telemetry`;
    const ws = new WebSocket(wsUrl);
    ws.binaryType = "arraybuffer";
    state.ws = ws;

    ws.onopen = () => {
      state.connected = true;
      state.reconnectDelayMs = 1000;
      dom.connPill.className = state.running ? "status-pill live" : "status-pill paused";
      dom.connText.textContent = state.running ? "LIVE STREAM" : "PAUSED";
    };

    ws.onmessage = (event) => {
      if (event.data instanceof ArrayBuffer) {
        handleBinaryFrame(event.data);
      }
    };

    ws.onclose = () => {
      state.connected = false;
      dom.connPill.className = "status-pill connecting";
      dom.connText.textContent = "RECONNECTING";
      const delay = state.reconnectDelayMs;
      state.reconnectDelayMs = Math.min(4000, Math.round(state.reconnectDelayMs * 1.5));
      window.setTimeout(connectWebSocket, delay);
    };

    ws.onerror = () => {
      try {
        ws.close();
      } catch (_) {
        // ignore close errors
      }
    };
  }

  // --------------------------------------------------------------------------
  // REST Control Helpers
  // --------------------------------------------------------------------------
  async function postJson(url, body) {
    try {
      const res = await fetch(url, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      if (!res.ok) {
        console.error(`POST ${url} failed:`, res.status, await res.text());
      }
    } catch (err) {
      console.error(`Network error on POST ${url}:`, err);
    }
  }

  function makeThrottledConfigSender(delayMs = 60) {
    let timer = null;
    let pending = {};
    return (patch) => {
      Object.assign(pending, patch);
      if (timer === null) {
        timer = window.setTimeout(() => {
          const payload = pending;
          pending = {};
          timer = null;
          postJson("/api/config", payload);
        }, delayMs);
      }
    };
  }

  const sendConfigThrottled = makeThrottledConfigSender(55);

  // --------------------------------------------------------------------------
  // Panel D Control Event Bindings
  // --------------------------------------------------------------------------
  dom.perturbButtons.forEach((btn) => {
    btn.addEventListener("click", () => {
      const action = btn.dataset.perturb;
      const isCurrentlyActive = (Number(state.activePerturbations[action]) || 0) > 0;
      postJson("/api/perturb", {
        action,
        intensity: isCurrentlyActive ? 0.0 : 1.0,
      });
    });
  });

  dom.btnPlayPause.addEventListener("click", () => {
    const nextRunning = !state.running;
    state.running = nextRunning;
    postJson("/api/config", { running: nextRunning });
  });

  dom.btnReset.addEventListener("click", () => {
    postJson("/api/perturb", { action: "reset", intensity: 1.0 });
  });

  dom.btnExportCsv.addEventListener("click", () => {
    window.location.href = "/api/export/csv";
  });

  // Sliders
  function bindSlider(el, dragKey, formatFn, buildPayloadFn) {
    el.addEventListener("pointerdown", () => {
      state.userDraggingSlider[dragKey] = true;
    });
    const endDrag = () => {
      state.userDraggingSlider[dragKey] = false;
    };
    el.addEventListener("pointerup", endDrag);
    el.addEventListener("pointercancel", endDrag);
    el.addEventListener("change", () => {
      state.userDraggingSlider[dragKey] = false;
      const v = Number(el.value);
      formatFn(v);
      postJson("/api/config", buildPayloadFn(v));
    });
    el.addEventListener("input", () => {
      const v = Number(el.value);
      formatFn(v);
      sendConfigThrottled(buildPayloadFn(v));
    });
  }

  bindSlider(
    dom.sliderHz,
    "hz",
    (v) => {
      dom.valHz.textContent = `${Math.round(v)} Hz`;
    },
    (v) => ({ patch_hz: v })
  );

  bindSlider(
    dom.sliderSpeed,
    "speed",
    (v) => {
      dom.valSpeed.textContent = `${v.toFixed(1)}x`;
    },
    (v) => ({ sim_speed: v })
  );

  bindSlider(
    dom.sliderNoise,
    "noise",
    (v) => {
      dom.valNoise.textContent = `${Math.round(v)}%`;
    },
    (v) => ({ noise_scale: v / 100.0 })
  );

  // Adaptive Kalman + SavGol toggle
  dom.toggleFilter.addEventListener("change", () => {
    const enabled = dom.toggleFilter.checked;
    dom.valFilter.textContent = enabled ? "ON" : "OFF";
    dom.valFilter.className = `mono-val filter-state ${enabled ? "on" : "off"}`;
    postJson("/api/config", { filter_enabled: enabled });
  });

  // PDE Field Layer segmented buttons
  dom.overlayButtons.forEach((btn) => {
    btn.addEventListener("click", () => {
      const mode = btn.dataset.overlay;
      state.overlayMode = mode;
      state.webglDirty = true;
      updateColorbar(mode);
      dom.overlayButtons.forEach((b) =>
        b.classList.toggle("active", b.dataset.overlay === mode)
      );
      postJson("/api/config", { overlay_mode: mode });
    });
  });

  // Panel C Counterfactual Overlay toggle
  if (dom.btnToggleCfOverlay) {
    dom.btnToggleCfOverlay.addEventListener("click", () => {
      state.showCounterfactuals = !state.showCounterfactuals;
      dom.btnToggleCfOverlay.classList.toggle("active", state.showCounterfactuals);
      dom.btnToggleCfOverlay.textContent = state.showCounterfactuals
        ? "COUNTERFACTUALS ON"
        : "COUNTERFACTUALS OFF";
      state.chartsDirty = true;
    });
  }

  // Panel D Tab Switching
  dom.deckTabs.forEach((tab) => {
    tab.addEventListener("click", () => {
      const target = tab.dataset.tab;
      dom.deckTabs.forEach((t) => t.classList.toggle("active", t === tab));
      Object.entries(dom.deckPanes).forEach(([k, pane]) => {
        if (pane) pane.classList.toggle("active", k === target);
      });
    });
  });

  // Adaptive Optimizer sliders & closed-loop buttons
  function sendCounterfactualUpdate(extra = {}) {
    postJson("/api/counterfactual", {
      pause_threshold: Number(dom.sliderCfPause.value) / 100.0,
      resume_threshold: Number(dom.sliderCfResume.value) / 100.0,
      dose_intensity: Number(dom.sliderCfDose.value) / 100.0,
      ...extra,
    });
  }
  if (dom.sliderCfPause) {
    [
      [dom.sliderCfPause, "cfPause", dom.valCfPause],
      [dom.sliderCfResume, "cfResume", dom.valCfResume],
      [dom.sliderCfDose, "cfDose", dom.valCfDose],
    ].forEach(([el, key, readout]) => {
      el.addEventListener("pointerdown", () => { state.userDraggingSlider[key] = true; });
      el.addEventListener("pointerup", () => { state.userDraggingSlider[key] = false; });
      el.addEventListener("input", () => { readout.textContent = `${el.value}%`; });
      el.addEventListener("change", () => {
        state.userDraggingSlider[key] = false;
        readout.textContent = `${el.value}%`;
        sendCounterfactualUpdate();
      });
    });
    dom.btnApplyOptimal.addEventListener("click", () => sendCounterfactualUpdate({ apply_mode: "optimal" }));
    dom.btnApplyCombo.addEventListener("click", () => sendCounterfactualUpdate({ apply_mode: "combo" }));
    dom.btnStopAdaptive.addEventListener("click", () => sendCounterfactualUpdate({ apply_mode: "off" }));
  }

  // Hardware BLE/Serial simulator & ingestion controls
  if (dom.toggleHwSim) {
    dom.toggleHwSim.addEventListener("change", () => {
      postJson("/api/hardware/simulator", { enabled: dom.toggleHwSim.checked });
    });
    dom.toggleHwNlms.addEventListener("change", () => {
      postJson("/api/hardware/simulator", { motion_canceller_enabled: dom.toggleHwNlms.checked });
    });
    dom.btnHwBurst.addEventListener("click", () => {
      postJson("/api/hardware/simulator", { motion_burst: !state.hwBurst });
    });
    dom.btnHwPeel.addEventListener("click", () => {
      postJson("/api/hardware/simulator", { peel_off_fault: !state.hwPeel });
    });
    dom.btnHwInject.addEventListener("click", () => {
      postJson("/api/hardware/simulator", { inject_test_packet: true });
    });
  }

  // Redraw everything cleanly on resize
  window.addEventListener("resize", () => {
    state.webglDirty = true;
    state.chartsDirty = true;
  });

  // --------------------------------------------------------------------------
  // Decoupled 60 FPS Animation & Rendering Loop
  // --------------------------------------------------------------------------
  function renderLoop(tsMs) {
    state.animTimeSec = tsMs * 0.001;

    // Smoothly animate epidermal patch ultrasonic scan sweep on HUD
    drawMicroenvHud(state.animTimeSec);

    if (state.webglDirty) {
      webglRenderer.render(state.overlayMode);
      state.webglDirty = false;
    }

    if (state.chartsDirty && state.latestJson) {
      const { patch, history, prediction, metrics, counterfactual } = state.latestJson;
      drawPatchProfileChart(patch);
      drawPhaseAngleStrip(history, patch);
      drawForecastChart(history, prediction, metrics, counterfactual);
      state.chartsDirty = false;
    }

    window.requestAnimationFrame(renderLoop);
  }

  // Boot
  updateColorbar(state.overlayMode);
  connectWebSocket();
  window.requestAnimationFrame(renderLoop);
})();
