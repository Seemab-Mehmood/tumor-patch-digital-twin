/* ============================================================================
   NITOR & NITOR-S Interactive Launch Portal Logic
   ============================================================================ */

(() => {
  "use strict";

  const FX_PKR_PER_USD = 280;
  let currentCurrency = "PKR";

  // --------------------------------------------------------------------------
  // 1. Interactive Hero Patch Scanner Canvas
  // --------------------------------------------------------------------------
  const canvas = document.getElementById("hero-patch-canvas");
  const ctx = canvas ? canvas.getContext("2d") : null;
  let scanNormX = 0.52;
  let animPhase = 0;

  const simDe = document.getElementById("sim-de");
  const simPhi = document.getElementById("sim-phi");
  const simSto2 = document.getElementById("sim-sto2");
  const simAlert = document.getElementById("sim-alert");

  function updateScannerReadouts(nx) {
    const dist = Math.abs(nx - 0.52);
    const core = Math.exp(-(dist * dist) / 0.022);
    const rim = Math.exp(-Math.pow(dist - 0.14, 2) / 0.008);
    const de = 1.8 + 18.4 * core + 5.2 * rim;
    const phi = 7.4 - 2.3 * core + 0.9 * rim;
    const sto2 = 91.0 - 36.0 * core - 12.0 * rim;

    if (simDe) simDe.textContent = `+${de.toFixed(1)} kPa`;
    if (simPhi) simPhi.textContent = `${phi.toFixed(2)}\u00b0`;
    if (simSto2) simSto2.textContent = `${sto2.toFixed(1)}%`;
    if (simAlert) {
      if (core > 0.55) {
        simAlert.textContent = "STIFF CORE";
        simAlert.style.color = "#ff3366";
      } else if (rim > 0.45) {
        simAlert.textContent = "RIM HYPOXIA";
        simAlert.style.color = "#f59e0b";
      } else {
        simAlert.textContent = "HEALTHY MARGIN";
        simAlert.style.color = "#10b981";
      }
    }
  }

  function drawHeroScanner() {
    if (!canvas || !ctx) return;
    animPhase += 0.045;
    const W = canvas.width;
    const H = canvas.height;
    ctx.clearRect(0, 0, W, H);

    // Deep tissue gradient
    const bg = ctx.createLinearGradient(0, 0, 0, H);
    bg.addColorStop(0, "#071022");
    bg.addColorStop(0.18, "#060c1a");
    bg.addColorStop(1, "#04070e");
    ctx.fillStyle = bg;
    ctx.fillRect(0, 0, W, H);

    // Subtle millimeter grid
    ctx.strokeStyle = "rgba(41, 64, 105, 0.28)";
    ctx.lineWidth = 1;
    for (let x = 0; x <= W; x += 40) {
      ctx.beginPath(); ctx.moveTo(x, 38); ctx.lineTo(x, H); ctx.stroke();
    }
    for (let y = 38; y <= H; y += 38) {
      ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(W, y); ctx.stroke();
    }

    // Simulated lesion cross-section (stromal + proliferative rim + hypoxic ring + necrotic core)
    const cx = W * 0.52;
    const cy = H * 0.58;
    const rings = [
      { r: 86, col: "rgba(139, 92, 246, 0.16)" },
      { r: 68, col: "rgba(255, 51, 102, 0.34)" },
      { r: 44, col: "rgba(245, 158, 11, 0.42)" },
      { r: 24, col: "rgba(100, 116, 139, 0.62)" },
    ];
    rings.forEach((rg) => {
      const grad = ctx.createRadialGradient(cx, cy, rg.r * 0.15, cx, cy, rg.r);
      grad.addColorStop(0, rg.col);
      grad.addColorStop(1, "rgba(0,0,0,0)");
      ctx.fillStyle = grad;
      ctx.beginPath();
      ctx.arc(cx, cy, rg.r, 0, Math.PI * 2);
      ctx.fill();
    });

    // Live cellular agent dots
    for (let i = 0; i < 240; i++) {
      const a = (i * 2.39996) + animPhase * 0.08;
      const rad = 10 + ((i * 37) % 72);
      const px = cx + Math.cos(a) * rad;
      const py = cy + Math.sin(a) * rad * 0.88;
      ctx.fillStyle = rad < 25 ? "#64748b" : rad < 44 ? "#f59e0b" : rad < 64 ? "#ff3366" : "#00e5ff";
      ctx.fillRect(px, py, 2, 2);
    }

    // Active ultrasound + EIS beam cone from skin-mounted Nitor patch
    const beamX = scanNormX * W;
    const beamGrad = ctx.createLinearGradient(0, 34, 0, H);
    beamGrad.addColorStop(0, "rgba(0, 229, 255, 0.34)");
    beamGrad.addColorStop(0.65, "rgba(16, 185, 129, 0.14)");
    beamGrad.addColorStop(1, "rgba(0, 229, 255, 0.0)");
    ctx.fillStyle = beamGrad;
    ctx.beginPath();
    ctx.moveTo(beamX - 18, 34);
    ctx.lineTo(beamX + 18, 34);
    ctx.lineTo(beamX + 58, H);
    ctx.lineTo(beamX - 58, H);
    ctx.closePath();
    ctx.fill();

    // Animated wavefront arcs inside beam
    ctx.strokeStyle = "rgba(0, 229, 255, 0.55)";
    ctx.lineWidth = 1.4;
    for (let k = 0; k < 4; k++) {
      const depth = 46 + (((animPhase * 42) + k * 64) % (H - 54));
      const spread = 16 + (depth / H) * 34;
      ctx.beginPath();
      ctx.arc(beamX, depth - 16, spread, 0.25 * Math.PI, 0.75 * Math.PI);
      ctx.stroke();
    }

    // Flexible epidermal Nitor patch bar along top (skin surface y = 0..34)
    ctx.fillStyle = "#0e1a33";
    ctx.fillRect(0, 0, W, 34);
    ctx.strokeStyle = "rgba(0, 229, 255, 0.55)";
    ctx.beginPath(); ctx.moveTo(0, 34); ctx.lineTo(W, 34); ctx.stroke();

    // 32 gold-cyan micro-transducer pads
    for (let i = 0; i < 32; i++) {
      const tx = 10 + i * ((W - 20) / 31);
      const dist = Math.abs(tx - beamX);
      const hot = Math.max(0, 1 - dist / 45);
      ctx.fillStyle = hot > 0.2 ? `rgba(0, 229, 255, ${0.4 + 0.6 * hot})` : "rgba(245, 196, 81, 0.48)";
      ctx.fillRect(tx - 4, 24, 8, 6);
    }

    ctx.fillStyle = "#8ea5ca";
    ctx.font = "700 10px Consolas, monospace";
    ctx.fillText("NITOR EPIDERMAL PATCH  •  64-CH ULTRASOUND + AD5940 EIS + OPTICAL StO2", 12, 16);

    requestAnimationFrame(drawHeroScanner);
  }

  if (canvas) {
    const onMove = (clientX) => {
      const rect = canvas.getBoundingClientRect();
      scanNormX = Math.max(0.08, Math.min(0.92, (clientX - rect.left) / rect.width));
      updateScannerReadouts(scanNormX);
    };
    canvas.addEventListener("pointermove", (e) => onMove(e.clientX));
    canvas.addEventListener("pointerdown", (e) => onMove(e.clientX));
    updateScannerReadouts(scanNormX);
    requestAnimationFrame(drawHeroScanner);
  }

  // --------------------------------------------------------------------------
  // 2. PKR / USD Currency Toggle & Interactive Ward ROI Calculator
  // --------------------------------------------------------------------------
  const fmtMoney = (pkrAmount) => {
    if (currentCurrency === "USD") {
      const usd = Math.round(pkrAmount / FX_PKR_PER_USD);
      return `$${usd.toLocaleString("en-US")}`;
    }
    return `PKR ${Math.round(pkrAmount).toLocaleString("en-US")}`;
  };

  function updateCalculator() {
    const sector = document.getElementById("calc-sector").value;
    const units = Number(document.getElementById("calc-units").value);
    const patients = Number(document.getElementById("calc-patients").value);
    document.getElementById("calc-units-val").textContent = `${units} unit${units > 1 ? "s" : ""}`;
    document.getElementById("calc-patients-val").textContent = `${patients} patients/mo`;

    const retailPerUnit = 245000;
    let unitPrebook = sector === "public" ? 129000 : 185000;
    if (units >= 25) unitPrebook = sector === "public" ? 114000 : 138000;
    else if (units >= 5) unitPrebook = sector === "public" ? 129000 : 159000;

    const total = units * unitPrebook;
    const retailTotal = units * retailPerUnit;
    const savings = Math.max(0, retailTotal - total);
    const deposit = Math.round(total * 0.12);
    // Conservative estimate: avoiding 1 interim MRI/CT per 3 patients/mo (~PKR 40,500 net savings after cartridge)
    const annualRoi = patients * 12 * 0.35 * (42000 - 1950);

    document.getElementById("out-total").textContent = fmtMoney(total);
    document.getElementById("out-deposit").textContent = fmtMoney(deposit);
    document.getElementById("out-savings").textContent = fmtMoney(savings);
    document.getElementById("out-roi").textContent = fmtMoney(annualRoi);
  }

  document.querySelectorAll(".cur-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      currentCurrency = btn.dataset.currency;
      document.querySelectorAll(".cur-btn").forEach((b) => b.classList.toggle("active", b === btn));
      document.querySelectorAll("[data-pkr]").forEach((el) => {
        el.textContent = currentCurrency === "USD" ? el.dataset.usd : el.dataset.pkr;
      });
      updateCalculator();
    });
  });

  ["calc-sector", "calc-units", "calc-patients"].forEach((id) => {
    const el = document.getElementById(id);
    if (el) el.addEventListener("input", updateCalculator);
    if (el) el.addEventListener("change", updateCalculator);
  });
  updateCalculator();

  // --------------------------------------------------------------------------
  // 3. Tabbed Registration Portal (Pre-Book Nitor & Nitor-S Ward Testing)
  // --------------------------------------------------------------------------
  function switchRegTab(tabName) {
    document.querySelectorAll(".reg-tab").forEach((t) => t.classList.toggle("active", t.dataset.regTab === tabName));
    document.querySelectorAll(".reg-pane").forEach((p) => p.classList.toggle("active", p.id === `pane-${tabName}`));
  }

  document.querySelectorAll(".reg-tab").forEach((tab) => {
    tab.addEventListener("click", () => switchRegTab(tab.dataset.regTab));
  });

  document.querySelectorAll("[data-jump-tab]").forEach((link) => {
    link.addEventListener("click", () => switchRegTab(link.dataset.jumpTab));
  });

  document.querySelectorAll(".select-tier-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      switchRegTab("prebook");
      document.getElementById("pb-tier").value = btn.dataset.tier;
      document.getElementById("pb-units").value = btn.dataset.units;
      document.getElementById("register").scrollIntoView({ behavior: "smooth" });
    });
  });

  const STORAGE_KEY = "nitor_launch_submissions_v1";
  const loadLeads = () => {
    try {
      return JSON.parse(localStorage.getItem(STORAGE_KEY) || "[]");
    } catch (_) {
      return [];
    }
  };
  const saveLead = (record) => {
    const list = loadLeads();
    list.push(record);
    localStorage.setItem(STORAGE_KEY, JSON.stringify(list));
    updateLeadCounter();
  };

  function updateLeadCounter() {
    const list = loadLeads();
    const pb = list.filter((x) => x.kind === "PREBOOK_NITOR").length;
    const ns = list.filter((x) => x.kind === "NITORS_WARD_PILOT").length;
    const el = document.getElementById("lead-counter");
    if (el) {
      el.textContent = `Recorded Submissions: ${pb} Nitor Pre-Booking${pb !== 1 ? "s" : ""} • ${ns} Nitor-S Hospital Ward${ns !== 1 ? "s" : ""}`;
    }
  }
  updateLeadCounter();

  async function tryPostBackend(url, payload) {
    try {
      const res = await fetch(url, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      if (res.ok) return await res.json();
    } catch (_) {
      // Static hosting fallback (GitHub Pages / local file)
    }
    return null;
  }

  document.getElementById("form-prebook").addEventListener("submit", async (e) => {
    e.preventDefault();
    const fd = new FormData(e.target);
    const payload = Object.fromEntries(fd.entries());
    payload.units = Number(payload.units || 1);

    const apiResp = await tryPostBackend("/api/prebook", payload);
    const refId = (apiResp && apiResp.reference_id) || `NTR-2026-${Math.floor(1000 + Math.random() * 9000)}`;
    saveLead({ kind: "PREBOOK_NITOR", reference_id: refId, timestamp: new Date().toISOString(), ...payload });

    const box = document.getElementById("prebook-receipt");
    box.classList.remove("hidden");
    box.innerHTML = `
      <h4>Nitor Pre-Booking Rate Locked!</h4>
      <div class="receipt-code">${refId}</div>
      <p>Thank you, <strong>${payload.name}</strong> (${payload.organization}, ${payload.city}). Your pre-booking reservation for <strong>${payload.units} &times; ${payload.tier}</strong> is recorded ahead of the <strong>April 15, 2026</strong> national launch, including priority upgrade credit toward <strong>Nitor-S</strong>.</p>
    `;
    e.target.reset();
  });

  document.getElementById("form-nitors").addEventListener("submit", async (e) => {
    e.preventDefault();
    const fd = new FormData(e.target);
    const payload = Object.fromEntries(fd.entries());
    payload.ward_beds = Number(payload.ward_beds || 20);

    const apiResp = await tryPostBackend("/api/register-nitors", payload);
    const refId = (apiResp && apiResp.reference_id) || `NTRS-PK-${Math.floor(1000 + Math.random() * 9000)}`;
    saveLead({ kind: "NITORS_WARD_PILOT", reference_id: refId, timestamp: new Date().toISOString(), ...payload });

    const box = document.getElementById("nitors-receipt");
    box.classList.remove("hidden");
    box.innerHTML = `
      <h4>Nitor-S Clinical Testing Ward Registration Confirmed!</h4>
      <div class="receipt-code">${refId}</div>
      <p>Registered <strong>${payload.hospital_name} — ${payload.ward_name}</strong> (${payload.city}, ${payload.ward_beds} beds, Focus: ${payload.tumor_focus}). Our clinical onboarding team will dispatch the <strong>Nitor-S IRB Protocol &amp; Biomedical Evaluation Dossier</strong> to <strong>${payload.email}</strong>.</p>
    `;
    e.target.reset();
  });

  document.getElementById("btn-export-leads").addEventListener("click", () => {
    const list = loadLeads();
    if (!list.length) {
      alert("Submit a Pre-Booking or Nitor-S Hospital Ward registration first to export CSV.");
      return;
    }
    const cols = Array.from(new Set(list.flatMap((o) => Object.keys(o))));
    const csv = [
      cols.join(","),
      ...list.map((row) => cols.map((c) => `"${String(row[c] ?? "").replace(/"/g, '""')}"`).join(",")),
    ].join("\n");
    const blob = new Blob([csv], { type: "text/csv;charset=utf-8;" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = "nitor_prebookings_and_ward_pilots.csv";
    a.click();
  });

  // --------------------------------------------------------------------------
  // 4. Interactive Social Media Copy Studio
  // --------------------------------------------------------------------------
  const SOCIAL_COPIES = {
    linkedin: `🚀 Resistance starts on Day 7. So why do oncology wards still have to wait 12 weeks for a follow-up scan?

On April 15, 2026, we are launching NITOR — a wearable epidermal tumor patch scanner paired with a live 25,000+ cell Predictive Digital Twin, built to be deployed across oncology wards in Pakistan.

How Nitor works continuously from the skin surface:
🔹 64-Channel Ultrasound Elastography — tracks mechanical ECM stiffness shifts (ΔE in kPa) & volumetric velocity (dV/dt)
🔹 AD5940 Multi-Frequency Bio-Impedance (5–250 kHz) — separates viable proliferative rim from therapy-induced necrosis via phase angle (Δφ)
🔹 Optical NIRS StO₂ + 3-Axis IMU Motion Cancellation — monitors real-time tumor hypoxia & angiogenesis
🔹 Adaptive Therapy Counterfactual Optimizer — helps oncologists test Continuous MTD vs Adaptive Intermittent protocols in real time

✅ Pre-Booking for NITOR is NOW OPEN (up to 30% early-bird lock + special subsidized pricing for Public, PAEC & Charity Oncology Wards).
🏥 Hospital & Oncology Ward Representatives across Pakistan: Applications are NOW OPEN to register your ward as a Founding Clinical Testing Site for NITOR-S (zero pilot hardware cost + IRB protocol kit).

🔬 Try our live interactive Digital Twin today:
https://tumor-patch-digital-twin.streamlit.app/

👇 Drop "NITOR-S" in the comments or register your oncology ward via the launch portal!

#OncologyPakistan #MedTechPakistan #DigitalTwin #WearableHealth #CancerCare #Nitor #NitorS #AdaptiveTherapy #PrecisionOncology`,

    instagram: `📍 SLIDE 1 (Hero Visual):
"What if an oncology ward could watch a tumor respond to chemotherapy LIVE — instead of waiting 12 weeks?"
Meet NITOR. Launching April 15, 2026 across Pakistan. 🇵🇰🧬

📍 SLIDE 2 (The Problem):
Between Day 1 and Week 12 MRI, resistant tumor clones can silently emerge. That 84-day blind window costs precious time and toxicity.

📍 SLIDE 3 (The Patch):
Nitor is a flexible epidermal sensor patch combining:
• Ultrasound Elastography (ΔE stiffness)
• AD5940 Bio-Impedance (Δφ phase angle)
• Optical Oxygenation (StO₂)
• 3-Axis IMU Motion Cancellation

📍 SLIDE 4 (The Digital Twin):
Every patch streams into a live 25,000+ cell Biophysical Digital Twin that predicts 14-day progression and compares Continuous vs Adaptive Therapy live.

📍 SLIDE 5 (CTA + Interactive Poll):
🔓 Nitor Pre-Booking is OPEN (Save up to 30% before April 15, 2026!)
🏥 Oncology Ward Representatives: Register your hospital for NITOR-S Clinical Pilot Testing!

💬 INTERACTIVE STORY STICKERS TO ADD:
• Countdown Sticker: "NITOR LAUNCH — APRIL 15, 2026"
• Poll Sticker: "Biggest challenge in Pakistan oncology wards? [Late resistance detection] / [Scan cost & waitlists]"
• Link Sticker: "Try the Live Digital Twin + Pre-Book Nitor"`,

    twitter: `🧵 1/6 Cancer treatment resistance can begin in week 1. Yet standard oncology follow-up still waits 8–12 weeks for a repeat MRI/CT.

On April 15, 2026, we're launching NITOR — a wearable tumor patch scanner + live Predictive Digital Twin built for every oncology ward in Pakistan. 👇

2/6 What sits inside the NITOR epidermal patch?
• 64-ch Ultrasound Elastography (ΔE stiffness in kPa)
• AD5940 5–250 kHz Bio-Impedance (Δφ necrosis vs viable rim)
• 660/850 nm Optical StO₂ (hypoxia/angiogenesis)
• 3-Axis IMU NLMS motion cancellation

3/6 Where the magic happens: NITOR streams into a 25,000+ cell Biophysical Digital Twin (<10 ms/step) that infers patient-specific tumor proliferation (ρ) and invasion (D), forecasts 14 days ahead, and fires automated Resistance Divergence Alerts.

4/6 Oncologists can also simulate Adaptive Therapy vs Continuous MTD right inside the twin — testing intermittent dosing schedules to suppress resistant subclones.

Try the live twin right now:
https://tumor-patch-digital-twin.streamlit.app/

5/6 Pre-Booking for NITOR is NOW OPEN ahead of our April 15, 2026 launch — with subsidized pricing for Public, PAEC & Charity oncology wards across Pakistan.

6/6 🏥 Calling HODs, Medical Oncologists & Medical Superintendents in Lahore, Karachi, Islamabad, Peshawar, Multan & Quetta:
Register your oncology ward today for early NITOR-S clinical pilot testing!

RT to reach an oncologist or biomedical engineer in Pakistan. 🇵🇰🔬 #MedTech #Oncology #Nitor`,

    whatsapp: `Assalam-o-Alaikum Colleagues & Oncology Department Leads 🩺🇵🇰

*NITOR — Wearable Tumor Patch Scanner & Predictive Digital Twin*
📅 *National Launch:* April 15, 2026

We are opening TWO opportunities for Pakistani Hospitals, Oncologists & Clinical Researchers ahead of launch:

1️⃣ *Pre-Book NITOR (Early-Bird Lock — Up to 30–43% Off):*
• Starter Unit (Nitor-1): PKR 185,000 (Refundable token: PKR 25,000)
• Ward 5-Unit Pack: PKR 795,000 (Priority Nitor-S upgrade credit)
• Public / PAEC / Charity Oncology Ward 10-Pack: PKR 1,290,000 (PKR 129k/unit)

2️⃣ *Register Your Hospital Ward for NITOR-S Clinical Testing (Zero Pilot Hardware Fee):*
We are inviting Oncology Ward Representatives across Lahore, Karachi, Islamabad/Rawalpindi, Peshawar, Multan, Faisalabad & Quetta to apply as founding Nitor-S testing sites (breast, head & neck, sarcoma & superficial oncology cohorts).

🔬 *Live Interactive Digital Twin Demo:*
https://tumor-patch-digital-twin.streamlit.app/

Reply with your *Hospital Name + Ward + City* or register directly on our Launch Portal to receive the Nitor-S IRB & Technical Dossier!`,

    email: `Subject: Invitation: Founding Clinical Testing Partner for NITOR-S & Early Pre-Booking of NITOR (Launching April 15, 2026)

Dear Prof. / Dr. [Head of Oncology / Medical Superintendent],

We are writing to invite [Hospital Name — Oncology Department] to join our national rollout of NITOR and NITOR-S — a wearable multi-modal tumor patch scanner coupled with a real-time Biophysical Predictive Digital Twin, officially launching on April 15, 2026 across oncology wards in Pakistan.

Clinical Problem Addressed:
During neoadjuvant chemotherapy, targeted therapy, or immunotherapy for superficial and subcutaneous lesions (breast, head & neck, thyroid/cervical lymph nodes, soft-tissue sarcomas), clinicians typically wait 8–12 weeks between anatomical imaging scans. NITOR bridges this blind window by continuously tracking tissue stiffness shift (ΔE in kPa), bio-impedance phase angle (Δφ), tissue oxygenation (StO₂), and volumetric expansion velocity (dV/dt) from a conformable epidermal patch.

Two Pathways for [Hospital Name]:
1. NITOR-S Hospital Ward Clinical Testing (No Hardware Cost): Selected partner wards receive pilot Nitor-S evaluation units, on-site biomedical physics & nursing onboarding, institutional IRB/ERC protocol templates, and multi-center publication co-authorship.
2. NITOR Early Pre-Booking (April 15, 2026 Release): Subsidized public/charity oncology ward pricing starting at PKR 129,000 per unit (10-unit Nitor-Hope ward pack) with 100% refundable reservation tokens.

You can explore the live interactive 25,000+ cell Predictive Digital Twin and Adaptive Therapy Optimizer immediately here:
https://tumor-patch-digital-twin.streamlit.app/

We would welcome a 15-minute demonstration with your oncology faculty and biomedical engineering team this week.

Warm regards,
[Your Name / Title]
NITOR & NITOR-S Launch Team — Pakistan Oncology Rollout`,
  };

  let activeCopyTab = "linkedin";
  const copyDisplay = document.getElementById("social-copy-display");
  const renderCopy = () => {
    if (copyDisplay) copyDisplay.textContent = SOCIAL_COPIES[activeCopyTab] || "";
  };

  document.querySelectorAll(".copy-tab").forEach((tab) => {
    tab.addEventListener("click", () => {
      activeCopyTab = tab.dataset.copyTab;
      document.querySelectorAll(".copy-tab").forEach((t) => t.classList.toggle("active", t === tab));
      renderCopy();
    });
  });
  renderCopy();

  document.getElementById("btn-copy-caption").addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText(SOCIAL_COPIES[activeCopyTab] || "");
      const toast = document.getElementById("copy-toast");
      toast.classList.remove("hidden");
      setTimeout(() => toast.classList.add("hidden"), 2000);
    } catch (_) {
      alert("Select and copy the caption text directly.");
    }
  });
})();
