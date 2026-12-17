# CVI Lab · Carbon Felt Multiphysics Densification Workbench

**English** | [简体中文](README.zh-CN.md)

**CVI Lab** is an interactive 3D multiphysics simulation and verification workbench for **Chemical Vapor Infiltration (CVI)** of carbon felt and C/C composite preforms. It helps process engineers and materials researchers model how hydrocarbon precursor gases ($\text{CH}_4$ or $\text{C}_3\text{H}_8$) flow through a furnace, heat up, crack in the gas phase, diffuse into porous carbon preforms, and deposit pyrolytic carbon—so you can balance **uniform core densification** against **surface pore crusting** and **gas-phase soot loss** before running expensive furnace cycles.

> **Scope & Honesty Notice**: CVI Lab is an **engineering multiphysics research workbench**, not a furnace-certified production digital twin. Every simulation reports conservation, convergence, and operating-window diagnostics, and every literature benchmark separates fixed baselines, opt-in trials, and read-only blind tests.

[Live Demo](https://carbon-felt-cvi-lab.vercel.app/) · [Quick Start](#quick-start) · [Choosing a Physics Model](#choosing-the-right-physics-model) · [Accuracy & Limits](#quantitative-credibility--honest-limits) · [API Overview](#api-overview) · [Research Docs](#research-documentation)

---

## What CVI Lab Does

### 1. Furnace & Preform Setup
- **7 Built-In Industrial & Lab Layouts**: Single slab, stacked slabs, central gas channel, concentric rings, 3D cross-flow rack, staggered rack, and vertical thin-walled tube—plus **STL / STEP CAD** preform import.
- **3 Heating Regimes**: Resistance hot-wall heaters (single-zone or 3-zone), RF induction coil heating (with eddy-current skin effect), and inside-out direct **E-CVI** Joule heating.
- **Multi-Segment Process Schedules**: Stage temperature ramps, pressure/gas switches, pulse **P-CVI**, inter-cycle preform flipping, and surface de-crusting.

### 2. Coupled 2D Axisymmetric & Full 3D FVM Solver (`backend/cvi_sim`)
- **Flow**: Variable-property staggered-grid (MAC FVM) Navier–Stokes–Brinkman + Boussinesq natural convection with evolving porous permeability.
- **Thermal & Radiation**: Fully implicit coupled energy + P1 radiative transfer (plus optional 3D diffuse-gray surface-to-surface radiation and Danckwerts inlet thermal boundaries).
- **Electromagnetics**: Complex magnetic vector potential Helmholtz solver for RF induction and DC electric potential solver for E-CVI Joule heating.
- **Kinetics, Soot & Evolving Microstructure**: Multi-species gas cracking & deposition for **methane** and **propane**, optional heavy-PAH ($\text{C}_{16}\text{H}_{10}$) & carbon-conserving soot aerosol transport, hot graphite wall reactions, and single-scale random felt or **dual-scale woven/needled tow** pore evolution—all with zero runtime Cantera dependency (plus optional inline Cantera YAML import and **OpenFOAM + Cantera** case export).

### 3. Interactive 3D Visualization & Process Engineering (`src/`)
- **8 Physical Field Views in Three.js**: Bulk density, open porosity, temperature, gauge pressure, gas species / Thiele modulus $\Phi$, electromagnetic field, superficial flow velocity, and volumetric deposition rate.
- **Live 3D Inspection**: Free `XY` / `ZY` / `XZ` slicing, cutaway view, flow plume particles, custom thermocouple probes, and real-time 3D hover readout.
- **Design Exploration & Factory Tools**: Streaming parameter sweeps, surrogate-assisted multi-objective Pareto optimization, one-way cooling residual stress & warpage analysis, factory PLC CSV replay, ParaView `.vtu` export, and bilingual (`EN / 中文`) printable HTML & editable Word (`.docx`) reports.

### 4. Verification, Calibration & Blind Testing
- **Built-In Numerical Audits**: 4-channel carbon conservation (gas outlet + felt deposition + wall deposition + soot aerosol), flow mass balance, solid-mass inventory defect, STP inlet boundary audit, mesh/time-step studies, and Latin hypercube uncertainty bands.
- **Furnace Calibration & Holdout Guardrails**: Single-parameter (`kineticScale`) or regularized multi-parameter calibration with furnace-grouped train/blind holdout splits, 95% confidence intervals, and an anti-leakage intake audit CLI (`python -m backend.cvi_sim.intake_audit`).
- **Interactive Literature & Blind Validation**: Built-in `CVI-7/1` fixed baseline, `Li 2008` cross-condition transfer, and a read-only **6-dataset / 45-case / 125-spatial-reading** international-journal blind runner directly in **Results → Studies**.

```mermaid
flowchart LR
    A["1. Setup<br/>Layouts / CAD · Heating<br/>Gas & Schedule"] --> B["2. Coupled FVM Solver<br/>Flow · Thermal/Rad · EM<br/>Species/PAH · Pore Evolution"]
    B --> C["3. 3D Workbench<br/>8 Fields · Slices · Probes<br/>EN/ZH Reports · VTU"]
    B --> D["4. Engineering Loops<br/>Sweeps · Pareto · Stress<br/>Calibration · Blind GT · OpenFOAM"]
```

---

## Quick Start

Requires **Node.js 22+** (22.6+ for built-in TypeScript test runner) and **Python 3.12**.

### Local Single-Origin App (Recommended)

```bash
# 1. Build frontend bundle
npm ci
npm run build

# 2. Start Python FVM backend (serves both API and built UI)
python -m venv .venv
source .venv/bin/activate  # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r backend/requirements.txt
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m uvicorn backend.app:app --host 127.0.0.1 --port 8000
```

Open `http://localhost:8000/` (append `?lang=en` or `?lang=zh-CN` to force UI language; switch anytime via the top-bar `EN / 中文` button). For frontend hot-reload, run `npm run dev` in a second terminal (`vite.config.ts` proxies `/api` to `:8000`).

### Docker Compose

```bash
docker compose up --build -d
```

Exposes port `8000` with a `/api/health` check. Default local mode allows anonymous compute; restrict network access and enable authentication before any public deployment.

### Zero-Backend Offline Single-File HTML

```bash
npm run build:offline
```

Bundles the 3D UI, bilingual dictionaries, and a lightweight WebWorker kernel into `dist-offline/index.html`—open directly in any modern browser with no server.

### Execution Modes at a Glance

| Mode | Best For | Limitations |
|---|---|---|
| **Online Python FVM (default)** | Full 2D/3D coupled solves, schedules, sweeps, Pareto, calibration, blind validation, VTU export | Always check carbon balance, mesh/time sensitivity, and operating-window warnings |
| **Offline Single-File** | Portable demos, furnace loading layouts, and qualitative 3D trend exploration | Simplified WebWorker kernel; cannot run acceptance, advanced M3–M7 physics, blind validation, or calibration |
| **OpenFOAM + Cantera Export** | Exporting runnable OpenFOAM v2406 + Cantera case tarballs for external HPC/Docker runs | Requires external Linux/Docker/K8s solver runtime; FVM credibility tables below do not apply |

---

## Choosing the Right Physics Model

CVI Lab keeps the historical `legacy` model as default for bit-exact regression stability, while offering opt-in first-principles models tailored to specific materials and regimes under **Solver**:

| Scenario / Preform | Recommended Options | Valid Window & Notes |
|---|---|---|
| **Fixed Baseline / Quick Trend** | Default (`legacy`, `fixed` species) | Matches the frozen `CVI-7/1` baseline bit-for-bit |
| **Random Carbon Felt · Methane ICVI** | `speciesConvergenceMode="adaptive"` (`ω=0.7`), `microstructureModel="ts-bosanquet"` (or `rikvold-stell-ts`), `kineticsModel="m3-lh-pathway"` | Standard `800–1300 °C`, `1–100 kPa`; optional `textureDensityModel="zhang2002-h2-ch4"` in `~1050–1120 °C, 15–35 kPa` |
| **High-T / Low-P Methane · Soot & Hot Walls** | `kineticsModel="m7-high-t-pah-soot"` (6-species $\text{C}_{16}\text{H}_{10}$ + pure PAH-dimerization soot) + `wallReactionMode="graphite-wall"` | Unlocks `800–1450 °C` and `0.25–100 kPa`; also available as 5-species `m6-high-t-soot` |
| **Propane ($\text{C}_3\text{H}_8$) CVI** | `kineticsModel="m6-propane-pathway"` (exact C & H conservation, active $\text{C}_2\text{H}_2$) | Built-in propane only (`800–1300 °C`); pairs cleanly with `m7-dual-scale-tow` |
| **2.5D/3D Woven or Needled Tow Preforms & Cloth Laminates** | `microstructureModel="m7-dual-scale-tow"` (X-ray CMT-anchored intra-tow + inter-tow macropores) | Captures `12–24 µm` inter-tow coatings & tow choking; for random unbundled felts, keep `ts-bosanquet` |
| **Multi-Piece 3D Furnaces & Long Cycles** | `thermalBoundaryMode="danckwerts-pid"`, `substepConservationMode="reconcile-outlet"` (or `"pfr-damped"`) | Removes 3D inlet radiation sink & sub-step carbon drift; optional experimental `molarExpansionFlow` (~3.5× slower) |

---

## Quantitative Credibility & Honest Limits

All advanced physics modules are strictly opt-in, derived from primary peer-reviewed mechanisms and synchrotron X-ray CMT data with **zero fitting to any blind dataset**.

| Verification Tier | Scope & Protocol | Key Quantitative Summary | Honest Limitations |
|---|---|---|---|
| **Fixed Baseline (`CVI-7/1`)** | 7 single-preform cases (`Benzinger 1999`, `Tang 2018`, `Li 2006`), nominal `legacy`, `standard` grid, 4 steps | Mean gain error **`9.14%`**, worst endpoint `20.36%`, Li radial RMSE `0.2852 g/cm³`, max carbon imbalance `0.547%` | Only 3 papers / 6 radial points; development trials are never scored as `CVI-7/1` |
| **Cross-Condition Transfer (`Li 2008`)** | 2 fiber fractions (`7.1%` / `14.2%`), 11 mean densities, 28 axial slices, 5 boundary variants | Opt-in M3 cuts `14.2%` RMSE `0.151 → 0.041 g/cm³` (`p90` `0.122 → 0.073`) | Same Karlsruhe lineage; `7.1%` RMSE degrades under M3; annulus clearance flips 30 h gradient sign |
| **Independent Blind Suite** *(read-only, zero fitting, 12 frozen presets)* | **6 international-journal datasets · 45 cases · 125 spatial readings · 15 propane cases** (`jeong2019`, `nam2020`, `benzinger23`, `vignoles2012`, `park1994`, `sohda1997`) | • **Sohda 1997** (45 wall pts): `m7-high-t-pah-soot + wall` cuts RMSE `-47.8%` (`3.86 → 2.01 µm/h`), captures `1300→1400 °C` soot turnover & matches `τ=0.12 s` $\text{C}_6\text{H}_6$ to `0.4%`<br>• **Vignoles 2012** (propane 2.5D): `m7-dual-scale-tow + m6-propane` breaks `4.5 µm` cap (`δ_macro = 12.8–23.8 µm`, `5/5` B > C gradient)<br>• **Park 1994** (64 slices): cuts $\Delta\rho_{\text{S-C}}$ RMSE `-38%` (`0.162 → 0.100`) & restores 3D `No. 5 > No. 1`<br>• **Nam 2020**: `m7-high-t-pah-soot` reaches `0.0394 g/cm³` RMSE | • **Open industrial GT gaps**: Multi-layer furnaces (`0 / 3`), large tubes (`0 / 3`), independent industrial blind campaigns (`0 / 10`)<br>• Extreme vacuum `95% H₂` (`Jeong P5`) & `1100 °C` rayon felt (`Sohda 3B`) remain underpredicted<br>• Propane `950 °C` foam & `1050 °C` absolute `δ_macro` await propane heavy-PAH kinetics<br>• Ceramic $\alpha\text{-Al}_2\text{O}_3$ (`Benzinger II/III`) lies outside carbon-felt closure assumptions |

To validate real factory furnace campaigns without data leakage or implicit geometry defaults, prepare a JSON file modeled on [examples/furnace-campaign.synthetic.json](examples/furnace-campaign.synthetic.json) and run:

```bash
python -m backend.cvi_sim.intake_audit path/to/campaign.json --strict
```

---

## Project Architecture

```text
carbon-felt-cvi-lab/
├── backend/
│   ├── app.py                   # FastAPI server, SSE streaming, auth, jobs, OpenAPI (/docs)
│   └── cvi_sim/
│       ├── solver_coupled.py    # Macro/sub-step multiphysics coupling & carbon/mass audits
│       ├── solver_flow.py       # 2D-RZ & 3D staggered MAC Navier–Stokes–Brinkman + Boussinesq
│       ├── solver_thermal.py    # Implicit Newton energy + P1 / 3D surface radiation
│       ├── solver_em.py         # RF induction Helmholtz & DC E-CVI Joule heating
│       ├── solver_species.py    # Multi-species transport, adaptive Picard convergence, soot
│       ├── m6_propane_kinetics.py / m6_methane_kinetics.py / m7_pah_kinetics.py
│       ├── m7_dual_scale.py     # CMT-anchored dual-scale tow + inter-tow pore evolution
│       ├── blind_validation.py  # 6-dataset / 12-preset read-only independent blind suite
│       ├── calibration.py / intake_audit.py / digital_twin.py / optimizer.py / openfoam_engine.py
│       └── persistence.py / queue_jobs.py / i18n_backend.py
├── src/                         # TypeScript + Three.js 3D workbench, bilingual EN/ZH UI, reports
├── examples/                    # Layout audit CLI, Cantera YAML demo, synthetic campaign template
├── tests/                       # Frontend Node/TS tests + backend pytest/unittest V&V suites
└── docs/                        # Research docs, GT registry, milestone history & deployment guide
```

---

## API Overview

Interactive Swagger documentation is served at `/docs` (OpenAPI at `/openapi.json`). All `/api/*` endpoints support `Accept-Language: en | zh-CN` with cache-preserving Copy-on-Write localization.

| Group | Key Endpoints |
|---|---|
| **Simulation & Streaming** | `POST /api/simulate`, `POST /api/simulate/stream` (SSE + disconnect cancel), `POST /api/mechanism/check` |
| **Background Jobs** | `POST /api/jobs[/mesh-study\|uncertainty\|optimize]`, `GET /api/jobs`, `GET /api/jobs/{id}?result=true`, `DELETE /api/jobs/{id}[?force=true]` |
| **Studies & Validation** | `POST /api/mesh-study`, `POST /api/time-study`, `POST /api/uncertainty`, `POST /api/validation/run`, `GET /api/validation/blind-catalog`, `POST /api/validation/blind` |
| **Optimization & Calibration** | `POST /api/sweep[/stream]`, `POST /api/optimize`, `POST /api/calibrate`, `POST /api/calibrate/multi` |
| **Artifacts, Mechanics & Twin** | `GET /api/artifacts/{id}/{meta,slice,line,vtu}`, `POST /api/mechanics/analyze`, `POST /api/twin/{parse-plc,replay}`, `POST /api/openfoam/export-case` |
| **Health, Metrics & Auth** | `GET /api/health`, `GET /api/metrics[/prometheus]`, `GET /api/audit/logs`, `/api/auth/{me,google/login,google/callback,logout}` |

### Key Environment Variables

`CVI_MAX_CONCURRENT_JOBS` (`2`), `CVI_MAX_PENDING_JOBS` (`4`), `CVI_CACHE_SIZE` (`24`), `CVI_BENCHMARK_SERIAL` (set `1` in restricted environments), `CVI_REQUIRE_AUTH`, `CVI_CORS_ORIGINS`. For cloud deployment (Vercel + Google OAuth + Neon Postgres + Vercel Blob + Vercel Queues), see the [Vercel & Production Deployment Guide *(in Chinese)*](docs/deployment/vercel-and-production.md).

---

## Automated Testing

```bash
# Frontend typecheck, unit & bilingual integrity tests, standard + offline builds
npx tsc --noEmit && npm test && npm run build && npm run build:offline

# Full backend pytest suite (runs real multiphysics solves)
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CVI_BENCHMARK_SERIAL=1 python -m pytest -q

# Fast P0–P3 V&V, OpenFOAM export & platform deployment unittest suite
python -m unittest discover -s tests/backend -p "test_p*.py" -v

# Pre-flight industrial campaign intake audit dry-run
python -m backend.cvi_sim.intake_audit examples/furnace-campaign.synthetic.json
```

---

## Research Documentation

- [Independent GT Registry & Blind Validation Audit](docs/research/independent-gt-registry.md) — Complete §5 metadata cards, primary experimental tables, frozen-model re-audits, 21-entry excluded-candidate ledger, and open gap tracker.
- [Milestone History & Extended Solver Notes (M0–M7)](docs/research/milestone-history.md) — Chronological engineering archive, ablation numbers, and extended radiation/two-scale/CAD modeling notes.
- [Validation & Calibration Notes *(in Chinese)*](docs/research/validation-and-calibration.md) — `CVI-7/1` protocol, `Li 2008` 5-boundary transfer, 3D layout audits, and industrial campaign workflow.
- [Multiphysics Review *(in Chinese)*](docs/research/cvi-multiphysics-review.md) · [Numerical Architecture *(in Chinese)*](docs/research/numerical-architecture.md) · [R&D Handoff Spec *(in Chinese)*](docs/research/gemini-handoff.md)

---

## Domain Keywords

`Chemical Vapor Infiltration (CVI)` · `Isothermal CVI (ICVI)` · `Pulse CVI (P-CVI)` · `Electrified CVI (E-CVI)` · `Carbon/Carbon (C/C) Composites` · `Carbon Felt` · `2.5D/3D Needled Preforms` · `Pyrolytic Carbon (PyC)` · `Methane & Propane Pyrolysis` · `Heavy-PAH & Soot Kinetics` · `Dual-Scale Tow Porosity` · `Knudsen Diffusion` · `Thiele Modulus` · `Finite Volume Method (FVM)` · `Navier–Stokes–Brinkman` · `P1 Radiative Transfer` · `RF Induction Heating` · `OpenFOAM` · `Cantera` · `Three.js` · `ParaView VTU` · `化学气相渗透` · `碳/碳复合材料` · `碳毡增密` · `热解碳` · `多物理场仿真`
