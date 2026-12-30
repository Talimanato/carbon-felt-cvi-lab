# CVI Lab · Carbon Felt Multiphysics Densification Workbench

**English** | [简体中文](README.zh-CN.md)

**CVI Lab** is an interactive 3D multiphysics simulation and verification workbench for **Chemical Vapor Infiltration (CVI)** of carbon felt and C/C composite preforms. It helps process engineers and materials researchers model how hydrocarbon precursor gases ($\text{CH}_4$ or $\text{C}_3\text{H}_8$) flow through a furnace, heat up, crack in the gas phase, diffuse into porous carbon preforms, and deposit pyrolytic carbon—so you can balance **uniform core densification** against **surface pore crusting** and **gas-phase soot loss** before running expensive furnace cycles.

> **Scope & Honesty Notice**: CVI Lab is an **engineering multiphysics research workbench**, not a furnace-certified production digital twin. Every simulation reports conservation, convergence, and operating-window diagnostics, and every literature benchmark separates fixed baselines, opt-in trials, and read-only blind tests.

[Live Demo](https://carbon-felt-cvi-lab.vercel.app/) · [Quick Start](#quick-start) · [Choosing a Physics Model](#choosing-the-right-physics-model) · [Accuracy & Limits](#quantitative-credibility--honest-limits) · [API Overview](#api-overview) · [Research Docs](#research-documentation)

## What CVI Lab Does

### 1. Furnace & Preform Setup
- **7 Built-In Industrial & Lab Layouts**: Single slab, stacked slabs, central gas channel, concentric rings, 3D cross-flow rack, staggered rack, and vertical thin-walled tube—plus **STL / STEP CAD** preform import.
- **3 Heating Regimes**: Resistance hot-wall heaters (single-zone or 3-zone), RF induction coil heating (with eddy-current skin effect), and inside-out direct **E-CVI** Joule heating.
- **Multi-Segment Process Schedules**: Stage temperature ramps, pressure/gas switches, pulse **P-CVI**, inter-cycle preform flipping, and surface de-crusting.

### 2. Coupled 2D Axisymmetric & Full 3D FVM Solver (`backend/cvi_sim`)
- **Flow**: Variable-property staggered-grid (MAC FVM) Navier–Stokes–Brinkman with opt-in variable-density or Boussinesq thermal buoyancy convection (`buoyancyMode`) and evolving porous permeability.
- **Thermal & Radiation**: Fully implicit coupled energy + P1 radiative transfer (plus optional 3D diffuse-gray surface-to-surface radiation, Danckwerts inlet thermal boundaries, and explicit non-isothermal preheat / axial wall temperature profiles via `axialWallProfileMode`).
- **Electromagnetics**: Complex magnetic vector potential Helmholtz solver for RF induction and DC electric potential solver for E-CVI Joule heating.
- **Kinetics, Soot, Overcoat & Evolving Microstructure**: Multi-species gas cracking & deposition for **methane** and **propane**, optional 2-tier PAH (naphthalene $\text{C}_{10}\text{H}_8$ + pyrene $\text{C}_{16}\text{H}_{10}$), slow-$\text{CH}_4$ bypass & linear pyrolytic carbon-conserving soot aerosol transport, hot graphite wall reactions, opt-in **post-closure external overcoat crust tracking** (`overcoatModel="external-crust"`), and single-scale random felt, **dual-scale woven/needled tow**, or **1st-carbonized cloth-laminate crack** pore evolution—all with zero runtime Cantera dependency (plus optional inline Cantera YAML import and **OpenFOAM + Cantera** case export).

### 3. Interactive 3D Visualization & Process Engineering (`src/`)
- **8 Physical Field Views in Three.js**: Bulk density, open porosity, temperature, gauge pressure, gas species / Thiele modulus $\Phi$, electromagnetic field, superficial flow velocity, and volumetric deposition rate.
- **Live 3D Inspection**: Free `XY` / `ZY` / `XZ` slicing, cutaway view, flow plume particles, custom thermocouple probes, and real-time 3D hover readout.
- **Design Exploration & Factory Tools**: Streaming parameter sweeps, surrogate-assisted multi-objective Pareto optimization, one-way cooling residual stress & warpage analysis, factory PLC CSV replay, ParaView `.vtu` export, and bilingual (`EN / 中文`) printable HTML & editable Word (`.docx`) reports.

### 4. Verification, Calibration & Blind Testing
- **Built-In Numerical Audits**: 4-/5-channel carbon conservation (gas outlet + felt deposition + external overcoat crust + wall deposition + soot aerosol), H-atom & flow mass balances, solid-mass inventory defect, STP inlet boundary audit, mesh/time-step studies, and Latin hypercube uncertainty bands.
- **Furnace Calibration & Holdout Guardrails**: Single-parameter (`kineticScale`) or regularized multi-parameter calibration with furnace-grouped train/blind holdout splits, 95% confidence intervals, and an anti-leakage intake audit CLI (`python -m backend.cvi_sim.intake_audit`).
- **Interactive Literature & Blind Validation**: Built-in `CVI-7/1` fixed baseline, `Li 2008` cross-condition transfer, and a read-only **8-dataset / 55-case / 138-spatial-reading** (26 frozen presets) international-journal blind runner directly in **Results → Studies**.

```mermaid
flowchart LR
    A["1. Setup<br/>Layouts / CAD · Heating<br/>Gas & Schedule"] --> B["2. Coupled FVM Solver<br/>Flow · Thermal/Rad · EM<br/>Species/PAH · Pore Evolution"]
    B --> C["3. 3D Workbench<br/>8 Fields · Slices · Probes<br/>EN/ZH Reports · VTU"]
    B --> D["4. Engineering Loops<br/>Sweeps · Pareto · Stress<br/>Calibration · Blind GT · OpenFOAM"]
```

## Quick Start

Requires **Node.js 22+** (22.6+ for built-in TypeScript test runner) and **Python 3.12**.

### Local Single-Origin App (Recommended)

```bash
# 1. Build frontend bundle
npm ci && npm run build

# 2. Start Python FVM backend (serves both API and built UI)
python -m venv .venv
source .venv/bin/activate  # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r backend/requirements.txt
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m uvicorn backend.app:app --host 127.0.0.1 --port 8000
```

Open `http://localhost:8000/` (append `?lang=en` or `?lang=zh-CN` to force UI language; switch anytime via the top-bar `EN / 中文` button). For frontend hot-reload, run `npm run dev` in a second terminal (`vite.config.ts` proxies `/api` to `:8000`).

### Docker Compose & Offline Single-File HTML

```bash
docker compose up --build -d  # Exposes :8000 with /api/health; enable auth before public exposure
npm run build:offline         # Bundles self-contained WebWorker 3D UI into dist-offline/index.html
```

### Execution Modes at a Glance

| Mode | Best For | Limitations |
|---|---|---|
| **Online Python FVM (default)** | Full 2D/3D coupled solves, schedules, sweeps, Pareto, calibration, blind validation, VTU export | Always check carbon balance, mesh/time sensitivity, and operating-window warnings |
| **Offline Single-File** | Portable demos, furnace loading layouts, and qualitative 3D trend exploration | Simplified WebWorker kernel; cannot run acceptance, advanced M3–M10 physics, blind validation, or calibration |
| **OpenFOAM + Cantera Export** | Exporting runnable OpenFOAM v2406 + Cantera case tarballs for external HPC/Docker runs | Requires external Linux/Docker/K8s solver runtime; FVM credibility tables below do not apply |

## Choosing the Right Physics Model

CVI Lab keeps the historical `legacy` model as default for bit-exact regression stability, while offering opt-in first-principles models tailored to specific materials and regimes under **Solver**:

| Scenario / Preform | Recommended Options | Valid Window & Notes |
|---|---|---|
| **Fixed Baseline / Quick Trend** | Default (`legacy`, `fixed` species) | Matches the frozen `CVI-7/1` baseline bit-for-bit |
| **Random Carbon Felt · Methane ICVI** | `speciesConvergenceMode="adaptive"` (`ω=0.7`), `microstructureModel="ts-bosanquet"` (or `rikvold-stell-ts`), `kineticsModel="m3-lh-pathway"` | Standard `800–1300 °C`, `1–100 kPa`; optional `textureDensityModel="zhang2002-h2-ch4"` in `~1050–1120 °C, 15–35 kPa` |
| **High-T / Low-P / Strong-$\text{H}_2$ Methane & Hot Walls** | `kineticsModel="m9-methane-creck-pah"` (7-species CRECK 2-tier PAH $\text{C}_{10}\text{H}_8$/$\text{C}_{16}\text{H}_{10}$ + direct C1 + linear graphitic soot) + `wallReactionMode="graphite-wall"` | Unlocks `800–1450 °C` and `0.25–100 kPa`; best for strong-$\text{H}_2$/low-$P$ methane & `1300/1400 °C` turnover; `m7-high-t-pah-soot` & `m6-high-t-soot` retained |
| **Propane ($\text{C}_3\text{H}_8$) CVI · 2-Tier PAH & Soot** | `kineticsModel="m9-propane-2tier-pah"` (8-species 2-tier PAH $\text{C}_{10}\text{H}_8$/$\text{C}_{16}\text{H}_{10}$ + slow-$\text{CH}_4$ bypass + linear pyrolytic soot + low-$P$ edge/basal $\text{H}_2$ closure) | Built-in propane (`800–1450 °C`, `0.25–100 kPa`, exact C/H balance); `m8-propane-pah` & 5-species `m6-propane-pathway` (`800–1300 °C`) retained |
| **2.5D/3D Raw Woven or Needled Tow Preforms** | `microstructureModel="m7-dual-scale-tow"` (X-ray CMT-anchored intra-tow + inter-tow macropores) | Captures `12–24 µm` inter-tow coatings & tow choking; for unbundled random felts, keep `ts-bosanquet` |
| **1st-Carbonized Cloth Laminates ($\varepsilon_0 \approx 12\text{–}35\%$)** | `microstructureModel="m8-laminate-crack"` (slit-crack aperture $H_{c0}=11.46\text{ }\mu\text{m}$, `8%` pinch-off, anisotropic permeability) | Strictly for pre-carbonized resin/pitch-char cloth laminates; **never** use on raw felts, foams, or raw 2.5D tows (auto-warns at $\varepsilon_0 > 45\%$) |
| **Post-Closure Surface Crusting & De-Crusting** | `overcoatModel="external-crust"` (pair with M9 kinetics & `substepConservationMode="reconcile-outlet"`) | Tracks gas-side external PyC overcoat (`W1` partition-of-unity + seal choke) with exact 5-channel C/H conservation & overcoat-first `surfaceStrip` / `flip` |
| **Industrial Buoyancy Plumes & Axial Preheat** | `buoyancyMode="variable-density"` (or `"boussinesq"` / `"off"`), `axialWallProfileMode` (`"preheat-ramp"` / `"trapezoid"` / `"tabulated"`), `inletGasTempC` | Resolves aiding vs. opposing buoyancy plumes ($Gr \sim 10^6\text{–}10^8$) & explicit furnace preheat/thermocouple wall profiles (use `radiationMode="surface"` in 3D); default `"legacy"` / `"off"` stays bit-exact |
| **Multi-Piece 3D Furnaces & Long Cycles** | `thermalBoundaryMode="danckwerts-pid"`, `substepConservationMode="reconcile-outlet"` (or `"pfr-damped"`) | Removes 3D inlet radiation sink & sub-step carbon drift; optional experimental `molarExpansionFlow` (~3.5× slower) |

## Quantitative Credibility & Honest Limits

All advanced physics modules are strictly opt-in, derived from primary peer-reviewed mechanisms, synchrotron X-ray CMT, and independent laminate characterization with **zero fitting to any blind dataset**.

| Verification Tier | Scope & Protocol | Key Quantitative Summary | Honest Limitations |
|---|---|---|---|
| **Fixed Baseline (`CVI-7/1`)** | 7 single-preform cases (`Benzinger 1999`, `Tang 2018`, `Li 2006`), nominal `legacy`, `standard` grid, 4 steps | Mean gain error **`9.14%`**, worst endpoint `20.36%`, Li radial RMSE `0.2852 g/cm³`, max carbon imbalance `0.547%` | Only 3 papers / 6 radial points; development trials are never scored as `CVI-7/1` |
| **Cross-Condition Transfer (`Li 2008`)** | 2 fiber fractions (`7.1%` / `14.2%`), 11 mean densities, 28 axial slices, 5 boundary variants | Opt-in M3 cuts `14.2%` RMSE `0.151 → 0.041 g/cm³` (`p90` `0.122 → 0.073`) | Same Karlsruhe lineage; `7.1%` RMSE degrades under M3; annulus clearance flips 30 h gradient sign |
| **Independent Blind Suite** *(read-only, zero fitting, 26 frozen presets)* | **8 international-journal datasets · 55 cases · 138 spatial readings · 15 propane cases** (`jeong2019`, `nam2020`, `benzinger23`, `vignoles2012`, `park1994`, `sohda1997`, `burgio2014`, `sohda1998`) | • **Methane (`Jeong / Burgio / Sohda`)**: `m9-methane-creck-pah + wall` lifts `Jeong P5 (95% H₂)` `11.6×` (`0.76 → 8.84 nm/h`, `P100 = 154.5`), fixes `Burgio CVI3` soot (`55.9% → 6.5%` vs. CRECK `5.5%`), & captures `Sohda 3B` `1300/1400 °C` turnover; `m7-high-t-pah-soot + wall` retains lowest isothermal `Sohda 3A` RMSE (`2.01 µm/h`)<br>• **Propane (`Vignoles 2012 / Park 1994`)**: `m9-propane-2tier-pah` cuts 0D CRECK soot MAE `4.0×` (`16.3% → 4.1%`), slashes `Vignoles` foam MAPE `44.4% → 13.6%` (`20.9/33.0 µm`) & dual macro center MAPE `247% → 116–119%`, and cuts `Park` RMSE `-28%` on `dual` (`0.101`, $r=0.675$, $\Delta\rho_{\text{S-C}} = 0.024$) & `-20%` on `laminate` (`0.115`)<br>• **Laminate (`Nam 2020`)**: `m8-laminate-crack` cuts `≥60 kPa` overshoot `70–93%` & reaches best RMSE `0.0382 g/cm³`<br>• **Overcoat Crust & Axial Preheat (`Burgio / Park / Sohda`)**: `overcoatModel="external-crust"` (`W1 + choke`) breaks `Burgio CVI3`'s `0.1786 µm/h` ceiling (`0.569` mean / `0.852 max µm/h`, `O/I = 8.47×` resolved), hits `Park` Table 4 `BotSpR = 0.9411` (`0.000` on `No. 3/4`, 3D `Bot >> Top` `4.1–4.5×`, bulk RMSE `0.0999` dual / `0.1083` laminate), & captures `Sohda 3B 1400 °C` choking (`1.226 → 0.976 g/cm³` vs. `0.972`, `+0.37%`); published `Sohda` Fig. 2 `T(y)` cuts M9 `3A` RMSE `-10.5% / -19.6%` (`4.82 → 4.32 / 3.88 µm/h`) | • **Industrial GT gaps**: `large_tube_experimental` **`3 / 3` (pilot-scale met with caveat via ENEA `ID = 300 mm` `preform_dims_from_ref10` & Fig. 6 skeletal-density caveats)**; **multi-layer (`0 / 3`)** & **industrial blind (`0 / 10`)** remain open<br>• **Honest falsifications**: `Sohda 1998` `15/9 = 1.96×` is falsified under both isothermal 452-sp CRECK (`0.99×`) and coupled buoyancy ($Gr_{D_h} \le 0.087$, `0.0%` recirc, `0.976×`), and `Burgio` (`Gr = 3.4`, `0.0%` recirc) is non-buoyant<br>• **Remaining M9/M10 limits**: `Burgio CVI1/2` low-$T$ ceiling & sub-mm `CVI3` skin resolution, `Park No. 1/5` overshoot & `No. 8` sub-closure crust, `Sohda 3B 1100/1300 °C` skin thickness, `P5-2` fine-grid rim sensitivity, & ceramic $\alpha\text{-Al}_2\text{O}_3$ remain open |

To validate real factory furnace campaigns without data leakage or implicit geometry defaults, prepare a JSON file modeled on [examples/furnace-campaign.synthetic.json](examples/furnace-campaign.synthetic.json) and run:

```bash
python -m backend.cvi_sim.intake_audit path/to/campaign.json --strict
```

## Project Architecture

```text
carbon-felt-cvi-lab/
├── backend/
│   ├── app.py                   # FastAPI server, SSE streaming, auth, jobs, OpenAPI (/docs)
│   └── cvi_sim/
│       ├── solver_coupled.py    # Macro/sub-step multiphysics coupling & carbon/mass audits
│       ├── solver_flow.py       # 2D-RZ & 3D staggered MAC Navier–Stokes–Brinkman + variable-density buoyancy
│       ├── solver_thermal.py    # Implicit Newton energy + P1 / 3D surface radiation + axial preheat profiles
│       ├── solver_em.py         # RF induction Helmholtz & DC E-CVI Joule heating
│       ├── solver_species.py    # Multi-species transport, adaptive Picard convergence, soot
│       ├── m6_propane_kinetics.py / m6_methane_kinetics.py / m7_pah_kinetics.py / m8_propane_pah_kinetics.py
│       ├── m9_methane_creck_kinetics.py / m9_propane_2tier_kinetics.py  # Harmonized 2-tier PAH + linear soot
│       ├── m7_dual_scale.py / m8_laminate.py  # Dual-scale tow & cloth-laminate crack pore evolution
│       ├── m10_overcoat.py      # Post-closure external overcoat crust & cut-cell interface tracking
│       ├── blind_validation.py  # 8-dataset / 26-preset read-only independent blind suite
│       ├── calibration.py / intake_audit.py / digital_twin.py / optimizer.py / openfoam_engine.py
│       └── persistence.py / queue_jobs.py / i18n_backend.py
├── src/                         # TypeScript + Three.js 3D workbench, bilingual EN/ZH UI, reports
├── examples/                    # Layout audit CLI, Cantera YAML demo, synthetic campaign template
├── tests/                       # Frontend Node/TS tests + backend pytest/unittest V&V suites
└── docs/                        # Research docs, GT registry, milestone history & deployment guide
```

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

**Key Environment Variables**: `CVI_MAX_CONCURRENT_JOBS` (`2`), `CVI_MAX_PENDING_JOBS` (`4`), `CVI_CACHE_SIZE` (`24`), `CVI_BENCHMARK_SERIAL` (set `1` in restricted environments), `CVI_REQUIRE_AUTH`, `CVI_CORS_ORIGINS`. For cloud deployment (Vercel + Google OAuth + Neon Postgres + Vercel Blob + Vercel Queues), see the [Vercel & Production Deployment Guide *(in Chinese)*](docs/deployment/vercel-and-production.md).

## Automated Testing

```bash
# Frontend typecheck, unit & bilingual integrity tests, standard + offline builds
npx tsc --noEmit && npm test && npm run build && npm run build:offline

# Full backend pytest suite & fast P0–P3 V&V / OpenFOAM / deployment unittest suite
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CVI_BENCHMARK_SERIAL=1 python -m pytest -q
python -m unittest discover -s tests/backend -p "test_p*.py" -v

# Pre-flight industrial campaign intake audit dry-run
python -m backend.cvi_sim.intake_audit examples/furnace-campaign.synthetic.json
```

## Research Documentation

- [Independent GT Registry & Blind Validation Audit](docs/research/independent-gt-registry.md) — Complete §5 metadata cards (8 datasets / 55 cases / 138 spatial readings), primary experimental tables, frozen-model re-audits (26 presets), 34-entry excluded-candidate ledger, and open gap tracker.
- [Milestone History & Extended Solver Notes (M0–M10)](docs/research/milestone-history.md) — Chronological engineering archive, ablation numbers, and extended radiation/two-scale/CAD modeling notes.
- [Validation & Calibration Notes *(in Chinese)*](docs/research/validation-and-calibration.md) — `CVI-7/1` protocol, `Li 2008` 5-boundary transfer, 3D layout audits, and industrial campaign workflow.
- [Multiphysics Review *(in Chinese)*](docs/research/cvi-multiphysics-review.md) · [Numerical Architecture *(in Chinese)*](docs/research/numerical-architecture.md) · [R&D Validation Spec *(in Chinese)*](docs/research/rd-validation-spec.md)

## Domain Keywords

`Chemical Vapor Infiltration (CVI)` · `Isothermal CVI (ICVI)` · `Pulse CVI (P-CVI)` · `Electrified CVI (E-CVI)` · `Carbon/Carbon (C/C) Composites` · `Carbon Felt` · `2.5D/3D Needled Preforms` · `Cloth Laminate Crack Microstructure` · `Pyrolytic Carbon (PyC)` · `Methane & Propane Pyrolysis` · `Heavy-PAH & Soot Kinetics` · `Dual-Scale Tow Porosity` · `Knudsen Diffusion` · `Thiele Modulus` · `Finite Volume Method (FVM)` · `Navier–Stokes–Brinkman` · `P1 Radiative Transfer` · `RF Induction Heating` · `OpenFOAM` · `Cantera` · `Three.js` · `ParaView VTU` · `化学气相渗透` · `碳/碳复合材料` · `碳毡增密` · `热解碳` · `多物理场仿真`
