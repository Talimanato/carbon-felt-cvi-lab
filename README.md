# CVI Lab · Carbon Felt Multiphysics Densification Workbench

**English** | [简体中文](README.zh-CN.md)

A process-research workbench for chemical vapor infiltration (CVI) of carbon felt preforms in C/C composites. Configure furnace loading and temperature/pressure schedules, solve densification with a Python/SciPy finite-volume (FVM) backend, inspect 3D local physical fields in Three.js, and verify results against peer-reviewed literature or independent furnace campaigns. **This is an engineering surrogate workbench, not a furnace-certified digital twin.**

[Quick Start](#quick-start) · [Accuracy & Limits](#quantitative-credibility-boundaries) · [Independent GT Registry](docs/research/independent-gt-registry.md) · [Backend API](#backend-api-endpoints) · [Testing](#automated-testing) · [Validation & Calibration Notes *(in Chinese)*](docs/research/validation-and-calibration.md)

[R&D Handoff Specification *(in Chinese)*](docs/research/gemini-handoff.md) · Frozen baselines, reproduction commands, adaptive species-convergence milestones, and staged acceptance criteria.

| Execution Mode | Best Suited For | Limitations |
|---|---|---|
| **Online Python FVM (default)** | Axisymmetric or full 3D coupled solving, multi-segment schedules, field probes, sweeps, calibration, credibility & blind-validation studies | Results depend on mesh, boundary conditions, and reaction mechanism; always inspect conservation and convergence diagnostics |
| **Offline Single-File** | Demonstrating furnace loading, exploring 3D fields and process trends without a backend | Uses a lightweight WebWorker kernel that is not equivalent to the Python FVM solver; cannot run fixed acceptance, M2/M3/M4 trials, interactive blind validation, or calibration |
| **OpenFOAM + Cantera Extension** | Exporting runnable OpenFOAM v2406 + Cantera case tarballs and connecting an external solver runtime | Requires an external Linux/Docker/K8s solver runtime; quantitative credibility figures below do not apply to this engine |

## Core Capabilities

- **Segregated Coupled FVM Backend (`backend/cvi_sim`)**: Macro steps update quasi-steady gas-phase transport, flow, and temperature; sub-steps accumulate pyrocarbon deposition and feed evolving porosity back into subsequent macro steps.
  - **Flow (`solver_flow.py`)**: 2D axisymmetric (`r-z`) or full 3D staggered-grid (MAC FVM) variable-property Navier–Stokes–Brinkman + Boussinesq natural convection with Kozeny–Carman (or Tomadakis–Robertson) permeability evolution.
  - **Thermal (`solver_thermal.py`)**: Fully implicit $2N\times 2N$ Newton coupling of the energy equation and P1 radiative transfer across resistance heaters, RF induction hot-wall heating, and inside-out E-CVI Joule heating.
  - **Electromagnetics (`solver_em.py`)**: Complex magnetic vector potential Helmholtz equation for high-frequency induction coil eddy currents and skin effect; 3D/axisymmetric DC electric potential $\nabla\cdot(\sigma_{\mathrm{eff}}\nabla\varphi)=0$ for E-CVI current density and Joule heating.
  - **Deposition & Microstructure (`solver_species.py`, `materials.py`)**: Built-in methane model transports CH₄, C₂H₄, C₂H₂, PAH, and H₂ separately, plus a passive carbon tracer accounting for carbon-bearing byproducts. Supports specific surface area evolution, molecular and Knudsen diffusion, optional bimodal pore-size approximation, and a `0.06` closed-porosity threshold (with percolation-consistent closure in M4). Propane uses a separate simplified pathway.
- **3D Visualization, Bilingual UX & Engineering Tools (`src/scene.ts`, `src/workbench.ts`, `src/i18n.ts`)**
  - **End-to-End Bilingual EN/ZH Stack (Frontend + Cache-Preserving Backend)**: Zero-dependency `EN / ZH` top-bar switcher, `?lang=en|zh-CN` URL override, automatic browser language detection (`localStorage` persistence with English default fallback), mid-session in-place switching without resetting WebGL state, offline-safe single-file support (`dist-offline/index.html`), localized HTML/Word engineering reports, and cache-preserving backend `Accept-Language: en | zh-CN` localization (`Content-Language`, `Vary: Accept-Language`, Copy-on-Write post-cache translation with `< 1 ms` cache hits across language switches, default `"zh-CN"`, plus additive structured warning codes for instant `0 ms` client-side re-localization).
  - **8 Physical Field Views**: Density, porosity, temperature, pressure, species / Thiele modulus, electromagnetics, flow, and deposition rate (deposition-rate view requires Python FVM).
  - **Real-Time 3D Point Probe**: Hover any slice plane or felt surface to inspect 3D coordinates $(x,y,z)$ and local multiphysics values; supports isometric/front/top/side camera presets, free `XY`/`ZY`/`XZ` slicing, cutaway view, flow plume particles, and thermocouple probe markers.
  - **Quick Presets & Multi-Segment Schedules**: Start from resistance methane, RF induction, direct E-CVI, propane central-channel, 3D cross-flow rack, or vertical tube presets; configure staged temperature ramps, pressure/gas steps, pulse P-CVI, felt flipping, and surface crust stripping.
  - **Streaming Sweeps, Pareto Optimization, Mechanics & PLC Twin**: SSE real-time parameter sweeps with abortable jobs, surrogate-assisted multi-objective Pareto optimization, one-way thermo-mechanical cooling stress & warpage analysis, and factory PLC CSV digital-twin replay.
  - **Engineering Reports & Data Export**: Standalone printable localized HTML reports (with 3D viewport capture, KPIs, layer & sensor tables, and M1–M4 provenance disclosures), editable Word (`.docx`) export, CSV time series, JSON case import/export, high-res PNG capture, and full-resolution ParaView VTU export.
- **Vertical Cylindrical Preform 3D Loading**: Includes the `Tube` layout and `"Vertical Tube Furnace (Full 3D)"` preset representing Zhou 2024-style thin-walled cylindrical carbon felt/insulation sleeves with bottom inlet upward bore/annulus flow and radial wall infiltration; `fiberRadiusUm` simultaneously scales specific surface area, permeability, and effective diffusivity.
- **Calibration & Independent Holdout Testing**: Single-parameter `kineticScale` inversion or regularized multi-parameter calibration (kinetics, activation energy, pyrocarbon density, H₂ inhibition, axial diffusivity) with furnace-grouped train/holdout blind splits, hardened intake leakage/bounds/species-convergence guards (`POST /api/calibrate/multi`), standalone pre-flight CLI verification (`python -m backend.cvi_sim.intake_audit`), observation weighting, layer-density errors, and identifiability checks.
- **Credibility Studies & Interactive Blind Validation**: Inspect cumulative/instantaneous carbon balance, flow imbalance, solid-mass defect, boundary audits, and energy equation residuals; compare meshes and macro time steps; propagate input ranges via Latin hypercube sampling (LHS); and run frozen-parameter independent-journal blind validation directly inside **Results → Studies** (with propane auto-skip handling, `Abort` cancellation, JSON export, and offline refusal). Quantile bands reflect assumed input ranges rather than empirical prediction intervals, and equation residuals are not an independent whole-furnace heat balance.
- **Runtime Reliability & Cloud Deployment (`backend/app.py`, `backend/cvi_sim/runtime.py`)**: Bounded thread-pool concurrency limits, client-disconnect / `AbortSignal` cooperative cancellation, SHA-256 content-addressed thread-safe LRU cache, SSE-bypass selective GZip compression, `X-Request-ID` tracing and security headers, `/api/health`, `/api/metrics`, and `/api/metrics/prometheus` telemetry, plus optional Vercel + Google OAuth + Neon Postgres + Vercel Blob + Vercel Queues deployment ([Deployment Guide *(in Chinese)*](docs/deployment/vercel-and-production.md)).

---

## Quantitative Credibility Boundaries

### Fixed Acceptance Protocol `CVI-7/1` (M0 Frozen Baseline)

In **Results → Studies**, select the **nominal model** and `standard` grid to run the fixed literature benchmark suite and export JSON. `CVI-7/1` freezes 7 single-preform proxy cases from 3 papers (`Benzinger 1999` ×3, `Tang 2018` ×1, `Li 2006` ×3) on the `standard` grid, 4 macro steps, fixed species iterations, `legacy` microstructure/kinetics, isotropic transport, `inletControlMode="flow"`, nominal parameters (`kineticScale=1.0`), and zero fitting. Benzinger and Li are scored at densification endpoints; Tang is scored across its transient curve without double-counting the endpoint in the mean.

| Metric | Fixed Acceptance `CVI-7/1` | Feed H₂ Dual-Site Trial | Local Temp–H₂ Saturation Trial | Engineering Target | Stretch Target |
|---|---:|---:|---:|---:|---:|
| Seven-Case Mean Abs. Gain Error | 9.14% | 9.02% | 9.00% | ≤10% | ≤5% |
| Max Endpoint Abs. Gain Error | 20.36% | 20.36% | 20.36% | ≤10% | ≤5% |
| Li 2006 Max Radial RMSE (g/cm³) | 0.2852 | 0.0829 | 0.0468 | ≤0.10 | ≤0.05 |
| Max Cumulative Carbon Imbalance / Inlet Carbon | 0.547% | 0.547% | 0.243% | ≤1% | ≤0.1% |

**Trials never replace `CVI-7/1` fixed acceptance and never emit a fixed-protocol pass badge.** After selecting a trial model, expand the Li 2006 cases to inspect 5/15 mm biases and inner-to-outer differences. Those 6 digitized points participated in model development: although the local temp–H₂ trial reaches `< 0.05 g/cm³` max radial RMSE, it still underpredicts the 15 mm point at 4 kPa by `0.062 g/cm³` and cannot prove full radial accuracy. Enable trial models explicitly under **Solver → Kinetics, Buoyancy & Radiation**. See [Model & Comparison Notes *(in Chinese)*](docs/research/validation-and-calibration.md#局部温氢饱和试算).

### Li 2008 Cross-Condition Transfer & 5-Boundary Sensitivity

The 7 cases above cover only 3 papers and 6 radial points. In **Studies**, enable **Include Li 2008 transfer** to evaluate the [international-journal cross-condition check *(in Chinese)*](docs/research/validation-and-calibration.md#英文期刊跨工况复核): two initial fiber volume fractions (`7.1%` and `14.2%`), `11` mean-density readings, and `28` axial slice readings. On the `standard` grid with 8 macro steps, the local temp–H₂ trial yields `30 / 90 h` profile RMSEs of **`0.1971 / 0.0844 g/cm³`**, failing to replicate its `0.05 g/cm³` radial performance. Results are reported separately, excluded from fitting and `CVI-7/1` scoring, and come from the same Karlsruhe research lineage rather than an independent-lab blind test.

When running Li 2008 transfer, select among [five boundary-sensitivity configurations *(in Chinese)*](docs/research/validation-and-calibration.md#li-2008-轴向差与边界敏感性); fix species iterations to `8` or `16` (or use M1 adaptive convergence) for fair model comparisons. Under the `sealed-2mm` isothermal end-sealed control, flow-held vs. velocity-held inlet modes flip the sign of the 30 h axial density difference — estimated annulus clearances must not be treated as measured fixture dimensions, nor does matching gradient sign alone establish quantitative accuracy.

### M1–M3 Numerical Convergence, STP Consistency & Opt-In Microstructure/Kinetics

- **M1 — Opt-In Nonlinear Adaptive Species Convergence**: Setting `speciesConvergenceMode="adaptive"` (`speciesRtol=1e-3`, `speciesMaxIterations=40`, recommended lagged under-relaxation `ω=0.7`) solves coupled species nonlinearity to tolerance per macro step, exposing per-step residual telemetry and explicit failure callouts (`max_iterations`, `oscillating`, `diverging`, `non_finite`). Default `"fixed"` mode preserves bit-exact `CVI-7/1` invariance (`MAX_ABS_DIFF = 0.0`: `9.1440% / 20.3579% / 0.2852 / 0.5468%`).
- **M2 — Unified STP & Inlet Boundary Consistency Audit**: Standardizes gas/flow conversions to strict STP (`273.15 K`, `101.325 kPa`, `R = 8.314462618 J/(mol·K)`, `Vm = 22.41397 L/mol`), enforces mutually exclusive `inletControlMode` (`"flow"` SLM vs. `"velocity"` m/s with explicit temperature and area bases), and attaches `boundaryAudit` telemetry reporting nominal vs. open-grid area, occlusion status, `T_in` vs. `T_set`, `u_in` vs. `u_hot`, discrete-vs.-analytical mass/carbon inflow error, and outlet tangential flow fraction.
- **M3 — Opt-In Microstructure & Reaction Kinetics Trials** *(coupled Python FVM built-in methane only; non-scoring)*:
  - `microstructureModel`: `ts-bosanquet` (Tomadakis–Sotirchos dual tortuosity + Tomadakis–Robertson permeability + `fiberOrientation` anisotropy tensor: `isotropic`, `planar-xy`, `axial-y`, `cylindrical-radial`) and experimental `rikvold-stell-ts`.
  - `kineticsModel`: `m3-lh-saturated` (Tier 1 Langmuir–Hinshelwood saturation) and `m3-lh-pathway` (Tier 2 pathway kinetics, achieving `0.0000 g` passive byproduct on `A0` and 3D layouts).
  - Verified on `sealed-2mm A0` (8 macro steps, M1 adaptive `ω=0.7`): `M3-J1-rad` (`ts-bosanquet + m3-lh-saturated + cylindrical-radial`) cuts `14.2%` RMSE from `0.1508 → 0.0558 g/cm³` and `p90` RMSE from `0.1218 → 0.0678 g/cm³`; `M3-J2-rad` (`ts-bosanquet + m3-lh-pathway + cylindrical-radial`) reaches `14.2%` RMSE `0.0414 g/cm³` (`p90` `0.0726`, byproduct `0.0000 g`).
  - **Honest trade-offs**: Both models worsen `A0 7.1%` RMSE (`0.0822 → 0.1287 / 0.1432 g/cm³`) and sit at `10.17% / 11.52%` `CVI-7/1` mean gain error (with `Tang` `+5.9% / +8.3%`) when run without M4-P3; experimental `rikvold-stell-ts` also exhibited a `1.147%` 4-step 3D `tube` cumulative carbon drift under legacy frozen outlet bookkeeping (resolved in M4-A below).

### M4 Upgrades: 3D Discretization & High-Fidelity Opt-In Physics

All M4 physics switches are **strictly opt-in** (excluded from `CVI-7/1` fixed acceptance; default `CVI-7/1` remains bit-exact):

- **M4-A — 3D Thermal Boundary, Mirror Symmetry, Tube Subgrid & Sub-Step Conservation**:
  - Default 7 layouts × 3 grids keep felt volume bias `≤ 0.12%` (worst case `-0.1169%`). Tie-preserving support-post snapping restores exact `x`-mirror symmetry on `rack fine` (`mirrorMaxAbsRhoX: 0.0107 → 0.0000 g/cm³`), and dominant-layer voxel ownership eliminates thin-gap (`gap < dy`) missing layers.
  - Opt-in `thermalBoundaryMode="danckwerts-pid"` replaces the 3D Dirichlet `300 K` inlet radiative sink (which drained `4.9–8.3 kW`, `8.4–14.3×` physical convective enthalpy) with Danckwerts convective enthalpy inflow, restricts opaque-to-gas interface conduction to `k_base` with physical heater-area scaling, adds hot-zone setpoint PID (supporting both uniform and 3-zone profiles), and aligns the `tube` thin-wall subgrid threshold (`wall < dx`, reducing `tube` `fine → ultra36` jump from `+3.37–4.18%` to `+1.22–1.34%`). On 3D `rack`/`staggered`, `standard → fine` gain shift and max same-layer density difference drop from **`+2.7–5.5%` / `0.034–0.045 g/cm³`** to **`-1.12%..+0.38%` / `0.0061–0.0103 g/cm³`** (`stack`: `+0.21% / 0.0047`, `channel`: `-1.43% / 0.0069`, `tube`: `+0.24–0.58% / 0.0014–0.0023`).
  - Opt-in `substepConservationMode` (`"reconcile-outlet"` / `"pfr-damped"`) reconciles sub-step solid carbon uptake against outlet flux while preserving the exact instantaneous species-PDE residual (`-0.0143 g`, never hiding PDE defects), slashing 4-step 3D `tube` `rikvold-stell-ts` cumulative carbon drift from **`1.147% → 0.00007%`** (and with `"pfr-damped"`, cutting 4-step vs. 16-step time-truncation error from `+2.24% → +1.57%`).
  - **Honest Cartesian limit**: Sub-cell horizontal channels (`rack 18.8 mm`, `staggered 16.6 mm`, `annular 13.3 mm`) and `7.2 mm` support trays remain smaller than `fine` (`21.4 mm`) voxel spacing; resolving them requires OpenFOAM or body-fitted meshes.
- **M4-P2 — Percolation-Consistent Pore Closure (`rikvold-stell-ts`)**: Harmonizes reactive $S_v$ and porous CH₄ activation closure to $\varepsilon_{\text{close}} = \max(0.06, \min \varepsilon_p)$ via a Hermite smoothstep (`band = 0.04`), eliminating disconnected-pore reaction mismatch inside `[0.06, 0.11]`. Cuts `rikvold-stell-ts` `A0 p90` RMSE by **51–54%** (`0.1395 → 0.0644` / `0.1235 → 0.0601 g/cm³`), `A0 14.2%` by **21–24%** (`0.1437 → 0.1132` / `0.1078 → 0.0824`), and `CVI-7/1` mean gain error from **`14.68% → 11.28%`** (`Li 0/4 kPa`: `0.071/0.149 → 0.027/0.057`). Scoped strictly to `rikvold-stell-ts` to avoid double-capping density when combining `ts-bosanquet` with M4-P3.
- **M4-P3 — Opt-In Texture–Density Coupling (`textureDensityModel="zhang2002-h2-ch4"`)**: Replaces the prematurely collapsing legacy `c4/(c2+c5+c3)` ratio with a cooperative local $p_{\text{H}_2}/p_{\text{CH}_4}$ and $p_{\text{H}_2}$ chemisorption law when `textureDensityCoupling=True`. Cuts `CVI-7/1` `M3-J1-rad` `meanGain` from **`10.17% → 6.11%`** and `Li 0 kPa` radial RMSE from **`0.075 → 0.003 g/cm³`** (`Li 4 kPa`: `0.118 → 0.057`, `Li 10 kPa`: `0.268 → 0.144`); improves `legacy` `wR` (`0.297 → 0.112`) and `meanGain` (`9.26% → 7.28%`), and `M3-J2-rad` (`meanGain 11.52% → 8.96%`, `wR 0.228 → 0.126`), while preserving rough-laminar `ρ_PyC ≈ 2.06–2.09 g/cm³` in 3D `rack`/`tube`. **Explicit regime scope**: validated for methane ICVI in **`~1050–1120 °C, 15–35 kPa`**; does **not** apply to high-T/vacuum conditions (`1200 °C, 1.33 kPa`), where Jeong 2019 observed inverted HT/LT texture ordering.
- **M4-P1 — Opt-In Experimental Molar-Expansion / Stefan Flow (`molarExpansionFlow: bool = False`)**: Injects Darcy-percolation-gated chemical molar expansion `(k_eff/(k_eff+1e-10)) * smoothstep(eps, eps_close+0.01, 0.04)` into flow continuity under a damped outer flow–species Picard loop. Relaxes `c_sum / c_ideal` from `1.24–1.26 → 0.996–1.015` (2D) and `1.09–1.15 → 1.02–1.07` (3D) with exact FVM carbon conservation (`instC ~ 1e-12%` 2D, `< 2e-4%` 3D) and improves `CVI-7/1` for M3 models (`M3-J1-rad` `meanGain 10.17% → 8.84%`, `M3-J2-rad` `wR 0.228 → 0.173`). **Honest trade-offs**: degrades `A0 7.1%` RMSE (`0.1287 → 0.1715` / `0.1432 → 0.2019`) and `legacy` `CVI-7/1` (`9.26% → 12.02%`) due to ~25% Stefan residence-time shortening, and adds ~3.5× runtime overhead.

### M5 Upgrades: Independent Blind GT Suite (6 Datasets / 45 Cases / 125 Spatial Readings), Bilingual Backend & Industrial Intake

- **Independent International-Journal Blind Validation Suite (`split="blind"`, Read-Only, Frozen Parameters, Zero Fitting, `scorecard=None`)**: Accessible via `GET /api/validation/blind-catalog`, `POST /api/validation/blind`, and the interactive **Run Frozen Blind Validation** panel inside **Results → Studies** (supporting dynamic dataset/preset selection, automatic `Skipped (CH₄ only)` rows when methane-only M3 presets meet propane datasets, mid-run **Abort** cancellation, JSON export, and explicit offline refusal in `dist-offline/index.html`). Strictly isolated from `CVI-7/1` scoring and calibration; see the complete provenance cards, primary tables, and 21-entry excluded-candidate ledger in the [Independent GT Registry](docs/research/independent-gt-registry.md).
  - **Cumulative Verified Coverage**: **6 datasets / 45 reproducible cases** (`35` strictly independent-lab across 5 distinct labs; `33` excluding ceramic and carbon-foam stress tests) / **125 spatial readings** (`80` inside fibrous preforms + `45` axial annular-wall readings) / **15 propane (`C₃H₈`) cases** across 2 independent labs.
  - **Honest Gap Ledger (`gemini-handoff.md` §5)**: Reproducible cases `>= 30` (**MET: 45**), spatial readings `>= 100` (**MET: 125**), and propane blind coverage (**CLOSED: 0 → 15**); **Multi-layer furnace runs (`0 / 3`)**, **Large-tube experimental runs (`0 / 3`)**, and **Independent industrial blind furnace runs (`0 / 10`)** remain **open gaps** requiring real partner furnace campaign data.

| Blind Dataset (`sourceId`) | Independent Source, Gas & Scale | Frozen-Model Highlights (M1 Adaptive, Zero Fitting) | Honest Gap / Failure Mode |
|---|---|---|---|
| `jeong2019-kicet` *(M4)* | Jeong et al., *J. Korean Ceram. Soc.* 2019 (`10.4191/kcers.2019.56.3.09`, KICET, South Korea) · 2 cases / 6 spatial pts · `CH₄/H₂`, 2.5D PAN felt (`1200 °C, 1.333 kPa`) | `P100` (`179.7 nm/h`): `m3-lh-saturated` **`141.9 nm/h (-21.0%)`**, `m3-lh-pathway` **`138.3 nm/h (-23.0%)`** vs. `legacy` `63.5 nm/h (-64.7%)`; `P100/P5` ratio improved ~55× (`109–114×` vs. `6,346×`; GT `10.0×`) | Extreme vacuum `95% H₂` (`P5`) still underpredicted ~14× (`1.27 vs. 18.0 nm/h`, `-92.9%`); HT/LT texture inversion scopes Zhang 2002 to `~1050–1120 °C, 15–35 kPa` |
| `nam2020-vast` *(M4)* | Nam et al., *Chem. Eng. Trans.* 2020 (`10.3303/CET2078036`, VAST, Vietnam) · 9 cases · `CH₄:H₂=1:2` (`6.6–93.3 kPa`, `1000–1150 °C`, `10 h`) | `m3-lh-pathway` achieves lowest 9-run RMSE (**`0.0440 g/cm³`**, MAE `0.0352` vs. `legacy` `0.0462`/`0.0430`) and cuts open-pore (`6.6–30 kPa, 1100 °C`) `Δρ` MAPE **`66.8% → 29.6%`** (`RMSE 0.0461 → 0.0249 g/cm³`) | At `≥60 kPa` or `1150 °C`, experiment plateaus at `ε_open ≈ 8.2–8.8%` via inter-ply crack bridging while felt solvers continue filling toward `EPS_CLOSED = 6.0%` (`+55%..+91%` overshoot) |
| `benzinger1998-1999-part23` *(M4)* | Benzinger & Hüttinger Parts II & III (*Carbon* 36/37, `10.1016/S0008-6223(97)00238-8` & `239-X`; digitized in Akhare et al. 2024) · 10 cases (69 pts) · `CH₄/Ar`, sintered $\alpha\text{-Al}_2\text{O}_3$ | **Ceramic domain-boundary stress test** (same Karlsruhe lineage as `CVI-7/1` Part V felt, non-felt substrate; excluded from 35 independent-lab cases) | All 4 felt models systematically overshoot (`+85.7%..+101.4%` mean `|endErr|`, transient RMSE `0.104–0.124`): alumina closes at `ε_res ≈ 12.7%` vs. felt `6.0%`, and felt $S_v$ is ~3.4× ceramic capillary $4\varepsilon/d_p$ |
| `vignoles2012-lcts-propane` *(M5)* | Vignoles et al., *Ceram. Eng. Sci. Proc.* 33(8) 2012 (`10.1002/9781118217528.ch16`, CNRS/LCTS Bordeaux, France) · 7 cases (5 2.5D preforms + 2 foams) / 10 fibrous spatial pts · Pure `C₃H₈` (`950–1050 °C`, `0.5–5 kPa`) | First independent propane blind dataset (`digitizedFlag=false`); all 37 nominal and sensitivity runs converge cleanly (`failedSteps=0`, `cumC ≤ 0.41%`) | Exposes built-in propane H-stoichiometry bug (`C₃H₈ → 1.5 C₂H₄ + 2.5 H₂`, omitted `C₂H₂`) causing `-88.1%..-88.8%` underprediction on `950 °C` foams (`2.9–4.3 vs. 25–37 μm`) and flat gradients; single-scale felt caps `δ_max = 4.50 μm` vs. `12–13 μm` inter-tow coatings |
| `park1994-krict-propane` *(M5)* | Park et al., *Korean J. Mater. Res.* 4(3) 1994 (`KoreaScience:JAKO199411920332295`, KRICT/KAIST/ADD, South Korea) · 8 $L_8$ runs / 64 2-mm slice spatial pts · `C₃H₈/N₂` (`900/1100 °C`, `5/50 Torr`, `100 h`) | `propane-ts-bosanquet` (`RMSE 0.1373`) cuts `legacy` bulk error (`0.1800`) by 24%; M4 `reconcile-outlet` rescues low-flow `No. 6` carbon imbalance **`4.4626% → 2.92e-10%`** (`failedSteps=0`, identical `ρ=1.5339`) | All models overpredict bulk densification (`+0.02..+0.33 g/cm³`), invert `No. 5` vs. `No. 1` rank, and overshoot `1100 °C` crust contrast (`+0.20..+0.27` vs. `+0.042..+0.054 g/cm³`); also surfaced & fixed 3D unheated resistance convergence (`SOLVER_3D_RESISTANCE_NO_HEATER`) |
| `sohda1997-tanso-methane` *(M5)* | Sohda & Diefendorf, *TANSO* 1997 (`10.7209/tanso.1997.153`, Nippon Oil Japan / Clemson Univ. USA) · 9 cases (6 axial profiles = 45 spatial pts + 3 rayon felt runs) + 4 MS checkpoints · Pure `CH₄` (`1100–1400 °C`, `2–50 Torr`) | Inside `1300 °C` rayon felt, frozen M3 jumps from `legacy` `0.474 (-66.2%)` to **`0.989–1.144 g/cm³ (-22.0%..-8.7%)`** (`1.236 g/cm³`, `-0.8%` at $r_f=3.5\text{ }\mu\text{m}$ vs. `1.245` GT); `50 Torr` wall peak jumps `32×` (`5.75` vs. `0.18 μm/h`) | All 5 models underpredict `1100 °C` (`-83%..-96.5%`), M3 overshoots `1400 °C` (`OOW`, `+44.6%..+68.3%`) due to missing soot/tar sink, and `1250 °C / 6 kPa` table clamps + zero non-porous graphite-wall initiation yield `2–7%` vs. `50–90%` measured MS `CH₄` conversion |

- **Cache-Preserving Backend Bilingual Localization (`Accept-Language: en | zh-CN`)**: All `/api/*` JSON payloads, SSE progress/error streams, and HTTP 400/401/403/404/422/429/500 responses negotiate locale via `Accept-Language` (with `Content-Language` and `Vary: Accept-Language`, optional top-level `locale` override, and default `"zh-CN"` preserving 100% backwards compatibility). Pure Copy-on-Write post-cache localization (`backend/cvi_sim/i18n_backend.py`) never alters `make_cache_key()` or mutates cached dicts (`< 1 ms` LRU cache hit across `en` / `zh-CN` toggles), keeps `sensors[].label`/`id` canonical for UI state stability, and emits additive structured warning/issue codes (`warningEntries`, `windowIssueEntries`, `solverWarningEntries`) for `0 ms` client-side re-localization.
- **Hardened Industrial Multi-Run Holdout Intake (`POST /api/calibrate/multi` & `intake_audit` CLI)**: Enforces case/whitespace-insensitive `runId` uniqueness, cross-split `specimenIds`/`batchId`/fingerprint leakage checks, physical `finalLayerDensities` bounds and upfront layer-count checks, cross-split gas/model consistency, porous-volume fast-surrogate guards, and species-convergence/carbon-imbalance gating on `usable` and `ci95`. Validate campaign JSON files before submission with `python -m backend.cvi_sim.intake_audit examples/furnace-campaign.synthetic.json [--strict]`.

### 3D Layout Audit & Industrial Furnace Calibration Workflow

All seven built-in layouts are accompanied by [3D numerical verification and external experimental records *(in Chinese)*](docs/research/validation-and-calibration.md#排布复核与外部实验记录). Run `python -m examples.layout_audit --grid standard --model local` to inspect layer density, conservation, and loading volume across layouts. Keeping default volume bias within `0.12%` does not imply mesh-independent density fields, nor does single-specimen sectioning validate multi-piece stacked industrial loads.

When working with real industrial furnace campaigns, first reconstruct loading and operating schedules, download the [synthetic campaign template](examples/furnace-campaign.synthetic.json) (`schemaVersion: "cvi-campaign-v1"`) under **Calibration → Multi-Run Calibration & Blind Testing**, replace it with measured QC data split by furnace run into `trainingRuns` and `holdoutRuns` (converting MFC readings to STP `273.15 K / 101.325 kPa` and setting `isSynthetic: false`), audit it locally with `python -m backend.cvi_sim.intake_audit <campaign.json> --strict`, and submit to inspect both error sets, 95% confidence intervals (`ci95`), and `intakeAudit` telemetry without overwriting the active case. **This repository contains no certified industrial furnace accuracy dataset.**

---

## Quick Start

### 1. Local Development / Single-Origin Deployment (Recommended)

Requires **Node.js 22+** (Node.js 22.6+ for built-in TypeScript test execution) and **Python 3.12**. From the repository root:

```bash
# Install frontend dependencies and build static bundle
npm ci
npm run build

# Install backend dependencies and start single-origin FastAPI server
python -m venv .venv
source .venv/bin/activate  # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r backend/requirements.txt
python -m uvicorn backend.app:app --host 127.0.0.1 --port 8000
```

Open `http://localhost:8000/` for the full multiphysics workbench (append `?lang=en` or `?lang=zh-CN` to force a locale per session). For frontend hot-reload during development, run `npm run dev` in parallel (`vite.config.ts` proxies `/api` to `127.0.0.1:8000`).

On first run, start from a quick preset on the `fast` grid, verify layer density and carbon balance under **Results**, then compare grids and time steps under **Studies**. If BLAS thread oversubscription slows solves, set `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1` before starting `uvicorn`.

### 2. Docker Compose

```bash
docker compose up --build -d
```

Compose exposes port `8000` with a `/api/health` healthcheck. Default local mode allows anonymous compute; before any public deployment, restrict network access and enable authentication rather than exposing the default service directly. `openfoam-worker` belongs to the optional `production` profile and is not started by the command above.

### 3. Offline Single-File Build

```bash
npm run build:offline
```

Outputs `dist-offline/index.html` bundling Three.js, styles, fonts, the bilingual `EN / ZH` dictionaries (`?lang=en|zh-CN` and top-bar switcher work fully offline), and the WebWorker surrogate kernel for direct opening in any modern browser with zero backend required.

---

## Environment Variables

| Variable | Default | Description |
|---|---|---|
| `CVI_MAX_CONCURRENT_JOBS` | `2` | Maximum concurrent backend FVM solver threads (range `1..8`) |
| `CVI_MAX_PENDING_JOBS` | `4` | Additional queued request capacity (range `1..16`) |
| `CVI_CACHE_SIZE` | `24` | Max simulation result LRU cache entries (range `0..128`) |
| `CVI_LOG_LEVEL` | `INFO` | Python logging level |
| `CVI_BENCHMARK_SERIAL` | unset | Set to `1` to run literature benchmarks serially in process-constrained environments (does not affect scores) |
| `CVI_REQUIRE_AUTH` | Auto from auth config | Set to `1`/`true` to require sign-in before submitting compute jobs (requires configured authentication) |
| `CVI_CORS_ORIGINS` | Local Vite/FastAPI origins | Comma-separated allowed CORS origins (may be explicitly set to `*`) |

For cloud / production deployment variables (`GOOGLE_CLIENT_ID`, `GOOGLE_CLIENT_SECRET`, `AUTH_SESSION_SECRET`, `DATABASE_URL`, `BLOB_READ_WRITE_TOKEN`, `CVI_USER_MAX_CONCURRENT_JOBS`, `CVI_ADMIN_EMAILS`, `CVI_OPENFOAM_WORKER_URL`, `PUBLIC_BASE_URL`), see the [Vercel & Production Deployment Guide *(in Chinese)*](docs/deployment/vercel-and-production.md).

---

## Backend API Endpoints

FastAPI serves interactive docs at `/docs` and OpenAPI schema at `/openapi.json`. All `/api/*` endpoints support `Accept-Language: en | zh-CN` localization (returning `Content-Language` and `Vary: Accept-Language`, defaulting to `"zh-CN"`, using Copy-on-Write post-cache localization for `< 1 ms` cache hits across language switches). Python client and Jupyter examples live in `examples/`.

- **Health, Telemetry & Audit**:
  - `GET /api/health`: Service version, uptime, active job count, LRU cache stats, queue mode, and engine capabilities.
  - `GET /api/metrics` & `GET /api/metrics/prometheus`: Cumulative simulation/sweep counts, cancellation/failure counts, mean solve latency, cache hit rate, and Prometheus exposition metrics.
  - `GET /api/audit/logs`: RBAC audit log entries (admin role when auth is enabled).
- **Authentication (Google OAuth 2.0)**:
  - `GET /api/auth/me`, `GET /api/auth/google/login`, `GET /api/auth/google/callback`, `POST /api/auth/logout`: Session inspection, PKCE Google sign-in, callback, and logout.
- **Coupled Simulation & Streaming**:
  - `POST /api/simulate` & `POST /api/simulate/stream`: Synchronous JSON (`X-Cache: HIT|MISS`) or SSE streaming coupled FVM solve with cooperative client-disconnect cancellation.
- **Parameter Sweeps & Multi-Objective Optimization**:
  - `POST /api/sweep` & `POST /api/sweep/stream`: Synchronous or SSE point-by-point parameter sweep with Pareto scoring recommendations.
  - `POST /api/optimize`: Surrogate-assisted multi-objective Pareto optimization.
- **Verification & Uncertainty Studies**:
  - `POST /api/mesh-study`: Runs `fast`/`standard`/`fine` meshes at fixed conditions, returning terminal metrics and GCI when estimable.
  - `POST /api/time-study`: Compares 4/8/16 macro steps on a fixed mesh for density, gain, crusting ratio, and conservation diagnostics.
  - `POST /api/uncertainty`: Latin hypercube sampling (LHS) over input ranges, returning mean/layer density quantile bands and terminal Spearman rank correlations.
- **Literature Validation, Independent Blind Testing & Calibration**:
  - `GET /api/validation/benchmarks` & `POST /api/validation/run`: Literature case catalog and fixed/trial regression output. In **Results → Studies**, run `CVI-7/1` on the `standard` grid and export JSON (`CVI-7/1` scores mean gain error, worst endpoint, radial RMSE, and carbon balance separately; see [Fixed Acceptance & Commands *(in Chinese)*](docs/research/validation-and-calibration.md#固定验收协议-cvi-71)).
  - `GET /api/validation/blind-catalog` & `POST /api/validation/blind`: Read-only catalog (including the `gapLedger`) and frozen-parameter runner for all **6 verified independent blind datasets** (`jeong2019-kicet`, `nam2020-vast`, `benzinger1998-1999-part23`, `vignoles2012-lcts-propane`, `park1994-krict-propane`, `sohda1997-tanso-methane`; 45 cases, 125 spatial readings, 15 propane cases; always `scorecard=None`), with client-disconnect/Abort cancellation (`HTTP 499`) and automatic skipped rows for methane-only M3 presets on propane datasets. See [Independent GT Registry](docs/research/independent-gt-registry.md).
  - `POST /api/calibrate` & `POST /api/calibrate/multi`: Single-factor `kineticScale` fit or regularized multi-parameter calibration with 95% confidence intervals (`ci95`), furnace-isolated blind holdout testing, and hardened leakage/bounds/species-convergence intake guards (`intakeAudit`). Pre-validate JSON files locally with `python -m backend.cvi_sim.intake_audit examples/furnace-campaign.synthetic.json [--strict]`; see the [synthetic request template](examples/furnace-campaign.synthetic.json) and [furnace workflow notes *(in Chinese)*](docs/research/validation-and-calibration.md). Synthetic data does not represent measured accuracy.
- **Custom Mechanisms**:
  - `POST /api/mechanism/check`: Validates inline Cantera YAML (`{yaml, gas, carrier}`); at runtime source text is stored in `config.mechanismYaml`.
- **Background Jobs**:
  - `POST /api/jobs`, `/api/jobs/mesh-study`, `/api/jobs/uncertainty`, `/api/jobs/optimize`: Submit background simulation, study, or optimization jobs.
  - `GET /api/jobs`, `GET /api/jobs/{job_id}?result=true`, `DELETE /api/jobs/{job_id}`: List persisted jobs, poll progress/results, or request cancellation. Default in-process queue differs from persistent cloud queues (Vercel Queues + Postgres/Blob) and does not resume in-memory tasks after restart.
- **OpenFOAM Extension**:
  - `GET /api/openfoam/status` & `POST /api/openfoam/export-case`: Inspect OpenFOAM + Cantera runtime availability and export a runnable OpenFOAM v2406 + Cantera case tarball.
- **Lossless Field Artifacts**:
  - `GET /api/artifacts/{artifact_id}/meta`, `/slice`, `/line`, `/vtu`: Retrieve full-resolution artifact metadata, 2D slices, 3D line probes, and ParaView VTK XML (`.vtu`) files.
- **Thermo-Mechanical Analysis**:
  - `POST /api/mechanics/analyze`: One-way thermo-mechanical cooling stress and warpage analysis from densified fields.
- **Factory Digital Twin (PLC Replay)**:
  - `POST /api/twin/parse-plc`, `POST /api/twin/replay`, `GET /api/twin/runs`, `DELETE /api/twin/runs/{run_id}`: Parse industrial furnace PLC CSV logs into process segments, replay against QC measurements, and manage archived runs.

### Extended Modeling & Field Data Notes

- Process segments use piecewise quasi-steady boundary conditions with temperature ramps sampled at macro coupling steps. Pre-segment vertical flipping supports symmetric loads; surface crust stripping resets outer grid layers to initial felt density while preserving geometry and skeleton.
- Permeability and diffusivity support diagonal multipliers along the furnace axis and transverse plane. STL and online-workbench STEP imports accept centered closed triangle meshes and perform fractional voxelization on the 3D grid. STEP units are read from the file and converted to millimeters in the browser via [occt-import-js](https://github.com/kovacsv/occt-import-js/tree/0.0.23) (LGPL-2.1).
- VTU exports use the resampled Cartesian visualization grid with coordinates in meters; mesh studies always run on the native solver grid. Run records capture parameter hashes, solver version, mesh tier, and calibration provenance.
- HTML engineering reports preserve viewport screenshots and active language (`en` / `zh-CN`), PDF output uses browser printing, and Word export provides editable prose and data tables in the same active language.
- Custom Cantera YAML gas-phase mechanisms can be imported under **Process → Custom Gas-Phase Mechanism** (see [methane mechanism demo](examples/methane_mechanism_demo.yaml)). Files must define a single inline ideal-gas phase matching the active precursor, transported species, and carrier gas. Surface deposition remains on the built-in model; custom mechanisms require re-validation.
- Optional 3D surface-to-surface radiation treats voxel boundaries as diffuse gray surfaces, computes view factors via 48 cosine-weighted rays with reciprocity and row-sum enforcement, and solves radiosity iteratively. Gas cavities are transparent, furnace walls sit at the process setpoint, and inlets/outlets sit at `300 K`; porous felt interiors retain the Rosseland radiative-conductivity approximation.
- Two-scale mode applies to constant-condition flat single-layer or stacked preforms: the reactor solves only the initial steady gas field, each slab updates reaction, diffusion, and porosity across 48 thickness control volumes, and volume-conserving projection maps fields back to the furnace grid. Local slabs assume symmetric two-sided concentration boundaries and equivalent carbon sources; gas-field feedback from densification requires coupled mode.
- Two-scale outlet carbon flux is estimated from initial reactor outlet flux minus the change in preform carbon uptake, preserving the initial reactor carbon balance defect. The built-in methane passive tracer is counted in outlet carbon and does not identify specific byproduct species.
- Two-scale playback computes carbon utilization from actual frame-to-frame deposited mass over supplied carbon; the initial frame and API terminal summary report the instantaneous deposition-to-supply rate ratio.

---

## Automated Testing

```bash
# Frontend typecheck + unit tests (including bilingual i18n integrity) + standard & offline builds
npx tsc --noEmit && npm test && npm run build && npm run build:offline

# Full backend pytest suite (runs real multiphysics solves; may take several minutes)
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CVI_BENCHMARK_SERIAL=1 python -m pytest -q

# Targeted M0–M5 acceptance, convergence, STP, M3/M4 physics, blind GT, backend i18n, intake & 3D mesh regression
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CVI_BENCHMARK_SERIAL=1 python -m pytest -q \
  tests/backend/test_fixed_acceptance.py \
  tests/backend/test_li2008.py \
  tests/backend/test_species_convergence.py \
  tests/backend/test_boundary_consistency.py \
  tests/backend/test_m3_microstructure_kinetics.py \
  tests/backend/test_3d_volume.py \
  tests/backend/test_layout_audit.py \
  tests/backend/test_m4_validation_and_physics.py \
  tests/backend/test_m5_blind_gt_and_i18n.py

# Pre-flight industrial furnace campaign intake audit CLI (normal dry-run vs. --strict gate)
python -m backend.cvi_sim.intake_audit examples/furnace-campaign.synthetic.json

# P0–P3 V&V, OpenFOAM case export & Vercel deployment unittest gate (matches CI)
python -m unittest \
  tests/backend/test_p0_physics_and_calibration.py \
  tests/backend/test_p1_openfoam_and_artifacts.py \
  tests/backend/test_p2_production_loop.py \
  tests/backend/test_p3_platform_and_vercel.py -v
```
