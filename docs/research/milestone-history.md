# CVI Lab Research Milestone History & Technical Notes (M0–M10)

This archive preserves the detailed milestone-by-milestone engineering evolution, numerical ablation tables, and extended solver modeling notes moved out of the top-level `README.md` / `README.zh-CN.md` so that the project landing page stays concise and user-focused.

For full independent-journal blind ground-truth cards and excluded-candidate records, see [independent-gt-registry.md](independent-gt-registry.md). For fixed `CVI-7/1` acceptance and `Li 2008` cross-condition transfer methodology, see [validation-and-calibration.md](validation-and-calibration.md).

---

## M0 — Frozen Baseline (`CVI-7/1`) & `Li 2008` Transfer

- **Fixed Acceptance Protocol `CVI-7/1`**: 7 single-preform proxy cases from 3 papers (`Benzinger 1999` ×3, `Tang 2018` ×1, `Li 2006` ×3) on `standard` grid, 4 macro steps, fixed species iterations, `legacy` microstructure/kinetics, isotropic transport, `inletControlMode="flow"`, nominal `kineticScale=1.0`, zero fitting.
  - Mean Abs. Gain Error: `9.14%` (engineering target `≤10%`, stretch `≤5%`)
  - Max Endpoint Abs. Gain Error: `20.36%`
  - Li 2006 Max Radial RMSE: `0.2852 g/cm³` (feed H₂ dual-site trial `0.0829`; local temp–H₂ saturation trial `0.0468`, development-split only)
  - Max Cumulative Carbon Imbalance / Inlet Carbon: `0.547%`
- **Li 2008 Cross-Condition Transfer**: Two initial fiber volume fractions (`7.1%`, `14.2%`), 11 mean-density readings, 28 axial slice readings across 5 boundary configurations (`proxy`, `sealed-2mm`, etc.). Local temp–H₂ trial yields `30 / 90 h` profile RMSEs of `0.1971 / 0.0844 g/cm³` on `standard` 8-step runs.
- **Bit-exact baseline guarantee**: All M1–M10 extensions are strictly opt-in; default `CVI-7/1` (`fixed, nominal, legacy`) remains bit-exact (`MAX_ABS_DIFF = 0.0`).

---

## M1 — Opt-In Nonlinear Adaptive Species Convergence

- Setting `speciesConvergenceMode="adaptive"` (`speciesRtol=1e-3`, `speciesMaxIterations=40`, recommended lagged under-relaxation `ω=0.7`) solves coupled nonlinear species transport to tolerance per macro step, exposing per-step residual telemetry and explicit failure states (`max_iterations`, `oscillating`, `diverging`, `non_finite`).
- Default `"fixed"` mode preserves bit-exact `CVI-7/1` invariance (`9.1440% / 20.3579% / 0.2852 / 0.5468%`).

---

## M2 — Unified STP & Inlet Boundary Consistency Audit

- Standardizes gas/flow conversions to strict STP (`273.15 K`, `101.325 kPa`, `R = 8.314462618 J/(mol·K)`, `Vm = 22.41397 L/mol`).
- Enforces mutually exclusive `inletControlMode` (`"flow"` SLM vs. `"velocity"` m/s with explicit temperature and area bases).
- Emits `boundaryAudit` telemetry reporting nominal vs. open-grid area, occlusion status, `T_in` vs. `T_set`, `u_in` vs. `u_hot`, discrete-vs.-analytical mass/carbon inflow error, and outlet tangential flow fraction.

---

## M3 — Opt-In Microstructure & Reaction Kinetics Trials

*(Coupled Python FVM built-in methane only; excluded from `CVI-7/1` scoring)*

- **`microstructureModel`**: `ts-bosanquet` (Tomadakis–Sotirchos dual tortuosity + Tomadakis–Robertson permeability + `fiberOrientation` anisotropy tensor: `isotropic`, `planar-xy`, `axial-y`, `cylindrical-radial`) and experimental `rikvold-stell-ts`.
- **`kineticsModel`**: `m3-lh-saturated` (Tier 1 Langmuir–Hinshelwood saturation) and `m3-lh-pathway` (Tier 2 pathway kinetics, achieving `0.0000 g` passive byproduct on `A0` and 3D layouts).
- **Li 2008 `sealed-2mm A0` (8 steps, M1 adaptive `ω=0.7`)**: `M3-J1-rad` (`ts-bosanquet + m3-lh-saturated + cylindrical-radial`) cuts `14.2%` RMSE `0.1508 → 0.0558 g/cm³` (`p90`: `0.1218 → 0.0678`); `M3-J2-rad` (`ts-bosanquet + m3-lh-pathway + cylindrical-radial`) reaches `14.2%` RMSE `0.0414 g/cm³` (`p90` `0.0726`).
- **Trade-offs**: Both models worsen `A0 7.1%` RMSE (`0.0822 → 0.1287 / 0.1432 g/cm³`) and sit at `10.17% / 11.52%` `CVI-7/1` mean gain error without M4-P3.

---

## M4 — 3D Discretization, Conservation & High-Fidelity Opt-In Physics

- **M4-A — 3D Thermal Boundary, Mirror Symmetry, Tube Subgrid & Sub-Step Conservation**:
  - Default 7 layouts × 3 grids keep felt volume bias `≤ 0.12%` (worst `-0.1169%`). Support-post snapping restores exact `x`-mirror symmetry on `rack fine` (`mirrorMaxAbsRhoX: 0.0107 → 0.0000 g/cm³`), and dominant-layer voxel ownership prevents thin-gap (`gap < dy`) missing layers.
  - `thermalBoundaryMode="danckwerts-pid"` replaces the 3D Dirichlet `300 K` inlet radiative sink (`4.9–8.3 kW`) with Danckwerts convective enthalpy inflow, restricts opaque-to-gas interface conduction to `k_base` with heater-area scaling, adds hot-zone PID (single and 3-zone), and aligns `tube` thin-wall subgrid thresholds (`wall < dx`, reducing `fine → ultra36` jump from `+3.37–4.18%` to `+1.22–1.34%`). On 3D `rack`/`staggered`, `standard → fine` gain shift and max same-layer density difference drop from `+2.7–5.5% / 0.034–0.045 g/cm³` to `-1.12%..+0.38% / 0.0061–0.0103 g/cm³`.
  - `substepConservationMode` (`"reconcile-outlet"` / `"pfr-damped"`) reconciles sub-step solid uptake against outlet flux without masking instantaneous PDE residuals, cutting 4-step 3D `tube` `rikvold-stell-ts` cumulative carbon drift from `1.147% → 0.00007%`.
  - **Cartesian grid limit**: Sub-cell horizontal channels (`rack 18.8 mm`, `staggered 16.6 mm`, `annular 13.3 mm`) and `7.2 mm` trays remain smaller than `fine` (`21.4 mm`) voxels; resolving them requires OpenFOAM or body-fitted meshes.
- **M4-P2 — Percolation-Consistent Pore Closure (`rikvold-stell-ts`)**: Harmonizes reactive $S_v$ and CH₄ activation closure to $\varepsilon_{\text{close}} = \max(0.06, \min \varepsilon_p)$ via Hermite smoothstep (`band = 0.04`), cutting `A0 p90` RMSE by `51–54%` (`0.1395 → 0.0644` / `0.1235 → 0.0601 g/cm³`) and `CVI-7/1` mean gain error from `14.68% → 11.28%`.
- **M4-P3 — Texture–Density Coupling (`textureDensityModel="zhang2002-h2-ch4"`)**: Cooperative local $p_{\text{H}_2}/p_{\text{CH}_4}$ and $p_{\text{H}_2}$ chemisorption law when `textureDensityCoupling=True`, cutting `CVI-7/1` `M3-J1-rad` `meanGain` `10.17% → 6.11%` and `Li 0 kPa` radial RMSE `0.075 → 0.003 g/cm³`. Regime-scoped strictly to methane ICVI in `~1050–1120 °C, 15–35 kPa`.
- **M4-P1 — Experimental Molar-Expansion / Stefan Flow (`molarExpansionFlow=True`)**: Darcy-percolation-gated chemical molar expansion in flow continuity relaxes `c_sum / c_ideal` from `1.24–1.26 → 0.996–1.015` (2D) and `1.09–1.15 → 1.02–1.07` (3D) with exact FVM carbon conservation (`~1e-12%` 2D, `< 2e-4%` 3D), at ~3.5× runtime overhead and degraded `A0 7.1%` RMSE.

---

## M5 — Independent Blind GT Suite, Bilingual Backend & Industrial Intake

- **6 Verified Independent-Journal Blind Datasets (`split="blind"`, `scorecard=None`, zero fitting)**: **45 reproducible cases** (`35` strictly independent-lab across 5 labs; `33` excluding ceramic/foam stress tests), **125 spatial readings** (`80` fibrous preform interiors + `45` axial annular wall), and **15 propane cases** (`jeong2019-kicet`, `nam2020-vast`, `benzinger1998-1999-part23`, `vignoles2012-lcts-propane`, `park1994-krict-propane`, `sohda1997-tanso-methane`).
- **Cache-Preserving Backend Localization (`backend/cvi_sim/i18n_backend.py`)**: Pure Copy-on-Write post-cache localization for `Accept-Language: en | zh-CN` (`Content-Language`, `Vary: Accept-Language`, `< 1 ms` LRU hits across language switches, canonical `sensors[].label`/`id`, structured warning codes for `0 ms` frontend re-localization).
- **Industrial Multi-Run Holdout Intake (`POST /api/calibrate/multi` & `intake_audit` CLI)**: Enforces case/whitespace-insensitive `runId` uniqueness, cross-split `specimenIds`/`batchId`/fingerprint leakage checks, explicit geometry/process fields, STP gas basis, layer bounds, and convergence/carbon gating on `usable` and `ci95`.

---

## M6 — First-Principles Propane Kinetics, High-T/Low-P Methane Soot & Graphite Wall

*(Zero blind fitting; zero runtime Cantera dependency via statically embedded NumPy tables)*

- **M6-A — C/H-Conserving Propane Pathway (`kineticsModel="m6-propane-pathway"`, `m6_propane_kinetics.py`)**:
  - Restores active `C₂H₂` in a 5-species (`C₃H₈, C₂H₄, C₆H₆, H₂, C₂H₂`) CRECK C1–C3 HT + Norinaga + M3 LH network (`max |Eν| = 0`), slashing H-atom imbalance from `0.37–23.4% → ≤ 1.36e-8%` (2D) / `≤ 7.14e-5%` (3D).
  - Blind results: Vignoles 2012 5-preform border MAPE `65.94% → 39.45%` (`ts`) / `39.05%` (`rikvold`), positive gradient sign `3/5 → 5/5`, `950 °C` foams `F1/F2` `2.89/4.13 → 7.54/13.75 μm` (`ts`) / `8.09/15.57 μm` (`rikvold`); Park 1994 Spearman $r$ `0.5422 → 0.6747` (`rikvold` RMSE `0.1378 → 0.1277 g/cm³`).
- **M6-B — High-$T$/Low-$P$ Methane Soot & Hot Graphite Wall (`kineticsModel="m6-high-t-soot"`, `wallReactionMode="graphite-wall"`, `m6_methane_kinetics.py`)**:
  - Conditionally unlocks `800–1450 °C` and `0.25–100 kPa`; fixes a legacy adiabatic `158 K` GRI-3.0 table self-cooling artifact; couples verbatim Leung–Lindstedt–Jones (1991) soot aerosol nucleation/coagulation/growth + LH H₂ inhibition + `C₆H₆` condensation with exact 4-channel carbon conservation (`< 3.5e-11%` 2D / `< 2.9e-4%` 3D) and mesh-independent geometric hot graphite wall reactions.
  - Blind results: Sohda 1997 3A 45-pt RMSE `3.860 → 2.431 μm/h` (`-37.0%`; `T1400-P20Torr` `4.941 → 0.874 μm/h`), 3B rayon felt captures `1300 → 1400 °C` soot-starvation turnover, 3C MS `CH₄` conversion `2–7% → 65–86%`; Nam 2020 RMSE `0.0440 → 0.0431 g/cm³`.

---

## M7 — Coupled Dual-Scale Tow Microstructure & 6-Species Heavy-PAH Soot Kinetics

*(Zero blind fitting; zero runtime Cantera dependency)*

- **M7-A — Dual-Scale Tow + Inter-Tow Macropores (`microstructureModel="m7-dual-scale-tow"`, `m7_dual_scale.py`, canonical `D3_cmt_cc2_ec06`)**:
  - Anchored to Coindreau & Vignoles (*J. Mater. Res.* 2005 Fig. 9) synchrotron X-ray CMT (`φ_f,tow = 0.58`, `L_tow = 150 μm`, `R_bundle,ref = 14.90 μm`), reproducing CC0/CC1/CC2 `S_v = 145.7k / 89.9k / 29.1k` vs. `146k / 102k / 31k m⁻¹` (`solidInventoryDefectG ≤ 1.4e-14 g`, `|ε - (ε_micro + ε_macro)| ≤ 1e-15`).
  - Blind results (with M6-A): Vignoles 2012 breaks the `4.5 μm` single-scale cap (`δ_macro = 12.8–23.8 μm`, `5/5` positive `B > C`, `GradMAE = 3.33 μm`); Park 1994 64-slice `Δρ_S-C` RMSE drops `-38%` (`0.1623 → 0.1000 g/cm³`) and 3D heated box restores `No. 5 > No. 1` (`1.768 > 1.747`).
  - Scope boundary: Built for 2.5D/3D tow preforms and carbon-cloth laminates; unbundled random carbon felts (`Tang / Li`) should remain on `ts-bosanquet` / `rikvold-stell-ts`.
- **M7-B — 6-Species Heavy-PAH (`C₁₆H₁₀`) + Pure PAH-Dimerization Soot (`kineticsModel="m7-high-t-pah-soot"`, `m7_pah_kinetics.py`)**:
  - Adds pyrene (`c6 = C₁₆H₁₀`) from static CRECK `CVICVD_2210` + GRI-3.0 + Norinaga + ABF 2000 + LLJ 1991 + Li 2007/2008 tables (`max |Eν| = 0.0` across 15 reactions, acyclic M-matrix DAG, 2D C/H balance `≤ 5.95e-11%`, 3D `≤ 2.06e-5%`), replacing empirical `C₂H₂` soot nucleation with verbatim neutral pyrene dimerization (`2 C₁₆H₁₀ → 32 C_soot + 10 H₂`).
  - Blind results (`graphite-wall`): Sohda 3A 45-pt RMSE drops another `-17.2%` (`2.431 → 2.013 μm/h`, `-47.8%` vs. M5), 3C `τ = 0.12 s` matches `X_C6H6` within `0.4%` (`5.32e-4` vs. `5.30e-4`), `τ = 0.43 s` lowers `X_C6H6` `2.92×` (`2.40e-3 → 8.23e-4`, matching full 452-species CRECK `7.49e-4`); Nam 2020 improves to `0.0394 / 0.0401 g/cm³` (`Open MAPE 24.52%`); 3D `Tang 2018` improves `4.37% → 3.57%` (`0.0%` soot).
- **12 Frozen Blind Presets**: Expands the read-only blind runner to 12 presets with symmetric `PRESET_METHANE_ONLY` / `PRESET_PROPANE_ONLY` auto-skip routing.

---

## M8 — Propane Heavy-PAH/CH₄-Bypass Kinetics, Pre-Carbonized Laminate Crack Microstructure & Pilot Large-Tube GT

*(Zero blind fitting; zero runtime Cantera dependency; bit-exact M0–M7 invariance `MAX_ABS_DIFF = 0.0`)*

- **M8-A — 7-Species Propane Heavy-PAH ($\text{C}_{16}\text{H}_{10}$) + Slow-$\text{CH}_4$ Bypass + Soot (`kineticsModel="m8-propane-pah"`, `m8_propane_pah_kinetics.py`)**:
  - Solves 7 gas species (`C₃H₈, CH₄, C₂H₄, C₂H₂, C₆H₆, C₁₆H₁₀, H₂`) + 2-eq soot aerosol in a strictly acyclic M-matrix DAG from static `12 × 10` (`800–1450 °C`, `0.25–100 kPa`) CRECK `CVICVD_2210` + GRI-3.0 + frozen M7-B PAH/HACA + verbatim neutral pyrene dimerization (`k_dim = 1.1206e3·T^0.5`, `use_llj_nuc=False`) + CRECK Group 10/8 `k_s6/k_s3` (`163.2×` at `950 °C`, `93.0×` at `1050 °C`, `31.2×` at `1300 °C`) tables (`20` reactions, `maxAbsC = 1.11e-16`, `maxAbsH = 0.0`; 2D C/H `≤ 1.80e-10% / 1.12e-8%`; 3D `≤ 4.39e-5%`; Park `No. 6` `reconcile-outlet` `solidDefectG = -5.33e-15 g`, `cumC = 1.71e-11%`; M4-P1 Stefan `cSum/cIdeal = 0.990–1.018`; `1300 °C` 2D/3D parity `CH₄ 7.27 vs. 7.33%`, `PAH 46.42 vs. 46.40 ppm`, `soot 86.21 vs. 85.41%`).
  - Blind results (`standard` grid): Vignoles 2012 dual-scale macro Border/Center MAPE drops `130.1/533.5% → 88.9/246.7%` (`85.1/242.0%` wall, `GradMAE 3.33 → 2.78 μm`, `P5-3` `23.8/20.2 → 14.0/8.3 μm` vs. exp `13/3`); `950 °C` foams on `ts-bosanquet` drop MAPE `66.3% → 44.4%` (`F2 = 24.2 μm`); Park 1994 All-8 RMSE drops `-35%` on `ts` (`0.1454 → 0.0946`, MAE `-45%`), `-32%` on `dual` (`0.2083 → 0.1409`, 64-slice `Δρ_S-C` `-38%` to `0.0619 / 0.0608`), and `-28%` jointly with M8-B (`0.1978 → 0.1435 / 0.1428`, `Δρ_S-C` `0.0730 / 0.0717`). Ablations confirm both `c_ch4` and PAH/soot are necessary (omitting `c_ch4` triggers unphysical `0% CH₄` and runaway soot).
  - Honest limits: 0D mid-to-heavy soot runs `~1.5–2×` above 452-sp CRECK `BIN1+` due to `C10–C14` lumping into `C₁₆H₁₀`; Park `900 °C` (`No. 1/2`) still overshoots across all 3 microstructures (depressing Spearman $r$); short-$\tau$ foam `F1` (`0.2 s`) misses early naphthalene (`C₁₀H₈`).
- **M8-B — Pre-Carbonized Cloth-Laminate Shrinkage-Crack Microstructure (`microstructureModel="m8-laminate-crack"`, `m8_laminate.py`)**:
  - Anchored strictly to 4 independent primary studies (zero Park/Nam fitting): Alghamdi et al. (2013/2014/2019, char-filled intra-tow void `1.8%` vs. `18.6%` macro-cracks), Lavaggi & Advani (2025/2026, air Klinkenberg $b = 3.55\text{ kPa} \Rightarrow H_{c0} = 11.46\text{ μm}$, $f_{\text{sheet}} = 2.19$, predicted $K_\parallel = 2.54\times 10^{-13}$ vs. `2.80e-13 m²` and $K_\perp = 4.59\times 10^{-14}$ vs. `4.60e-14 m²`), Vorel/Šejnoha/Tomková (2013, residual closed porosity $\varepsilon_{\text{closed,lam}} = 0.08$, tapered-slit stereology verified to `1.71e-13`), and Wittel/DLR (2003). Exact conservation (`|solidDefectG| ≤ 5.3e-15 g`, 2D/3D parity `0.161%`, `failedSteps = 0`).
  - Blind results & strict scope guard: Cuts Nam 2020 `≥ 60 kPa` plateau overshoot by **`70–93%`** and achieves best All-9 $\rho$ RMSE (**`0.0382`** iso / **`0.0374`** `planar-xy` vs. `0.0440` `m3-lh-pathway`); improves Park 1994 64-slice `Δρ_S-C` (`0.0730 / 0.0717` with `m8-propane-pah`; `0.0652` & Spearman $r = 0.8434$ under `legacy`). **Strictly scoped to 1st-carbonized cloth laminates (`ε₀ ~ 12–35%`)**: emits `WINDOW_M8_LAMINATE_HIGH_POROSITY_OOW` at $\varepsilon_0 > 0.45$ and MUST NOT be used on raw felts (`CVI-7/1` explodes to `49.7%`), foams (`212.7%`), or raw 2.5D tows (`m7-dual-scale-tow`).
- **M8-GT — 8 Blind Datasets / 55 Cases / 138 Spatial Readings / 17 Frozen Presets**:
  - Promotes **`burgio2014-enea-pilot-methane`** (ENEA Italy, `10.3221/IGF-ESIS.30.10`, Diamond OA, `digitizedFlag=false`, pilot `ID = 300 mm, H = 700 mm`, `25% CH₄/75% H₂`, 3 runs / 6 direct tabular Inner & Outer PyC rates, closing pilot `large_tube_experimental` `3/3` with explicit `preform_dims_from_ref10` & Fig. 6 He-skeletal caveats while exposing `5–30×` underprediction under `75% H₂`) and **`sohda1998-tanso-part2-gap-flow`** (`10.7209/tanso.1998.109`, `same-lab-extension`, 400-DPI Fig. 8 `9 mm @ 270 sccm` vs. `15 mm @ 450 sccm` gap scaling at `1300 °C`, 7 wall points isolating $V/S$ soot-turnover scaling). Appends `M8-EX-01`..`M8-EX-13` (34 total excluded audit entries); industrial `multilayer_furnace` (`0/3`) and `industrial_blind` (`0/10`) gaps remain honestly open.

---

## M9 — Harmonized 2-Tier PAH ($\text{C}_{10}\text{H}_8 + \text{C}_{16}\text{H}_{10}$), Linear Graphitic Soot & CRECK Surface Kinetics

*(Zero blind fitting; zero runtime Cantera dependency; bit-exact M0–M8 invariance `MAX_ABS_DIFF = 0.0`)*

- **M9-A — 7-Species Methane CRECK 2-Tier PAH + Direct C1 + Graphite-Wall Radical Kinetics (`kineticsModel="m9-methane-creck-pah"`, `m9_methane_creck_kinetics.py`)**:
  - Separates 2-ring naphthalene (`c_a2 = C₁₀H₈`, `lightPah`, Fuller $V_F = 140.88$) from 4-ring pyrene (`c6 = C₁₆H₁₀`, `heavyPah`) + 2 soot moments across 27 C/H-conserving reactions (`max |Eν| = 1.11e-16`) from 19 static CRECK `CVICVD_2210` + verbatim `CVICVD_2210.surface` arrays (`800–1450 °C`, `0.25–100 kPa`, feed-$\text{H}_2$ multipliers): adds direct C1 deposition (`K_S1`), verbatim armchair `C₁₀H₈/C₆H₆` ratio (`0.696581`) + collision-kinetic `C₁₆H₁₀` ratio (`0.621415`), graphite-wall radical initiation (`V_W_ACT`, active only on `wallReactionMode="graphite-wall"`), linear graphitic `k_s5 * A_s` soot growth (eliminating `1,060×` flame-LLJ runaway on `Burgio CVI3`: `55.9% → 6.5%` vs. CRECK `5.5%`), and Heron damping (`om_bi = min(ω, 0.55)`) fixing `100 kPa` `benzinger1999-felt-i/ii/iii` (`fail 9 → 0`, `24–25` iters). Exact 2D/3D conservation, M4-P1 Stefan (`instC ≤ 3.65e-12%`, `cumC = 1.45e-12%`), and `CVI-7/1` sanity (`Li 2006 -3.2%/-9.9%/-6.0%`, `Tang 2018 3D +9.1%`, `failedSteps = 0`).
  - Blind results (`standard` grid, `graphite-wall`): `Jeong P5 (95% H₂)` jumps **`11.6×`** (`0.76 → 8.84 nm/h`, `P100 = 154.5`, ratio `137.8× → 17.5×`); `Burgio CVI1/2/3` jumps `9.5×/3.1×/3.7×` (`0.0057 / 0.0482 / 0.1786 μm/h`, `fine` grid resolves `2.3×` outer choke `p10/p95 = 0.612/1.041`); `Sohda 3B` reproduces exact `1300/1400 °C` turnover (`1.301 → 1.226 g/cm³`, `31.1%` soot); `Sohda 98` lifts `2T` `10×` (`0.31`) & `10T` `2.1×` (`1.34`, within `5%` of CRECK `1.41`); `Benzinger II/III` beats M3 & M7 on all 4 metrics (`p2End 100.8% → 84.1%`).
  - Honest falsifications & trade-offs: Full 452-sp CRECK + verbatim surface falsifies `Sohda 1998` `15/9 = 1.96×` (`10T`) & `0.52×` (`20T`), predicting `0.99×/1.02×`; `Burgio CVI1` hits a hard CRECK ceiling (`0.005–0.017 μm/h`) and `CVI3` evaluator caps at `eps_floor = 0.06 → 0.1786 μm/h`; explicit `CH₃*` (`V3A`) was rejected due to high-$S_v$ felt quenching; dense `Nam 2020` (`allRMSE 0.0606`) & OOW `Sohda 3A 1400 °C` (`4.824 μm/h`) trade off against M7/M8-B.
- **M9-B — 8-Species Propane 2-Tier PAH + Pyrolytic Soot + Low-$P$ Edge/Basal H₂ Kinetics (`kineticsModel="m9-propane-2tier-pah"`, `m9_propane_2tier_kinetics.py`)**:
  - Solves 8 gas species (`C₃H₈ → CH₄ → C₂H₄ → C₂H₂ → C₆H₆ → C₁₀H₈ → C₁₆H₁₀ → H₂`) + 2-eq pyrolytic soot across 26 reactions (`max |Eν| = 1.11e-16`) from 8 static `12 × 10` CRECK tables + radical-bath `K_CH4_BATH`, linear graphitic soot growth (**slashing 20-pt 0D CRECK soot MAE `4.0×`: `16.30% → 4.08%`**, `x_CH4 1.92% → 1.35%`, 41-pt `A2 = 0.33%`), verbatim Li et al. (2008 Table 1) pressure-invariant ratio H₂ inhibition (`li-ratio-pi`) on edge species, and basal-plane $\pi$-$\pi$ pyrene stacking (`I_6 = 1.0`, Zacharia et al. 2004, `10.1103/PhysRevB.69.155406`). Full 3D heated/unheated Park parity (`No. 5 > No. 1` preserved on `dual` & `laminate`; unheated `1.3400` exact), High-$T$ `950–1400 °C` non-runaway onset (`0.01% → 69.68%`), M4-P1 Stefan (`cSum/cIdeal = 0.990–1.010`), and Park `No. 6` `reconcile-outlet` (`cumC = 2.36e-12%`, `solidDefectG = -4.00e-15 g`).
  - Blind results (`standard` grid): `Vignoles 2012` `ts` 2-foam MAPE slashed **`3.3×`** (`44.4% → 13.6%`, `F1 = 20.91/25`, `F2 = 33.01/37 μm`) and `dual` macro center MAPE cut **`>2×`** (`246.7% → 116.0%/118.6%`, `P5-3 = 12.1/3.4` & `12.0/3.5` vs. `13/3 μm`); `Park 1994` `dual` RMSE drops **`-28%`** (`0.1409 → 0.1017/0.1011`, Spearman $r$ `0.566 → 0.675`, `dSC64` `2.6×` better `0.0619 → 0.0242/0.0255`) and `laminate` RMSE drops **`-20%`** (`0.1435 → 0.1159/0.1154`, $r$ `0.530 → 0.615`, `dSC64` `2.4×` better `0.0730 → 0.0306/0.0312`).
  - Honest trade-offs: `ts-bosanquet` Park RMSE shifts `0.0946 → 0.1067` (removing M8-A's LLJ over-sooting error cancellation while improving $r$ and `dSC64`), `No. 1/5` retain `0.16–0.21 g/cm³` overshoot, and basal-plane pyrene creates a steep `P5-2` boundary layer (`rhoMean 1.519 → 1.414` `standard → fine`).
- **23 Frozen Blind Presets & Shared 2-Tier PAH Telemetry**: Appends 6 frozen opt-in M9 presets (`m9-methane-creck-pah`, `m9-methane-creck-pah-wall`, `m9-propane-2tier-pah`, `m9-dual-scale-propane-2tier-pah`, `m9-dual-scale-propane-2tier-pah-wall`, `m9-laminate-propane-2tier-pah`), adds `outletLightPahPpm` (`C₁₀H₈`) alongside `outletPahPpm` (`C₁₆H₁₀`), and reads `sp_res.r_wall_flux_m2` directly in Sohda wall evaluators. Blind GT counts remain unchanged (`8` datasets / `55` cases / `138` spatial readings; `large_tube_experimental 3/3` pilot-met w/ caveat; `multilayer_furnace 0/3` & `industrial_blind 0/10` open).

---

## M10 — Variable-Density Thermal Buoyancy, Explicit Axial Preheat & Post-Closure External Overcoat Crust

*(Zero blind fitting; zero runtime Cantera dependency; bit-exact M0–M9 invariance `MAX_ABS_DIFF = 0.0`)*

- **M10-A — Coupled Thermal Buoyancy Convection & Explicit Non-Isothermal Axial Wall Profiles (`buoyancyMode`, `axialWallProfileMode`)**:
  - Adds strictly opt-in `buoyancyMode = "legacy" | "off" | "boussinesq" | "variable-density"` (default `"legacy"` preserving bit-exact pre-M10 defaults and `test_flow.py`), `axialWallProfileMode = "off" | "preheat-ramp" | "trapezoid" | "tabulated"`, and explicit `inletGasTempC` / ramp / tabulated profile inputs across `solver_flow.py`, `solver_thermal.py`, `solver_species.py`, and `solver_coupled.py`. Hydrostatic-subtracted ideal-gas buoyancy $(\rho_{\text{ref}} - \rho)g$ with exact volume-weighted $\rho_{\text{ref}}$ ($\sum f_{b,y} V_c \equiv 0$, `0.0` isothermal artifact, `4.41×` stronger cold-plume force than Boussinesq at `300 → 1323 K`) resolves six pre-M10 defects: unweighted cylindrical `rho_ref`, `13.8×` 2D-RZ Stokes overshoot (`max_iters = 2` previously freezing `3.6×` error at `100 kPa`), premature 3D SIMPLE exit (`it = 11` without `du_rel` check), joint $(u, T)$ outer oscillation (stabilized via $\omega_o = 0.45$ 2D / `0.35` 3D + synchronized final flow pass + `SOLVER_BUOYANCY_HIGH_RA_UNSTEADY` telemetry for $Ra > 10^6$), 2D axial `t_heater_2d` & 3D `bare_wall_heated` wall BC, and 3D top-route buoyancy swirl M-matrix/BiCGSTAB failure (`cImb: 59.0% → 6.53e-6%`, `fail: 4 → 0` via `max(-div_q, 0)` outlet closure + `spsolve` fallback).
  - Industrial & blind verification (`failedSteps = 0`): Industrial `Ø600×900 mm` (`Re = 12.6`, `Gr_full = 3.81e6..1.69e8`, `Ri_full = 2.40e4..1.07e6`) exhibits clear aiding (`bottom`) vs. opposing (`top`) recirculation asymmetry (`15 kPa` 2D: `20.7% vs. 31.1%`; `100 kPa` 2D: `34.7% vs. 53.9%` with vertical gradient inversion; 3D `radiationMode = "surface"` `cImb ≤ 1.01e-4%` rack / `≤ 1.28e-4%` channel, `mImb ≤ 0.035%`), 2D/3D heated-cylinder parity (`Gr = 1.34e5`, plume within `5.8%`, porous `u_felt/u_gas = 0.0000`), and M4-P1 Stefan closure (`expRatio = 1.069`, `cImb ≤ 6.0e-6%`). Applying published **Sohda 1997 Fig. 2 `T(y)`** cuts M9-A 3A 45-pt RMSE by **`-10.5% / -19.6%`** (`4.824 → 4.316 / 3.877 μm/h`, zero fitting).
  - Ruthlessly honest falsifications: `Sohda 1998` narrow low-$P$ annuli ($Gr_{D_h,\text{loc}} \le 0.087$, $Ra_{D_h,\text{loc}} \le 0.072$, `0.0%` recirc) cannot flip `10 Torr` `15/9 mm` (`0.958× → 0.976× / 0.940×` vs. `1.96×` exp), confirming $V/S$ radical wall-termination / PAH maturation; `Burgio 2014` (`1.8 kPa, 75% H₂`, $Pe_D \approx 1.02$) preheats feed well above the coupon (`Gr = 3.4, recirc = 0.0%`, `< 0.0002 μm/h` shift).
- **M10-B — Post-Closure External Overcoat Crust Tracking (`overcoatModel = "external-crust"`, `m10_overcoat.py`)**:
  - Places the external PyC overcoat sink in adjacent fluid host cells (`sv_ext`) using exact rank-1 cut-cell area factorization + cylindrical $r_{\text{eff}}$ inversion (**`0.0000%`** 2D-RZ area error; 3D $\pi/4$ lateral projection + coarse inter-layer gap recovery), canonical **`W1` partition-of-unity** exposure weight $w_{\text{ext}} = 1 - g_{\text{open}}(\varepsilon_p)$ (zero perturbation on open-pore `Vignoles P5-3`: $\Delta\rho = +0.000000$, $h = 0.000\ \mu\text{m}$; decisively rejecting `W2` `1 - eps*g_open`, which overshoots Park Table 4 `23–31×` and creates false `24.2 μm` Vignoles crust), and gas–porous interface seal choke ($\max(g_{\text{open}}, 10^{-6})$). Closes exact **5-channel C/H conservation** (`inlet = outlet + internal_felt + external_overcoat + hot_wall + soot`) to **`≤ 1.20e-11%` (2D)** across all 9 built-in kinetics × 5 microstructures and **`≤ 1.41e-4%` (3D**, matching baseline `3D off` SIMPLE floor), `solidInventoryDefectG ≤ 1.1e-11 g`, M4-P1 Stefan 2D/3D parity (`expRatio = 1.464`), and overcoat-first `surfaceStrip` (`5 μm` skim → `removedInternalG = 0.0 g`) + `regeometryStrip=True` + 2D/3D `flip` (`BOT↔TOP`, 3D `ZLO↔ZHI`).
  - Blind crust results & honest limits (`failedSteps = 0`): **Burgio `CVI3`** resolved (`48×196`) leaps past the `0.1786 μm/h` pore-closure ceiling (`0.154 → 0.569 mean / 0.852 max μm/h`, **`O/I = 8.47×`** on M9 `ts`; **`0.631 / 0.928`**, **`O/I = 8.40×`** on `rikvold`); **Park 1994 Table 4** achieves **`BotSpR = 0.9411`**, exact `0.000` on `No. 3/4`, `No. 6 = 2.35/0.88`, `No. 7 = 1.57/0.91`, improved bulk RMSE (`0.1011 → 0.0999` dual / `0.1154 → 0.1083` laminate), and 3D `Bot >> Top` asymmetry (`4.1–4.5×` on `No. 5`); **Sohda 1997 3B `1400 °C`** captures premature pore-mouth choking (`1.226 → 0.9756 g/cm³` vs. `0.972`, **`+0.37%` error**, crust `125.5` vs. `95.5 μm`). Honest limits: `Burgio CVI1/2` low-$T$ kinetics, `Park No. 5/8`, and `Sohda 3B 1100/1300 °C` radial skin thickness remain open.
- **26 Frozen Blind Presets & M10 Telemetry**: Appends 3 frozen opt-in overcoat presets (`m10-methane-creck-pah-wall-overcoat`, `m10-dual-scale-propane-2tier-pah-wall-overcoat`, `m10-laminate-propane-2tier-pah-overcoat`) and additive `diagnostics.buoyancy` / `axialWallProfile` / `overcoat` telemetry. Blind GT counts remain unchanged (`8` datasets / `55` cases / `138` spatial readings; `large_tube_experimental 3/3` pilot-met w/ caveat; `multilayer_furnace 0/3` & `industrial_blind 0/10` open).

---

## Extended Solver & Field Data Technical Notes

- **Multi-Segment Schedules & Cycle Ops**: Segments use piecewise quasi-steady boundary conditions with temperature ramps sampled at macro coupling steps. Pre-segment vertical flipping supports symmetric loads; surface crust stripping resets outer grid layers to initial felt density while preserving geometry and skeleton.
- **Anisotropy & CAD Import**: Permeability and diffusivity support diagonal multipliers along the furnace axis and transverse plane. STL and online-workbench STEP imports accept centered closed triangle meshes and perform fractional voxelization on the 3D grid. STEP units are converted to millimeters in the browser via [occt-import-js](https://github.com/kovacsv/occt-import-js/tree/0.0.23) (LGPL-2.1).
- **VTU & Reports**: VTU exports use the resampled Cartesian visualization grid in meters; mesh studies always run on the native solver grid. HTML reports preserve viewport screenshots and active language (`en` / `zh-CN`); Word export generates editable `.docx` reports in the same active language.
- **Custom Cantera YAML Mechanisms**: Inline ideal-gas YAML mechanisms matching the active precursor, transported species, and carrier gas can be imported under **Process → Custom Gas-Phase Mechanism** (see [examples/methane_mechanism_demo.yaml](../../examples/methane_mechanism_demo.yaml)). Surface deposition stays on the built-in model; custom mechanisms require re-validation.
- **3D Surface-to-Surface Radiation**: Optional diffuse-gray voxel-boundary radiation computes view factors via 48 cosine-weighted rays with reciprocity and row-sum enforcement and solves radiosity iteratively (transparent gas cavities, walls at setpoint, ports at `300 K`, porous felt using Rosseland radiative conductivity).
- **Two-Scale Mode**: Constant-condition single or stacked flat slabs solve only the initial steady reactor gas field, integrate 48 thickness control volumes per slab assuming symmetric two-sided boundaries, and project back volume-conservingly. Gas-field feedback from densification requires coupled mode.
