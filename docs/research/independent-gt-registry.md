# Independent Ground-Truth (GT) Registry & Blind Validation Audit

This registry is the single engineering source of truth for the read-only independent international-journal blind validation suite in `carbon-felt-cvi-lab`, maintained under the provenance and separation rules of [gemini-handoff.md](gemini-handoff.md) (Section 5).

---

## 1. Governance Rules & Evaluation Protocol

Every dataset recorded in this registry and exposed via [blind_validation.py](../../backend/cvi_sim/blind_validation.py) (`GET /api/validation/blind-catalog`, `POST /api/validation/blind`, and the interactive **Run Frozen Blind Validation** panel under **Results → Studies**) adheres strictly to the following non-negotiable rules:

1. **Strict Split Isolation**: Every dataset carries `split = "blind"`, `scored = false`, `scorecard = null`, `frozenParameters = true`, and `zeroFitting = true`. Blind datasets never enter `CVI-7/1` fixed acceptance, `Li 2008` cross-condition transfer, or any calibration loop (`POST /api/calibrate`, `POST /api/calibrate/multi`).
2. **Zero Parameter Tuning**: All frozen blind evaluations execute with `kineticScale = 1.0`, `hydrogenInhibitionScale = 1.0`, `surfaceActivationScale = 1.0`, `methaneActivationScale = 1.0`, M1 adaptive species convergence (`speciesConvergenceMode = "adaptive"`, `speciesRtol = 1e-3`, `speciesMaxIterations = 40`, `speciesRelaxation = 0.7`), and `substepConservationMode = "legacy-frozen"` unless an isolated diagnostic (such as M4 `reconcile-outlet` on Park `No. 6`) is explicitly labeled as such.
3. **Zero Fabrication & Sanctioned Access Only**: Every ground-truth value is verified directly from primary peer-reviewed tables (`digitizedFlag = false`) or pixel-calibrated, crosshair-verified 350–600 DPI figure digitizations (`digitizedFlag = true`) obtained through open-access primary sources. Subscription-paywalled papers without open-access full text and portals protected by anti-bot proof-of-work challenges (`hal.science` Anubis) are strictly excluded rather than transcribed from memory or bypassed.
4. **Honest Precursor Compatibility**: Gas-specific presets are enforced strictly by precursor in [config.py](../../backend/cvi_sim/config.py) and [blind_validation.py](../../backend/cvi_sim/blind_validation.py): methane-only presets (`m3-lh-saturated`, `m3-lh-pathway`, `m6-high-t-soot`, `m6-high-t-soot-wall`, `m7-dual-scale-methane`, `m7-high-t-pah-soot`, `m7-high-t-pah-soot-wall`, `m8-laminate-methane`) are defined only for built-in methane (`gas == "methane"`), while propane-only presets (`m6-propane-pathway`, `m7-dual-scale-propane`, `m8-propane-pah`, `m8-dual-scale-propane-pah`, `m8-dual-scale-propane-pah-wall`, `m8-laminate-propane-pah`) are defined only for built-in propane (`gas == "propane"`). (Note that both `microstructureModel = "m7-dual-scale-tow"` and `microstructureModel = "m8-laminate-crack"` support both methane and propane, while their frozen blind presets inherit the precursor scope of their paired kinetics model.) When a mixed methane + propane blind batch runs across any subset of the 17 frozen presets, `POST /api/validation/blind` automatically emits structured skipped rows (`skipped = true`, `skipCode = "PRESET_METHANE_ONLY"` for methane-only presets on propane datasets, and `skipCode = "PRESET_PROPANE_ONLY"` for propane-only presets on methane datasets) instead of failing the batch or silently substituting another model.
5. **Non-Leakage Rule**: If any blind or holdout run is ever used to tune model parameters or select closures, that dataset permanently loses blind status and must be reclassified into a development split with fresh independent data sourced to replace it. All Phase M6 opt-in models (`m6-propane-pathway`, `m6-high-t-soot`, `wallReactionMode = "graphite-wall"`), Phase M7 opt-in models (`microstructureModel = "m7-dual-scale-tow"`, `kineticsModel = "m7-high-t-pah-soot"`, plus 4 frozen M7 presets), and Phase M8 opt-in models (`kineticsModel = "m8-propane-pah"`, `microstructureModel = "m8-laminate-crack"`, plus 5 frozen M8 presets: `m8-propane-pah`, `m8-dual-scale-propane-pah`, `m8-dual-scale-propane-pah-wall`, `m8-laminate-methane`, `m8-laminate-propane-pah`) derive exclusively from independent peer-reviewed microstructure literature (Coindreau & Vignoles 2005; Vignoles et al. 2007; Rikvold & Stell 1985; Tomadakis & Sotirchos 1993; Lavaggi & Advani 2025/2026; Alghamdi et al. 2013/2014/2019; Vorel, Zeman, Šejnoha & Tomková 2013; Wittel, Schulte-Fischedick et al. 2003), static Cantera 3.1.0 integration of primary kinetic mechanisms (CRECK C1–C3 HT, CRECK `CVICVD_2210`, GRI-Mech 3.0), and primary peer-reviewed kinetics literature (Serse et al. 2023; Pejpichestakul et al. 2019; Norinaga & Deutschmann 2007/2008; Appel, Bockhorn & Frenklach 2000; Leung, Lindstedt & Jones 1991; Li & Deutschmann 2007/2008; Becker & Hüttinger 1998) with zero parameter fitting to any blind dataset and zero runtime Cantera dependency.

---

## 2. Master Summary Matrix (All 8 Verified Blind Datasets)

| `sourceId` | Phase | Precursor / Gas | Lab & Lineage | Reactor Scale | Reproducible Cases | Spatial Readings | `digitizedFlag` | Role / Stress-Test Tag |
|---|---|---|---|---|---:|---:|---|---|
| `jeong2019-kicet` | M4 | $\text{CH}_4/\text{H}_2$ | KICET, South Korea (`independent-lab`) | Lab ($\varnothing 120\text{ mm}$ proxy) | 2 | 6 | `false` | 2.5D PAN felt Top/Center/Bottom FE-SEM growth rates & texture |
| `nam2020-vast` | M4 | $\text{CH}_4/\text{H}_2$ (1:2) | VAST, Vietnam (`independent-lab`) | Lab ($\varnothing 45\text{ mm}$ proxy) | 9 | 0 | `false` | Pre-carbonized C/C cloth/pitch $P$ (`6.6–93.3 kPa`) & $T$ (`1000–1150 °C`) sweep |
| `benzinger1998-1999-part23` | M4 | $\text{CH}_4/\text{Ar}$ | Univ. Karlsruhe, Germany (`same-lab-cross-substrate`) | Lab ($\varnothing 22\text{ mm}$ TGA) | 10 | 0 | `true` | Porous sintered $\alpha\text{-Al}_2\text{O}_3$ ceramic domain-boundary stress test (9 curves / 69 time pts + 1 `P100` check) |
| `vignoles2012-lcts-propane` | M5 | Pure $\text{C}_3\text{H}_8$ | CNRS / LCTS Bordeaux, France (`independent-lab`) | Lab ($\varnothing 34\text{ mm}$) | 7 | 10 | `false` | 5 fibrous 2.5D preforms (10 Border/Center PyC thicknesses) + 2 60-ppi carbon foam stress tests |
| `park1994-krict-propane` | M5 | $\text{C}_3\text{H}_8/\text{N}_2$ | KRICT / KAIST / ADD, South Korea (`independent-lab`) | Lab ($\varnothing 150\text{ mm}$) | 8 | 64 | `false` (Tables 3–4) / `true` (Fig. 2) | Full $L_8$ matrix (16 bulk density/porosity tabular pts + crusts) + 64 2 mm slice spatial densities |
| `sohda1997-tanso-methane` | M5 | Pure $\text{CH}_4$ | Nippon Oil (Japan) / Clemson Univ. (USA) (`independent-lab`) | Lab ($\varnothing 74\text{ mm}$, $9\text{ mm}$ annulus) | 9 | 45 | `true` | 6 axial wall deposition profiles (45 spatial pts) + 3 rayon felt runs (`1400 °C` OOW) + 4 MS speciation checkpoints |
| `burgio2014-enea-pilot-methane` | M8 | $\text{CH}_4/\text{H}_2$ (25/75) | ENEA Faenza / Univ. Bologna, Italy (`independent-lab`) | Pilot ($\varnothing 300\text{ mm} \times 700\text{ mm}$) | 3 | 6 | `false` | Pilot large-tube ($\text{ID} \ge 200\text{ mm}$) $1100\text{–}1300\text{ }^\circ\text{C}$ direct tabular Inner/Outer PyC rates (`preform_dims_from_ref10` & Fig. 6 He-skeletal caveats) |
| `sohda1998-tanso-part2-gap-flow` | M8 | Pure $\text{CH}_4$ | Nippon Oil (Japan) / Clemson Univ. (USA) (`same-lab-extension`) | Lab ($\varnothing 74 / 86\text{ mm}$, $9 / 15\text{ mm}$ gap) | 7 | 7 | `true` | High-$T$ (`1300 °C`) wall-block gap $V/S$ scaling (`9 mm @ 270 sccm` vs. `15 mm @ 450 sccm`, 400-DPI crosshair-verified Fig. 8) |
| **M4 Subtotal** | M4 | 3 $\text{CH}_4$ | 2 independent + 1 Karlsruhe | All lab-scale | **21** *(11 indep.)* | **6** | — | 0 propane cases |
| **M5 New Subtotal** | M5 | 2 $\text{C}_3\text{H}_8$ + 1 $\text{CH}_4$ | **3 independent** | All lab-scale | **24** *(24 indep.)* | **119** *(74 fibrous + 45 wall)* | — | **+15 propane cases, +119 spatial readings** |
| **M8 New Subtotal** | M8 | 2 $\text{CH}_4$ | **1 independent (Italy) + 1 same-lab ext.** | **1 pilot ($\varnothing 300\text{ mm}$) + 1 lab** | **10** *(3 indep. + 7 same-lab)* | **13** *(6 fibrous + 7 wall)* | — | **Pilot large-tube (`3/3` w/ caveat) + $1300\text{ }^\circ\text{C}$ $V/S$ gap scaling** |
| **Cumulative Blind Total** | **M4 + M5 + M8** | **6 $\text{CH}_4$ + 2 $\text{C}_3\text{H}_8$** | **6 independent + 1 Karlsruhe + 1 same-lab ext.** | **7 lab + 1 pilot ($\varnothing 300\text{ mm}$)** | **55** *(38 indep.-lab; 36 excl. $\text{Al}_2\text{O}_3$/foam)* | **138** *(86 fibrous + 52 wall)* | — | **15 propane cases across 2 independent labs; pilot large-tube met w/ caveat; zero overlap with `CVI-7/1` or Li 2008** |

> **Counting transparency**:
> - **55 reproducible cases** = `2` (Jeong) + `9` (Nam) + `10` (Benzinger) + `7` (Vignoles) + `8` (Park) + `9` (Sohda 1997: 6 axial wall profiles + 3 rayon felt runs) + `3` (Burgio 2014) + `7` (Sohda 1998 Fig. 8 gap-scaling runs). Sohda 1997's 4 exhaust MS speciation checkpoints and Sohda 1998's auxiliary Figs. 1/3/4 flow/source sweeps are tracked separately as diagnostics and are **not** added to the 55-case count.
> - **38 strictly independent-lab cases** exclude Benzinger Parts II & III (`10` same-lab Karlsruhe cases) and Sohda 1998 Part II (`7` `same-lab-extension` cases sharing Sohda 1997's Nippon Oil / Clemson reactor lineage); **36 non-stress-test independent cases** additionally exclude the `2` Vignoles 60-ppi vitreous carbon foam stress tests (`F1`, `F2`).
> - **138 spatial readings** = `6` (Jeong Top/Center/Bottom) + `10` (Vignoles fibrous Border/Center) + `64` (Park 8 runs × 8 through-thickness 2 mm slices) + `45` (Sohda 1997 6 axial wall profiles across $y = 12\text{–}190\text{ mm}$) + `6` (Burgio 2014 Inner/Outer fibers across 3 runs) + `7` (Sohda 1998 Fig. 8 mid-block annular wall readings across 9 mm & 15 mm gaps). Both the **138 total** and the **86 strictly inside fibrous preforms** (`6 + 10 + 64 + 6`) plus **52 wall readings** (`45 + 7`) sub-counts are reported explicitly.

---

## 3. Verified Blind Dataset Cards (`gemini-handoff.md` §5 Metadata & Frozen-Model Findings)

### 3.1 `jeong2019-kicet` — KICET 2.5D PAN Carbon Felt Vacuum ICVI (M4, South Korea)

| §5 Field | Verified Primary Value |
|---|---|
| **`sourceId`** | `jeong2019-kicet` |
| **`doi`** | [`10.4191/kcers.2019.56.3.09`](https://doi.org/10.4191/kcers.2019.56.3.09) — Jeong, Choi & Yoon, *J. Korean Ceram. Soc.* **56**(3) (2019) 291–297 |
| **`lab`** | Korea Institute of Ceramic Engineering and Technology (KICET), Icheon, South Korea |
| **`labLineage`** | `independent-lab` (South Korea — KICET; zero overlap with Karlsruhe/KIT, CSU, NPU, VAST, LCTS, KRICT, or Nippon Oil/Clemson) |
| **`furnace`** | Vertical hot-wall tubular ICVI furnace (reconstructed isothermal zone $D = 120\text{ mm}$, $H = 240\text{ mm}$ matching printed $\tau = 1.3\text{ s}$ -> computed $\tau = 1.315\text{ s}$) |
| **`specimens`** | 2 runs: `P5` (`5% CH4 / 95% H2`) and `P100` (`100% CH4`) |
| **`material`** | 2.5D needle-punched PAN carbon felt disc, $\varnothing 50 \times 10\text{ mm}$, $\rho_0 = 0.45\text{ g/cm}^3$ (PAN $\rho_f = 1.76\text{ g/cm}^3 \Rightarrow \varepsilon_0 = 0.7443$, nominal $r_f = 3.5\text{ }\mu\text{m}$) |
| **`fixture`** | Horizontal disc in vertical tubular hot zone; spatial FE-SEM sampling at Top (inlet-facing), Center, and Bottom (outlet-facing) across the $10\text{ mm}$ thickness |
| **`gasBasis`** | Total flow $300\text{ sccm}$ (`0.30 SLM` at STP `273.15 K / 101.325 kPa`), $P_{\text{tot}} = 10\text{ Torr}$ (`1.3332 kPa`), $\tau = 1.3\text{ s}$; `P5`: $p_{\text{CH}_4} = 0.0667\text{ kPa}$, $p_{\text{H}_2} = 1.2666\text{ kPa}$; `P100`: $p_{\text{CH}_4} = 1.3332\text{ kPa}$ |
| **`tpHistory`** | Isothermal $1200\text{ }^\circ\text{C}$ (`1473.15 K`), isobaric `1.3332 kPa`; thin-film growth regime (`5 h` steady-rate proxy) |
| **`measurementMethod`** | FE-SEM PyC coating thickness growth rate [$\text{nm/h}$] (20 spots per zone -> 6 spatial readings) + XRD orientation angle (OA) & Raman $I_D/I_G$ texture classification |
| **`uncertainty`** | `P5`: Top $23 \pm 8$, Center $17 \pm 4$, Bottom $14 \pm 5\text{ nm/h}$ (mean $18.0$); `P100`: Top $179 \pm 52$, Center $179 \pm 16$, Bottom $181 \pm 14\text{ nm/h}$ (mean $179.7$); `P100/P5 = 10.0x` (text: 8–12x) |
| **`digitizedFlag`** | `false` (direct printed values from primary journal text/tables) |
| **`missingItems`** | (1) Exact reactor tube ID & hot-zone length (reconstructed $D = 120\text{ mm}, H = 240\text{ mm} \Rightarrow \tau = 1.315\text{ s}$); (2) Exact PAN fiber radius ($3.5\text{ }\mu\text{m}$ nominal, $4.5\text{ }\mu\text{m}$ sensitivity); (3) Exact deposition duration (time-normalized $\text{nm/h}$ in thin-film limit) |
| **`duplicateCheck`** | Confirmed absent from `CVI-7/1`, `Li 2008` transfer, and `CONTEXTUAL_PAPER_DATA` |
| **`split`** | `"blind"` |

**Primary Ground Truth & Frozen-Model Findings (`standard` grid, M1 adaptive, `failedSteps = 0`):**

| Case / Preset | Top [nm/h] | Center [nm/h] | Bottom [nm/h] | Mean [nm/h] | Rel. Err. (`P5` / `P100`) | `P100 / P5` Ratio | Texture / Audit Note |
|---|---:|---:|---:|---:|---:|---:|---|
| **Exp. `P5` (`5% CH4 / 95% H2`)** | 23 ± 8 | 17 ± 4 | 14 ± 5 | **18.0** | — | — | HT (`OA = 44.2°`, $I_D/I_G = 0.695$) |
| **Exp. `P100` (`100% CH4`)** | 179 ± 52 | 179 ± 16 | 181 ± 14 | **179.7** | — | **10.0×** | LT (`OA = 118.0°`, $I_D/I_G = 0.968$) |
| Frozen `legacy` | — | — | — | `0.01` / `63.46` | `-99.9%` / `-64.7%` | `6,346×` | Severe underprediction across vacuum/high-H₂ |
| Frozen `ts-bosanquet` | — | — | — | `0.01` / `64.54` | `-99.9%` / `-64.1%` | `6,454×` | Microstructure alone does not fix vacuum cracking |
| Frozen `m3-lh-saturated` | — | — | — | `1.24` / **`141.95`** | `-93.1%` / **`-21.0%`** | `114.5×` | 3× error cut on `P100`; ~55× ratio improvement |
| Frozen `m3-lh-pathway` | — | — | — | `1.27` / **`138.35`** | `-92.9%` / **`-23.0%`** | **`108.9×`** | Best ratio; `P5` still ~14× low |

- **Honest Gap**: At extreme vacuum + `95% H2` (`P5`, `1200 °C / 1.333 kPa`), even frozen M3 underpredicts by ~14× (`1.27` vs. `18.0 nm/h`). Moreover, the observed `P5 = HT / P100 = LT` texture inversion directly scopes M4-P3 (`textureDensityModel = "zhang2002-h2-ch4"`) to **`~1050–1120 °C, 15–35 kPa`** methane ICVI.

---

### 3.2 `nam2020-vast` — VAST Hanoi Pressure & Temperature Sweep (M4, Vietnam)

| §5 Field | Verified Primary Value |
|---|---|
| **`sourceId`** | `nam2020-vast` |
| **`doi`** | [`10.3303/CET2078036`](https://doi.org/10.3303/CET2078036) — Nam, Thu, Hong, Dung, Thanh & Huong, *Chem. Eng. Trans.* **78** (2020) 211–216 |
| **`lab`** | Vietnam Academy of Science and Technology (VAST), Hanoi, Vietnam |
| **`labLineage`** | `independent-lab` (Vietnam — VAST; zero overlap with all other M4/M5 labs) |
| **`furnace`** | Nabertherm tubular furnace ($L = 1000\text{ mm}$; modeled isothermal hot zone $D = 45\text{ mm}$, $H = 200\text{ mm}$ consistent with Eq. 5 residence time $\tau = 5/10/20\text{ s}$) |
| **`specimens`** | 9 isothermal runs: `C1-P6.6-T1100`, `C2-P15.0-T1100`, `C3-P30.0-T1100`, `C4-P60.0-T1100`, `C5-P93.3-T1100`, `C6-P16.0-T1000`, `C7-P16.0-T1050`, `C8-P16.0-T1100`, `C9-P16.0-T1150` |
| **`material`** | Pre-carbonized carbon cloth + nanographite + coal-tar pitch C/C cube $10 \times 10 \times 10\text{ mm}$ (equiv. cylinder $D = 11.284\text{ mm} \times H = 10\text{ mm}$), $\rho_0 = 1.604$–$1.616\text{ g/cm}^3$, open porosity `14.64–15.39%`, closed porosity `13.71–14.12%` |
| **`fixture`** | Single $1\text{ cm}^3$ preform centered in the isothermal zone of the tubular furnace |
| **`gasBasis`** | $\text{CH}_4:\text{H}_2 = 1:2$ (`33.33% CH4 / 66.67% H2`), $90\text{ mL/min }\text{CH}_4 + 180\text{ mL/min }\text{H}_2 = 0.27\text{ SLM}$ (STP); $P_{\text{tot}} \in \{6.6, 15, 16, 30, 60, 93.3\}\text{ kPa}$ |
| **`tpHistory`** | Isothermal $10\text{ h}$ per run; Table 1 pressure sweep (`1100 °C`, `6.6–93.3 kPa`); Table 2 temperature sweep (`16 kPa`, `1000–1150 °C`) |
| **`measurementMethod`** | Hydrostatic balance (`< 1e-4 g` precision) bulk density [$\text{g/cm}^3$] & open/closed porosity [%] (direct tabular printout) |
| **`uncertainty`** | Balance precision `< 1e-4 g`; `C2` (`15 kPa`) and `C8` (`16 kPa`) report identical final density `1.674 g/cm³` |
| **`digitizedFlag`** | `false` (direct tabular numbers from Tables 1 & 2) |
| **`missingItems`** | (1) Printed furnace ID "5 mm" is a physical typo (`< 10 mm` cube; $D = 45\text{ mm}, H = 200\text{ mm}$ reconstructed from Eq. 5 residence time); (2) Exact internal $S_v$ of pitch-impregnated cloth (approximated at $r_f = 5.0\text{ }\mu\text{m}$); (3) Upstream preheat length (sensitivity verified at $H = 600\text{ mm}$) |
| **`duplicateCheck`** | Confirmed absent from `CVI-7/1`, `Li 2008` transfer, and `CONTEXTUAL_PAPER_DATA` |
| **`split`** | `"blind"` |

**Primary Ground Truth (Tables 1 & 2, direct tabular) & Frozen-Model Summary (`standard` grid, `failedSteps = 0`):**

| Case | Sweep | $P$ [kPa] | $T$ [°C] | $\rho_0$ [$\text{g/cm}^3$] | $\varepsilon_{\text{open},0}$ [%] | $\rho_{\text{exp}}$ [$\text{g/cm}^3$] ($\Delta\rho$) | $\varepsilon_{\text{open,exp}}$ [%] |
|---|---|---:|---:|---:|---:|---:|---:|
| `C1-P6.6-T1100` | Pressure | 6.6 | 1100 | 1.604 | 15.10 | 1.642 (+0.038) | 13.37 |
| `C2-P15.0-T1100` | Pressure | 15.0 | 1100 | 1.606 | 15.39 | 1.674 (+0.068) | 11.88 |
| `C3-P30.0-T1100` | Pressure | 30.0 | 1100 | 1.605 | 15.08 | 1.707 (+0.102) | 8.55 |
| `C4-P60.0-T1100` | Pressure | 60.0 | 1100 | 1.612 | 14.71 | 1.715 (+0.103) | 8.21 |
| `C5-P93.3-T1100` | Pressure | 93.3 | 1100 | 1.612 | 14.83 | 1.715 (+0.103) | 8.32 |
| `C6-P16.0-T1000` | Temp. | 16.0 | 1000 | 1.615 | 14.64 | 1.629 (+0.014) | 13.31 |
| `C7-P16.0-T1050` | Temp. | 16.0 | 1050 | 1.612 | 15.09 | 1.629 (+0.017) | 13.32 |
| `C8-P16.0-T1100` | Temp. | 16.0 | 1100 | 1.606 | 15.39 | 1.674 (+0.068) | 11.88 |
| `C9-P16.0-T1150` | Temp. | 16.0 | 1150 | 1.616 | 14.76 | 1.696 (+0.080) | 8.78 |

| Frozen Preset | All-9 $\rho$ RMSE [$\text{g/cm}^3$] | All-9 $\Delta\rho$ MAPE [%] | Open-Pore (`C1,C2,C3,C8`) $\rho$ RMSE [$\text{g/cm}^3$] | Open-Pore $\Delta\rho$ MAPE [%] |
|---|---:|---:|---:|---:|
| `legacy` | 0.0462 | 77.44% | 0.0461 | 66.83% |
| `ts-bosanquet` | 0.0583 | 87.76% | 0.0516 | 72.67% |
| `m3-lh-saturated` | 0.0489 | 64.61% | 0.0351 | 48.73% |
| **`m3-lh-pathway`** | **`0.0440`** | **`51.20%`** | **`0.0249`** | **`29.58%`** |

- **Honest Gap**: Frozen `m3-lh-pathway` cuts open-pore (`6.6–30 kPa, 1100 °C`) $\Delta\rho$ MAPE by more than half (`66.83% -> 29.58%`), but at $\ge 60\text{ kPa}$ or $1150\text{ }^\circ\text{C}$, experimental open porosity plateaus at `8.2–8.8%` due to inter-ply crack bridging while felt solvers continue filling toward `EPS_CLOSED = 6.0%` (`+55%..+91%` overshoot).

---

### 3.3 `benzinger1998-1999-part23` — Sintered $\alpha\text{-Al}_2\text{O}_3$ Domain-Boundary Stress Test (M4, Germany)

| §5 Field | Verified Primary Value |
|---|---|
| **`sourceId`** | `benzinger1998-1999-part23` |
| **`doi`** | [`10.1016/S0008-6223(97)00238-8`](https://doi.org/10.1016/S0008-6223(97)00238-8) (Part II, *Carbon* **36**, 1998, 1033–1042) & [`10.1016/S0008-6223(97)00239-X`](https://doi.org/10.1016/S0008-6223(97)00239-X) (Part III, *Carbon* **37**, 1999, 181–193); digitized in Akhare et al., *npj Comput. Mater.* **10**:120 (2024), [`10.1038/s41524-024-01307-5`](https://doi.org/10.1038/s41524-024-01307-5) |
| **`lab`** | Universität Karlsruhe (TH), Germany |
| **`labLineage`** | `same-lab-cross-substrate` (same PI lineage as `CVI-7/1` Part V carbon felt; separate Parts II & III on sintered $\alpha\text{-Al}_2\text{O}_3$ ceramic — excluded from the 35 independent-lab count) |
| **`furnace`** | Vertical thermobalance tubular reactor ($D = 22\text{ mm}$, $H = 80\text{ mm}$ hot-zone proxy, $\tau = 1.0\text{ s}$) |
| **`specimens`** | 10 cases (9 unique TGA curves, 69 digitized time points + 1 `P_tot = 100 kPa` check): Part II (`B2-pCH4-{2.5,5,10,20}kPa-P20`), Part III pure (`B3-pure-{5,10,30,50,100}kPa`), and `B3-akhareP100-10kPa` |
| **`material`** | Porous sintered $\alpha\text{-Al}_2\text{O}_3$ cylinder (NON-FELT ceramic substrate), $\varnothing 16 \times 20\text{ mm}$, $\rho_0 = 1.40\text{ g/cm}^3$, $\varepsilon_0 = 0.23$, mean pore diameter $d_p = 30\text{ }\mu\text{m}$ ($r_{f,\text{eq}} = 15\text{ }\mu\text{m}$) |
| **`fixture`** | Vertical microbalance-suspended cylinder in $22\text{ mm}$ tubular reactor (suspension wire omitted) |
| **`gasBasis`** | Constant $\tau = 1.0\text{ s}$ at $1100\text{ }^\circ\text{C}$ (`0.01554–0.31085 SLM` STP); Part II: $P_{\text{tot}} = 20\text{ kPa}$ $\text{CH}_4/\text{Ar}$ ($p_{\text{CH}_4} = 2.5, 5, 10, 20\text{ kPa}$); Part III: pure $\text{CH}_4$ at $P_{\text{tot}} = 5, 10, 30, 50, 100\text{ kPa}$ + `P_tot = 100 kPa` check |
| **`tpHistory`** | Isothermal $1100\text{ }^\circ\text{C}$ (`1373.15 K`), isobaric per curve, $8$–$80\text{ h}$ continuous thermobalance trajectories |
| **`measurementMethod`** | In-situ continuous thermobalance relative mass gain $\Delta m/m_0$ [-] (Akhare et al. 2024 digitized CSVs) |
| **`uncertainty`** | Figure digitization uncertainty (~1–2% rel.); experimental ceramic asymptote saturates at $\Delta m/m_0 \approx 0.145$–$0.155$ ($\varepsilon_{\text{res}} \approx 12.7\%$) |
| **`digitizedFlag`** | `true` (Akhare et al. 2024 open-access PiNDiff-CVI repository) |
| **`missingItems`** | (1) Sintered ceramic capillary pore geometry (non-fibrous) and microbalance suspension wire; (2) Explicitly classified as same-lab / cross-substrate domain-boundary stress test |
| **`duplicateCheck`** | Confirmed absent from `CVI-7/1` (Part V carbon felt), `Li 2008` transfer, and `CONTEXTUAL_PAPER_DATA` |
| **`split`** | `"blind"` |

**Frozen-Model Domain-Boundary Results (`standard` grid, `failedSteps = 0`):**

| Frozen Preset | Part II Mean `|endErr|` [%] | Part III Pure Mean `|endErr|` [%] | Exp. Asymptote $\Delta m/m_0$ | Felt Solver Ceiling $\Delta m/m_0$ |
|---|---:|---:|---:|---:|
| `legacy` | +88.32% | +85.73% | 0.145–0.155 | ~0.255 |
| `ts-bosanquet` | +92.77% | +94.45% | 0.145–0.155 | ~0.255 |
| `m3-lh-saturated` | +101.37% | +100.01% | 0.145–0.155 | ~0.255 |
| `m3-lh-pathway` | +100.67% | +99.34% | 0.145–0.155 | ~0.255 |

- **Honest Gap**: All 4 carbon-felt models systematically overshoot (`+85.7%..+101.4%`, transient RMSE `0.104–0.124`), proving that carbon-felt closures (`EPS_CLOSED = 6.0%`, felt $S_v \approx 3.4\times$ ceramic capillary $4\varepsilon/d_p$) must **not** be extrapolated uncalibrated to sintered ceramic capillary substrates ($\varepsilon_{\text{res}} \approx 12.7\%$).

---

### 3.4 `vignoles2012-lcts-propane` — LCTS Bordeaux Pure Propane ICVI (M5, France)

| §5 Field | Verified Primary Value |
|---|---|
| **`sourceId`** | `vignoles2012-lcts-propane` |
| **`doi`** | [`10.1002/9781118217528.ch16`](https://doi.org/10.1002/9781118217528.ch16) (*Ceram. Eng. Sci. Proc.* **33**(8), 2012, 153–165); open-access companion extended paper *Carbon 2012* #133 ([CNRS PYROMAN PDF](https://www.pyroman.cnrs.fr/pyroman/wp-content/uploads/Carbon2012_133_ext_316.pdf)) |
| **`lab`** | CNRS / LCTS (Laboratoire des Composites ThermoStructuraux, UMR 5801), Université de Bordeaux, Pessac, France |
| **`labLineage`** | `independent-lab` (France — CNRS/LCTS Bordeaux; zero overlap with Karlsruhe/KIT, CSU, NPU, KICET, VAST, KRICT, or Nippon Oil/Clemson) |
| **`furnace`** | Vertical hot-wall tubular ICVI reactor: inner diameter $D = 34\text{ mm}$, isothermal hot-zone length $H_{\text{hz}} = 30\text{ mm}$ ($\pm 10\text{ K}$) |
| **`specimens`** | 7 runs: **5 fibrous 2.5D preforms** (`P5-1`, `P5-2`, `P5-3`, `P2-3`, `P0.5-1`) + **2 vitreous carbon foam stress tests** (`F1`, `F2`) |
| **`material`** | Primary (P-series): 2.5D needle-punched fibrous carbon preform cylinders, $\varnothing 10 \times 10\text{ mm}$, Archimedes $\varepsilon_0 = 82\%$ ($0.82$), nominal PAN $\rho_f = 1.76\text{ g/cm}^3 \Rightarrow \rho_0 = 0.3168\text{ g/cm}^3$, $r_f = 3.5\text{ }\mu\text{m}$ ($4.5\text{ }\mu\text{m}$ sensitivity). Secondary (F-series): 60 ppi vitreous carbon foam cylinders, $\varnothing 10 \times 10\text{ mm}$, $\varepsilon_0 = 98\%$ ($0.98$), $\rho_{\text{skel}} = 1.50\text{ g/cm}^3 \Rightarrow \rho_0 = 0.030\text{ g/cm}^3$, strut $r_f = 25\text{ }\mu\text{m}$ proxy |
| **`fixture`** | Single $\varnothing 10 \times 10\text{ mm}$ cylinder coaxially suspended at the center of the $30\text{ mm}$ hot zone inside the $\varnothing 34\text{ mm}$ vertical tube; axial flow |
| **`gasBasis`** | 100% pure propane ($\text{C}_3\text{H}_8$). Residence time $\tau = V_{\text{hz}} / Q_{\text{actual}}(T, P)$ with $V_{\text{hz}} = \pi (17\text{ mm})^2 (30\text{ mm}) = 27.238\text{ cm}^3$; mapped to STP (`273.15 K / 101.325 kPa`): $Q_{\text{STP}} \in [0.00216, 0.1617]\text{ SLM}$ |
| **`tpHistory`** | Isothermal, isobaric: P-series at $1323\text{ K}$ ($1050\text{ }^\circ\text{C}$), $P \in \{0.5, 2.0, 5.0\}\text{ kPa}$, $\tau \in [0.065, 3.0]\text{ s}$, $t \in [14.5, 28.5]\text{ h}$; F-series at $1223\text{ K}$ ($950\text{ }^\circ\text{C}$), $P = 5.0\text{ kPa}$, $\tau \in \{0.2, 3.0\}\text{ s}$, $t \in \{19.0, 11.917\}\text{ h}$ |
| **`measurementMethod`** | Table 1: flat-substrate gravimetric CVD rate [$\mu\text{g}\cdot\text{cm}^{-2}\cdot\text{min}^{-1}$]. Table 2: PLOM/SEM cross-section PyC coating thickness [$\mu\text{m}$] at preform **Border** and **Center** (**10 fibrous spatial readings** + 2 foam readings) + optical nanotexture (`SL-RL`, `SL`, `ReL-SL`, `RL`, `ReL`) |
| **`uncertainty`** | Temperature uniformity $\pm 10\text{ K}$ explicitly stated; Table 2 PyC thicknesses rounded to nearest $1\text{ }\mu\text{m}$ ($\pm 0.5$ to $\pm 1.0\text{ }\mu\text{m}$ optical resolution) |
| **`digitizedFlag`** | `false` (100% direct tabular values from Tables 1 & 2) |
| **`missingItems`** | (1) Upstream preheat length outside the $30\text{ mm}$ $\pm 10\text{ K}$ zone (tested via $H_{\text{hz}} = 60\text{ mm}$ sensitivity); (2) Exact fiber radius & bimodal tow/inter-tow pore split ($r_f = 3.5$ vs $4.5\text{ }\mu\text{m}$, `planar-xy` vs `isotropic`); (3) Exact 60-ppi foam strut diameter & final bulk preform density; (4) Flow direction (upward assumed) |
| **`duplicateCheck`** | Programmatic `grep` across `backend/`, `docs/`, `src/`, `tests/` confirmed zero prior occurrences of Vignoles 2012 or any LCTS propane dataset |
| **`split`** | `"blind"` |

**Primary Experimental Ground Truth (Tables 1 & 2, direct tabular) & Frozen-Model Comparison (`propane-ts-bosanquet`, nominal $H_{\text{hz}}=30\text{ mm}$, $r_f=3.5\text{ }\mu\text{m}$, `failedSteps = 0`):**

| Case | Substrate | $T$ [°C] | $P$ [kPa] | $\tau$ [s] | $Q_{\text{STP}}$ [SLM] | $t$ [h] | Flat CVD [$\mu\text{g}\cdot\text{cm}^{-2}\cdot\text{min}^{-1}$] | Exp (B, C) [$\mu\text{m}$] | Texture | Frozen `ts` $\delta_{\text{cyl}}$ (B, C) | Frozen `ts` $\delta_{S_v}$ (B, C) | `cumC` [%] |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|
| `P5-1` | 2.5D Preform | 1050 | 5.0 | 0.100 | 0.16170 | 28.50 | 2.1 | (12.0, 7.0) | SL-RL | (3.33, 3.37) | (5.89, 6.05) | 0.0035 |
| `P5-2` | 2.5D Preform | 1050 | 5.0 | 0.350 | 0.04620 | 18.00 | 1.7 | (6.0, 3.0) | SL | (3.23, 3.22) | (5.55, 5.54) | 0.0158 |
| `P5-3` | 2.5D Preform | 1050 | 5.0 | 3.000 | 0.00539 | 15.00 | 1.4 | (13.0, 3.0) | ReL-SL | (3.43, 3.37) | (6.27, 6.05) | 0.2247 |
| `P2-3` | 2.5D Preform | 1050 | 2.0 | 3.000 | 0.00216 | 14.50 | 3.8 | (4.0, 1.0) | ReL-SL | (1.85, 1.84) | (2.35, 2.33) | 0.0082 |
| `P0.5-1` | 2.5D Preform | 1050 | 0.5 | 0.065 | 0.02488 | 22.00 | 0.9 | (4.0, 1.0) | RL | (0.64, 0.65) | (0.68, 0.69) | 0.0007 |
| `F1` | 60 ppi Foam | 950 | 5.0 | 0.200 | 0.08746 | 19.00 | 4.9 | (25.0, 25.0) | SL | (2.89, 2.91) | (0.92, 0.92) | <0.0001 |
| `F2` | 60 ppi Foam | 950 | 5.0 | 3.000 | 0.00583 | 11.92 | 22.3 | (37.0, 37.0) | ReL | (4.13, 4.13) | (1.34, 1.34) | <0.0001 |

- **Aggregate 5-Preform Errors**: `propane-legacy` Border/Center $\delta_{\text{cyl}}$ MAPE `65.94% / 38.22%` ($\delta_{S_v}$ `46.85% / 72.72%`); `propane-ts-bosanquet` `65.94% / 38.23%` ($\delta_{S_v}$ `46.86% / 72.79%`); `propane-rikvold-stell-ts` `62.80% / 43.45%` ($\delta_{S_v}$ `44.86% / 72.57%`). All 37 nominal and sensitivity runs (`H60`, `r_f=4.5`, `isotropic`) converged cleanly (`failedSteps = 0`, `cumC <= 0.41%`).
- **Honest Mechanistic Diagnosis (Two Real Defects Uncovered)**:
  1. **Built-in propane H-stoichiometry bug & omitted $\text{C}_2\text{H}_2$ pathway** ([solver_species.py](../../backend/cvi_sim/solver_species.py#L348-L355), [L445](../../backend/cvi_sim/solver_species.py#L445), [L893-L908](../../backend/cvi_sim/solver_species.py#L893-L908)): Cracking `C3H8 -> 1.5 C2H4 + 2.5 H2` creates 3 spurious H atoms (`8 H -> 11 H`; balanced is `+1.0 H2`), aromatization `C2H4 -> (1/3) C6H6 + 0 H2` drops `+1.0 H2`, `nu_h2_surf_c2 = 1.0` drops `1.0 H2`, and the $\text{C}_2\text{H}_2$ intermediate (`c5_s`) is bypassed (`0`). On open-pore `950 °C` foams (`F1`, `F2`, zero pore-closure ceiling), all 3 frozen propane presets underpredict thickness by **`-88.1%` to `-88.8%`** (`2.89–4.29 um` vs. `25–37 um`), and on 2.5D preforms they produce flat border-to-center gradients (`Δ ≈ 0.00–0.10 um` vs. `3–10 um` measured).
  2. **Single-scale felt geometric closure ceiling**: At $\varepsilon_0 = 0.82$, $r_f = 3.5\text{ }\mu\text{m}$, single-scale cylindrical closure (`EPS_CLOSED = 6%`) caps $\delta_{\max} = 4.50\text{ }\mu\text{m}$ (`5.78 um` at $r_f = 4.5\text{ }\mu\text{m}$), geometrically unable to represent `12–13 um` inter-tow optical coatings in `P5-1` / `P5-3` without a dual-scale (intra-tow + inter-tow) pore model.

---

### 3.5 `park1994-krict-propane` — KRICT $\text{C}_3\text{H}_8/\text{N}_2$ $L_8$ Matrix & 64 Spatial Slices (M5, South Korea)

| §5 Field | Verified Primary Value |
|---|---|
| **`sourceId`** | `park1994-krict-propane` |
| **`doi`** | `None` (pre-DOI 1994 journal); verified KoreaScience persistent ID [`JAKO199411920332295`](https://koreascience.kr/article/JAKO199411920332295.pdf) — H. D. Park, C. W. Ahn, K. Cho, B. Y. Yoon & K. S. Kim, *Korean J. Mater. Res.* **4**(3) (1994) 259–267 (English title, abstract, all tables & figure captions) |
| **`lab`** | Korea Research Institute of Chemical Technology (KRICT), KAIST, Agency for Defense Development (ADD) & Daewoo Heavy Industries, Taejon/Changwon, South Korea |
| **`labLineage`** | `independent-lab` (South Korea — KRICT/KAIST/ADD 1994; 25 years prior to & institutionally distinct from Jeong 2019 KICET) |
| **`furnace`** | Vertical cylindrical hot-wall graphite furnace: inner diameter $D = 150\text{ mm}$, hot-zone height $H = 200\text{ mm}$, upward (bottom-to-top) gas flow |
| **`specimens`** | 8 runs (`No. 1`–`No. 8`) forming a complete Taguchi $L_8(2^7)$ orthogonal matrix spanning $T$, $x_{\text{C}_3\text{H}_8}$, $Q$, and $P$ |
| **`material`** | 8-harness satin PAN carbon cloth / phenolic resin laminate, 1st-carbonized to porous C/C preform block $50 \times 40 \times 15\text{ mm}$, initial bulk density $\rho_0 = 1.34\text{ g/cm}^3$, initial open porosity $\varepsilon_{\text{open},0} = 27.4\%$ ($\rho_{\text{skel}} = 1.8457\text{ g/cm}^3$; nominal $r_f = 3.5\text{ }\mu\text{m}$, coarse-pore sensitivity $7.0\text{ }\mu\text{m}$) |
| **`fixture`** | Horizontal $50 \times 40 \times 15\text{ mm}$ block centered in the $\varnothing 150 \times 200\text{ mm}$ hot zone; bottom surface faces upward gas inlet (confirmed by Table 4 thicker bottom crust, e.g. `No. 5` bottom $15\text{ }\mu\text{m}$ vs. top $2\text{ }\mu\text{m}$). Evaluated in 2D via area-equivalent cylinder ($D_{\text{eq}} = 50.46\text{ mm} \times 15\text{ mm}$) and cross-checked in 3D as an exact $50 \times 40 \times 15\text{ mm}$ box inside a cylindrical graphite heater |
| **`gasBasis`** | $\text{C}_3\text{H}_8 + \text{N}_2$ at `5%` or `100%` $\text{C}_3\text{H}_8$; total mass-flow-controlled flow `10` or `100 SCCM` (`0.010` or `0.100 SLM` at STP `273.15 K / 101.325 kPa`); total pressure `5 Torr` (`0.6666 kPa`) or `50 Torr` (`6.6661 kPa`) |
| **`tpHistory`** | Isothermal, isobaric: $T = 900\text{ }^\circ\text{C}$ (`No. 1–4`) or $1100\text{ }^\circ\text{C}$ (`No. 5–8`), fixed infiltration duration $100\text{ h}$ across all 8 runs |
| **`measurementMethod`** | **Table 3 (`digitizedFlag = false`)**: whole-block bulk density [$\text{g/cm}^3$] & apparent open porosity [%] via ASTM C20-87 (16 readings). **Table 4 (`digitizedFlag = false`)**: Bottom & Top PyC surface crust thickness [$\mu\text{m}$]. **Fig. 2 (`digitizedFlag = true`)**: 8-slice through-thickness density profiles cut at $2\text{ mm}$ intervals ($0, 2, 4, 6, 8, 10, 12, 14\text{ mm}$ -> **64 spatial density readings**, 600 DPI crosshair-verified) |
| **`uncertainty`** | Table 3: $\pm 0.01\text{ g/cm}^3$, $\pm 0.1\%$ porosity. Fig. 2 digitization precision $\pm 0.004\text{ g/cm}^3$. **Documented method offset**: diamond-sliced wafers in Fig. 2 read `+0.04` to `+0.06 g/cm³` higher than intact-block Table 3 bulk densities because cutting exposes/removes closed inter-ply voids during ASTM C20-87 immersion; therefore absolute bulk density (Table 3) and through-thickness surface-minus-core contrast $\Delta\rho_{\text{S-C}}$ (Fig. 2) are evaluated separately |
| **`digitizedFlag`** | `false` for Tables 3 & 4 (bulk density/porosity & crusts); `true` for Fig. 2 (64 spatial slice readings) |
| **`missingItems`** | (1) Pre-DOI 1994 publication (persistent KoreaScience ID verified); (2) Exact pore-size distribution / $S_v$ of 1st-carbonized phenolic-cloth laminate ($r_f = 3.5$ vs $7.0\text{ }\mu\text{m}$ sensitivity); (3) Exact specimen holder fixture geometry (2D equivalent cylinder vs. 3D heated box cross-checked); (4) Axial thermal gradient along the $200\text{ mm}$ hot zone |
| **`duplicateCheck`** | Programmatic `grep` across `backend/`, `docs/`, `src/`, `tests/` confirmed zero prior occurrences of Park 1994 or KRICT propane $L_8$ data |
| **`split`** | `"blind"` |

**Primary Ground Truth (Tables 3 & 4 + Fig. 2 Summary) & Frozen `propane-ts-bosanquet` Comparison (2D nominal, `failedSteps = 0`):**

| Run | $T$ [°C] | $\text{C}_3\text{H}_8$ [%] | $Q$ [SCCM] | $P$ [Torr / kPa] | Exp $\rho$ ($\Delta\rho$) | `ts` $\rho$ | Exp $\varepsilon$ [%] | `ts` $\varepsilon$ [%] | Crust Bot / Top [$\mu\text{m}$] | Exp $\Delta\rho_{\text{S-C}}$ | `ts` $\Delta\rho_{\text{S-C}}$ | `ts` `cumC` [%] |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|
| `No. 1` | 900 | 100 | 100 | 50 / 6.666 | 1.39 (+0.05) | 1.6441 | 17.2 | 12.92 | 2.0 / 0.5 | +0.0457 | +0.1264 | 0.4273 |
| `No. 2` | 900 | 100 | 10 | 5 / 0.667 | 1.36 (+0.02) | 1.5735 | 19.3 | 16.28 | 1.0 / — | +0.0355 | +0.1345 | 0.3387 |
| `No. 3` | 900 | 5 | 100 | 5 / 0.667 | 1.35 (+0.01) | 1.3654 | 20.8 | 26.19 | — / — | +0.0260 | +0.0126 | 0.0038 |
| `No. 4` | 900 | 5 | 10 | 50 / 6.666 | 1.34 (+0.00) | 1.4225 | 21.0 | 23.47 | — / — | +0.0178 | +0.0554 | 0.4733 |
| `No. 5` | 1100 | 100 | 100 | 5 / 0.667 | **1.46** (+0.12) | 1.5238 | **13.4** | 18.65 | 15.0 / 2.0 | +0.0543 | +0.2193 | 0.3630 |
| `No. 6` | 1100 | 100 | 10 | 50 / 6.666 | 1.40 (+0.06) | 1.5339 | 17.0 | 18.17 | 2.0 / 1.0 | +0.0460 | +0.2521 | **4.4626** |
| `No. 7` | 1100 | 5 | 100 | 50 / 6.666 | 1.39 (+0.05) | 1.4882 | 17.2 | 20.34 | 2.0 / 1.0 | +0.0420 | +0.2156 | 2.6821 |
| `No. 8` | 1100 | 5 | 10 | 5 / 0.667 | 1.36 (+0.02) | 1.4052 | 19.2 | 24.29 | 0.8 / 0.4 | +0.0485 | +0.0780 | 1.4707 |

- **Aggregate 8-Run / 64-Slice Metrics**: `propane-ts-bosanquet` (`RMSE = 0.1373`, `MAE = 0.1133 g/cm³`, nonzero-7 $\Delta\rho$ MAPE `346.91%`, Spearman $r = +0.5422$, $\Delta\rho_{\text{S-C}}$ RMSE `0.1218 g/cm³`) and `propane-rikvold-stell-ts` (`RMSE = 0.1378`, `MAE = 0.1117`, $\Delta\rho_{\text{S-C}}$ RMSE `0.1066`) reduce `propane-legacy` error (`RMSE = 0.1800`, `MAE = 0.1508`) by 24%, but all frozen models overpredict bulk densification (`+0.02` to `+0.33 g/cm³`), invert the top-ranked run (`No. 5` measured `1.46` vs. `No. 1` predicted `1.64–1.79`), and overshoot `1100 °C` surface-to-core contrast (`+0.20..+0.27` vs. `+0.042..+0.054 g/cm³`). Cause: 1st-carbonized phenolic-cloth laminates (`ε0 = 27.4%`) have substantially lower reactive open $S_v$ and earlier inter-ply pore-mouth sealing than clean random fiber felts.
- **Isolated Numerical Diagnostics (Two Critical Findings)**:
  1. **Low-flow carbon conservation rescue on `No. 6` (`10 SCCM, 1100 °C, 50 Torr`)**: Under `substepConservationMode = "legacy-frozen"`, high-conversion low flow produces **`4.4626%`** (`ts-bosanquet`) to **`8.9136%`** (`isotropic`) cumulative carbon imbalance despite `failedSteps = 0`. Enabling only M4 `substepConservationMode = "reconcile-outlet"` on `propane-ts-bosanquet` cuts cumulative carbon imbalance by 10 orders of magnitude (**`4.4626% -> 2.92e-10%`**, `failedSteps = 0`, predicted `rho = 1.5339` preserved identically).
  2. **3D rectangular-box cross-check & custom unheated arrangement defect**: 3D heated runs (`[felt, heater-tube]`, `fast [18, 28, 18]`, `macroSteps = 4`) heat Park `No. 1` / `No. 5` cleanly to `893.6 °C` / `1091.7 °C` with `failedSteps = 0` (`rhoPred = 1.7282 / 1.6613`, reflecting the `+13.5%` box perimeter-to-area ratio vs. 2D cylinder). Conversely, omitting a `role = "heater"` object in a custom 3D resistance arrangement left `feltMeanTempC = 27.5–29.5 °C` (`meanThiele = 0`) while falsely triggering `failedSteps = 5` (`maxIters = 40`) in `solve_species_3d` — prompting the M5 zero-reaction 3D convergence fix and `SOLVER_3D_RESISTANCE_NO_HEATER` warning.

---

### 3.6 `sohda1997-tanso-methane` — Pure $\text{CH}_4$ Axial Profiles, Rayon Felt & MS Speciation (M5, Japan/USA)

| §5 Field | Verified Primary Value |
|---|---|
| **`sourceId`** | `sohda1997-tanso-methane` |
| **`doi`** | [`10.7209/tanso.1997.153`](https://doi.org/10.7209/tanso.1997.153) — Y. Sohda & R. J. Diefendorf, *TANSO* **1997**, No. 179, pp. 153–158 (English text, Gold OA via J-STAGE) |
| **`lab`** | Central Technical Research Laboratory, Nippon Oil Co., Ltd. (Yokohama, Japan) & Ceramic and Materials Engineering, Clemson University (SC, USA) |
| **`labLineage`** | `independent-lab` (Japan/USA — Nippon Oil & Clemson Univ.; zero overlap with all other M4/M5 labs) |
| **`furnace`** | Vertical hot-wall graphite tubular furnace: tube inner diameter $\text{ID} = 74\text{ mm}$ enclosing a concentric cylindrical graphite block $\varnothing 56 \times 220\text{ mm}$, leaving an explicit **$9\text{ mm}$ annular gas gap** (bottom-to-top flow; measured Fig. 2 axial $T(y)$ profiles digitized). Independent geometric check: reconstructed $\tau = 0.410\text{ s}$ at `1300 °C, 20 Torr, 270 sccm` matches printed `0.42 s` (Level-1 `0.065` vs. `0.06 s`; Level-2 `0.280` vs. `0.28 s`) |
| **`specimens`** | **3A (6 unique `(T, P)` axial wall profiles, 45 spatial pts)**: `1100/1300/1400 °C @ 20 Torr` & `2/10/20/50 Torr @ 1300 °C` ($y = 12$–$190\text{ mm}$). **3B (3 rayon felt runs)**: `1100 °C × 100 h`, `1300 °C × 18 h`, `1400 °C × 15 h` at `20 Torr`. **3C (4 MS speciation checkpoints)**: $\tau \in \{0.12, 0.17, 0.26, 0.43\}\text{ s}$ at `1300 °C, 20 Torr` |
| **`material`** | 3A: dense graphite coupons along the $9\text{ mm}$ annulus. 3B: rayon-based carbon felt ($\rho_0 = 0.080\text{ g/cm}^3$, modeled skeletal $\rho_f = 1.50\text{ g/cm}^3 \Rightarrow \varepsilon_0 = 0.9467$, within the nominal $1.50$–$1.55\text{ g/cm}^3$ rayon fiber range; nominal $r_f = 5.0\text{ }\mu\text{m}$ with $3.5\text{ }\mu\text{m}$ sensitivity) |
| **`fixture`** | 3A: concentric solid graphite block ($\varnothing 56 \times 220\text{ mm}$) inside $\text{ID} = 74\text{ mm}$ tube. 3B: rayon felt seated inside machined pocket on graphite block (nominal $10\text{ mm}$ pocket proxy + free-standing $20\text{ mm}$ cylinder sensitivity) |
| **`gasBasis`** | 100% pure $\text{CH}_4$, upward bottom-to-top flow `270 sccm` (`0.270 SLM` STP) for all 3A & 3B runs; varied flow `0.258–0.924 SLM` for 3C $\tau$ sweep |
| **`tpHistory`** | $T \in \{1100, 1300, 1400\}\text{ }^\circ\text{C}$ (both isothermal and measured Fig. 2 $T(y)$ profiles evaluated); $P \in \{2, 10, 20, 50\}\text{ Torr}$ (`0.267, 1.333, 2.666, 6.666 kPa`). **`1400 °C` sits $100\text{ }^\circ\text{C}$ above `Config.temperature` nominal ceiling (`1300 °C`) and is tagged `outOfWindow = true` as an explicit high-$T$ / soot-turnover stress test** |
| **`measurementMethod`** | 3A (Figs. 4 & 10): optical/microscopic wall PyC deposition rate [$\mu\text{m/h}$] along $y = 12$–$190\text{ mm}$. 3B (Fig. 7): bulk density [$\text{g/cm}^3$] & surface deposit thickness (`16, 100, 95.5 um`). 3C (Fig. 6): quadrupole MS exhaust mole fractions ($\text{CH}_4, \text{C}_2\text{H}_2, \text{C}_6\text{H}_6$) + Fig. 5 carbon balance (gas + PyC + soot/tar) |
| **`uncertainty`** | 400 DPI pixel-calibrated digitization with visual crosshair verification: $\pm 0.05\text{ }\mu\text{m/h}$ (Figs. 4 & 10), $\pm 0.015\text{ g/cm}^3$ (Fig. 7), $\pm 10\%$ rel. (log-scale Fig. 6) |
| **`digitizedFlag`** | `true` (crosshair-verified across Figs. 2, 4, 6, 7, 10) |
| **`missingItems`** | (1) Exact machined pocket dimensions for Fig. 7 rayon felt (`10 mm` pocket vs. `20 mm` free cylinder tested); (2) Exact rayon fiber radius & skeletal density ($r_f = 5.0$ vs. $3.5\text{ }\mu\text{m}$ tested); (3) Exact preheater geometry below $y = 0\text{ mm}$ (Fig. 2 shows gas already at $1245\text{ }^\circ\text{C}$ by $y = 10\text{ mm}$); (4) `1400 °C` exceeds solver's `1300 °C` nominal ceiling |
| **`duplicateCheck`** | Programmatic `grep` across `backend/`, `docs/`, `src/`, `tests/` confirmed zero prior occurrences of Sohda, Diefendorf 1997, or `10.7209/tanso.1997.153` |
| **`split`** | `"blind"` |

**Sub-Benchmark 3B — Rayon Carbon-Felt Densification (Fig. 7, `20 Torr = 2.666 kPa`, `0.270 SLM pure CH4`, $\rho_0 = 0.080\text{ g/cm}^3$, `failedSteps = 0`):**

| Variant / Preset | $r_f$ [$\mu\text{m}$] | `1100 °C × 100 h` (Exp `1.075`) | `1300 °C × 18 h` (Exp `1.245`) | `1400 °C × 15 h` *(OOW)* (Exp `0.972`) | In-Scope (`1100+1300`) RMSE | All-3 RMSE | Max `cumC` [%] |
|---|---:|---:|---:|---:|---:|---:|---:|
| `nominal` / `legacy` | 5.0 | 0.1152 (-96.5%) | 0.4742 (-66.2%) | 0.7644 (-23.3%) | 0.8705 | 0.7208 | 0.2287 |
| `nominal` / `ts-bosanquet` | 5.0 | 0.1151 (-96.5%) | 0.4741 (-66.2%) | 0.7644 (-23.3%) | 0.8705 | 0.7208 | 0.2287 |
| `nominal` / **`m3-lh-saturated`** | 5.0 | 0.2044 (-87.5%) | 1.0035 (-20.7%) | 1.3714 (+44.8%) | 0.6389 | **0.5703** | 0.1710 |
| `nominal` / **`m3-lh-pathway`** | 5.0 | 0.1793 (-90.0%) | 0.9889 (-22.0%) | 1.3700 (+44.6%) | 0.6588 | 0.5849 | 0.1730 |
| `nominal` / **`rikvold-m3-pathway`** | 5.0 | 0.1950 (-88.4%) | **1.1440 (-8.7%)** | 1.5623 (+66.2%) | **0.6263** | 0.6146 | 0.5173 |
| `sens-rf3.5` / `m3-lh-pathway` | 3.5 | 0.2488 (-83.0%) | **1.2357 (-0.8%)** | 1.5814 (+68.3%) | **0.5842** | 0.5927 | 0.1234 |
| `sens-freecyl20mm` / `m3-lh-pathway` | 5.0 | 0.1374 (-94.2%) | 1.5356 (+24.9%) | 1.8184 (+94.9%) | 0.6941 | 0.7483 | 0.2242 |

*(Percentages in parentheses are relative $\Delta\rho = \rho - 0.080$ errors; `1400 °C` is tagged `OOW`.)*

**Sub-Benchmark 3A (45 Axial Wall Points, `9 mm` Annulus) & 3C (4 MS Exhaust Speciation Checkpoints, `1300 °C / 20 Torr`):**

| Mode & Kinetics | All-45 RMSE [$\mu\text{m/h}$] | All-45 MAE [$\mu\text{m/h}$] | `1100°C/20T` Peak (Exp `0.22`) | `1300°C/2T` Peak (Exp `1.48`) | `1300°C/10T` Peak (Exp `3.82`) | `1300°C/20T` Peak (Exp `6.40`) | `1300°C/50T` Peak (Exp `9.32`) | `1400°C/20T` Peak (Exp `6.38`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Isothermal / `legacy` | 4.019 | 3.168 | 0.001 | 0.000 | 0.006 | 0.023 | 0.179 | 0.038 |
| Isothermal / `m3-lh-saturated` | 3.860 | 3.010 | 0.003 | 0.001 | 0.028 | 0.185 | 4.150 | 0.357 |
| Isothermal / `m3-lh-pathway` | 3.860 | 3.032 | 0.004 | 0.001 | 0.033 | 0.234 | **5.749** | 0.457 |
| Fig. 2 $T(y)$ / `m3-lh-pathway` | **3.854** | **3.002** | 0.002 | 0.001 | 0.025 | 0.167 | 3.884 | 0.339 |

- **Exhaust MS Speciation (3C, `1300 °C / 20 Torr`)**: Across $\tau \in \{0.12, 0.17, 0.26, 0.43\}\text{ s}$, measured $x_{\text{CH}_4}$ falls from `0.420 -> 0.096` (`50–90%` conversion) and $\text{C}_6\text{H}_6/\text{C}_2\text{H}_2$ plunges `17×` (`0.0030 -> 0.00018`) as homogeneous tar/soot formation consumes aromatics (`>65%` carbon in Fig. 5). Frozen `m3-lh-pathway` predicts only `2–7%` $\text{CH}_4$ conversion (`x_CH4 = 0.9805 -> 0.9275`) and monotonically rising $\text{C}_6\text{H}_6/\text{C}_2\text{H}_2$ (`0.0032 -> 0.0288`).
- **Honest Mechanistic Diagnosis**:
  1. **M3 porous-felt leap at `1300 °C`**: Inside the porous rayon felt (3B), frozen M3 surface-assisted $\text{CH}_4$ activation dramatically outperforms `legacy`/`ts-bosanquet` (`1.0035 / 0.9889 / 1.1440` and `1.2357 g/cm³` at $r_f=3.5\text{ }\mu\text{m}$ vs. `1.245 g/cm³` GT, whereas `legacy` stalls at `0.474 g/cm³`, `-66.2%`).
  2. **Three explicit high-$T$ / low-$P$ / empty-wall gaps**: (a) GRI/Norinaga homogeneous rate tables in [solver_species.py](../../backend/cvi_sim/solver_species.py#L240-L252) and [m3_kinetics.py](../../backend/cvi_sim/m3_kinetics.py#L20-L22) stop at `1523 K (1250 °C)` and pressure scaling clips at `6.0 kPa` (`0.2 × 30 kPa`); (b) non-porous hot graphite walls (`porous_mask = False`) have `k_g1_surface = 0`, missing upstream preheater radical initiation (only at `50 Torr = 6.67 kPa` does homogeneous kinetics activate and jump `m3-lh-pathway` to `5.75 um/h`, `32×` `legacy`'s `0.18 um/h` vs. `9.32 um/h` GT); (c) at `1100 °C`, M3's steep $E_a = 471.1\text{ kJ/mol}$ law drops `190×` below `1300 °C` (`-83%` to `-96.5%`), while at `1400 °C` (OOW) the absence of a homogeneous PAH-to-soot/tar sink causes monotonic overshoot (`+44.6%` to `+68.3%`).

---

### 3.7 `burgio2014-enea-pilot-methane` — ENEA Faenza Pilot Large-Tube $\text{CH}_4/\text{H}_2$ ICVI (M8, Italy)

| §5 Field | Verified Primary Value |
|---|---|
| **`sourceId`** | `burgio2014-enea-pilot-methane` |
| **`doi`** | [`10.3221/IGF-ESIS.30.10`](https://doi.org/10.3221/IGF-ESIS.30.10) — F. Burgio, R. Pilloni, M. Scafè, A. Brentari, C. Mingazzini & A. Donato, *"Chemical vapour infiltration of carbon fiber preforms: influence of process temperature on microstructure and densification"*, *Frattura ed Integrità Strutturale* **30** (2014) 68–74 (Diamond Open Access) |
| **`lab`** | ENEA Faenza Research Center & University of Bologna, Italy |
| **`labLineage`** | `independent-lab` (6th independent country/institution — Italy; zero overlap with `CVI-7/1`, `Li 2008`, `CONTEXTUAL_PAPER_DATA`, or the 6 M4–M5 blind datasets) |
| **`furnace`** | Vertical cylindrical graphite hot-wall resistance furnace: **pilot-scale $\text{ID} = 300\text{ mm}$ ($\ge 200\text{ mm}$)**, **$H = 700\text{ mm}$**, top-down multi-hole gas distributor (`route = "top"`) |
| **`specimens`** | 3 isothermal runs (`CVI1` `1100 °C × 100 h`, `CVI2` `1200 °C × 50 h`, `CVI3` `1300 °C × 50 h`) yielding **6 direct tabular spatial optical PyC coating-rate readings** (Inner & Outer fibers) |
| **`material`** | PAN carbon fiber preform (reported fiber skeletal density $\rho_f = 1.80\text{ g/cm}^3$, p. 72; Dark Laminar PyC texture $A_e = 4\text{–}8^\circ$ across $1100\text{–}1300\text{ }^\circ\text{C}$, Table 2 & Fig. 2). **Explicit `preform_dims_from_ref10` caveat**: exact coupon dimensions and initial bulk porosity $\varepsilon_0$ are referenced to Burgio et al. ECCM15 (2012, Ref. [10], host `escm.eu.org`/`openarchive.enea.it` SSL-unavailable via non-RG OA); frozen evaluation uses a representative $\varnothing 50 \times 15\text{ mm}$ PAN felt ($\varepsilon_0 = 0.80$) with geometry sensitivity verified across $t = 10\text{–}20\text{ mm}$ and $\varepsilon_0 = 0.70\text{–}0.80$ (`< 15%` shift) |
| **`fixture`** | 4 axial specimen rack levels (`250, 375, 500, 625 mm` from inlet) inside the $\varnothing 300 \times 700\text{ mm}$ hot zone; top-down flow |
| **`gasBasis`** | $800\text{ sccm }\text{CH}_4 + 2400\text{ sccm }\text{H}_2 = 3.20\text{ SLM}$ (STP `273.15 K / 101.325 kPa`, **`25% CH4 / 75% H2`**, `carrier = "hydrogen"`), $P_{\text{tot}} = 18\text{ mbar} = 1.80\text{ kPa}$. Independent STP cross-check against printed Table 1: `1100 °C` $v = 0.2135$ (`0.21 m/s`), $\tau = 3.28$ (`3.3 s`); `1200 °C` $v = 0.2291$ (`0.23 m/s`), $\tau = 3.06$ (`3.1 s`); `1300 °C` $v = 0.2446$ (`0.24 m/s`), $\tau = 2.86$ (`2.9 s`) |
| **`tpHistory`** | Isothermal, isobaric: `CVI1` $1100\text{ }^\circ\text{C} \times 100\text{ h}$, `CVI2` $1200\text{ }^\circ\text{C} \times 50\text{ h}$, `CVI3` $1300\text{ }^\circ\text{C} \times 50\text{ h}$, all at $1.80\text{ kPa}$ |
| **`measurementMethod`** | **Table 3 (`digitizedFlag = false`)**: optical micrograph PyC coating deposition rates [$\mu\text{m/h}$] on Inner vs. Outer preform fibers (**6 fibrous spatial readings**) + PLOM extinction angle $A_e = 4\text{–}8^\circ$ (Figs. 2 & 8, `40 um` scale bars). **Mandatory Fig. 6 caveat**: Figure 6 reports He-pycnometer *skeletal* density (`1.80 -> 1.52–1.70 g/cm³` due to porous DL-PyC), **NOT** bulk preform density, and is strictly excluded from bulk-density evaluation |
| **`uncertainty`** | Table 3 rates printed to `0.01 um/h`; coupon-geometry sensitivity across `t = 10–20 mm`, $\varepsilon_0 = 0.70\text{–}0.80$ shifts predicted coating rates by `< 15%` |
| **`digitizedFlag`** | `false` (100% direct tabular values from Table 1 & Table 3) |
| **`missingItems`** | (1) Exact coupon dimensions & initial bulk porosity $\varepsilon_0$ (`preform_dims_from_ref10`, ECCM15 2012 Ref. [10] host SSL-unavailable); (2) Whole-preform bulk density (Fig. 6 is He-skeletal density only); (3) Exact radial offset of coupons on the 4-level axial rack |
| **`duplicateCheck`** | Programmatic check confirmed zero prior occurrences in `CVI-7/1`, `Li 2008`, `CONTEXTUAL_PAPER_DATA`, or the 6 M4–M5 blind datasets |
| **`split`** | `"blind"` |

**Direct Tabular Ground Truth (Table 3) & Frozen Methane Baseline Evaluation (`ID = 300 mm, H = 700 mm, 25% CH4/75% H2, 1.80 kPa, 3.20 SLM`, representative $\varnothing 50 \times 15\text{ mm}$ PAN felt $\varepsilon_0 = 0.80$, `failedSteps = 0` on all 12 runs):**

| Run ID | $T$ [°C] | Time [h] | $\tau$ [s] | Exp Inner / Outer [$\mu\text{m/h}$] (`O/I`) | `legacy` Inner / Outer | `m3-lh-pathway` Inner / Outer (`O/I`) | `m7-high-t-pah-soot` Inner / Outer | `m7-high-t-pah-soot-wall` Inner / Outer (`O/I`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `CVI1` | 1100 | 100 | 3.3 | **0.06 / 0.12** (`2.00×`) | `0.0000 / 0.0000` | `0.0019 / 0.0020` (`1.08×`) | `0.0005 / 0.0006` | `0.0006 / 0.0007` (`1.16×`) |
| `CVI2` | 1200 | 50 | 3.1 | **0.11 / 0.13** (`1.18×`) | `0.0009 / 0.0015` | `0.0205 / 0.0273` (`1.33×`) | `0.0129 / 0.0140` | `0.0147 / 0.0156` (`1.06×`) |
| `CVI3` | 1300 | 50 | 2.9 | **0.02 / 0.70** (`35.0×`) | `0.0139 / 0.0223` | `0.1042 / 0.1334` (`1.28×`) | `0.0469 / 0.0500` | `0.0457 / 0.0481` (`1.05×`) |

- **Geometry Sensitivity Check (`m7-high-t-pah-soot-wall`, `CVI3`)**: `t = 10 mm, eps0 = 0.80` (`0.0432 / 0.0473 um/h`), `t = 20 mm, eps0 = 0.80` (`0.0470 / 0.0519`), `t = 15 mm, eps0 = 0.70` (`0.0460 / 0.0486`) — all within `< 15%`, confirming the discrepancy is kinetic rather than geometric.
- **High-Value Scientific Diagnostic**: Closes the pilot-scale large-tube ($\text{ID} \ge 200\text{ mm}$) gap (`0/3 -> 3/3` with explicit `preform_dims_from_ref10` and Fig. 6 He-skeletal caveats) while exposing severe **75% $\text{H}_2$ inhibition / low-$P$ (`1.80 kPa`) $\text{CH}_4$ activation suppression** across all current methane models (`5–30×` underprediction on `m3-lh-pathway`, `~15×` on `m7-high-t-pah-soot-wall` at `1300 °C`, missing the experimental `35.0×` outer choking jump at `CVI3`).

---

### 3.8 `sohda1998-tanso-part2-gap-flow` — Nippon Oil / Clemson $1300\text{ }^\circ\text{C}$ Wall-Block Gap $V/S$ Scaling Extension (M8, Japan/USA)

| §5 Field | Verified Primary Value |
|---|---|
| **`sourceId`** | `sohda1998-tanso-part2-gap-flow` |
| **`doi`** | [`10.7209/tanso.1998.109`](https://doi.org/10.7209/tanso.1998.109) — Y. Sohda & R. J. Diefendorf, *TANSO* **1998**, No. 182, pp. 109–114 (English text, Gold OA via J-STAGE) |
| **`lab`** | Central Technical Research Laboratory, Nippon Oil Co., Ltd. (Yokohama, Japan) & Ceramic and Materials Engineering, Clemson University (SC, USA) |
| **`labLineage`** | `same-lab-extension` (Part II continuation of `sohda1997-tanso-methane` reactor lineage; adds **+7** cumulative blind cases and **+7** wall spatial readings, **+0** to strictly independent-lab case count) |
| **`furnace`** | Vertical hot-wall graphite tubular furnace enclosing a concentric $\varnothing 56 \times 220\text{ mm}$ graphite block in two interchangeable tubes: **$9\text{ mm}$ annular gap** ($\text{ID} = 74\text{ mm}$) vs. **$15\text{ mm}$ annular gap** ($\text{ID} = 86\text{ mm}$) |
| **`specimens`** | 7 crosshair-verified Fig. 8 mid-block wall-deposition runs at $1300\text{ }^\circ\text{C}$ under matched gas residence time: `9 mm @ 270 sccm` at `2, 10, 20, 50 Torr` (4 points) vs. `15 mm @ 450 sccm` at `2, 10, 20 Torr` (3 points). *(Auxiliary Figs. 1, 3 & 4 additionally report a 4-point `90–700 sccm` $\text{CH}_4$ flow sweep, total carbon material balance, and matched-H/C $\text{CH}_4/\text{C}_2\text{H}_2/\text{C}_6\text{H}_6$ source comparison.)* |
| **`material`** | Dense graphite wall coupons on the concentric $\varnothing 56 \times 220\text{ mm}$ cylindrical block |
| **`fixture`** | Concentric graphite block ($\varnothing 56 \times 220\text{ mm}$) inside $\text{ID} = 74\text{ mm}$ (`9 mm` gap) or $\text{ID} = 86\text{ mm}$ (`15 mm` gap) hot graphite tube; upward flow |
| **`gasBasis`** | 100% pure $\text{CH}_4$, upward STP flow `270 sccm` (`0.270 SLM`, `9 mm` gap) vs. `450 sccm` (`0.450 SLM`, `15 mm` gap) maintaining matched nominal gas residence time; $P \in \{2, 10, 20, 50\}\text{ Torr}$ (`0.2666, 1.3332, 2.6664, 6.6661 kPa`) |
| **`tpHistory`** | Isothermal $1300\text{ }^\circ\text{C}$ (`1573.15 K`), isobaric per run |
| **`measurementMethod`** | Fig. 8 optical/microscopic PyC wall deposition rate [$\mu\text{m/h}$] across pressure and annular gap width (**7 wall spatial readings**) |
| **`uncertainty`** | 400-DPI frame-calibrated centroid crosshair verification (`sohda1998_fig8_calibrated.png`, precision $\le \pm 0.05\text{ }\mu\text{m/h}$) |
| **`digitizedFlag`** | `true` (400-DPI crosshair-verified Fig. 8) |
| **`missingItems`** | (1) Upstream preheater geometry below block entrance; (2) No `50 Torr` experimental point printed for the `15 mm` gap curve in Fig. 8 |
| **`duplicateCheck`** | Distinct geometry-scaling experiments from `sohda1997-tanso-methane` Part I (introduces the wider `15 mm / ID = 86 mm / 450 sccm` annulus); explicitly tagged `same-lab-extension` |
| **`split`** | `"blind"` |

**400-DPI Crosshair-Verified Fig. 8 Ground Truth (`1300 °C`, Matched Residence Time) & Frozen M7-B $V/S$ Diagnostic (`failedSteps = 0`):**

| Annular Gap / Flow (`ID`) | Model / Source | `2 Torr` (`0.27 kPa`) | `10 Torr` (`1.33 kPa`) | `20 Torr` (`2.67 kPa`) | `50 Torr` (`6.67 kPa`) |
|---|---|---:|---:|---:|---:|
| **`9 mm` gap, `270 sccm` (`ID = 74 mm`)** | **Exp (Fig. 8)** | **1.54 µm/h** | **3.70 µm/h** | **5.36 µm/h** *(peak)* | **3.89 µm/h** *(turnover)* |
| `9 mm` gap, `270 sccm` | `m3-lh-pathway` (center) | `0.001` | `0.020` | `0.119` | `2.653` |
| `9 mm` gap, `270 sccm` | `m7-high-t-pah-soot-wall` (center, soot%) | `0.034` (`0.0%`) | `0.643` (`7.2%`) | `3.122` (`43.1%`) | `4.729` (`77.4%`) |
| **`15 mm` gap, `450 sccm` (`ID = 86 mm`)** | **Exp (Fig. 8)** | **1.28 µm/h** | **7.25 µm/h** *(2.0× jump!)* | **2.78 µm/h** *(early crash!)* | — |
| `15 mm` gap, `450 sccm` | `m3-lh-pathway` (center) | `0.001` | `0.023` | `0.148` | — |
| `15 mm` gap, `450 sccm` | `m7-high-t-pah-soot-wall` (center, soot%) | `0.025` (`0.0%`) | `0.674` (`7.3%`) | `3.434` (`42.7%`) | — |

- **High-Value Scientific Diagnostic**: At matched gas residence time, frozen `m7-high-t-pah-soot-wall` predicts nearly identical wall rates (`0.643 vs. 0.674 um/h` at `10 Torr`; `3.122 vs. 3.434 um/h` at `20 Torr`) and soot yield (`43.1% vs. 42.7%`) across the `9 mm` and `15 mm` gaps, missing the experimental **volume-to-surface ($V/S$) scaling** that doubles the `10 Torr` peak (`7.25 vs. 3.70 um/h`) and shifts soot turnover down from `20–50 Torr` to `10–20 Torr` in the wider `15 mm` annulus. This isolates $V/S$-sensitive radical wall termination and homogeneous PAH maturation as a crisp post-M8 physical frontier.

---

## 4. Phase M6 Frozen Blind Re-Audit (Zero Fitting, Strictly Opt-In)

Phase M6 addresses the two classes of first-principles kinetic and transport omissions diagnosed during the M5 blind audit (Section 3.4–3.6) through **strictly opt-in** physics modules — [m6_propane_kinetics.py](../../backend/cvi_sim/m6_propane_kinetics.py) and [m6_methane_kinetics.py](../../backend/cvi_sim/m6_methane_kinetics.py) — with **zero parameter fitting** to any blind dataset and **zero runtime Cantera dependency** (all mechanism rate tables are statically embedded as NumPy arrays).

- **Bit-Exact Pre-M6 Invariance**: Default `CVI-7/1` (`fixed, nominal, legacy`), legacy propane (`kineticsModel = "legacy"`), `m3-lh-saturated`, and `m3-lh-pathway` remain bit-exact untouched (`MAX_ABS_DIFF = 0.0`).
- **8 Frozen Blind Presets (`split = "blind"`, `scorecard = null`, `zeroFitting = true`)**: Phase M6 appends 3 strictly frozen opt-in presets — `m6-propane-pathway` (`supportedGases = ["propane"]`), `m6-high-t-soot` (`supportedGases = ["methane"]`, `wallReactionMode = "off"`), and `m6-high-t-soot-wall` (`supportedGases = ["methane"]`, `wallReactionMode = "graphite-wall"`) — alongside the 5 frozen M0–M5 presets (`legacy`, `ts-bosanquet`, `rikvold-stell-ts`, `m3-lh-saturated`, `m3-lh-pathway`), with symmetric `PRESET_METHANE_ONLY` / `PRESET_PROPANE_ONLY` auto-skip routing.
- **Automated Regression Gates**: [test_m6_propane_kinetics.py](../../tests/backend/test_m6_propane_kinetics.py) and [test_m6_methane_high_t_soot.py](../../tests/backend/test_m6_methane_high_t_soot.py).

### 4.1 Phase M6-A — First-Principles C- & H-Conserving Propane Pathway (`kineticsModel = "m6-propane-pathway"`)

**Primary Literature Provenance & Stoichiometric Proof (Zero Blind Fitting):**
- **Exact 5-Species Basis (`C3H8, C2H4, C6H6, H2, C2H2`)**: Restores the previously hardcoded-zero acetylene (`c5`) intermediate and eliminates all three legacy H-atom stoichiometry defects (`+3 H` in `G1`, `-2 H` in `G2`, `-2 H` in `S2`). Direct elemental matrix multiplication verifies $\max_r \|E\boldsymbol{\nu}_r\|_\infty = 0$ across all 8 homogeneous and heterogeneous steps (`G1`, `G2a`, `G2b`, `G3`, `S1`, `S2`, `S5`, `S3`).
- **Homogeneous Rates**: Statically embedded `10 × 5` $(T, P)$ rate tables (`800–1250 °C`, `0.5–50 kPa`) extracted via Cantera 3.1.0 from **CRECK C1–C3 HT** (`C1_C3_HT_114_1999`, Serse et al., *Carbon Trends* **11** (2023) 100263, DOI [`10.1016/j.cartre.2023.100263`](https://doi.org/10.1016/j.cartre.2023.100263)), cross-checked against **GRI-Mech 3.0** (`k_g2a` agrees within `2.7–10.7%` across `1050–1200 °C`), including parallel propargyl/C4 direct aromatization (`G2b`: $\text{C}_2\text{H}_4 \to \tfrac{1}{3}\text{C}_6\text{H}_6 + \text{H}_2$ scaled by $\operatorname{clip}(x_{\text{HC}}, 10^{-4}, 1.0)^{0.38}$), serial Norinaga & Deutschmann (2007/2008) $\text{C}_2\text{H}_2 \to \tfrac{1}{3}\text{C}_6\text{H}_6$ (`G3`, low-$P$ floor extended to `0.45 kPa`), smooth Arrhenius continuation below `800 °C`, and strict cold cutoff at `T <= 550 K`.
- **Unified M3 Surface Chemistry**: Zero unvalidated direct alkane surface deposition (`k_s1 = 0`), Li et al. (2008 Table 1) `k_s2, k_s5, k_s3`, and competitive single-site Langmuir–Hinshelwood inhibition $\theta = [1 + (3.8/h_{\text{scale}})c_4 + 2.5(c_2 + c_5)]^{-1}$ shared directly with frozen `m3-lh-pathway` (Becker & Hüttinger 1998, `10.1016/S0008-6223(97)00177-2`; Zhang, Hu & Hüttinger 2002, `10.1016/S0008-6223(02)00206-3`).
- **Discrete Conservation, M1 Convergence & M4-P1 Stefan Closure**: Reactor H-atom imbalance drops by $>10^{10}\times$ from legacy **`6.28–23.0%`** (Vignoles) and **`0.37–23.4%`** (Park) down to **`<= 6.29e-10%`** (2D Vignoles), **`<= 1.36e-8%`** (2D Park), and **`<= 7.14e-5%`** (3D Park BiCGSTAB `rtol = 1e-7`). Every 2D and 3D case converges with **`failedSteps = 0`** (`9–15` Picard iterations), unheated 3D yields exact zero deposition (`rho = 1.3400 g/cm³`), and M4-P1 Stefan molar expansion on `F2` / `P5-3` closes to `feltCSumOverCIdeal = 0.984 / 0.968` with `H_imb <= 5.06e-10%` (`failedSteps = 0`, vs. legacy Stefan `H_imb = 21–27%`).

**Frozen Blind Re-Audit — Legacy Propane vs. Opt-In `m6-propane-pathway` (`standard` grid, M1 adaptive, zero fitting):**

| Blind Metric (`vignoles2012-lcts-propane` & `park1994-krict-propane`) | Legacy Propane (`ts-bosanquet`) | `m6-propane-pathway` (`ts-bosanquet`) | `m6-propane-pathway` (`rikvold-stell-ts`) | Notes / Ablation Comparison |
|---|---:|---:|---:|---|
| Analytical stoichiometry defect $\max\|E\nu\|_\infty$ | `+3.0 / -2.0 H` | **`0.0`** | **`0.0`** | Exact C & H balance on all 8 reactions |
| Reactor H-atom imbalance (2D Vignoles / 2D Park / 3D Park) | `6.28–23.0%` / `0.37–23.4%` / non-cons. | **`<= 6.29e-10%`** / **`<= 1.36e-8%`** / **`<= 7.14e-5%`** | **`<= 6.71e-10%`** / **`<= 1.30e-8%`** / — | 3D limited strictly by BiCGSTAB `rtol = 1e-7` |
| **Vignoles 2012** Fibrous-5 border MAPE ($\delta_{\text{cyl}}$) | `65.94%` | **`39.45%`** (`-26.5 pp`) | **`39.05%`** (`-26.9 pp`) | GRI-3.0 serial ablation `P-A`: `47.41%` / `45.11%` |
| **Vignoles 2012** Fibrous-5 center MAPE ($\delta_{\text{cyl}}$) | `38.23%` | `103.36%` | `111.00%` | Single-scale felt open-core diffusivity vs. bimodal 2.5D tows |
| **Vignoles 2012** Fibrous-5 positive border–center gradient sign | `3 / 5` (`-0.04..+0.06 um`) | **`5 / 5`** (`+0.13..+0.49 um`) | **`5 / 5`** | Gradient MAE `4.794 -> 4.484 um` (`ts`) |
| **Vignoles 2012** `950 °C` 60-ppi foams `F1 / F2` (exp `25 / 37 um`) | `2.89 / 4.13 um` (`88.64%`) | **`7.54 / 13.75 um`** (`66.34%`, **`3.3× F2`**) | **`8.09 / 15.57 um`** (**`62.78%`**, **`3.8× F2`**) | Preserves `F2 > F1` maturation (Li ratio inverts `F2 < F1`) |
| **Park 1994** 8-run $L_8$ Spearman rank correlation $r$ | `0.5422` | **`0.6747`** (`+0.1325`) | `0.4579` | Strong monotonic trend lift on `ts-bosanquet` |
| **Park 1994** All-8 bulk density RMSE [$\text{g/cm}^3$] | `0.1373` (`rikvold`: `0.1378`) | `0.1454` (MAE `0.1226`) | **`0.1277`** (MAE `0.1074`) | `rikvold` beats both legacy baselines; `failedSteps = 0` |
| **Park 1994** `No. 6` (`reconcile-outlet`) `cumC` / `H_imb` | `2.92e-10%` / H-violating | **`1.44e-10%`** / **`6.77e-9%`** | — | `rhoPred = 1.5000 g/cm³`, `failedSteps = 0` (`9.80%` under `legacy-frozen`) |

**Honest Remaining Non-Kinetic Gaps (M6-A):**
1. **Single-scale felt closure cap (`4.50 um`) vs. bimodal 2.5D inter-tow coatings (`12–13 um`)**: At $\varepsilon_0 = 0.82$, $r_f = 3.5\text{ }\mu\text{m}$, single-scale cylindrical closure caps $\delta_{\text{cyl,max}} = 4.50\text{ }\mu\text{m}$ while open-core diffusivity drives core thickness to `3.7–4.2 um` (lifting center $\delta_{\text{cyl}}$ MAPE to `103.4%`), whereas border $\delta_{S_v}$ reaches `12.05–12.78 um` (matching `P5-1: 12.0 um` and `P5-3: 13.0 um`). Resolving intra-tow choking alongside `12–13 um` outer bundle coatings requires a dual-porosity bundle-matrix microstructure model, not kinetic tuning.
2. **Park 1994 carbonized phenolic-cloth reactive $S_v$**: The dense carbonized phenolic-resin cloth (`rho0 = 1.34 g/cm³`, $\varepsilon_{\text{open}} = 27.4\%$) has $5$–$15\times$ smaller reactive macropore/crack $S_v$ than an equivalent $r_f = 3.5\text{ }\mu\text{m}$ random fiber felt, causing bulk density and `1100 °C` surface-core contrast overshoot across all kinetics models.
3. **Vignoles `950 °C` 60-ppi foam growth rate (`7.54 / 13.75` vs. `25 / 37 um`)**: Methane-calibrated Li 2008 `k_s3` (`Ea = 217 kJ/mol`) drops `5×` from `1050 °C` to `950 °C` and omits direct propene/heavy-PAH sticking on ultra-low-$S_v$ foams; frozen M3 `K_HC = 2.5` is intentionally retained for methane/propane unification and zero-blind-selection integrity.
4. **5-species lumping of slow `CH4` carbon**: Full CRECK 0D pyrolysis routes `18.5–24.0%` of propane carbon into slow `CH4` at `950–1050 °C`; the 5-species basis retains 100% of propane carbon in active `C2 -> C2H2/C6H6`, introducing a known `~20%` upper-bound carbon availability bias cleanly addressable in a future 6-species extension.

### 4.2 Phase M6-B — High-$T$/Low-$P$ Methane Kinetics, Carbon-Conserving Soot Aerosol Sink & Geometric Graphite Wall (`kineticsModel = "m6-high-t-soot"`, `wallReactionMode = "off" | "graphite-wall"`)

**Primary Literature Provenance & Physical Closures (Zero Blind Fitting):**
- **Isothermal Cantera GRI-Mech 3.0 2D/3D Tables (`800–1450 °C`, `0.25–100 kPa`)**: Forensic audit proved to 7 significant digits that legacy `GRI_METHANE_K30_S` and `GRI_C2H4_1PCT_K30_S` were extracted with Cantera's default **adiabatic** reactor (`energy = 'on'`), self-cooling `1523 K (1250 °C)` methane by **`158 K`** (to `1365.0 K`, suppressing `k_g1` by `3.75–4.75×`) and `1% C2H4` by `48.7 K` before clamping flat above `1250 °C` and below `6.0 kPa`. M6-B embeds static **isothermal** (`energy = 'off'`), half-life-safe molar disappearance tables (`12 T × 10 P` for `k_g1, k_g2`; `12 × 10 × 8` for feed-H₂ inhibition `r_H2 = 0..20`) directly in [m6_methane_kinetics.py](../../backend/cvi_sim/m6_methane_kinetics.py) (zero runtime Cantera dependency).
- **Extended Norinaga Aromatization & Site/Collision Ceilings**: Extends Norinaga & Deutschmann (2007/2008, [`10.1021/ie061207p`](https://doi.org/10.1021/ie061207p), [`10.1002/kin.20302`](https://doi.org/10.1002/kin.20302)) `C2H2 -> 1/3 C6H6` along its exact Arrhenius slope to `1723.15 K (1450 °C)`, `x_C2H2 = 0.25`, and low-$P$ floor `0.15 kPa`; applies smooth CRECK active-site saturation ($\Gamma_s = 8 \times 10^{14}\text{ sites/cm}^2$, Serse et al. 2023, [`10.1016/j.cartre.2023.100263`](https://doi.org/10.1016/j.cartre.2023.100263)) and Hertz–Knudsen gas-kinetic collision ceilings ($Z_{\text{coll},i} = \sqrt{RT/(2\pi M_i)}$) to prevent exponential divergence at `>= 1400 °C`.
- **Verbatim Leung–Lindstedt–Jones (1991) Carbon-Conserving Soot Aerosol Sink**: Transports open-gas non-infiltrating soot carbon $c_{\text{soot}}$ and particle number density $n_{\text{soot}}$ using verbatim LLJ (1991, *Combust. Flame* **87**(3–4), 289–305, DOI [`10.1016/0010-2180(91)90114-Q`](https://doi.org/10.1016/0010-2180(91)90114-Q)) nucleation (`A1 = 1e4 s^-1, Ta1 = 21100 K, Cmin = 100, rho_s = 2000 kg/m³`), implicitly linearized Brownian coagulation (`Ca = 9.0`), and surface growth (`A2 = 6000 m^(1/2)/s, Ta2 = 12100 K`) coupled with pyrolytic Langmuir–Hinshelwood H₂ site inhibition $\theta$ (Becker & Hüttinger 1998; Frenklach & Wang 1991, [`10.1016/S0082-0784(06)80426-1`](https://doi.org/10.1016/S0082-0784(06)80426-1)) plus Li/Norinaga `C6H6` condensation onto soot surface area ($\theta k_{s3}^{\text{eff}} A_s c_3$). Enforces exact instantaneous **4-channel species carbon conservation** ($\dot{C}_{\text{in}} = \dot{C}_{\text{out,gas}} + \dot{C}_{\text{dep,felt}} + \dot{C}_{\text{dep,wall}} + \dot{C}_{\text{soot,aerosol}}$) within **`< 3.5e-11%`** (2D-RZ) and **`< 2.9e-4%`** (3D).
- **Opt-In Mesh-Independent Geometric Hot Graphite Wall (`wallReactionMode = "off" | "graphite-wall"`)**: Computes exact FVM non-porous hot wall area per cell volume $S_{v,\text{wall}} = (A_{\text{wall}}/V_{\text{cell}})\cdot\text{void}$ (matching Sohda's `9 mm` annulus analytic `0.089850 m²` to 6 digits in 2D-RZ; using exact $\pi/4$ smooth-cylinder Manhattan projection in 3D within `-1.60%` of 2D) and evaluates smooth-wall CH₄ initiation at the exact $S_v \to 0$ limit $v_{\text{wall,act}} = k_{\max,\text{eff}}/S_{\text{sat}}$, proving grid independence across `fast / standard / fine` (`T1300-P20Torr`: `outletXCh4 = 0.1477 / 0.1464 / 0.1464`, `wallDep = 2.95% / 2.94% / 2.94%`) and 2D/3D parity (`soot = 57.2% vs. 56.4%` at `1300 °C`; `91.2% vs. 90.3%` at `1400 °C`), while strictly isolating `r_c_wall` from porous felt density updates.
- **Conditional High-$T$/Low-$P$ Window**: `Config` unlocks `temperature <= 1450 °C` and `pressure >= 0.25 kPa` strictly when `kineticsModel == "m6-high-t-soot"` (preserving `<= 1300 °C` and `>= 1.0 kPa` for all other models) and emits structured window codes `WINDOW_M6_HIGH_T_SOOT`, `WINDOW_M6_GRAPHITE_WALL`, and `WINDOW_HIGH_T_ABOVE_1300C`.

**Frozen Blind Re-Audit & Zero-Distortion Cross-Check (`m3-lh-pathway` vs. Opt-In `m6-high-t-soot`, `failedSteps = 0` everywhere):**

| Benchmark / Audit Gate | Baseline (`m3-lh-pathway`) | `m6-high-t-soot` (`wall = "off"`) | `m6-high-t-soot` (`wall = "graphite-wall"`) | Experimental GT / Diagnostic Note |
|---|---:|---:|---:|---|
| **Sohda 1997 3A** (45 axial wall pts) RMSE [$\mu\text{m/h}$] | `3.860` (MAE `3.032`) | `3.106` (`-19.5%`, MAE `2.463`) | **`2.431`** (**`-37.0%`**, MAE `1.914`) | `T1400-P20Torr` RMSE **`4.941 -> 0.874 um/h`** (**`5.7×`** better) |
| **Sohda 1997 3B** Rayon felt `1100 / 1300 / 1400 °C` [$\text{g/cm}^3$] | `0.1793 / 0.9889 / 1.3700` (no turnover) | `0.1708 / 0.9001 / 0.9892` (flat) | **`0.1908 / 0.8795 / 0.7898`** (**turnover YES**) | Exp `1.075 / 1.245 / 0.972`; cum. `soot = 0.0% / 36.6% / 72.6%` (`0.008% / 36.62% / 72.64%`); all-3 RMSE **`0.5849 -> 0.5623`** |
| **Sohda 1997 3C** Exhaust `X_CH4` ($\tau = 0.12$–$0.43\text{ s}$) | `0.981 -> 0.928` (`2–7%` conv.) | `0.756 -> 0.398` (`24–60%`) | **`0.350 -> 0.142`** (**`65–86%` conv.**) | Exp `0.420 -> 0.096` (`58–90%` conv.) |
| **Sohda 1997 3C** Exhaust `X_C2H2` ($\tau = 0.12$–$0.43\text{ s}$) | `0.0010 -> 0.0089` (rising) | `0.0178 -> 0.0254 -> 0.0306 -> 0.0280` | **`0.0475 -> 0.0540 -> 0.0497 -> 0.0348`** | Exp `0.170 -> 0.091 -> 0.044 -> 0.016` (captures turnover & decay) |
| **Nam 2020** (M4 blind, 9 runs) RMSE / Open-pore $\Delta\rho$ MAPE | `0.0440` / `29.58%` | **`0.0435`** / **`25.40%`** | **`0.0431`** / `27.94%` | **Improves** both bulk RMSE and open-pore MAPE |
| **Benzinger II/III** (M4 stress test, 10 curves) Part II / III `|endErr|` | `100.67%` / `99.34%` | `100.35%` / `98.85%` | `100.70%` / `99.25%` | Unchanged ceramic capillary closure stress test |
| **Jeong 2019** (M4 blind, `1200 °C, 1.33 kPa`) `P100` [nm/h] | `138.35` (`4.5×` P-clamp bias) | `96.79` | `100.70` | Exp `179.7`; `wall="off"` shift = `-18.2` (no `< 6 kPa` clamp) + `-23.3` (`5.8%` soot) = `-41.5`; `wall="graphite-wall"` adds `+3.9 nm/h` |
| **`CVI-7/1`** `legacy` (`fixed, nominal, legacy`) | Frozen | **Bit-exact (`0.0`)** | **Bit-exact (`0.0`)** | Strictly opt-in; zero distortion to M0 fixed baseline |
| **`CVI-7/1`** `Li 2006` (`0 / 4 / 10 kPa H2`) [$\text{g/cm}^3$] | `1.8970 / 1.7585 / 1.4356` | `1.8972 / 1.7615 / 1.4471` | `1.8991 / 1.7654 / 1.4550` | `0.00–0.80%` (`wall="off"`, `sootMax <= 0.13%`) / `0.00–1.35%` (`wall="graphite-wall"`, `sootMax <= 0.15%`), both dropping monotonically with H₂ |
| **`CVI-7/1`** `Benzinger I–III` & 3D `Tang 2018` [$\text{g/cm}^3$] | `1.9380` & `1.7887` | `1.9380` & `1.7535` (`-2.0%`) | `1.9380` & `1.7629` (`-1.4%`) | Zero degradation across 2D & 3D literature checks |
| **Instantaneous 4-Channel Species Carbon Balance** (2D-RZ / 3D) | `<= 4.0e-11%` (no soot/wall) | `< 4.4e-11%` (2D) | **`< 3.5e-11%` (2D) / `< 2.9e-4%` (3D)** | Soot aerosol closure `< 4.1e-14%` (2D) / `<= 2.21e-7%` (3D); multi-step `legacy-frozen` runs show `0.003–0.20%` (3B) / `1.49%` (3D `1300 °C`) |

**Honest Remaining Gaps (M6-B & Overall Registry):**
1. **Sohda 3A low-pressure (`2–10 Torr`) & 3B `1100 °C` rayon felt**: `T1300-P2Torr` (`0.047` vs. `1.48 um/h`), `T1300-P10Torr` (`0.654` vs. `3.82 um/h`), and `Felt-1100C-100h` (`0.1908` vs. `1.075 g/cm³`) remain underpredicted due to (a) unmodeled upstream preheater residence length below `y = 0 mm` (Sohda Fig. 2 already reads `1245 °C` at `y = 10 mm`), (b) disordered high-roughness rayon carbon fibers with higher reactive area than smooth PAN fibers, and (c) low-pressure direct radical ($\text{CH}_3\cdot$, $\text{C}_2\text{H}\cdot$) wall sticking absent from the 5-species molecular network.
2. **Sohda 3C exhaust `C6H6` plateau at `tau = 0.43 s`**: While `tau = 0.12 s` matches within `26%` (`6.70e-4` vs. `5.30e-4`), at `tau = 0.43 s` predicted `C6H6` plateaus at `2.40e-3` vs. measured `3.00e-6` (`C6H6/C2H2 = 0.0689` vs. `0.00018`). This reflects a structural 5-species trade-off in which a single aromatic surrogate `c3` represents both monocyclic benzene and heavier depositing PAHs (`A2–A4`); resolving both exhaust `C6H6` decay and wall deposition simultaneously requires a 6th heavy-PAH species in a future phase.
3. **Jeong 2019 `P5` (`95% H2`) & Benzinger II/III $\alpha\text{-Al}_2\text{O}_3$**: `P5` remains severely underpredicted (`0.72` vs. `18.0 nm/h`) under extreme vacuum H₂ dilution, and Benzinger II/III remains unchanged (`~99–100%` overshoot) due to sintered ceramic capillary closure ($\varepsilon_{\text{res}} \approx 12.7\%$ vs. felt `6.0%`).
4. **Open industrial GT gaps unchanged (`0 / 3`, `0 / 3`, `0 / 10`)**: Phase M6 improves first-principles physics on existing lab-scale blind datasets without adding partner industrial furnace campaigns; all three industrial targets in Section 8 remain open gaps.

---

## 5. Phase M7 Frozen Blind Re-Audit (Zero Fitting, Strictly Opt-In)

Phase M7 addresses the two primary structural frontiers identified during the M6 blind re-audit (Section 4) — single-scale felt closure capping bimodal 2.5D inter-tow coatings at `4.50 um` and the 5-species single-aromatic trade-off on high-$T$ benzene depletion vs. PyC wall deposition — through **strictly opt-in** first-principles modules ([m7_dual_scale.py](../../backend/cvi_sim/m7_dual_scale.py) and [m7_pah_kinetics.py](../../backend/cvi_sim/m7_pah_kinetics.py)) with **zero blind-split fitting** and **zero runtime Cantera dependency**.

- **Bit-Exact Pre-M7 Invariance**: Default `CVI-7/1` (`fixed, nominal, legacy`), `legacy`, `ts-bosanquet`, `rikvold-stell-ts`, `m3-lh-saturated`, `m3-lh-pathway`, `m6-propane-pathway`, and `m6-high-t-soot` remain bit-exact untouched (`MAX_ABS_DIFF = 0.0`).
- **12 Frozen Blind Presets (`split = "blind"`, `scorecard = null`, `zeroFitting = true`)**: Phase M7 appends 4 strictly frozen opt-in presets alongside the 8 M0–M6 presets — `m7-dual-scale-propane` (`m7-dual-scale-tow` + `m6-propane-pathway`, `supportedGases = ["propane"]`), `m7-dual-scale-methane` (`m7-dual-scale-tow` + `m3-lh-pathway`, `supportedGases = ["methane"]`), `m7-high-t-pah-soot` (`ts-bosanquet` + `m7-high-t-pah-soot`, `wallReactionMode = "off"`, `supportedGases = ["methane"]`), and `m7-high-t-pah-soot-wall` (`ts-bosanquet` + `m7-high-t-pah-soot`, `wallReactionMode = "graphite-wall"`, `supportedGases = ["methane"]`) — preserving symmetric `PRESET_METHANE_ONLY` / `PRESET_PROPANE_ONLY` auto-skip routing.
- **Automated Regression Gates**: [test_m7_dual_scale.py](../../tests/backend/test_m7_dual_scale.py) and [test_m7_pah_soot.py](../../tests/backend/test_m7_pah_soot.py).

### 5.1 Phase M7-A — Coupled Dual-Scale Tow + Inter-Tow Macropore Model (`microstructureModel = "m7-dual-scale-tow"`, Canonical `D3_cmt_cc2_ec06`)

**Independent Synchrotron X-Ray CMT Provenance & Exact Conservation (Zero Blind Fitting):**
- **Coindreau & Vignoles (2005) Fig. 9 X-Ray CMT Anchor**: Every geometric constant is frozen directly from 3D synchrotron X-ray CMT measurements on 2.5D needled C/C preforms (Coindreau & Vignoles, *J. Mater. Res.* **20**(9), 2005, 2328–2339, DOI [`10.1557/JMR.2005.0311`](https://doi.org/10.1557/JMR.2005.0311)): intra-tow fiber packing fraction $\phi_{f,\text{tow}} = 0.58$, yarn half-thickness $L_{\text{tow}} = 150\text{ }\mu\text{m}$ (Fig. 4d), reference raw inter-tow macroporosity $\varepsilon_{\text{macro,ref}} = 0.50$, and CC2 CMT-anchored Tomadakis–Sotirchos inter-tow bundle radius $R_{\text{bundle,ref}} = 14.90\text{ }\mu\text{m}$ ($21.75\text{ }\mu\text{m}$ at CC2 $\varepsilon = 0.228$, $S_v = 31{,}000\text{ m}^{-1}$). Against Coindreau & Vignoles Fig. 9 (`CC0 / CC1 / CC2` measured $S_v = 146\text{k} / 102\text{k} / 31\text{k m}^{-1}$, CC2 $d_h = 29.4\text{ }\mu\text{m}$), canonical `D3_cmt_cc2_ec06` reproduces **`145.7k / 89.9k / 29.1k m^-1`** (**`-0.2% / -11.9% / -6.0%`**, CC2 $d_h = 28.6\text{ }\mu\text{m}$), whereas unimodal `ts-bosanquet` predicts $S_v$ rising in the wrong direction to `387.9k m^-1` (`+1151%`).
- **Coupled Dual-Porosity Formulation & Exact Mass Conservation**: Evolves two coupled porosity fields $(\varepsilon_{\text{micro}}(\mathbf{x},t), \varepsilon_{\text{macro}}(\mathbf{x},t))$ with intra-tow Rikvold–Stell $S_v$ (*J. Colloid Interface Sci.* **108**, 1985, [`10.1016/0021-9797(85)90246-2`](https://doi.org/10.1016/0021-9797(85)90246-2)), Vignoles et al. (*J. Mater. Res.* **22**(6), 2007, [`10.1557/jmr.2007.0216`](https://doi.org/10.1557/jmr.2007.0216)) Table I CMT yarn tortuosity ($\varepsilon_{\text{in-tow},c} = 0.04$) and Eq. (11)–(13) viscous macropore permeability, per-species intra-tow Thiele effectiveness $\eta_{\text{tow},i} = \tanh(\Phi_{\text{tow},i})/\Phi_{\text{tow},i}$, directional Tomadakis–Sotirchos / Tomadakis–Robertson transport tensors, exact stereological inter-tow coating identity $d(-\varepsilon_{\text{macro}})/d\delta_{\text{macro}} \equiv S_{v,\text{macro}}^{\text{geom}}$, and opt-in $\varepsilon_0 \in [0.08, 0.99]$, $r_{f,0} \in [1, 50]\text{ }\mu\text{m}$ foam-safe bounds (removing the `eps0 <= 0.96` / `r_f <= 15 um` `3.33×` foam $S_{v,0}$ inflation; incompatible with `couplingMode = "two-scale"`). Across all 2D-RZ and 3D runs, `solidInventoryDefectG <= 1.4e-14 g` (`<= 8.88e-15 g` for `D3`), $|\varepsilon - (\varepsilon_{\text{micro}} + \varepsilon_{\text{macro}})| \le 10^{-15}$, `failedSteps = 0`, M4-P1 Stefan is finite, Park `No. 6` `reconcile-outlet` closes to `cumC = 1.7e-10%`, and wall-clock time is `-7%` to `-17%` vs. `ts-bosanquet` (zero extra PDEs). Emits additive `diagnostics.dualScale` telemetry and `WINDOW_M7_DUAL_SCALE_TOW`.

**Frozen Blind Re-Audit — Single-Scale vs. Opt-In `m7-dual-scale-tow` (`D3_cmt_cc2_ec06`, `failedSteps = 0` across 2D/3D):**

| Benchmark / Audit Metric | Single-Scale Baseline (`ts-bosanquet`) | Canonical M7-A (`D3_cmt_cc2_ec06`) | Structural Sensitivity / Scope Note |
|---|---:|---:|---|
| **Coindreau & Vignoles (2005) CMT** `CC0 / CC1 / CC2` $S_v$ [$\text{k m}^{-1}$] | `145.7 / 255.3 / 387.9` (`+1151%` CC2) | **`145.7 / 89.9 / 29.1`** (**`-0.2% / -11.9% / -6.0%`**) | Measured CMT: `146 / 102 / 31 k m^-1` (`d_h = 29.4` vs. `28.6 um`); `D1` misses CC2 by `-90.7%` |
| **Vignoles 2012** (w/ M6-A, 5 fibrous) $\delta_{\text{macro}}$ range & `clMic` | Capped $\delta_{\text{cyl}} \le 4.50\text{ }\mu\text{m}$ | **`12.8–23.8 um`** (`P5-1..P2-3`), **`clMic = 1.00`** | Breaks `4.5 um` single-scale cap cleanly; `P0.5-1 = 3.61 um`, `e_mic = 0.013`, `eta_tow = 0.37–0.60` |
| **Vignoles 2012** (w/ M6-A, 5 fibrous) `B > C` sign / `GradMAE` | Capped $\delta_{\text{cyl}}$ (`GradMAE 4.48 um`) | **`5 / 5`** (**`GradMAE = 3.33 um`**) | `delta_cyl` Border/Center MAPE **`45.67% / 87.16%`** (`delta_macro`: `130.08% / 533.46%`); foams **`87.5%`**, zero blowup |
| **Park 1994** (w/ M6-A) 64-slice $\Delta\rho_{\text{S-C}}$ RMSE [$\text{g/cm}^3$] | `0.1623` | **`0.1000`** (**`-38%`**) | Resin-char cloth laminate sensitivity `D1b` (`R_tow = 150 um`): **`0.0392`** (`-76%`), `Spearman 0.9398` |
| **Park 1994** (w/ M6-A) 2D Bulk $\rho$ RMSE / Spearman $r$ | `0.1454` / `0.6747` | `0.2083` / `0.6747` | Transparent bulk overshoot under frozen M6-A propane (`D1b`: `0.1619` / `0.9398`) |
| **Park 1994** (w/ M6-A) 3D Heated Box `No. 5` vs. `No. 1` [$\text{g/cm}^3$] | `1.669 < 1.776` (inverted) | **`1.768 > 1.747`** (**`No. 5 > No. 1` restored**) | Unheated 3D `No. 1` exact `1.3400`; `D1b`: `1.677 > 1.522` (`fail = 0`) |
| **Nam 2020** (`m3-lh-pathway`) All-9 $\rho$ RMSE / Open MAPE | `0.0440` / `29.58%` | **`0.0454`** / `82.25%` | Pitch + nanographite matrix contains fine shrinkage microcracks (Open MAPE gap) |
| **Jeong 2019** (`m3-lh-pathway`) `P100` `svEq / macroCoat` [nm/h] | `138.4` | **`140.6 / 141.8`** | Exp `179.7 nm/h`; slight improvement over single-scale `ts-bosanquet` |
| **`CVI-7/1` (`m3`)** `Benzinger I–III` vs. random felts (`Tang / Li`) | `+7.7..+15.4%` vs. `-12.5%..+5.2%` | **`+6.5%..+14.1%`** (beats `ts`) vs. **`-22%..-52%`** | **Honest scope boundary**: random non-tow felts (`Tang/Li`) should stay on `ts-bosanquet`/`rikvold-stell-ts` |
| **Conservation & Invariance** (2D-RZ & 3D) | `CVI-7/1` frozen | `defG <= 1.4e-14 g`, `|eps - sum| <= 1e-15`, `fail = 0` | Bit-exact `0.0` invariance on `legacy`, `ts-bosanquet`, `rikvold-stell-ts`, and `CVI-7/1` |

**Honest Remaining Scope Boundaries & Non-Microstructural Gaps (M7-A):**
1. **Material-architecture scope (`2.5D/3D` tow preforms & carbon-cloth laminates vs. random felts)**: Unbundled random carbon felts (`Tang 2018` $\varepsilon_0 = 0.93$, `Li 2006` $\varepsilon_0 = 0.929$) do not possess `58%`-packed woven yarns and drop `-21.8%..-51.8%` under `D3` (vs. `-12.5%..+5.2%` on `ts-bosanquet`). Users modeling non-tow random carbon felts should remain on `ts-bosanquet` or `rikvold-stell-ts`; similarly, Nam 2020's pitch + nanographite shrinkage microcracks keep `Open MAPE` at `82.25%` under `D3`.
2. **Resin-char cloth laminate sensitivity (`Park 1994` `D3` vs. `D1b`)**: `D3_cmt_cc2_ec06` is the sole zero-fitting formulation anchored to synchrotron CMT across all three infiltration stages (`CC0–CC2`), achieves `5/5` Vignoles gradient sign, and preserves `Benzinger I–III` & `Nam 2020` RMSE, whereas `D1b_ts150_perc` (`R_tow = 150 um`, directional percolation) better matches smooth resin-char inter-ply channels on Park 1994 (`Spearman 0.9398`, `Δρ_S-C 0.0392`) at the cost of `-90.7%` CC2 $S_v$ error and `3/5` Vignoles gradients.
3. **Vignoles 2012 kinetic gap (`1050 °C` `delta_macro` overshoot & `950 °C` foam undershoot)**: Under frozen M6-A propane kinetics (no propane heavy-PAH maturation species), linear PyC growth velocity remains `2–6×` too fast at `1050 °C` (`P5-2/P5-3/P2-3`: `12.8–23.8 um` vs. `4–13 um`) and `7–10×` too slow on `950 °C` foams (`F1/F2`: `2.6 / 5.4 um` vs. `25 / 37 um`) — a kinetic frontier rather than a dual-scale microstructure defect.

### 5.2 Phase M7-B — 6-Species Heavy-PAH ($\text{C}_{16}\text{H}_{10}$) + Pure PAH-Dimerization Soot Kinetics (`kineticsModel = "m7-high-t-pah-soot"`, Canonical `P6-pure-pah`)

**Primary Literature Provenance, Exact Stoichiometry & Acyclic M-Matrix DAG (Zero Blind Fitting):**
- **Explicit 6th Gas Species `c6 = A4` Pyrene ($\text{C}_{16}\text{H}_{10}$) & Static Primary Tables (Zero Runtime Cantera)**: Introduces pyrene (`M = 0.202255 kg/mol`, Fuller $V_F = 204.30$, $d_{\text{LJ}} = 7.24\text{ \AA}$; Fuller, Ensley & Giddings 1969, [`10.1021/j100845a020`](https://doi.org/10.1021/j100845a020); Wang & Frenklach 1994, [`10.1016/0010-2180(94)90167-8`](https://doi.org/10.1016/0010-2180(94)90167-8)) as the heavy-PAH surrogate (`A2–A4`), governed by statically embedded NumPy tables extracted via Cantera 3.1.0 from **CRECK `CVICVD_2210`** (452 species, 24,041 reactions; Serse et al., *Carbon Trends* **11**, 2023, [`10.1016/j.cartre.2023.100263`](https://doi.org/10.1016/j.cartre.2023.100263)) combined with **GRI-Mech 3.0**, **Norinaga & Deutschmann** (2007/2008), **Appel, Bockhorn & Frenklach (ABF 2000)** (*Combust. Flame* **121**, [`10.1016/S0010-2180(99)00135-2`](https://doi.org/10.1016/S0010-2180(99)00135-2)), **Leung, Lindstedt & Jones (LLJ 1991)** (*Combust. Flame* **87**, [`10.1016/0010-2180(91)90114-Q`](https://doi.org/10.1016/0010-2180(91)90114-Q)), **Pejpichestakul et al. (2019)** ([`10.1016/j.combustflame.2019.04.001`](https://doi.org/10.1016/j.combustflame.2019.04.001)), and **Li et al. (2007/2008)** ([`10.1016/j.ces.2007.01.069`](https://doi.org/10.1016/j.ces.2007.01.069)).
- **Pure PAH-Dimerization Soot Nucleation & Exact Element Conservation**: Splits CRECK/HACA ring growth into two individually C- and H-conserving steps (`R4a`: $\text{C}_6\text{H}_6 \to \tfrac{3}{8}\text{C}_{16}\text{H}_{10} + \tfrac{9}{8}\text{H}_2$; `R4b`: $\text{C}_2\text{H}_2 \to \tfrac{1}{8}\text{C}_{16}\text{H}_{10} + \tfrac{3}{8}\text{H}_2$, summing identically to $\text{C}_6\text{H}_6 + 5\,\text{C}_2\text{H}_2 \to \text{C}_{16}\text{H}_{10} + 3\,\text{H}_2$), replaces empirical LLJ $\text{C}_2\text{H}_2 \to \text{Soot}$ nucleation with verbatim CRECK neutral pyrene dimerization ($2\,\text{C}_{16}\text{H}_{10} \to 32\,\text{C}_{\text{soot}} + 10\,\text{H}_2$, $k_{\text{dim}}(T) = 1.1206\times 10^3\,T^{0.5}\text{ m}^3/(\text{mol}\cdot\text{s})$) alongside LLJ $\text{C}_2\text{H}_2$ soot surface growth and graphitic PAH condensation ($\phi_{\text{soot}}\theta k_{s6} A_s c_6$), and derives collision-capped `k_s6` from the verbatim CRECK `CVICVD_2210.surface` Group 10 (`C10H8`) vs. Group 8 (`C6H6`) ratio (`16 C/mol` felt/wall PyC deposition). Analytical element conservation is exact (`max |E @ nu| = 0.0` across all 15 reactions, both C and H).
- **Acyclic M-Matrix DAG, 2D/3D Parity & Mesh Independence**: Solves $c_1 \to c_2 \to c_5 \to c_3 \to c_6 \to (c_{\text{soot}}, n_{\text{soot}}) \to c_4$ as diagonally dominant M-matrices (`failedSteps = 0` everywhere), closing exact 4-channel carbon and H-atom balances to **`<= 3.64e-11%` (C) / `<= 5.95e-11%` (H)** in 2D-RZ and **`<= 2.06e-5%`** in 3D BiCGSTAB (2D/3D heated-tube parity: `1300 °C` PAH `35.07 vs. 35.00 ppm`, soot `58.50% vs. 57.67%`; `1400 °C` PAH `11.04 vs. 10.70 ppm`, soot `92.47% vs. 91.64%`; 3D coupled felt `reconcile-outlet` C imbalance `1.32e-5%`; M4-P1 Stefan C imbalance `1.47e-12%`). Mesh refinement on Sohda 3A (`1300 °C / 20 Torr`, `fast [18×55] / standard [37×110] / fine [56×165]`) confirms grid independence (`peakWallUmH = 3.454 / 3.396 / 3.413 um/h`, `outletPahPpm = 42.77 / 42.09 / 43.04 ppm`, `15` iterations on all 3 grids). Shares the conditional `800–1450 °C` / `0.25–100 kPa` methane window with M6-B, emits `WINDOW_M7_HIGH_T_PAH_SOOT` plus additive `outletPahPpm` / `peakPahMolM3` / `pahFluxMolS` / `pahCarbonFluxMolS` telemetry, and is fully compatible with `m7-dual-scale-tow`.

**Frozen Blind Re-Audit & Cross-Check (`m6-high-t-soot` vs. Opt-In `m7-high-t-pah-soot`, `failedSteps = 0` everywhere):**

| Benchmark / Audit Gate | M5 (`m3-lh-pathway`) | M6-B (`m6-high-t-soot`) | **M7-B (`m7-high-t-pah-soot`)** | Experimental GT / Diagnostic Note |
|---|---:|---:|---:|---|
| **Stoichiometry `max \|E @ nu\|`** (15 rxns, C & H) | — | `0.0` (5-sp) | **`0.0` (C: `0.0`, H: `0.0`)** | Exact HACA split (`hacaCombinedErr = 0.0`) |
| **Sohda 3A** (`graphite-wall`, 45 pts) RMSE / MAE [$\mu\text{m/h}$] | `3.860` / `3.032` | `2.431` / `1.914` | **`2.013` / `1.577`** (**`-17.2%` vs. M6-B**) | **`-47.8%` vs. M5**; `1300/50T` RMSE **`3.11 -> 1.20 um/h`**; `1300/20T` peak `1.87 -> 3.39` (exp `6.40`) |
| **Sohda 3B** Rayon felt `1100 / 1300 / 1400 °C` (`wall`) [$\text{g/cm}^3$] | `0.179 / 0.989 / 1.370` | `0.191 / 0.880 / 0.790` | **`0.191 / 0.871 / 0.628`** (**turnover YES**) | Exp `1.075 / 1.245 / 0.972`; `1100 °C` soot `0.0001%` (zero low-$T$ nucleation leakage) |
| **Sohda 3C** `tau = 0.12 s` `X_C6H6` (`wall`) | — | `6.70e-4` | **`5.32e-4`** (**`0.4%` error**) | Exp `5.30e-4`; `PAH = 27.74 ppm`, `soot = 2.02%` |
| **Sohda 3C** `tau = 0.43 s` `X_C6H6` / `C6H6/C2H2` (`wall`) | `—` / `0.0288` | `2.40e-3` / `0.0689` | **`8.23e-4` (`2.92×` lower) / `0.0243` (`2.84×` lower)** | Matches full 452-sp Cantera CRECK `CVICVD_2210` (`7.49e-4` @ 48% soot); `PAH = 40.06 ppm` |
| **Nam 2020** (9 runs, `off` / `wall`) RMSE [$\text{g/cm}^3$] & Open MAPE | `0.0440` / `29.58%` | `0.0435` (`0.0431`) / `25.40%` | **`0.0401` (`0.0394`) / `24.52%`** | **Beats M6-B & M3** on bulk RMSE, Open MAPE & `maxCImb` (**`0.115%`** vs. M6 `0.385%`) |
| **Jeong 2019** (M4 blind, `1200 °C, 1.33 kPa`, `off` / `wall`) `P100` [nm/h] | `138.35` | `96.79` / `100.70` | **`98.38` / `104.69`** | Slight improvement over M6-B (`P5 = 0.65 / 0.76 nm/h`) |
| **Benzinger II/III** (10 curves) Part III Transient RMSE | `0.1175` | `0.1165` | **`0.1155`** | Part II `0.1129` unchanged; zero ceramic-domain regression |
| **`CVI-7/1`** `legacy` & 7-case `fast` (`1070–1100 °C`) | `11.46%` | `10.43%` (Tang `4.37%`) | **Legacy `0.0`**; M7-B **`10.53%`** (Tang **`3.57%`**) | **`0.0%` soot** across all 7 cases; max porosity shift `0.58 pct pts` |
| **2D / 3D C & H Conservation & Mesh Independence** | `<= 4.0e-11%` (2D) | `< 3.5e-11%` / `< 2.9e-4%` | **`<= 5.95e-11%` (2D) / `<= 2.06e-5%` (3D)** | Mesh `fast/std/fine` `peakWallUmH = 3.454 / 3.396 / 3.413 um/h` (`15 iters`) |

**Honest Remaining Gaps (M7-B & Overall Registry):**
1. **Sohda 3C `tau = 0.43 s` isothermal gas-phase benzene floor (`8.23e-4` vs. MS `3.0e-6`, `~270×`)**: Independent full **452-species, 24,041-reaction Cantera CRECK `CVICVD_2210`** isothermal PFR simulation yields `X_C6H6 = 5.04e-3` at `0.43 s` and `7.49e-4` (`C6H6/C2H2 = 0.0077`) at `48%` soot (`1.50 s`). This proves `m7-high-t-pah-soot` faithfully reproduces full isothermal gas-phase CRECK kinetics and indicates that the remaining `~270×` gap to Sohda's quadrupole MS reading likely arises from downstream transfer-line / quench condensation onto soot/walls or heterogeneous aromatic ring scission absent from isothermal gas mechanisms.
2. **Sohda 3A `1400 °C / 20 Torr` peak overshoot (`10.14` vs. `6.38 um/h`, RMSE `2.72` vs. M6-B `0.87`)**: While `graphite-wall` cuts overall 45-pt RMSE by `-17.2%` (`2.431 -> 2.013 um/h`) and slashes `1300/50T` RMSE (`3.11 -> 1.20 um/h`), `1400/20T` overshoots moderately; moreover, running with `wallReactionMode = "off"` leaves unconsumed `c6` at `48–83 ppm` (`1400/20T` diagnostic peak `20.68 um/h`, 45-pt RMSE `4.272`), confirming that `wallReactionMode = "graphite-wall"` is physically required for hot-wall annular reactors at `1300–1400 °C`.
3. **Sohda 3B `1100 °C` rayon felt (`0.191` vs. `1.075 g/cm³`) & methane-only scope**: The `1100 °C` low-pressure (`2.67 kPa`) rayon-felt underprediction is inherited identically from GRI-Mech methane initiation (`m3`, `m6`, and `m7` all yield `0.18–0.19 g/cm³`). `m7-high-t-pah-soot` is strictly scoped to `gas = "methane"` (`800–1450 °C`, `0.25–100 kPa`); propane remains on `m6-propane-pathway`.
4. **Open industrial GT gaps remain completely unchanged (`0 / 3`, `0 / 3`, `0 / 10`)**: Phase M7 advances dual-scale fibrous microstructure and heavy-PAH soot physics on the existing 6 lab-scale blind datasets without adding partner industrial furnace campaigns; all three industrial targets in Section 8 (`0 / 3` multi-layer, `0 / 3` large-tube, `0 / 10` industrial blind runs) remain open gaps.

---

## 6. Phase M8 Frozen Blind Re-Audit (Zero Fitting, Strictly Opt-In)

Phase M8 closes the two primary physics frontiers identified during the M6/M7 blind re-audits (Sections 4–5) — propane heavy-PAH maturation, primary demethanation `CH4` bypass, and aerosol soot depletion on the kinetics side, and pre-carbonized resin/pitch-char cloth-laminate shrinkage-crack morphology on the microstructure side — through **strictly opt-in** first-principles modules ([m8_propane_pah_kinetics.py](../../backend/cvi_sim/m8_propane_pah_kinetics.py) and [m8_laminate.py](../../backend/cvi_sim/m8_laminate.py)) with **zero blind-split fitting** and **zero runtime Cantera dependency**, while expanding the verified blind suite to **8 datasets / 55 cases / 138 spatial readings / 17 frozen presets**.

- **Bit-Exact Pre-M8 Invariance**: Default `CVI-7/1` (`fixed, nominal, legacy`), `legacy`, `ts-bosanquet`, `rikvold-stell-ts`, `m3-lh-saturated`, `m3-lh-pathway`, `m6-propane-pathway`, `m6-high-t-soot`, `m7-dual-scale-tow`, and `m7-high-t-pah-soot` remain bit-exact untouched (`MAX_ABS_DIFF = 0.0`).
- **17 Frozen Blind Presets (`split = "blind"`, `scorecard = null`, `zeroFitting = true`)**: Phase M8 appends **5** strictly frozen opt-in presets alongside the 12 M0–M7 presets — `m8-propane-pah` (`ts-bosanquet` + `m8-propane-pah`, `wallReactionMode = "off"`, `supportedGases = ["propane"]`), `m8-dual-scale-propane-pah` (`m7-dual-scale-tow` + `m8-propane-pah`, `wallReactionMode = "off"`, `supportedGases = ["propane"]`), `m8-dual-scale-propane-pah-wall` (`m7-dual-scale-tow` + `m8-propane-pah`, `wallReactionMode = "graphite-wall"`, `supportedGases = ["propane"]`), `m8-laminate-methane` (`m8-laminate-crack` + `m3-lh-pathway`, `wallReactionMode = "off"`, `supportedGases = ["methane"]`), and `m8-laminate-propane-pah` (`m8-laminate-crack` + `m8-propane-pah`, `wallReactionMode = "off"`, `supportedGases = ["propane"]`) — preserving symmetric `PRESET_METHANE_ONLY` / `PRESET_PROPANE_ONLY` auto-skip routing across all 8 blind datasets.
- **Automated Regression Gates**: [test_m8_propane_pah.py](../../tests/backend/test_m8_propane_pah.py) and [test_m8_laminate_and_gt.py](../../tests/backend/test_m8_laminate_and_gt.py).

### 6.1 Phase M8-A — Propane Heavy-PAH ($\text{C}_{16}\text{H}_{10}$) + Slow-$\text{CH}_4$ Bypass + Soot Kinetics (`kineticsModel = "m8-propane-pah"`)

**Primary Literature Provenance, 20-Reaction Exact Stoichiometry & Acyclic M-Matrix DAG (Zero Blind Fitting):**
- **7 Active Gas Species + 2-Eq Soot Aerosol in Acyclic DAG**: Solves $c_1\,(\text{C}_3\text{H}_8) \to c_{\text{CH}_4}\,(\text{CH}_4) \to c_2\,(\text{C}_2\text{H}_4) \to c_5\,(\text{C}_2\text{H}_2) \to c_3\,(\text{C}_6\text{H}_6) \to c_6\,(\text{C}_{16}\text{H}_{10}) \to (c_{\text{soot}}, n_{\text{soot}}) \to c_4\,(\text{H}_2)$ as diagonally dominant M-matrices (`failedSteps = 0` everywhere), with zero runtime Cantera dependency via statically embedded `12 × 10` (`800–1450 °C`, `0.25–100 kPa`) NumPy arrays (`K1, F_CH4, K2A, K2B_PURE`) extracted from Cantera 3.1.0 **CRECK `CVICVD_2210`** (452 species, 24,041 reactions; Serse et al., *Carbon Trends* **11**:100263, 2023, DOI [`10.1016/j.cartre.2023.100263`](https://doi.org/10.1016/j.cartre.2023.100263)) + pure 0D CRECK dilution laws ($f_{\text{CH}_4} = \operatorname{clip}(f_{\text{CH}_4,\text{pure}}\,x_{\text{HC}}^{0.115082}(1 + 0.577434\,x_{\text{H}_2,\text{in}}), 0.05, 0.95)$, $k_{g2b} = k_{g2b,\text{pure}}\,x_{\text{HC}}^{0.436420}$) + **GRI-Mech 3.0** (Smith et al. 1999) isothermal `CH4` secondary cracking + frozen M7-B CRECK PAH/HACA (`C6H6/C2H2 -> C16H10`; independently verified within `6–27%` in propane bath across `1000–1200 °C`) + **Norinaga & Deutschmann (2007/2008)** ([`10.1021/ie061207p`](https://doi.org/10.1021/ie061207p)) + **Appel, Bockhorn & Frenklach (2000)** ([`10.1016/S0010-2180(99)00135-2`](https://doi.org/10.1016/S0010-2180(99)00135-2)) + **Pejpichestakul et al. (2019)** ([`10.1016/j.combustflame.2019.04.001`](https://doi.org/10.1016/j.combustflame.2019.04.001)) verbatim neutral pyrene dimerization ($2\,\text{C}_{16}\text{H}_{10} \to 32\,\text{C}_{\text{soot}} + 10\,\text{H}_2$, $k_{\text{dim}} = 1.1206\times 10^3\,T^{0.5}\text{ m}^3/(\text{mol}\cdot\text{s})$, `use_llj_nuc = False`) + **Leung, Lindstedt & Jones (1991)** ([`10.1016/0010-2180(91)90114-Q`](https://doi.org/10.1016/0010-2180(91)90114-Q)) growth/coagulation + **Li & Deutschmann (2007/2008)** ([`10.1016/j.ces.2007.01.069`](https://doi.org/10.1016/j.ces.2007.01.069)) + **Becker & Hüttinger (1998)** ([`10.1016/S0008-6223(97)00177-2`](https://doi.org/10.1016/S0008-6223(97)00177-2)) LH inhibition + verbatim CRECK `CVICVD_2210.surface` Group 10 (`C10H8`, $E_a = 59.03\text{ kcal/mol}$) vs. Group 8 (`C6H6`, $E_a = 77.10\text{ kcal/mol}$) heavy-PAH deposition multiplier (`163.2×` at `950 °C`, `93.0×` at `1050 °C`, `72.4×` at `1100 °C`, `31.2×` at `1300 °C`).
- **Exact Element Conservation, M4-P1 Stefan & Grid Independence**: All 20 reactions satisfy analytical element conservation to machine precision (`maxAbsC = 1.11e-16`, `maxAbsH = 0.0`, `maxG1ParametricErr = 0.0`, `hacaCombinedErr = 0.0`). Across all 2D-RZ blind runs: `failedSteps = 0`, instantaneous 4-channel C balance `<= 1.80e-10%`, H-atom balance `<= 1.12e-8%`; in 3D BiCGSTAB: `instC <= 4.39e-5%`, `H <= 4.39e-5%`; Park `No. 6` `reconcile-outlet` closes to `solidDefectG = -5.33e-15 g`, `cumC = 1.71e-11%`, `H = 8.93e-9%`; M4-P1 Stefan closes on `F2` (`expansion = 2.458`, `cSum/cIdeal = 0.9899`, `cumC = 6.74e-12%`) and `P5-3` (`expansion = 3.062`, `cSum/cIdeal = 1.0183`, `cumC = 1.06e-12%`); mesh refinement on Vignoles `P5-2` (`fast [17×30] / standard [34×60] / fine [51×90]`) converges monotonically (`rhoMean = 1.7118 -> 1.6302 -> 1.5985`, `1.9%` `standard -> fine`). Conditionally unlocks `800–1450 °C` and `0.25–100 kPa` for propane (`WINDOW_M8_PROPANE_PAH`) and surfaces additive `outletCh4MolPct`, `ch4CarbonFluxMolS`, `outletPahPpm`, `peakPahMolM3`, `pahCarbonFluxMolS`, and `maxHydrogenImbalancePct` diagnostics.

**Frozen Blind Re-Audit — Vignoles 2012 (*Ceram. Eng. Sci. Proc.* **33**(8), 2012, [`10.1002/9781118217528.ch16`](https://doi.org/10.1002/9781118217528.ch16)) & Park 1994 (*Korean J. Mater. Res.* **4**(3), 1994, `KoreaScience:JAKO199411920332295`) (`standard` grid, zero fitting):**

| Benchmark Suite | Metric | M6-A (`m6-propane` + `ts`) | M7-A (`m6-propane` + `dual`) | **M8-A (`m8-propane-pah` + `ts`)** | **M8-A (`m8-propane-pah` + `dual`)** | **M8-A (`m8-propane-pah` + `dual` + `wall`)** | **Joint M8-A × M8-B (`m8-laminate-propane-pah`)** |
|---|---|---:|---:|---:|---:|---:|---:|
| **Vignoles 2012** (5 fibrous) | Macro Border / Center MAPE [%] | — | `130.1 / 533.5` | — | **`88.9 / 246.7`** | **`85.1 / 242.0`** | *(out of scope for laminate)* |
| **Vignoles 2012** (5 fibrous) | Macro Gradient MAE [$\mu\text{m}$] (`+grad`) | — | `3.328 (5/5)` | — | **`2.781 (5/5)`** | `2.918 (5/5)` | — |
| **Vignoles 2012** (5 fibrous) | Cyl Border / Center MAPE [%] | `39.5 / 103.4` | `45.7 / 87.2` | `45.7 / 64.2` | `51.8 / 49.3` | `52.5 / 48.7` | — |
| **Vignoles 2012** (`950 °C` foams) | `F1/F2` Cyl / Macro MAPE [%] | `66.3 / —` | `88.5 / 87.5` | **`44.4 / —`** (`F2 = 24.2 um`) | `78.3 / 74.3` (`F2 = 12.2 um`) | `78.8 / 74.9` | — |
| **Vignoles 2012** (`P5-3` / `P2-3`) | Macro B/C [$\mu\text{m}$] (`exp 13/3`, `4/1`) | — | `23.8/20.2` · `12.8/11.9` | — | **`14.0/8.3` · `7.6/5.0`** | **`13.6/8.2` · `6.9/4.8`** | — |
| **Park 1994 2D** (8 runs) | All-8 Bulk Density RMSE [$\text{g/cm}^3$] | `0.1454` | `0.2083` | **`0.0946`** (`-35%`) | **`0.1409`** (`-32%`) | **`0.1398`** | **`0.1435`** (`0.1428` wall; `-28%` vs. M8-B+M6 `0.1978`) |
| **Park 1994 2D** (8 runs) | All-8 Bulk Density MAE [$\text{g/cm}^3$] | `0.1226` | `0.1801` | **`0.0675`** (`-45%`) | **`0.0924`** (`-49%`) | **`0.0907`** | **`0.0930`** (`0.0916` wall) |
| **Park 1994 2D** (64 slices) | Surface–Core $\Delta\rho_{\text{S-C}}$ RMSE [$\text{g/cm}^3$] | `0.1623` | `0.1000` | `0.1153` | **`0.0619`** (`-38%`) | **`0.0608`** | **`0.0730`** (`0.0717` wall; `-29%` vs. `0.1030`) |
| **Park 1994 2D** (8 runs) | Spearman Rank $r$ | `0.6747` | `0.6747` | `0.4699` | `0.5663` | `0.5302` | `0.5302` |
| **Numerical Closure** | `failedSteps` / 2D `instC%` / 2D `H%` | `0 / 2.7e-10 / 0` | `0 / 2.2e-10 / 0` | **`0 / 1.8e-10 / 1.0e-8`** | **`0 / 1.2e-10 / 1.0e-8`** | **`0 / 1.4e-10 / 1.1e-8`** | **`0 / 1.0e-10 / 1.1e-8`** |

**Ablation Proof (`m7-dual-scale-tow`, `standard` grid) — Why BOTH `c_ch4` Bypass AND Heavy-PAH/Soot Are Required:**

| Ablation Variant | Vignoles Macro B/C MAPE | Vignoles `F2` Macro [$\mu\text{m}$] | Vignoles `P5-3` Soot [%] | Vignoles `P5-3` $x_{\text{CH}_4}$ [%] | Park All-8 RMSE | Park `No. 4` Soot [%] | Park `No. 6` Soot [%] |
|---|---:|---:|---:|---:|---:|---:|---:|
| `m7a_dual_m6` (no `CH4`, no PAH/soot) | `130.1 / 533.5%` | `5.37` | `0.00%` | `0.00%` | `0.2083` | `0.00%` | `0.00%` |
| `ablat_ch4_only` (`CH4` ON, PAH/soot OFF) | `136.1 / 506.2%` | `7.34` | `0.00%` | `22.74%` | `0.2032` | `0.00%` | `0.00%` |
| `ablat_pah_only` (`CH4` OFF, PAH/soot ON) | `85.9 / 228.9%` | `11.09` | `63.83%` *(runaway)* | `0.00%` *(unphysical)* | `0.1394` | `82.52%` *(runaway)* | `97.13%` |
| **Full `m8_dual_off` (`CH4` ON + PAH/soot ON)** | **`88.9 / 246.7%`** | **`12.21`** *(best dual)* | **`47.59%`** | **`19.40%`** *(CRECK 21.4%)* | **`0.1409`** | **`61.64%`** *(CRECK 54.2%)* | **`92.34%`** *(CRECK 88.5%)* |

**High-$T$ Propane Soot Onset (`950–1400 °C`, `2.67 kPa`, $\tau = 0.35\text{ s}$, `graphite-wall`) & 2D-RZ vs. 3D Parity (`failedSteps = 0`):**
- Monotonic soot onset across `950 -> 1100 -> 1250 -> 1300 -> 1400 °C`: `sootLossPct = 0.13% -> 37.22% -> 79.41% -> 86.21% -> 95.66%`; `outletCh4MolPct = 30.59% -> 19.14% -> 11.50% -> 7.27% -> 0.70%`; `wallDepPct = 0.02% -> 0.97% -> 2.32% -> 2.44% -> 2.30%` (`instC <= 1.26e-12%`, `H <= 3.85e-12%`).
- **`1300 °C` 2D-RZ vs. 3D Parity (`graphite-wall`)**: `outletCh4` `7.27% vs. 7.33%`, `outletPah` `46.42 vs. 46.40 ppm`, `sootLoss` `86.21% vs. 85.41%`, `wallDep` `2.44% vs. 3.15%` (`3D instC = 9.93e-6%`, `H = 2.71e-5%`, `failedSteps = 0`).
- **Park 1994 3D Heated Box & Unheated Gate**: All 3 microstructures (`ts-bosanquet`, `m7-dual-scale-tow`, `m8-laminate-crack`) pass heated `No. 1 / No. 5` (`instC <= 3.73e-5%`, `H <= 3.81e-5%`, `failedSteps = 0`) and unheated `No. 1` (`rho3dPred = 1.3400` exact, `outletCh4 = 0.00%`, `outletPah = 0.0 ppm`).

**Honest 0D CRECK & Blind Limitations (M8-A):**
1. **0D vs. 452-Species CRECK `CVICVD_2210` Soot & `CH4` Caveats (20 conditions, `C_err <= 1.8e-12%`, `H_err <= 2.8e-12%`)**: `m8-propane-pah` matches CRECK `x_CH4` within `~0.3–2.5%` abs and reproduces soot onset thresholds (`< 0.1%` vs. `> 3%`), but mid-to-heavy soot runs `~1.5–2×` higher than CRECK `BIN1+` (`51.1% vs. 26.0%` at `1050 °C, 1 s`; `82.0% vs. 42.8%` at `1300 °C, 0.2 s`) because `C10H8..C14H10` are lumped into `c6 (C16H10)` (`638 vs. 159 ppm` at `1050 °C, 0.2 s`), accelerating quadratic pyrene dimerization and LLJ `C2H2` growth. In addition, pure-`CH4` GRI-3.0 `k_ch4` decays slightly slower than radical-rich CRECK propane at long `1100–1300 °C` times (`16.0% vs. 10.6%` at `1100 °C, 15 s`; `12.6% vs. 7.9%` at `1300 °C, 0.2 s`).
2. **Remaining `950 °C` Foam `F1 (0.2 s)` & `P5-1/P5-2` Macro Gaps**: On `ts-bosanquet`, 2-foam MAPE drops `66.3% -> 44.4%` (`F2 = 24.17`, `F1 = 11.47` vs. `37 / 25 um`), while remaining `F1` underprediction reflects naphthalene `C10H8` (`266 ppm`) forming earlier than pyrene `C16H10` (`3.3 ppm`) at `0.2 s` (and `m7-dual-scale-tow` partitions `eps0 = 0.98` foams with non-zero tow volume). `P5-1/P5-2` macro-pore thicknesses still overshoot under `m7-dual-scale-tow`.
3. **Park 1994 `900 °C` (`No. 1 / No. 2`) Overshoot**: All 3 microstructures still overshoot `No. 1` (`1.596–1.686` vs. `1.39 g/cm³`) and `No. 2` (`1.504–1.618` vs. `1.36 g/cm³`), depressing Spearman $r$ (`0.6747 -> 0.5663 / 0.5302 / 0.4699`) despite cutting All-8 RMSE by `28–35%` and MAE by `45–49%` — pointing to phenolic-char surface deactivation or non-isothermal preheat effects absent from isothermal PAN-fiber Li 2008 kinetics.
4. **Table Boundary Notes**: `M8_PROPANE_F_CH4` touches its `0.9000` clip at `(800–850 °C, 100 kPa)`, and `M8_PROPANE_K2B_PURE` retains a minor authentic CRECK benzene-ring-opening dip (`4/110` cells) at `1450 °C, 1–5 kPa`.

### 6.2 Phase M8-B — Pre-Carbonized Cloth-Laminate Crack Microstructure (`microstructureModel = "m8-laminate-crack"`)

**4 Strictly Independent Peer-Reviewed Literature Anchors (Zero Fitting to Park 1994 or Nam 2020; Zero Runtime Cantera):**
1. **Char-Filled Intra-Tow Premise — Alghamdi, Mummery & Sheikh (2013/2014/2019)**: *Modelling Simul. Mater. Sci. Eng.* **21**:085014 (DOI [`10.1088/0965-0393/21/8/085014`](https://doi.org/10.1088/0965-0393/21/8/085014); Manchester PhD Thesis 2014 Tables 4.4–4.5) measures `63.8%` fiber + `34.4%` carbonized phenolic matrix + only `1.8%` residual intra-tow void vs. `18.6%` macro-crack porosity in 1st-carbonized 2/2 twill cloth laminates, corroborated by *Materials* **12**:3750 (2019, DOI [`10.3390/ma12223750`](https://doi.org/10.3390/ma12223750), SEM trans-tow crack width `7.9 um`, spacing `0.39 mm`). Bare-fiber intra-tow Rikvold–Stell $S_v$ is physically absent; CVI infiltrates the planar/trans-tow crack network.
2. **Shrinkage-Crack Aperture & Anisotropic Permeability — Lavaggi & Advani (2025/2026)**: *Composites Part A* (DOI [`10.1016/j.compositesa.2025.109126`](https://doi.org/10.1016/j.compositesa.2025.109126); Univ. Delaware PhD Thesis 2026 Tables 3.1–3.2 & 4.3, Figs. 2.3/2.5/4.8) measures air Klinkenberg slip $b = 3.55\text{ kPa}$ across four $1000\text{ }^\circ\text{C}$ 1st-carbonized 2×2 twill T800SC laminates (`B5, C5, B33, C33`, mean $\varepsilon_{\text{ref}} = 0.21325$) $\Rightarrow$ exact Maxwell–Klinkenberg parallel-plate aperture **$H_{c0} = 6\lambda P / b = 11.46\text{ }\mu\text{m}$** ($w_{c0} = 5.73\text{ }\mu\text{m}$, $d_{h0} = 22.92\text{ }\mu\text{m}$), 70-subvolume 6-µm $\mu$CT PoroS permeability $K_\parallel = 2.80\times 10^{-13}\text{ m}^2$, $K_\perp = 4.60\times 10^{-14}\text{ m}^2$ (`6.09×` anisotropy), impermeable-ply sheet-constriction ratio **$f_{\text{sheet}} = 2.19$** (`50.72 / 23.20`), and pulse-decay percolation cutoff between `6.9%` (`K_i = 0`) and `8.9%` (`2e-16 m^2`).
3. **Residual Closed Porosity & Tapered-Slit Stereology — Vorel, Zeman, Šejnoha & Tomková (2013)**: *Int. J. Multiscale Comput. Eng.* (`arXiv:1001.4063`, Table 1 & p. 6) measures `8% ± 3.5%` irreducible residual closed porosity ($\Rightarrow \varepsilon_{\text{closed,lam}} = 0.08$, Hermite band `0.04`, low-$\varepsilon_0$ guard $\min(0.08, 0.5\varepsilon_0)$) and tapered crack aspect ratio `0.4 ± 0.2`, yielding $H_c(\varepsilon) = H_{c0}\sqrt{\varepsilon/\varepsilon_0}$ and $S_v^{\text{geom}}(\varepsilon) = (2\varepsilon_0/H_{c0})\sqrt{\varepsilon/\varepsilon_0}$ with exact stereological identity $-d\varepsilon/d\delta \equiv S_v^{\text{geom}}(\varepsilon)$ (verified to `1.71e-13`).
4. **Cross-Ply Shrinkage-Crack Corroboration — Wittel, Schulte-Fischedick, Kun, Kröplin & Frieß (2003)**: *Comput. Mater. Sci.* **28** (`arXiv:1509.00970`, DLR Stuttgart) reports cross-ply open porosity `13–18%` and crack density `5.98/mm` ($\Rightarrow$ aperture `~13–18 um`).

- **Independent Permeability Cross-Check & Conservation (`failedSteps = 0`)**: Combining parallel-plate slit Poiseuille flow with Vignoles et al. (2007) Eq. (11–13) and Tomadakis & Sotirchos (1993) 2D exponents at $\varepsilon_p = 0.08$ predicts **$K_\parallel(\varepsilon_{\text{ref}}) = 2.54\times 10^{-13}\text{ m}^2$** (`9%` vs. Lavaggi `2.80e-13`) and **$K_\perp(\varepsilon_{\text{ref}}) = 4.59\times 10^{-14}\text{ m}^2$** (exact vs. `4.60e-14`, anisotropy `5.52×` vs. `6.09×`) with zero empirical multipliers. Park `No. 6` `reconcile-outlet` closes with `solidInventoryDefectG = 1.78e-15 g` (`0.0 g` Stefan ON) and `C% = 1.46e-12%`; 2D-RZ vs. 3D cylinder parity is `0.161%` (`1.7346` vs. `1.7374 g/cm³`); Park 3D unheated box is exact `1.3400 g/cm³`. Emits `WINDOW_M8_LAMINATE_CRACK` plus mandatory out-of-window warning `WINDOW_M8_LAMINATE_HIGH_POROSITY_OOW` whenever $\varepsilon_0 > 0.45$.

**Frozen Blind Benchmark Scorecard — Target Pre-Carbonized Cloth Laminates (`Nam 2020` & `Park 1994`, `standard` grid, `failedSteps = 0`):**

| Dataset | Preset / Pairing | Primary Metrics | High-$P$ Plateau / 64-Slice Gradient Highlight |
|---|---|---|---|
| **`nam2020-vast`** (9 runs, $\varepsilon_0 = 15.1\%$) | `m3-lh-pathway` (baseline) | All-9 $\rho$ RMSE `0.0440`, all9MAPE `51.2%`, open5MAPE **`29.6%`** | `>= 60 kPa` err `+0.0651 / +0.0725` (`+63%/+70%` $\Delta\rho$); `1150 °C` err `+0.0726` |
| `nam2020-vast` | `m7-dual-scale-methane` | All-9 $\rho$ RMSE `0.0454`, all9MAPE `73.4%`, open5MAPE `82.2%` | `>= 60 kPa` err `+0.0326 / +0.0598`; `1150 °C` err `-0.0393` |
| `nam2020-vast` | `m7-high-t-pah-soot` | All-9 $\rho$ RMSE `0.0401`, all9MAPE **`46.7%`**, open5MAPE **`24.5%`** | `>= 60 kPa` err `+0.0593 / +0.0657`; `1150 °C` err `+0.0708` |
| **`nam2020-vast`** | **`m8-laminate-methane` (frozen iso)** | **All-9 $\rho$ RMSE `0.0382` (BEST!)**, all9MAPE `63.7%`, open5MAPE `79.5%` | **`>= 60 kPa` err `+0.0043 / +0.0211` (`-70%` to `-93%` overshoot!!); `1150 °C` err `-0.0323`** |
| `nam2020-vast` | `m8-laminate-methane` (`planar-xy` diag.) | **All-9 $\rho$ RMSE `0.0374`**, all9MAPE `63.3%`, open5MAPE `84.3%` | `>= 60 kPa` err `+0.0055 / +0.0215`; `1150 °C` err `-0.0296` |
| **`park1994-krict-propane`** (8 runs, 64 slices, $\varepsilon_0 = 27.4\%$) | `m6-propane-pathway` | RMSE `0.1454`, MAE `0.1226`, nz7MAPE `400.9%`, $r = 0.6747$ | 64-slice $\Delta\rho_{\text{S-C}}$ RMSE `0.1623` |
| `park1994-krict-propane` | `m7-dual-scale-propane` | RMSE `0.2083`, MAE `0.1801`, nz7MAPE `506.9%`, $r = 0.6747$ | 64-slice $\Delta\rho_{\text{S-C}}$ RMSE `0.1000` |
| `park1994-krict-propane` | `m8-laminate + m6-propane` (diag.) | RMSE `0.1978`, MAE `0.1698`, nz7MAPE `500.1%`, $r = 0.5663$ | 64-slice $\Delta\rho_{\text{S-C}}$ RMSE `0.1030` *(900 °C `m6-propane` saturation)* |
| **`park1994-krict-propane`** | **`m8-laminate-propane-pah` (frozen)** | **RMSE `0.1435` (`0.1428` wall)**, **MAE `0.0930`**, **nz7MAPE `313.5%`**, $r = 0.5302$ | **64-slice $\Delta\rho_{\text{S-C}}$ RMSE `0.0730` (`0.0717` wall; `-29%` vs. M8-B+M6)** |
| **`park1994-krict-propane`** | `m8-laminate-legacy` (diag.) | RMSE `0.1797`, MAE `0.1421`, nz7MAPE `322.8%`, **$r = 0.8434$ (BEST!)** | **64-slice $\Delta\rho_{\text{S-C}}$ RMSE `0.0652` (BEST — `2.5×` better than `m6-propane`)** |

**Mandatory Scope Prohibition Audit (Non-Laminate Preforms — DO NOT USE `m8-laminate-crack`):**

| Benchmark (Preform Architecture) | Baseline (`legacy` / `m3` / `m6` / `m7`) | `m8-laminate-crack` | Mandatory Governance Verdict |
|---|---|---|---|
| **`CVI-7/1`** (Raw random carbon felt, $\varepsilon_0 \approx 0.90$) | `legacy`: `meanGain 9.14%`, `worstEnd 20.36%`, `worstRad 0.2852`, `C% 0.55%` | `m8-laminate-legacy`: **`meanGain 49.70%`**, `worstEnd 31.05%`, `worstRad 0.4594`, `C% 3.41%`; `m8-laminate-m3-lh`: `meanGain 32.39%` | **FORBIDDEN on raw felts; strictly excluded from `CVI-7/1` scorecard (`scorecard = None`)** |
| **`vignoles2012-lcts-propane`** (Raw 2.5D tow + 60-ppi foam) | `m6-propane`: foam `66.34%`, center `103.36%`; `m7-dual`: foam `88.47%`, center `87.16%` | `m8-laminate + m6-propane`: **2-foam MAPE explodes to `212.69%`**, center `108.68%` | **FORBIDDEN on foams & raw 2.5D/3D tows (use `m7-dual-scale-tow` or `ts-bosanquet`)** |
| **`jeong2019-kicet`** (Raw needled PAN felt) | `m3-lh-pathway`: `P5 1.27`, `P100 138.35 nm/h`, `108.9×` | `m8-laminate-methane`: `P5 1.33`, `P100 146.80 nm/h`, `110.4×` | Out-of-scope architecture (raw needled felt; triggers `WINDOW_M8_LAMINATE_HIGH_POROSITY_OOW`) |
| **`benzinger1998-1999-part23`** (Sintered $\alpha\text{-Al}_2\text{O}_3$ ceramic, $\varepsilon_0 = 0.23$) | `m3-lh-pathway`: P2 `100.7%`, P3 `99.3%`; `m7-dual`: P2 `75.5%`, P3 `72.6%` | `m8-laminate-methane`: P2 `67.6%`, P3 `66.7%` *(accidental lower-$S_v$ cancellation)* | Out-of-scope architecture (sintered ceramic capillary substrate, not cracked carbon cloth) |

---

## 7. Excluded Candidates Audit Ledger (34 Phase-Audit Entries: M4 5 + M5 16 + M8 13)

All 34 phase-audit entries screened across Phase M4 (`5`), Phase M5 (`16`, representing `19` distinct M4–M5 candidate groups after de-duplicating `M5-16` against `M4-1` and `M4-2`), and Phase M8 (`13`, adding `11` strictly new candidate groups plus `2` propane/propene-specific extensions `M8-EX-09` and `M8-EX-11` of M5 HAL/paywall screens) were verified against primary full texts or CrossRef/Unpaywall metadata and rejected for explicit scientific, duplication, or sanctioned-access reasons.

### 7.1 Phase M4 Excluded Candidates (5 Groups — Logged in `EXCLUDED_BLIND_CANDIDATES`)

| ID | Candidate Paper | Verified DOI | Rejection Category | Concrete Audit Reason |
|---|---|---|---|---|
| **M4-1** | Zhou et al., *Coatings* **14**(6):756 (2024) | `10.3390/coatings14060756` | Duplicate / simulation | Already in `CONTEXTUAL_PAPER_DATA`; Fig. 4 reuses Tang 2018 experimental data with zero new experimental furnace runs. |
| **M4-2** | Lyu et al., *Coatings* **15**(10):1192 (2025) | `10.3390/coatings15101192` | Simulation-only | Pure COMSOL numerical simulation without new experimental ground truth. |
| **M4-3** | Zhao et al., *Coatings* **12**(6):768 (2022) | `10.3390/coatings12060768` | Incomplete boundaries | Missing $T$, $P$, flow rate, and specimen dimensions; retained only as PyC density corroboration. |
| **M4-4** | Camyurdu et al., *Sakarya Univ. J. Sci.* (2025) | `10.16984/saufenbilder.1492476` | Incomplete boundaries | Missing inert carrier flow rate, $p_{\text{CH}_4}$, and preform block dimensions. |
| **M4-5** | Zhang et al., *Open Mater. Sci. J.* **5**:61 (2011) | `10.2174/1874088x01105010061` | Out-of-scope process | Cold-wall magnetic-field-assisted CVI (MFCVI) with LPG; outside hot-wall $\text{CH}_4$/$\text{C}_3\text{H}_8$ ICVI scope. |

### 7.2 Phase M5 Excluded Candidate Groups (16 Groups Covering 27+ Publications)

| ID | Candidate Paper / Group | Verified DOI / Persistent ID | Rejection Category | Concrete Audit Reason |
|---|---|---|---|---|
| **M5-1** | Ramanuj et al., *J. Am. Ceram. Soc.* (2021) [OSTI 1837874] | `10.1111/jace.18207` | Non-carbon precursor (SiC / MTS) | Methyltrichlorosilane (MTS) SiC CVI into additively manufactured preforms, not hydrocarbon PyC felt CVI (52 pp. PDF verified). |
| **M5-2** | Cha, Liliedahl, Sankaran & Ramanuj, *J. Am. Ceram. Soc.* (2022) | `10.1111/jace.18407` | Pore-resolved simulation / SiC | Numerical pore-scale permeability/infiltration study without reproducible hydrocarbon felt CVI experimental table (28 pp. PDF verified). |
| **M5-3** | Ramanuj, Li, Ge, Sankaran, She & Dardas, *J. Am. Ceram. Soc.* (2024) | `10.1111/jace.19986` | Simulation-only | Numerical temperature-inversion CVI study with zero primary experimental densification table (29 pp. PDF verified). |
| **M5-4** | Cordeiro Jr. et al., *Composites Part A* (2024) [OSTI 2341821] | `10.1016/j.compositesa.2024.108200` | Out-of-scope process (PIP) | Vascular C/C composites via polymer infiltration & pyrolysis for CSP, not gas-phase ICVI (29 pp. PDF verified). |
| **M5-5** | Jolowsky et al., Sandia Nat. Lab. Conf. (2024) | `OSTI:2540461` | Out-of-scope process (HIP) | Hot isostatic pressing rapid pitch densification slides, not hydrocarbon ICVI (17 pp. PDF verified). |
| **M5-6** | Chen & Xiong, *Carbon Letters* **8**(1) (2007) 25–29 | Pre-DOI (*Carbon Lett.*) | PG-CVI (propene) + missing boundaries | Pressure-gradient CVI with $\text{C}_3\text{H}_6$ on brake disc; omits flow rate, pressure-drop boundary, and initial porosity (5 pp. PDF verified). |
| **M5-7** | Kim et al., *Composites Research* **32**(1) (2019) 56–64 | `10.7234/composres.2019.32.1.056` | Simulation-only (COMSOL) | Numerical COMSOL multi-step $\text{CH}_4$ CVI study with zero new experimental furnace runs (9 pp. PDF verified). |
| **M5-8** | *Iranian J. Mater. Sci. Eng.* **22**(2) (2025) 66–77 | `10.22068/ijmse.3880` | Incomplete boundaries | Ablation-focused ICVI study lacking reactor dimensions, flow rate, and multi-condition density tables (12 pp. PDF verified). |
| **M5-9** | Li et al., *J. Adv. Ceram.* (2024) | `10.26599/JAC.2024.9220843` | Out-of-scope (PIP SiC) | Modified polymethylsilane PIP for C/C–SiC, not hydrocarbon CVI (17 pp. PDF verified). |
| **M5-10** | *ISIJ Int.* **37**(8) (1997) 738–747 & **38**(1) (1998) 28–35 | `10.2355/isijinternational.37.738`; `10.2355/isijinternational.38.28` | Non-felt substrate (charcoal / coke) | $\text{CH}_4$ infiltration into microporous activated charcoal / metallurgical coke lumps, outside fibrous felt CVI domain (J-STAGE PDFs verified). |
| **M5-11** | MDPI Gold-OA set: *C* 6(1):5; *JFB* 14(9):443; *Materials* 18(12):2672 & 19(8):1640; *JCS* 10(8):408 | `10.3390/c6010005`; `10.3390/jfb14090443`; `10.3390/ma18122672`; `10.3390/ma19081640`; `10.3390/jcs10080408` | Out-of-scope / review / missing boundaries | Local full-text audit confirmed PFO liquid impregnation, biomedical thin-film CVD, or review/incomplete CVI process conditions. |
| **M5-12** | Weisbecker et al., *Carbon* 50 (2012); Leyssale et al. (2012); Mallet et al. (2012); Vignoles, Pailler & Teyssandier (2012) | `10.1016/j.carbon.2011.11.035` (Weisbecker) | Characterization / atomistic / review | Neutron PDF, TEM atomistic modeling, Raman, and invited interphase review from CNRS PYROMAN; no new macroscopic preform CVI densification tables. |
| **M5-13** | Tischer, Li, Maier & Deutschmann (2010); Roman (1994) TU Eindhoven PhD | `10.6100/IR418123` (Roman) | Same-lineage workshop / SiC FCVI | Tischer et al. is a KIT simulation workshop note; Roman 1994 is forced-flow thermal-gradient SiC/$\text{Al}_2\text{O}_3$ CVI. |
| **M5-14** | Subscription-paywalled primary classics: Becker & Hüttinger *Carbon* 36 (1998); Feron et al. *Carbon* 37 (1999); Lavenac et al. *Carbon* 39 (2001); Zhang, Hu & Hüttinger *Carbon* 40 (2002) 2529; Coindreau & Vignoles *JMR* 20 (2005); Kim et al. *Carbon* 172 (2021) | `10.1016/S0008-6223(97)00175-9`; `10.1016/S0008-6223(98)00321-2`; `10.1016/S0008-6223(01)00024-0`; `10.1016/S0008-6223(02)00170-7`; `10.1557/JMR.2005.0311`; `10.1016/j.carbon.2020.10.036` | Closed-access (`Unpaywall is_oa = False`) | Verified paywalled via Unpaywall/CrossRef; strictly excluded per zero-fabrication & sanctioned-access policy (no memory transcription, no shadow libraries). |
| **M5-15** | CNRS HAL preprints (`hal.science`: Vignoles / Coindreau / Descamps) | `hal-00353831`; `hal-00465196`; `hal-00501325` | Anti-bot PoW gated (Anubis) | `hal.science` serves an Anubis proof-of-work challenge; per compliance policy, the challenge was never bypassed, and LCTS propane GT was sourced cleanly from un-gated `pyroman.cnrs.fr`. |
| **M5-16** | Zhou et al., *Coatings* **14**(6):756 (2024) & Lyu et al., *Coatings* **15**(10):1192 (2025) | `10.3390/coatings14060756`; `10.3390/coatings15101192` | Re-confirmed M4 exclusion (large-tube / multi-layer screen) | Re-audited during the M5 large-tube ($\varnothing 1185\text{ mm}$) & multi-layer search (re-confirms M4-1 & M4-2): numerical simulations reusing small-scale Tang 2018 ($36 \times 16 \times 58\text{ mm}$) data; zero new experimental runs. |

### 7.3 Phase M8 Excluded Candidates (13 Entries: `M8-EX-01`..`M8-EX-13`)

| ID | Candidate Paper / Group | Verified DOI / Persistent ID | Access / Screening Status | Concrete Audit Reason |
|---|---|---|---|---|
| **M8-EX-01** | Y. Yu & W.-G. Zhang (2010), *J. Inorg. Mater.* **25**(3):315–319 | `10.3724/SP.J.1077.2010.00315` | OA PDF inspected (`JIM2010_real_propane.pdf`) | Post-CVI high-temperature heat-treatment (`1400–2300 °C`) study; CVI propane furnace ID, flow, pressure, and duration not specified. |
| **M8-EX-02** | K. Li et al. (2015), *J. Inorg. Mater.* **30**:103–108 | `10.15541/jim20140291` | OA PDF inspected (`JIM2015_Li_TGCVI.pdf`) | Duplicate already in `CONTEXTUAL_PAPER_DATA` (TG-CVI / non-isothermal induction) and lacks full ICVI gas-basis boundaries. |
| **M8-EX-03** | H. Liu et al. (2017), *Scientific Reports* **7**:13030 | `10.1038/s41598-017-13569-9` | OA PDF inspected (`SciRep2017_sandwich_CVI.pdf`) | Sandwich C/C–SiC CVI+RMI study; lacks reactor ID, gas flow, pressure, and per-run densification history. |
| **M8-EX-04** | M. Inagaki / *TANSO* (1976) No. 84 & No. 87 (propylene on cellulose/graphite powder) | `10.7209/tanso.1976.7`; `10.7209/tanso.1976.130` | J-STAGE OA PDFs inspected | Non-fibrous powder compacts / cellulose carbonization, not fibrous C/C preform ICVI. |
| **M8-EX-05** | *TANSO* (1988) No. 133 p. 111 (CVD from propane) | `10.7209/tanso.1988.111` | J-STAGE OA PDF inspected | Flat-plate CVD (not porous fibrous CVI preform densification). |
| **M8-EX-06** | *TANSO* (2008) No. 233 p. 140 (PyC paper preform) | `10.7209/tanso.2008.140` | J-STAGE OA PDF inspected | Thin carbonized paper; lacks complete ICVI furnace & multi-condition boundaries. |
| **M8-EX-07** | Univ. Akron MS Thesis (2011) Methane CVD/CVI Modeling | N/A (OhioLINK ETD) | OA PDF inspected (`Akron2011_Methane_CVD_PyC.pdf`) | Simulation-only modeling thesis (no new primary experimental CVI campaign). |
| **M8-EX-08** | R. J. Diefendorf / Vaidyaraman et al. (1995), *J. Mater. Res.* (FCVI propane/propylene) | `10.1557/JMR.1995.1469` | Unpaywall closed; GaTech repo HTTP 503 | Paywalled/unavailable AND forced-flow thermal-gradient FCVI (out of ICVI scope). |
| **M8-EX-09** | D. Reuge / G. L. Vignoles / LCTS Bordeaux propane & propene CVI papers on HAL | `hal.science` archives | Anubis PoW anti-bot challenge | Strictly skipped per zero-PoW-bypass compliance rule (extends M5-15 screen to propane/propene HAL archives). |
| **M8-EX-10** | W. Benzinger & K. J. Hüttinger (1998/1999) propane/methane multi-part *Carbon* papers | `10.1016/S0008-6223(98)00193-6`; `10.1016/S0008-6223(98)00329-7` | Unpaywall closed / ScienceDirect HTTP 403 | Paywalled / 403-gated (strictly not bypassed); Part II/III methane already registered in `benzinger1998-1999-part23`. |
| **M8-EX-11** | J. Zhang / H. Li / R. Luo / A. Becker & K. J. Hüttinger (1998) *Carbon* propene/propane CVI | `10.1016/S0008-6223(97)00175-9`; `10.1016/S0008-6223(01)00237-8` | Unpaywall closed / ScienceDirect HTTP 403 | Paywalled / 403-gated (strictly not bypassed; adds `01)00237-8` alongside M5-14's `97)00175-9`). |
| **M8-EX-12** | F. Burgio et al. (2012) ECCM15 Venice (Ref. [10] of Burgio 2014) | N/A (ECCM15 conf. proc.) | `escm.eu.org` & `openarchive.enea.it` SSL EOF | Host SSL failure; unavailable via non-RG OA (logged explicitly as `preform_dims_from_ref10` caveat on `burgio2014-enea-pilot-methane`). |
| **M8-EX-13** | J. Choe / S.-M. Oh / J.-Y. Lee / L. M. Manocha *Carbon* 1988–1992 cloth laminate CVI | `10.1016/0008-6223(91)90208-Z` | Unpaywall closed / ScienceDirect HTTP 403 | Paywalled / 403-gated (strictly not bypassed). |

---

## 8. Independent GT Gap Ledger (`gemini-handoff.md` §5 Long-Term Targets)

| §5 Long-Term Target | Target | Verified Achieved | Status | Honest Assessment & Closing Path |
|---|---:|---:|---|---|
| Reproducible independent blind cases | `>= 30` | **55** (`38` strictly independent-lab; `36` excluding $\text{Al}_2\text{O}_3$/foam) | **MET** | Surpassed across 6 independent labs (South Korea × 2, Vietnam, France, Japan/USA, Italy) + 1 Karlsruhe ceramic stress test + 1 Sohda 1998 same-lab extension. |
| Spatial density / rate / thickness readings | `>= 100` | **138** (`86` fibrous preform interiors + `52` wall) | **MET** | Surpassed (`6` Jeong + `10` Vignoles + `64` Park + `45` Sohda 1997 + `6` Burgio 2014 + `7` Sohda 1998); both total and fibrous/wall sub-counts reported transparently. |
| Quantitative propane ($\text{C}_3\text{H}_8$) blind coverage | *(M5 Priority 1)* | **15** (`13` fibrous preform + `2` foam) | **CLOSED (`0 -> 15`)** | Covered across 2 independent labs (CNRS/LCTS France + KRICT South Korea), spanning `900–1100 °C` and `0.5–6.7 kPa`. Phase M8-B confirmed 0 additional qualifying OA fibrous propane ICVI datasets. |
| Large-tube experimental runs (`ID >= 200 mm`) | `>= 3` | **3** (`burgio2014-enea-pilot-methane`, ENEA `ID = 300 mm, H = 700 mm`) | **PILOT-MET WITH CAVEAT (`3 / 3`)** | Pilot-scale `ID = 300 mm` furnace with 3 runs / 6 direct tabular Inner & Outer PyC coating rates (`digitizedFlag = false`). Explicit caveats: coupon dims/$\varepsilon_0$ referenced to ECCM15 2012 (`preform_dims_from_ref10`) and Fig. 6 is He-skeletal density (no bulk density). Full-scale industrial bulk-density holdout remains awaited via partner intake. |
| Multi-layer full industrial furnace runs | `>= 3` | **0** | **OPEN GAP (`0 / 3`)** | No open-access peer-reviewed primary experimental multi-layer rack dataset provides full furnace geometry, flow distribution, and per-layer measured densities. |
| Independent industrial blind furnace runs | `>= 10` | **0** | **OPEN GAP (`0 / 10`)** | All 8 verified public blind datasets comprise 7 lab-scale ($\varnothing 22\text{–}150\text{ mm}$) + 1 pilot-scale ($\varnothing 300\text{ mm}$) campaign. Closing multi-layer (`0 / 3`) and production industrial blind (`0 / 10`) gaps requires real partner furnace campaign data ingested via the hardened holdout workflow below. |

### Concrete Industrial Campaign Intake Workflow (Closing the Remaining Open Gaps)

To ingest real multi-layer, large-tube, or production furnace runs without data leakage, implicit geometry defaults, or flow-basis errors:

1. **Prepare a Campaign JSON** modeled on [examples/furnace-campaign.synthetic.json](../../examples/furnace-campaign.synthetic.json) (`schemaVersion: "cvi-campaign-v1"`):
   - Set `isSynthetic: false`, supply `campaignId` and complete `provenance` (`facility`, `furnaceModel`, `gasFlowBasis: "STP-273.15K-101.325kPa"`, `units`, `operatorOrCitation`, `missingItems`, `duplicateCheck`). Convert any NTP (`20 °C` or `25 °C`) mass-flow-controller readings to STP (`273.15 K / 101.325 kPa`) before ingestion.
   - Explicitly specify reactor geometry (`diameter`, `height`, `thickness`, `layout`, `layers`, `gap`), gas/carrier/fraction, pressure, flow/inlet velocity, temperature/schedule, and initial felt properties on every run (never rely on implicit `Config()` defaults).
   - Assign distinct `runId`, `specimenIds`, and `batchId` values across `trainingRuns` and `holdoutRuns` so no physical specimen, lot, or duplicated condition crosses the train/blind boundary.
2. **Run Pre-Flight Strict Intake Audit (CLI)**:
   ```bash
   python -m backend.cvi_sim.intake_audit path/to/campaign.json --strict
   ```
   The standalone CLI (`backend/cvi_sim/intake_audit.py`) inspects raw JSON **before** Pydantic applies defaults, rejecting synthetic payloads (`isSynthetic: true`), empty `holdoutRuns`, missing explicit geometry/process fields (`INTAKE_IMPLICIT_DEFAULTS`), missing provenance (`INTAKE_MISSING_PROVENANCE`), non-STP gas flow basis (`INTAKE_NON_STP_FLOW_BASIS`), case/whitespace `runId` collisions, cross-split `specimenIds`/`batchId`/fingerprint leakage, out-of-bounds `finalLayerDensities`, layer-count mismatches, and cross-split gas/model mismatches. (Run without `--strict` to audit the synthetic template as a warning-only dry run; `--json` and `--locale en|zh-CN` are supported.)
3. **Execute Furnace-Grouped Calibration & Holdout Scoring**:
   - Submit the audited JSON via `POST /api/calibrate/multi` (or **Calibration → Multi-Run Calibration & Blind Testing**, which runs client-side pre-flight checks and renders 95% confidence intervals `ci95` and `intakeAudit` telemetry).
   - `fit_multi_parameters()` gates `usable` and `ci95` on flow imbalance, species convergence (`failedSteps == 0`), and carbon balance (`<= 1%`), and checks resolved porous volume before allowing fast-surrogate grid downgrades.
   - **Never tune on `holdoutRuns`**: once holdout residuals inform a model or parameter change, archive the campaign as development data and require fresh unseen furnace runs for blind verification.

---

## 9. Reproducibility & Physics Scope

To reproduce the frozen blind suite locally with deterministic single-threaded BLAS (including all 8 verified datasets and 17 frozen presets across M0–M8):

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CVI_BENCHMARK_SERIAL=1 \
  python -c "import json; from backend.cvi_sim.blind_validation import run_blind_validation; \
  print(json.dumps(run_blind_validation(grid='standard'), indent=2))"

# Run Phase M6 opt-in presets only (symmetric CH4-only / C3H8-only auto-skip applies)
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CVI_BENCHMARK_SERIAL=1 \
  python -c "import json; from backend.cvi_sim.blind_validation import run_blind_validation; \
  print(json.dumps(run_blind_validation(model_presets=['m6-propane-pathway', 'm6-high-t-soot', 'm6-high-t-soot-wall'], grid='standard'), indent=2))"

# Run Phase M7 opt-in presets only (symmetric CH4-only / C3H8-only auto-skip applies)
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CVI_BENCHMARK_SERIAL=1 \
  python -c "import json; from backend.cvi_sim.blind_validation import run_blind_validation; \
  print(json.dumps(run_blind_validation(model_presets=['m7-dual-scale-propane', 'm7-dual-scale-methane', 'm7-high-t-pah-soot', 'm7-high-t-pah-soot-wall'], grid='standard'), indent=2))"

# Run Phase M8 opt-in presets only (symmetric CH4-only / C3H8-only auto-skip applies)
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CVI_BENCHMARK_SERIAL=1 \
  python -c "import json; from backend.cvi_sim.blind_validation import run_blind_validation; \
  print(json.dumps(run_blind_validation(model_presets=['m8-propane-pah', 'm8-dual-scale-propane-pah', 'm8-dual-scale-propane-pah-wall', 'm8-laminate-methane', 'm8-laminate-propane-pah'], grid='standard'), indent=2))"
```

**Physics-Change Boundary**: Phase M5 intentionally froze the legacy propane stoichiometry ([solver_species.py](../../backend/cvi_sim/solver_species.py)) and pre-M6 methane tables ([m3_kinetics.py](../../backend/cvi_sim/m3_kinetics.py)) to preserve an untuned baseline. Phase M6 adds exact C/H-conserving CRECK propane kinetics (`m6-propane-pathway`), isothermal high-$T$/low-$P$ GRI-3.0 methane kinetics with carbon-conserving LLJ+LH soot aerosol (`m6-high-t-soot`), and opt-in mesh-independent graphite-wall reactions (`wallReactionMode = "graphite-wall"`). Phase M7 adds X-ray CMT-anchored coupled dual-scale tow + inter-tow macropore microstructure (`m7-dual-scale-tow`) and 6-species heavy-PAH pyrene ($\text{C}_{16}\text{H}_{10}$) + pure PAH-dimerization soot kinetics (`m7-high-t-pah-soot`). Phase M8 adds 7-species propane heavy-PAH + slow-$\text{CH}_4$ bypass + pure PAH-dimerization soot kinetics (`m8-propane-pah`, `800–1450 °C`, `0.25–100 kPa`), 4-study-anchored 1st-carbonized cloth-laminate shrinkage-crack microstructure (`m8-laminate-crack`, strictly opt-in for pre-carbonized laminates $\varepsilon_0 \approx 12\text{–}35\%$), and two new verified open-access blind datasets (`burgio2014-enea-pilot-methane` pilot large-tube `ID = 300 mm` and `sohda1998-tanso-part2-gap-flow` $V/S$ gap scaling), all strictly opt-in with zero blind-split fitting and zero runtime Cantera dependency while leaving all M0–M7 baselines bit-exact (`MAX_ABS_DIFF = 0.0`). Remaining frontiers — `75%–95% H2` low-$P$ methane inhibition (`Burgio 2014`, `Jeong P5`), $V/S$-dependent high-$T$ gap scaling (`Sohda 1998`), Park `900 °C` phenolic-char overshoot, early naphthalene (`C10H8`) short-$\tau$ foam growth, sintered ceramic capillary closure, and partner industrial multi-layer (`0 / 3`) / production blind (`0 / 10`) furnace campaign intake — remain open for future milestones.
