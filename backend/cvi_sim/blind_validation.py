"""Phase M4-B Independent International-Journal Blind Validation Suite (read-only, frozen models, zero fitting).

Strict separation from CVI-7/1 scoring and any calibration loop:
  - split == "blind" on every dataset card
  - zero overlap with QUANTITATIVE_BENCHMARKS, Li 2008 transfer, or CONTEXTUAL_PAPER_DATA
  - frozen nominal model parameters (kineticScale=1.0, zero fitting, scorecard=None)
  - complete gemini-handoff.md Section 5 provenance metadata cards
"""
from __future__ import annotations

import base64
import math
import time
from typing import Any, Literal, Optional

import numpy as np
from pydantic import BaseModel, Field, model_validator

from .config import ArrangementObject, Config
from .geometry import build_axisymmetric_grid
from .materials import P_STD_PA, RHO_PYC, SLM_TO_STD_M3_S, T_STD_K, felt_surface_area
from .solver_coupled import run_simulation

BlindGridResolution = Literal["fast", "standard", "fine"]

FROZEN_BLIND_MODEL_PRESETS: dict[str, dict[str, Any]] = {
    "legacy": {
        "id": "legacy",
        "label": "Frozen Legacy (M1 adaptive)",
        "microstructureModel": "legacy",
        "kineticsModel": "legacy",
    },
    "ts-bosanquet": {
        "id": "ts-bosanquet",
        "label": "Frozen TS-Bosanquet + Legacy Kinetics (M1 adaptive)",
        "microstructureModel": "ts-bosanquet",
        "kineticsModel": "legacy",
    },
    "m3-lh-saturated": {
        "id": "m3-lh-saturated",
        "label": "Frozen TS-Bosanquet + M3 LH-Saturated F1 (M1 adaptive)",
        "microstructureModel": "ts-bosanquet",
        "kineticsModel": "m3-lh-saturated",
    },
    "m3-lh-pathway": {
        "id": "m3-lh-pathway",
        "label": "Frozen TS-Bosanquet + M3 LH-Pathway F4 (M1 adaptive)",
        "microstructureModel": "ts-bosanquet",
        "kineticsModel": "m3-lh-pathway",
    },
}

_M1_FROZEN_KWARGS: dict[str, Any] = {
    "speciesConvergenceMode": "adaptive",
    "speciesRtol": 1.0e-3,
    "speciesMaxIterations": 40,
    "speciesRelaxation": 0.7,
    "hydrogenSiteSaturation": False,
    "textureDensityCoupling": False,
    "textureDensityModel": "legacy",
    "thermalBoundaryMode": "legacy",
    "substepConservationMode": "legacy-frozen",
    "molarExpansionFlow": False,
    "kineticScale": 1.0,
    "kineticScaleSource": "nominal",
    "hydrogenInhibitionScale": 1.0,
    "surfaceActivationScale": 1.0,
    "methaneActivationScale": 1.0,
}

# ---------------------------------------------------------------------------
# Exact Verified Peer-Reviewed Experimental Datasets (zero fabricated values)
# ---------------------------------------------------------------------------

_JEONG2019_GT: dict[str, Any] = {
    "P5": {
        "topNmH": 23.0,
        "topSdNmH": 8.0,
        "centerNmH": 17.0,
        "centerSdNmH": 4.0,
        "bottomNmH": 14.0,
        "bottomSdNmH": 5.0,
        "meanNmH": 18.0,
        "xrdOaDeg": 44.2,
        "ramanIdIg": 0.695,
        "texture": "HT",
    },
    "P100": {
        "topNmH": 179.0,
        "topSdNmH": 52.0,
        "centerNmH": 179.0,
        "centerSdNmH": 16.0,
        "bottomNmH": 181.0,
        "bottomSdNmH": 14.0,
        "meanNmH": 179.7,
        "xrdOaDeg": 118.0,
        "ramanIdIg": 0.968,
        "texture": "LT",
    },
    "ratioP100OverP5": 179.7 / 18.0,
}

_NAM2020_CASES: list[dict[str, Any]] = [
    {"id": "C1-P6.6-T1100", "sweep": "pressure", "P_kPa": 6.6, "T_C": 1100.0, "rho0": 1.604, "epsOpen0": 0.1510, "rhoExp": 1.642, "epsOpenExp": 0.1337},
    {"id": "C2-P15.0-T1100", "sweep": "pressure", "P_kPa": 15.0, "T_C": 1100.0, "rho0": 1.606, "epsOpen0": 0.1539, "rhoExp": 1.674, "epsOpenExp": 0.1188},
    {"id": "C3-P30.0-T1100", "sweep": "pressure", "P_kPa": 30.0, "T_C": 1100.0, "rho0": 1.605, "epsOpen0": 0.1508, "rhoExp": 1.707, "epsOpenExp": 0.0855},
    {"id": "C4-P60.0-T1100", "sweep": "pressure", "P_kPa": 60.0, "T_C": 1100.0, "rho0": 1.612, "epsOpen0": 0.1471, "rhoExp": 1.715, "epsOpenExp": 0.0821},
    {"id": "C5-P93.3-T1100", "sweep": "pressure", "P_kPa": 93.3, "T_C": 1100.0, "rho0": 1.612, "epsOpen0": 0.1483, "rhoExp": 1.715, "epsOpenExp": 0.0832},
    {"id": "C6-P16.0-T1000", "sweep": "temperature", "P_kPa": 16.0, "T_C": 1000.0, "rho0": 1.615, "epsOpen0": 0.1464, "rhoExp": 1.629, "epsOpenExp": 0.1331},
    {"id": "C7-P16.0-T1050", "sweep": "temperature", "P_kPa": 16.0, "T_C": 1050.0, "rho0": 1.612, "epsOpen0": 0.1509, "rhoExp": 1.629, "epsOpenExp": 0.1332},
    {"id": "C8-P16.0-T1100", "sweep": "temperature", "P_kPa": 16.0, "T_C": 1100.0, "rho0": 1.606, "epsOpen0": 0.1539, "rhoExp": 1.674, "epsOpenExp": 0.1188},
    {"id": "C9-P16.0-T1150", "sweep": "temperature", "P_kPa": 16.0, "T_C": 1150.0, "rho0": 1.616, "epsOpen0": 0.1476, "rhoExp": 1.696, "epsOpenExp": 0.0878},
]

# Digitized transient curves (timeHours, dm/m0) from Akhare et al., npj Comput. Mater. 10:120 (2024)
# PiNDiff-CVI/input/Exp_data_Benzinger2 and Exp_data_Benzinger3 (Carbon 36, 1998 & Carbon 37, 1999).
_BENZINGER_PART23_CURVES: dict[str, list[tuple[float, float]]] = {
    "B2-pCH4-2.5kPa-P20": [
        (6.0189155146797795, 0.01505761504948755),
        (10.977657579555416, 0.02616470821043901),
        (18.16944808284882, 0.03860852234713208),
        (25.210216011282714, 0.05084518301435781),
        (32.15675188385585, 0.05995757986952002),
        (39.19375053005531, 0.06906926998426324),
        (52.17515854543397, 0.0814678527341431),
        (64.24666182942107, 0.08949854411473696),
        (75.98508620662574, 0.0963860043409567),
    ],
    "B2-pCH4-5kPa-P20": [
        (7.631163169086857, 0.026711686031354154),
        (16.169592572001132, 0.05560331288497722),
        (23.33713402625305, 0.0729431498006992),
        (32.79677600726214, 0.09057757968105591),
        (41.67632545239239, 0.10227904153434915),
        (50.22028313591716, 0.1107539585316133),
        (59.33428193602899, 0.11682858874932074),
        (67.51199102910824, 0.1216605337303644),
        (75.32596438656499, 0.12493282039684259),
    ],
    "B2-pCH4-10kPa-P20": [
        (7.053457845289806, 0.04775786602086299),
        (13.113584179066027, 0.0719813546172137),
        (21.588187069477282, 0.09795681344879902),
        (27.604464086592966, 0.11082647795126946),
        (33.61709746421536, 0.12067533758634014),
        (39.716675618711974, 0.12760685129867477),
        (46.749904982676995, 0.13359357086093548),
        (53.6897817899693, 0.13718518640671185),
        (59.72390007632792, 0.13984637819093299),
        (66.66239481346761, 0.1422921712007991),
        (79.4520720058549, 0.14573391851440023),
    ],
    "B2-pCH4-20kPa-P20": [
        (8.947773453573436, 0.0682639000135066),
        (17.501279985425438, 0.10965540907705983),
        (26.14851600217361, 0.12875451921234565),
        (37.08018833846897, 0.14179411552221838),
        (45.9818509060412, 0.14682873795007587),
        (55.18317141125064, 0.15029851930029559),
        (61.18550208409894, 0.15160579275858063),
        (69.75069339087766, 0.15268471053482974),
        (78.04575280418888, 0.15480740538316326),
    ],
    "B3-pure-5kPa": [
        (6.518949518168331, 0.023309972553702846),
        (13.535144928620667, 0.04446352515810803),
        (20.544955159075776, 0.059864429658762014),
        (27.843894321280303, 0.07325243110739971),
        (34.888783134345175, 0.0827569461280368),
        (41.34934816291388, 0.09082225155414281),
    ],
    "B3-pure-10kPa": [
        (7.997956742400888, 0.043303043635721516),
        (13.59879719171802, 0.06431023594237772),
        (20.94606418502655, 0.08373859272628228),
        (28.831083056226497, 0.10014778199798266),
        (37.252417139818476, 0.11224345793413484),
        (44.46140507881207, 0.11959102922117759),
        (54.16715802622114, 0.12636782527753082),
        (56.957521592384076, 0.12781100066745082),
        (65.78567145654932, 0.13142226891385092),
        (74.86228463735668, 0.13388345649746936),
    ],
    "B3-pure-30kPa": [
        (6.0289268607561795, 0.06933018464144718),
        (12.061964181135579, 0.10471974547076233),
        (18.11986379612918, 0.1250086798540587),
        (24.084459968413313, 0.13623704382129073),
        (32.21027994025865, 0.14459297470570803),
        (41.24766417145804, 0.14921133050190505),
    ],
    "B3-pure-50kPa": [
        (3.1865639849908334, 0.05853888125660342),
        (9.068751427935759, 0.10802213063479661),
        (15.17130739553496, 0.13104364769370289),
        (20.092605063647262, 0.13982526555863836),
        (26.093237595540735, 0.1460201372614162),
        (32.175680246148694, 0.15092081279350622),
    ],
    "B3-pure-100kPa": [
        (1.9898615313856531, 0.06788476446168443),
        (3.9889416663922965, 0.10643102359423774),
        (7.098763769291473, 0.13318637442495962),
    ],
}

_BENZINGER_PART23_SPECS: list[dict[str, Any]] = [
    {"id": "B2-pCH4-2.5kPa-P20", "series": "Part-II", "curveKey": "B2-pCH4-2.5kPa-P20", "p_ch4_pa": 2500, "p_tot_kpa": 20.0, "carrier": "argon"},
    {"id": "B2-pCH4-5kPa-P20", "series": "Part-II", "curveKey": "B2-pCH4-5kPa-P20", "p_ch4_pa": 5000, "p_tot_kpa": 20.0, "carrier": "argon"},
    {"id": "B2-pCH4-10kPa-P20", "series": "Part-II", "curveKey": "B2-pCH4-10kPa-P20", "p_ch4_pa": 10000, "p_tot_kpa": 20.0, "carrier": "argon"},
    {"id": "B2-pCH4-20kPa-P20", "series": "Part-II", "curveKey": "B2-pCH4-20kPa-P20", "p_ch4_pa": 20000, "p_tot_kpa": 20.0, "carrier": "argon"},
    {"id": "B3-pure-5kPa", "series": "Part-III-pure", "curveKey": "B3-pure-5kPa", "p_ch4_pa": 5000, "p_tot_kpa": 5.0, "carrier": "argon"},
    {"id": "B3-pure-10kPa", "series": "Part-III-pure", "curveKey": "B3-pure-10kPa", "p_ch4_pa": 10000, "p_tot_kpa": 10.0, "carrier": "argon"},
    {"id": "B3-pure-30kPa", "series": "Part-III-pure", "curveKey": "B3-pure-30kPa", "p_ch4_pa": 30000, "p_tot_kpa": 30.0, "carrier": "argon"},
    {"id": "B3-pure-50kPa", "series": "Part-III-pure", "curveKey": "B3-pure-50kPa", "p_ch4_pa": 50000, "p_tot_kpa": 50.0, "carrier": "argon"},
    {"id": "B3-pure-100kPa", "series": "Part-III-pure", "curveKey": "B3-pure-100kPa", "p_ch4_pa": 100000, "p_tot_kpa": 100.0, "carrier": "argon"},
    {"id": "B3-akhareP100-10kPa", "series": "Part-III-P100-check", "curveKey": "B3-pure-10kPa", "p_ch4_pa": 10000, "p_tot_kpa": 100.0, "carrier": "argon"},
]

BLIND_DATASETS: dict[str, dict[str, Any]] = {
    "jeong2019-kicet": {
        "sourceId": "jeong2019-kicet",
        "title": "Jeong, Choi & Yoon (2019) — KICET 2.5D PAN Carbon Felt Vacuum ICVI",
        "paper": "Jeong, Choi & Yoon, J. Korean Ceram. Soc. 56(3) (2019) 291–297",
        "doi": "10.4191/kcers.2019.56.3.09",
        "lab": "Korea Institute of Ceramic Engineering and Technology (KICET), Icheon, South Korea",
        "furnace": "Vertical hot-wall tubular ICVI furnace (reconstructed isothermal zone D=120 mm, H=240 mm matching tau=1.3 s)",
        "specimens": ["P5 (5% CH4 / 95% H2)", "P100 (100% CH4)"],
        "material": "2.5D needle-punched PAN carbon felt disc, D=50 mm x 10 mm, rho0=0.45 g/cm3 (PAN rho_f=1.76 -> eps0=0.7443, nominal r_f=3.5 um)",
        "substrate": "2.5d-pan-carbon-felt",
        "fixture": "Horizontal disc in vertical tubular hot zone; spatial FE-SEM sampling at Top (inlet-facing), Center, and Bottom (outlet-facing) across 10 mm thickness",
        "gasBasis": "Total flow 300 sccm (0.30 SLM at STP 273.15 K / 101.325 kPa), P_tot=10 Torr (1.3332 kPa), tau=1.3 s; P5: p_CH4=0.0667 kPa + p_H2=1.2666 kPa; P100: p_CH4=1.3332 kPa",
        "tpHistory": "Isothermal 1200 C (1473.15 K), isobaric 1.3332 kPa; thin-film growth regime (5 h steady-rate proxy)",
        "measurementMethod": "FE-SEM PyC coating thickness growth rate [nm/h] (20 spots per zone) + XRD OA & Raman ID/IG texture",
        "uncertainty": "P5: Top 23+/-8, Center 17+/-4, Bottom 14+/-5 nm/h (Mean 18.0); P100: Top 179+/-52, Center 179+/-16, Bottom 181+/-14 nm/h (Mean 179.7); P100/P5=10.0x (text: 8-12x)",
        "digitizedFlag": False,
        "missingItems": [
            "Reactor inner tube diameter & hot-zone length (reconstructed D=120 mm, H=240 mm -> tau=1.315 s)",
            "Exact PAN fiber radius (3.5 um nominal, 4.5 um sensitivity)",
            "Exact deposition duration (time-normalized nm/h in thin-film limit)",
        ],
        "duplicateCheck": "Confirmed absent from CVI-7/1, Li 2008 transfer, and CONTEXTUAL_PAPER_DATA; 100% independent Korean lab",
        "split": "blind",
        "caseCount": 2,
        "referenceSummary": {
            "P5TargetMeanNmH": 18.0,
            "P100TargetMeanNmH": 179.7,
            "targetRatioP100OverP5": round(179.7 / 18.0, 2),
            "frozenAuditHighlights": {
                "legacyP100NmH": 63.46,
                "m3LhSaturatedP100NmH": 141.95,
                "m3LhPathwayP100NmH": 138.35,
                "honestGap": "Extreme 95% H2 (P5) at 1200 C / 1.33 kPa remains underpredicted (~1.27 vs 18.0 nm/h); HT/LT texture inversion scopes Zhang 2002 to ~1050-1120 C, 15-35 kPa.",
            },
        },
    },
    "nam2020-vast": {
        "sourceId": "nam2020-vast",
        "title": "Nam et al. (2020) — VAST Hanoi Pressure & Temperature Sweep (9 Runs)",
        "paper": "Nam, Thu, Hong, Dung, Thanh & Huong, Chem. Eng. Trans. 78 (2020) 211–216",
        "doi": "10.3303/CET2078036",
        "lab": "Vietnam Academy of Science and Technology (VAST), Hanoi, Vietnam",
        "furnace": "Nabertherm tubular furnace (L=1000 mm; modeled isothermal hot zone D=45 mm, H=200 mm consistent with Eq. 5 residence time)",
        "specimens": [c["id"] for c in _NAM2020_CASES],
        "material": "Pre-carbonized carbon cloth + nanographite + coal-tar pitch C/C cube 1x1x1 cm3 (equiv cylinder D=11.284 mm, H=10 mm), rho0=1.604-1.616 g/cm3, open porosity 14.64-15.39%, closed porosity 13.71-14.12%",
        "substrate": "pre-carbonized-cc-cloth-pitch",
        "fixture": "Single 1 cm3 preform centered in the isothermal zone of the tubular furnace",
        "gasBasis": "CH4:H2 = 1:2 (33.33% CH4 / 66.67% H2), 90 mL/min CH4 + 180 mL/min H2 = 0.27 SLM (STP); P_tot in {6.6, 15, 16, 30, 60, 93.3} kPa",
        "tpHistory": "Isothermal 10 h per run; Table 1: 1100 C at 6.6-93.3 kPa; Table 2: 16 kPa at 1000-1150 C",
        "measurementMethod": "Hydrostatic balance (< 1e-4 g precision) bulk density [g/cm3] & open/closed porosity [%] (direct tabular printout)",
        "uncertainty": "Balance precision < 1e-4 g; C2 (15 kPa) and C8 (16 kPa) report identical 1.674 g/cm3",
        "digitizedFlag": False,
        "missingItems": [
            "Printed furnace ID '5 mm' is a physical typo (< 10 mm cube); D=45 mm, H=200 mm reconstructed from Eq. 5 tau=5/10/20 s",
            "Exact internal specific surface area Sv of pitch-impregnated cloth (approximated via felt Sv at r_f=5.0 um)",
            "Upstream preheat length (sensitivity verified at H=600 mm)",
        ],
        "duplicateCheck": "Confirmed absent from CVI-7/1, Li 2008 transfer, and CONTEXTUAL_PAPER_DATA; 100% independent Vietnamese lab",
        "split": "blind",
        "caseCount": len(_NAM2020_CASES),
        "referenceSummary": {
            "pressureSweepKPa": [6.6, 15.0, 30.0, 60.0, 93.3],
            "temperatureSweepC": [1000.0, 1050.0, 1100.0, 1150.0],
            "frozenAuditHighlights": {
                "legacy9CaseRmseGcm3": 0.0462,
                "m3LhPathway9CaseRmseGcm3": 0.0440,
                "openPoreDeltaRhoMapeLegacyPct": 66.83,
                "openPoreDeltaRhoMapeM3PathwayPct": 29.58,
                "honestGap": "At >=60 kPa or 1150 C, experimental open porosity plateaus at ~8.2-8.8% due to inter-ply crack bridging while felt solvers fill toward EPS_CLOSED=6.0%.",
            },
        },
    },
    "benzinger1998-1999-part23": {
        "sourceId": "benzinger1998-1999-part23",
        "title": "Benzinger & Hüttinger Parts II & III (1998–1999) — Sintered Al2O3 Domain-Boundary Stress Test",
        "paper": "Benzinger & Hüttinger, Carbon 36 (1998) 1033–1042 (Part II) & Carbon 37 (1999) 181–193 (Part III); digitized in Akhare et al., npj Comput. Mater. 10:120 (2024)",
        "doi": "10.1016/S0008-6223(97)00238-8; 10.1016/S0008-6223(97)00239-X",
        "lab": "Universität Karlsruhe (TH), Germany (same PI lineage as CVI-7/1 Part V felt, separate Parts II & III on sintered Al2O3 ceramic)",
        "furnace": "Vertical thermobalance tubular reactor (D=22 mm, H=80 mm hot zone proxy, tau=1.0 s)",
        "specimens": [s["id"] for s in _BENZINGER_PART23_SPECS],
        "material": "Porous sintered alpha-Al2O3 cylinder (NON-FELT ceramic substrate), D=16 mm x H=20 mm, rho0=1.40 g/cm3, eps0=0.23, mean pore diameter d_p=30 um (r_f_eq=15 um)",
        "substrate": "sintered-al2o3-domain-boundary",
        "fixture": "Vertical microbalance-suspended cylinder in 22 mm tubular reactor (suspension wire omitted)",
        "gasBasis": "Constant tau=1.0 s at 1100 C (0.01554-0.31085 SLM); Part II: P_tot=20 kPa CH4/Ar (p_CH4=2.5, 5, 10, 20 kPa); Part III: pure CH4 at P_tot=5, 10, 30, 50, 100 kPa + Akhare P_tot=100 kPa check",
        "tpHistory": "Isothermal 1100 C (1373.15 K), isobaric per curve, 8–80 h continuous thermobalance curves (64 digitized points)",
        "measurementMethod": "In-situ continuous thermobalance relative mass gain dm/m0 [-] (Akhare et al. 2024 digitized CSVs)",
        "uncertainty": "Figure digitization uncertainty (~1-2% rel); experimental ceramic asymptote saturates at dm/m0 ~ 0.145-0.155 (eps_res ~ 12.7%)",
        "digitizedFlag": True,
        "missingItems": [
            "Sintered ceramic capillary pore geometry (non-fibrous) and microbalance suspension wire",
            "Explicitly classified as same-lab / cross-substrate domain-boundary stress test",
        ],
        "duplicateCheck": "Confirmed absent from CVI-7/1 (Part V carbon felt), Li 2008 transfer, and CONTEXTUAL_PAPER_DATA",
        "split": "blind",
        "caseCount": len(_BENZINGER_PART23_SPECS),
        "referenceSummary": {
            "totalCurves": len(_BENZINGER_PART23_SPECS),
            "totalTimePoints": sum(len(_BENZINGER_PART23_CURVES[s["curveKey"]]) for s in _BENZINGER_PART23_SPECS[:9]),
            "frozenAuditHighlights": {
                "experimentalAsymptoteDmOverM0": [0.145, 0.155],
                "feltSolverCeilingDmOverM0": 0.255,
                "honestGap": "All 4 carbon-felt models overshoot (+86%..+101%) because sintered Al2O3 closes at eps_res~12.7% vs felt EPS_CLOSED=6.0% and felt Sv is ~3.4x higher than ceramic capillary 4*eps/d_p.",
            },
        },
    },
}

EXCLUDED_BLIND_CANDIDATES: list[dict[str, str]] = [
    {
        "paper": "Zhou et al., Coatings 14(6):756 (2024)",
        "doi": "10.3390/coatings14060756",
        "reason": "Already in CONTEXTUAL_PAPER_DATA; Fig. 4 reuses Tang 2018 experimental data.",
    },
    {
        "paper": "Lyu et al., Coatings 15(10):1192 (2025)",
        "doi": "10.3390/coatings15101192",
        "reason": "Pure COMSOL simulation without new experimental ground truth.",
    },
    {
        "paper": "Zhao et al., Coatings 12(6):768 (2022)",
        "doi": "10.3390/coatings12060768",
        "reason": "Missing T, P, flow rate, and specimen dimensions; retained only as PyC density corroboration.",
    },
    {
        "paper": "Çamyurdu et al., Sakarya Univ. J. Sci. (2025)",
        "doi": "10.16984/saufenbilder.1492476",
        "reason": "Missing inert carrier flow rate, p_CH4, and preform block dimensions.",
    },
    {
        "paper": "Zhang et al., Open Mater. Sci. J. 5:61 (2011)",
        "doi": "10.2174/1874088x01105010061",
        "reason": "Cold-wall magnetic-field-assisted CVI (MFCVI) with LPG; outside hot-wall CH4/C3H8 ICVI scope.",
    },
]


class BlindValidationRequest(BaseModel):
    datasetIds: Optional[list[str]] = Field(default=None, max_length=6)
    modelPresets: Optional[list[str]] = Field(default=None, max_length=6)
    grid: BlindGridResolution = "standard"

    @model_validator(mode="before")
    @classmethod
    def accept_grid_resolution_alias(cls, data: Any) -> Any:
        if isinstance(data, dict) and "grid" not in data and "gridResolution" in data:
            updated = dict(data)
            updated["grid"] = updated["gridResolution"]
            return updated
        return data


def _slm_for_residence_time(vol_free_m3: float, tau_s: float, p_pa: float, t_k: float) -> float:
    q_hot_m3_s = vol_free_m3 / tau_s
    q_std_m3_s = q_hot_m3_s * (T_STD_K / t_k) * (p_pa / P_STD_PA)
    return q_std_m3_s / SLM_TO_STD_M3_S


def _extract_stage_density_grid(result: dict[str, Any], stage_idx: int = -1) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    sec = result["slice2d"]
    stage = sec["stages"][stage_idx]
    nx, ny = int(sec["nx"]), int(sec["ny"])
    rho = np.frombuffer(base64.b64decode(stage["density"]), dtype=np.float32).reshape(ny, nx)
    x_mm = ((np.arange(nx) + 0.5) / nx - 0.5) * float(sec["widthMm"])
    y_mm = ((np.arange(ny) + 0.5) / ny - 0.5) * float(sec["heightMm"])
    return rho, x_mm, y_mm


def _bare_dims(grid: BlindGridResolution, std_dims: tuple[int, int]) -> tuple[int, int]:
    nr, ny = std_dims
    if grid == "fast":
        return max(12, nr // 2), max(24, ny // 2)
    if grid == "fine":
        return int(round(nr * 1.5)), int(round(ny * 1.5))
    return nr, ny


def _eval_jeong2019(presets: list[dict[str, Any]], grid: BlindGridResolution) -> dict[str, Any]:
    p_kpa = 10.0 * 101.325 / 760.0
    t_c = 1200.0
    hours = 5.0
    rho0 = 0.45
    rho_f = 1.76
    eps0 = 1.0 - rho0 / rho_f
    rf_um = 3.5
    d_tube, h_tube = 120.0, 240.0
    dims = _bare_dims(grid, (48, 80))
    macro_steps = 2 if grid == "fast" else 4

    felt = ArrangementObject(
        id="jeong2019-felt",
        kind="felt",
        shape="cylinder",
        role="porous",
        material="carbon-felt",
        x=0.0,
        y=0.0,
        z=0.0,
        diameter=50.0,
        thickness=10.0,
    )
    objs = [felt]

    rows: list[dict[str, Any]] = []
    for preset in presets:
        pair: dict[str, Any] = {}
        for case_id, ch4_pct, carrier in (("P5", 5.0, "hydrogen"), ("P100", 100.0, "nitrogen")):
            t0 = time.perf_counter()
            cfg = Config(
                diameter=d_tube,
                height=h_tube,
                layout="single",
                layers=1,
                thickness=10.0,
                gap=5.0,
                initialDensity=rho0,
                fiberDensity=rho_f,
                fiberRadiusUm=rf_um,
                route="bottom",
                gas="methane",
                carrier=carrier,
                fraction=ch4_pct,
                flow=0.30,
                temperature=t_c,
                pressure=p_kpa,
                hours=hours,
                heatingMode="resistance",
                solverMode="axisymmetric",
                gridResolution=grid,
                macroSteps=macro_steps,
                inletOpeningMm=d_tube / 2.0,
                outletOpeningMm=d_tube / 2.0,
                inletRadiusMm=0.0,
                outletRadiusMm=0.0,
                fiberOrientation="planar-xy",
                microstructureModel=preset["microstructureModel"],
                kineticsModel=preset["kineticsModel"],
                **_M1_FROZEN_KWARGS,
            )
            mesh = build_axisymmetric_grid(cfg, objs, bare_dimensions=dims)
            res = run_simulation(cfg, objs, isothermal_grid=mesh)
            elapsed = time.perf_counter() - t0

            _, sv0_arr = felt_surface_area(
                np.array([eps0]), eps0, fiber_radius_m=rf_um * 1.0e-6,
                model=preset["microstructureModel"], fiber_orientation="planar-xy",
            )
            sv0 = float(sv0_arr[0])
            mean_rho = float(res["frames"][-1]["mean"])
            delta_rho_kg = (mean_rho - rho0) * 1000.0
            eps_end = max(0.06, eps0 - delta_rho_kg / RHO_PYC)
            _, sv_end_arr = felt_surface_area(
                np.array([eps_end]), eps0, fiber_radius_m=rf_um * 1.0e-6,
                model=preset["microstructureModel"], fiber_orientation="planar-xy",
            )
            sv_avg = 0.5 * (sv0 + float(sv_end_arr[0]))
            mean_growth_nm_h = (delta_rho_kg / (RHO_PYC * max(sv_avg, 1.0))) / hours * 1.0e9

            rho_grid, x_mm, y_mm = _extract_stage_density_grid(res, -1)
            felt_x = np.abs(x_mm) <= 25.0
            r_w = np.abs(x_mm[felt_x])

            def _band_growth(ymask: np.ndarray) -> float | None:
                sub = rho_grid[np.ix_(ymask, felt_x)]
                if sub.size == 0 or not np.any(r_w > 0):
                    return None
                r_mean = float(np.average(np.mean(sub, axis=0), weights=r_w))
                dr_kg = (r_mean - rho0) * 1000.0
                return round((dr_kg / (RHO_PYC * max(sv_avg, 1.0))) / hours * 1.0e9, 2)

            b_bot = (y_mm >= -5.0) & (y_mm < -5.0 / 3.0)
            b_mid = (y_mm >= -5.0 / 3.0) & (y_mm <= 5.0 / 3.0)
            b_top = (y_mm > 5.0 / 3.0) & (y_mm <= 5.0)
            na = res["diagnostics"]["numericalAudit"]
            target_mean = float(_JEONG2019_GT[case_id]["meanNmH"])
            pair[case_id] = {
                "meanGrowthNmH": round(mean_growth_nm_h, 2),
                "inletSideNmH": _band_growth(b_bot),
                "centerNmH": _band_growth(b_mid),
                "outletSideNmH": _band_growth(b_top),
                "targetMeanNmH": target_mean,
                "relErrorPct": round((mean_growth_nm_h - target_mean) / target_mean * 100.0, 2),
                "finalMeanDensityGcm3": round(mean_rho, 5),
                "failedSteps": int((na.get("speciesConvergence") or {}).get("failedSteps", 0)),
                "carbonImbalancePct": na.get("carbonImbalancePct"),
                "elapsedSec": round(elapsed, 3),
            }
        ratio = pair["P100"]["meanGrowthNmH"] / max(pair["P5"]["meanGrowthNmH"], 1.0e-6)
        rows.append({
            "modelPreset": preset["id"],
            "P5": pair["P5"],
            "P100": pair["P100"],
            "predictedRatioP100OverP5": round(ratio, 2),
            "targetRatioP100OverP5": round(float(_JEONG2019_GT["ratioP100OverP5"]), 2),
        })
    return {
        "sourceId": "jeong2019-kicet",
        "split": "blind",
        "metadata": BLIND_DATASETS["jeong2019-kicet"],
        "groundTruth": _JEONG2019_GT,
        "results": rows,
    }


def _eval_nam2020(presets: list[dict[str, Any]], grid: BlindGridResolution) -> dict[str, Any]:
    d_eq = math.sqrt(4.0 / math.pi) * 10.0
    dims = _bare_dims(grid, (36, 80))
    macro_steps = 2 if grid == "fast" else 4
    felt = ArrangementObject(
        id="nam2020-ccc-sample",
        kind="felt",
        shape="cylinder",
        role="porous",
        material="carbon-felt",
        x=0.0,
        y=0.0,
        z=0.0,
        diameter=d_eq,
        thickness=10.0,
    )
    objs = [felt]
    open_pore_ids = {"C1-P6.6-T1100", "C2-P15.0-T1100", "C3-P30.0-T1100", "C8-P16.0-T1100"}

    model_summaries: list[dict[str, Any]] = []
    for preset in presets:
        case_rows: list[dict[str, Any]] = []
        rho_errs: list[float] = []
        drho_abs_rel: list[float] = []
        open_rho_errs: list[float] = []
        open_drho_abs_rel: list[float] = []
        for c in _NAM2020_CASES:
            t0 = time.perf_counter()
            rho_skel = c["rho0"] / (1.0 - c["epsOpen0"])
            base_cfg = Config(
                diameter=45.0,
                height=200.0,
                layout="single",
                layers=1,
                thickness=10.0,
                gap=5.0,
                initialDensity=0.45,
                fiberDensity=1.80,
                fiberRadiusUm=5.0,
                route="bottom",
                gas="methane",
                carrier="hydrogen",
                fraction=100.0 / 3.0,
                flow=0.27,
                temperature=c["T_C"],
                pressure=c["P_kPa"],
                hours=10.0,
                heatingMode="resistance",
                solverMode="axisymmetric",
                gridResolution=grid,
                macroSteps=macro_steps,
                inletOpeningMm=22.5,
                outletOpeningMm=22.5,
                inletRadiusMm=0.0,
                outletRadiusMm=0.0,
                fiberOrientation="isotropic",
                microstructureModel=preset["microstructureModel"],
                kineticsModel=preset["kineticsModel"],
                **_M1_FROZEN_KWARGS,
            )
            cfg = base_cfg.model_copy(update={"initialDensity": c["rho0"], "fiberDensity": rho_skel})
            mesh = build_axisymmetric_grid(cfg, objs, bare_dimensions=dims)
            res = run_simulation(cfg, objs, isothermal_grid=mesh)
            elapsed = time.perf_counter() - t0

            final_frame = res["frames"][-1]
            rho_pred = float(final_frame["mean"])
            eps_pred_pct = float(final_frame["porosity"])
            drho_pred = rho_pred - c["rho0"]
            drho_exp = c["rhoExp"] - c["rho0"]
            rel_drho_err = (drho_pred - drho_exp) / max(drho_exp, 1.0e-6) * 100.0
            rho_errs.append(rho_pred - c["rhoExp"])
            drho_abs_rel.append(abs(rel_drho_err))
            if c["id"] in open_pore_ids:
                open_rho_errs.append(rho_pred - c["rhoExp"])
                open_drho_abs_rel.append(abs(rel_drho_err))
            na = res["diagnostics"]["numericalAudit"]
            case_rows.append({
                "caseId": c["id"],
                "sweep": c["sweep"],
                "P_kPa": c["P_kPa"],
                "T_C": c["T_C"],
                "rho0": c["rho0"],
                "rhoExp": c["rhoExp"],
                "rhoPred": round(rho_pred, 4),
                "deltaRhoExp": round(drho_exp, 4),
                "deltaRhoPred": round(drho_pred, 4),
                "deltaRhoRelErrPct": round(rel_drho_err, 2),
                "epsOpenExpPct": round(c["epsOpenExp"] * 100.0, 2),
                "epsOpenPredPct": round(eps_pred_pct, 2),
                "failedSteps": int((na.get("speciesConvergence") or {}).get("failedSteps", 0)),
                "elapsedSec": round(elapsed, 3),
            })
        model_summaries.append({
            "modelPreset": preset["id"],
            "allCasesRhoRmseGcm3": round(float(np.sqrt(np.mean(np.square(rho_errs)))), 4),
            "allCasesRhoMaeGcm3": round(float(np.mean(np.abs(rho_errs))), 4),
            "allCasesDeltaRhoMapePct": round(float(np.mean(drho_abs_rel)), 2),
            "openPoreRhoRmseGcm3": round(float(np.sqrt(np.mean(np.square(open_rho_errs)))), 4),
            "openPoreDeltaRhoMapePct": round(float(np.mean(open_drho_abs_rel)), 2),
            "cases": case_rows,
        })
    return {
        "sourceId": "nam2020-vast",
        "split": "blind",
        "metadata": BLIND_DATASETS["nam2020-vast"],
        "results": model_summaries,
    }


def _eval_benzinger_part23(presets: list[dict[str, Any]], grid: BlindGridResolution) -> dict[str, Any]:
    rho0 = 1.40
    eps0 = 0.23
    rho_skel = rho0 / (1.0 - eps0)
    t_c = 1100.0
    t_k = t_c + 273.15
    d_tube_mm = 22.0
    h_tube_mm = 80.0
    v_free_m3 = math.pi * ((0.011 ** 2) * 0.080 - (0.008 ** 2) * 0.020)
    dims = _bare_dims(grid, (22, 64))
    macro_steps = 4 if grid == "fast" else 8

    felt = ArrangementObject(
        id="benzinger-alumina-cyl",
        kind="felt",
        shape="cylinder",
        role="porous",
        material="carbon-felt",
        x=0.0,
        y=0.0,
        z=0.0,
        diameter=16.0,
        thickness=20.0,
    )
    objs = [felt]

    model_summaries: list[dict[str, Any]] = []
    for preset in presets:
        case_rows: list[dict[str, Any]] = []
        b2_end: list[float] = []
        b2_tr: list[float] = []
        b3_end: list[float] = []
        b3_tr: list[float] = []
        for s in _BENZINGER_PART23_SPECS:
            pts = _BENZINGER_PART23_CURVES[s["curveKey"]]
            t_max = math.ceil(pts[-1][0])
            p_tot_kpa = float(s["p_tot_kpa"])
            p_ch4_kpa = float(s["p_ch4_pa"]) / 1000.0
            frac_pct = 100.0 * p_ch4_kpa / p_tot_kpa
            flow_slm = _slm_for_residence_time(v_free_m3, 1.0, p_tot_kpa * 1000.0, t_k)
            t0 = time.perf_counter()
            base_cfg = Config(
                diameter=30.0,
                height=h_tube_mm,
                layout="single",
                layers=1,
                thickness=20.0,
                gap=5.0,
                initialDensity=0.45,
                fiberDensity=1.80,
                fiberRadiusUm=15.0,
                route="bottom",
                gas="methane",
                carrier=s["carrier"],
                fraction=frac_pct,
                flow=max(flow_slm, 0.1),
                temperature=t_c,
                pressure=p_tot_kpa,
                hours=float(t_max),
                heatingMode="resistance",
                solverMode="axisymmetric",
                gridResolution=grid,
                macroSteps=macro_steps,
                inletOpeningMm=d_tube_mm / 2.0,
                outletOpeningMm=d_tube_mm / 2.0,
                inletRadiusMm=0.0,
                outletRadiusMm=0.0,
                fiberOrientation="isotropic",
                microstructureModel=preset["microstructureModel"],
                kineticsModel=preset["kineticsModel"],
                **_M1_FROZEN_KWARGS,
            )
            cfg = base_cfg.model_copy(
                update={
                    "diameter": d_tube_mm,
                    "initialDensity": rho0,
                    "fiberDensity": rho_skel,
                    "flow": flow_slm,
                }
            )
            mesh = build_axisymmetric_grid(cfg, objs, bare_dimensions=dims)
            res = run_simulation(cfg, objs, isothermal_grid=mesh)
            elapsed = time.perf_counter() - t0

            t_sim = np.array([float(fr["time"]) for fr in res["frames"]], dtype=np.float64)
            dm_sim = np.array([(float(fr["mean"]) - rho0) / rho0 for fr in res["frames"]], dtype=np.float64)
            t_exp = np.array([p[0] for p in pts], dtype=np.float64)
            dm_exp = np.array([p[1] for p in pts], dtype=np.float64)
            dm_pred_at_exp = np.interp(t_exp, t_sim, dm_sim)
            tr_rmse = float(np.sqrt(np.mean((dm_pred_at_exp - dm_exp) ** 2)))
            end_pred = float(dm_pred_at_exp[-1])
            end_exp = float(dm_exp[-1])
            end_rel_err = (end_pred - end_exp) / max(end_exp, 1.0e-6) * 100.0
            na = res["diagnostics"]["numericalAudit"]

            if s["series"] == "Part-II":
                b2_end.append(abs(end_rel_err))
                b2_tr.append(tr_rmse)
            elif s["series"] == "Part-III-pure":
                b3_end.append(abs(end_rel_err))
                b3_tr.append(tr_rmse)
            case_rows.append({
                "caseId": s["id"],
                "series": s["series"],
                "pCh4Kpa": p_ch4_kpa,
                "pTotKpa": p_tot_kpa,
                "hours": t_max,
                "nExpPts": len(pts),
                "endDmExp": round(end_exp, 4),
                "endDmPred": round(end_pred, 4),
                "endRelErrPct": round(end_rel_err, 2),
                "transientDmRmse": round(tr_rmse, 4),
                "finalPorosityPct": round(float(res["frames"][-1]["porosity"]), 2),
                "failedSteps": int((na.get("speciesConvergence") or {}).get("failedSteps", 0)),
                "elapsedSec": round(elapsed, 3),
            })
        model_summaries.append({
            "modelPreset": preset["id"],
            "part2MeanAbsEndErrPct": round(float(np.mean(b2_end)), 2) if b2_end else None,
            "part2MeanTransientDmRmse": round(float(np.mean(b2_tr)), 4) if b2_tr else None,
            "part3PureMeanAbsEndErrPct": round(float(np.mean(b3_end)), 2) if b3_end else None,
            "part3PureMeanTransientDmRmse": round(float(np.mean(b3_tr)), 4) if b3_tr else None,
            "cases": case_rows,
        })
    return {
        "sourceId": "benzinger1998-1999-part23",
        "split": "blind",
        "metadata": BLIND_DATASETS["benzinger1998-1999-part23"],
        "results": model_summaries,
    }


def list_blind_datasets() -> dict[str, Any]:
    """Return read-only catalog of all independent peer-reviewed blind validation datasets."""
    return {
        "status": "ok",
        "split": "blind",
        "scored": False,
        "scorecard": None,
        "frozenParameters": True,
        "zeroFitting": True,
        "datasets": list(BLIND_DATASETS.values()),
        "frozenModelPresets": list(FROZEN_BLIND_MODEL_PRESETS.values()),
        "excludedCandidates": EXCLUDED_BLIND_CANDIDATES,
        "note": (
            "Read-only independent international-journal blind validation split. "
            "Strictly excluded from CVI-7/1 scoring and any inverse parameter fitting; "
            "all runs execute frozen nominal models (kineticScale=1.0, M1 adaptive)."
        ),
    }


def run_blind_validation(
    dataset_ids: Optional[list[str]] = None,
    model_presets: Optional[list[str]] = None,
    grid: BlindGridResolution = "standard",
) -> dict[str, Any]:
    """Execute frozen-parameter blind validation on selected independent peer-reviewed datasets."""
    if grid not in ("fast", "standard", "fine"):
        raise ValueError(f"未知盲测网格分辨率: {grid}")

    selected_datasets = list(dict.fromkeys(dataset_ids)) if dataset_ids else list(BLIND_DATASETS.keys())
    unknown_ds = [ds_id for ds_id in selected_datasets if ds_id not in BLIND_DATASETS]
    if unknown_ds:
        raise ValueError("未知盲测数据集: " + ", ".join(unknown_ds))

    selected_preset_ids = (
        list(dict.fromkeys(model_presets)) if model_presets else list(FROZEN_BLIND_MODEL_PRESETS.keys())
    )
    unknown_presets = [pid for pid in selected_preset_ids if pid not in FROZEN_BLIND_MODEL_PRESETS]
    if unknown_presets:
        raise ValueError("未知冻结模型预设: " + ", ".join(unknown_presets))

    presets = [FROZEN_BLIND_MODEL_PRESETS[pid] for pid in selected_preset_ids]
    evaluators = {
        "jeong2019-kicet": _eval_jeong2019,
        "nam2020-vast": _eval_nam2020,
        "benzinger1998-1999-part23": _eval_benzinger_part23,
    }

    t0_all = time.perf_counter()
    dataset_results = [evaluators[ds_id](presets, grid) for ds_id in selected_datasets]
    return {
        "status": "ok",
        "protocol": "Phase-M4B-Independent-Blind-Validation-Frozen-Models",
        "split": "blind",
        "scored": False,
        "scorecard": None,
        "frozenParameters": True,
        "zeroFitting": True,
        "gridResolution": grid,
        "datasetIds": selected_datasets,
        "modelPresets": selected_preset_ids,
        "frozenSettings": dict(_M1_FROZEN_KWARGS),
        "datasets": dataset_results,
        "elapsedSec": round(time.perf_counter() - t0_all, 3),
    }
