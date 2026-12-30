"""Phase M4-B / M5-A / M8-B Independent International-Journal Blind Validation Suite (read-only, frozen models, zero fitting).

Strict separation from CVI-7/1 scoring and any calibration loop:
  - split == "blind" on every dataset card
  - zero overlap with QUANTITATIVE_BENCHMARKS, Li 2008 transfer, or CONTEXTUAL_PAPER_DATA
  - frozen nominal model parameters (kineticScale=1.0, zero fitting, scorecard=None)
  - complete rd-validation-spec.md Section 5 provenance metadata cards
  - 8 verified blind datasets: 55 reproducible cases (38 independent-lab / 36 fibrous),
    138 spatial readings (86 fibrous + 52 annular wall), 15 quantitative propane cases.
"""
from __future__ import annotations

import base64
import math
import threading
import time
from typing import Any, Literal, Optional

import numpy as np
from pydantic import BaseModel, Field, model_validator

from .config import HIGH_T_METHANE_KINETICS_MODELS, ArrangementObject, Config
from .geometry import GAS, POROUS, build_axisymmetric_grid
from .m7_pah_kinetics import is_m7_pah_kinetics, m7_pyrene_diffusivity
from .m8_propane_pah_kinetics import is_m8_propane_pah_kinetics
from .m9_methane_creck_kinetics import is_m9_methane_kinetics
from .m9_propane_2tier_kinetics import is_m9_propane_2tier_kinetics
from .materials import (
    P_STD_PA,
    RHO_PYC,
    SLM_TO_STD_M3_S,
    T_STD_K,
    effective_closure_porosity,
    felt_microstructure,
    felt_surface_area,
    mixture_gas_properties,
)
from .runtime import SimulationCancelledError
from .solver_coupled import run_simulation
from .solver_flow import solve_flow_2d
from .solver_species import M_CARBON, _reaction_rates, _surface_terms, solve_species_2d

BlindGridResolution = Literal["fast", "standard", "fine"]
BlindProtocolVersion = "m4-blind-validation-v1"
BlindCatalogVersion = "m5-blind-catalog-v2"

FROZEN_BLIND_MODEL_PRESETS: dict[str, dict[str, Any]] = {
    "legacy": {
        "id": "legacy",
        "label": "Frozen Legacy (M1 adaptive)",
        "microstructureModel": "legacy",
        "kineticsModel": "legacy",
        "wallReactionMode": "off",
        "supportedGases": ["methane", "propane"],
    },
    "ts-bosanquet": {
        "id": "ts-bosanquet",
        "label": "Frozen TS-Bosanquet + Legacy Kinetics (M1 adaptive)",
        "microstructureModel": "ts-bosanquet",
        "kineticsModel": "legacy",
        "wallReactionMode": "off",
        "supportedGases": ["methane", "propane"],
    },
    "rikvold-stell-ts": {
        "id": "rikvold-stell-ts",
        "label": "Frozen Rikvold-Stell-TS + Legacy Kinetics (M1 adaptive)",
        "microstructureModel": "rikvold-stell-ts",
        "kineticsModel": "legacy",
        "wallReactionMode": "off",
        "supportedGases": ["methane", "propane"],
    },
    "m3-lh-saturated": {
        "id": "m3-lh-saturated",
        "label": "Frozen TS-Bosanquet + M3 LH-Saturated F1 (M1 adaptive)",
        "microstructureModel": "ts-bosanquet",
        "kineticsModel": "m3-lh-saturated",
        "wallReactionMode": "off",
        "supportedGases": ["methane"],
    },
    "m3-lh-pathway": {
        "id": "m3-lh-pathway",
        "label": "Frozen TS-Bosanquet + M3 LH-Pathway F4 (M1 adaptive)",
        "microstructureModel": "ts-bosanquet",
        "kineticsModel": "m3-lh-pathway",
        "wallReactionMode": "off",
        "supportedGases": ["methane"],
    },
    "m6-propane-pathway": {
        "id": "m6-propane-pathway",
        "label": "Frozen TS-Bosanquet + M6 Propane Pathway (M1 adaptive)",
        "microstructureModel": "ts-bosanquet",
        "kineticsModel": "m6-propane-pathway",
        "wallReactionMode": "off",
        "supportedGases": ["propane"],
    },
    "m6-high-t-soot": {
        "id": "m6-high-t-soot",
        "label": "Frozen TS-Bosanquet + M6 High-T Soot (M1 adaptive)",
        "microstructureModel": "ts-bosanquet",
        "kineticsModel": "m6-high-t-soot",
        "wallReactionMode": "off",
        "supportedGases": ["methane"],
    },
    "m6-high-t-soot-wall": {
        "id": "m6-high-t-soot-wall",
        "label": "Frozen TS-Bosanquet + M6 High-T Soot + Graphite Wall (M1 adaptive)",
        "microstructureModel": "ts-bosanquet",
        "kineticsModel": "m6-high-t-soot",
        "wallReactionMode": "graphite-wall",
        "supportedGases": ["methane"],
    },
    "m7-dual-scale-propane": {
        "id": "m7-dual-scale-propane",
        "label": "Frozen M7 Dual-Scale Tow + M6 Propane Pathway (M1 adaptive)",
        "microstructureModel": "m7-dual-scale-tow",
        "kineticsModel": "m6-propane-pathway",
        "wallReactionMode": "off",
        "supportedGases": ["propane"],
    },
    "m7-dual-scale-methane": {
        "id": "m7-dual-scale-methane",
        "label": "Frozen M7 Dual-Scale Tow + M3 LH-Pathway F4 (M1 adaptive)",
        "microstructureModel": "m7-dual-scale-tow",
        "kineticsModel": "m3-lh-pathway",
        "wallReactionMode": "off",
        "supportedGases": ["methane"],
    },
    "m7-high-t-pah-soot": {
        "id": "m7-high-t-pah-soot",
        "label": "Frozen TS-Bosanquet + M7 High-T PAH Soot (M1 adaptive)",
        "microstructureModel": "ts-bosanquet",
        "kineticsModel": "m7-high-t-pah-soot",
        "wallReactionMode": "off",
        "supportedGases": ["methane"],
    },
    "m7-high-t-pah-soot-wall": {
        "id": "m7-high-t-pah-soot-wall",
        "label": "Frozen TS-Bosanquet + M7 High-T PAH Soot + Graphite Wall (M1 adaptive)",
        "microstructureModel": "ts-bosanquet",
        "kineticsModel": "m7-high-t-pah-soot",
        "wallReactionMode": "graphite-wall",
        "supportedGases": ["methane"],
    },
    "m8-propane-pah": {
        "id": "m8-propane-pah",
        "label": "Frozen TS-Bosanquet + M8 Propane Heavy-PAH Soot (M1 adaptive)",
        "microstructureModel": "ts-bosanquet",
        "kineticsModel": "m8-propane-pah",
        "wallReactionMode": "off",
        "supportedGases": ["propane"],
    },
    "m8-dual-scale-propane-pah": {
        "id": "m8-dual-scale-propane-pah",
        "label": "Frozen M7 Dual-Scale Tow + M8 Propane Heavy-PAH Soot (M1 adaptive)",
        "microstructureModel": "m7-dual-scale-tow",
        "kineticsModel": "m8-propane-pah",
        "wallReactionMode": "off",
        "supportedGases": ["propane"],
    },
    "m8-dual-scale-propane-pah-wall": {
        "id": "m8-dual-scale-propane-pah-wall",
        "label": "Frozen M7 Dual-Scale Tow + M8 Propane Heavy-PAH Soot + Graphite Wall (M1 adaptive)",
        "microstructureModel": "m7-dual-scale-tow",
        "kineticsModel": "m8-propane-pah",
        "wallReactionMode": "graphite-wall",
        "supportedGases": ["propane"],
    },
    "m8-laminate-methane": {
        "id": "m8-laminate-methane",
        "label": "Frozen M8 Laminate-Crack + M3 LH-Pathway F4 (M1 adaptive)",
        "microstructureModel": "m8-laminate-crack",
        "kineticsModel": "m3-lh-pathway",
        "wallReactionMode": "off",
        "supportedGases": ["methane"],
    },
    "m8-laminate-propane-pah": {
        "id": "m8-laminate-propane-pah",
        "label": "Frozen M8 Laminate-Crack + M8 Propane Heavy-PAH Soot (M1 adaptive)",
        "microstructureModel": "m8-laminate-crack",
        "kineticsModel": "m8-propane-pah",
        "wallReactionMode": "off",
        "supportedGases": ["propane"],
    },
    "m9-methane-creck-pah": {
        "id": "m9-methane-creck-pah",
        "label": "Frozen TS-Bosanquet + M9 Methane 2-Tier PAH CRECK (M1 adaptive)",
        "microstructureModel": "ts-bosanquet",
        "kineticsModel": "m9-methane-creck-pah",
        "wallReactionMode": "off",
        "supportedGases": ["methane"],
    },
    "m9-methane-creck-pah-wall": {
        "id": "m9-methane-creck-pah-wall",
        "label": "Frozen TS-Bosanquet + M9 Methane 2-Tier PAH CRECK + Graphite Wall (M1 adaptive)",
        "microstructureModel": "ts-bosanquet",
        "kineticsModel": "m9-methane-creck-pah",
        "wallReactionMode": "graphite-wall",
        "supportedGases": ["methane"],
    },
    "m9-propane-2tier-pah": {
        "id": "m9-propane-2tier-pah",
        "label": "Frozen TS-Bosanquet + M9 Propane 2-Tier PAH (M1 adaptive)",
        "microstructureModel": "ts-bosanquet",
        "kineticsModel": "m9-propane-2tier-pah",
        "wallReactionMode": "off",
        "supportedGases": ["propane"],
    },
    "m9-dual-scale-propane-2tier-pah": {
        "id": "m9-dual-scale-propane-2tier-pah",
        "label": "Frozen M7 Dual-Scale Tow + M9 Propane 2-Tier PAH (M1 adaptive)",
        "microstructureModel": "m7-dual-scale-tow",
        "kineticsModel": "m9-propane-2tier-pah",
        "wallReactionMode": "off",
        "supportedGases": ["propane"],
    },
    "m9-dual-scale-propane-2tier-pah-wall": {
        "id": "m9-dual-scale-propane-2tier-pah-wall",
        "label": "Frozen M7 Dual-Scale Tow + M9 Propane 2-Tier PAH + Graphite Wall (M1 adaptive)",
        "microstructureModel": "m7-dual-scale-tow",
        "kineticsModel": "m9-propane-2tier-pah",
        "wallReactionMode": "graphite-wall",
        "supportedGases": ["propane"],
    },
    "m9-laminate-propane-2tier-pah": {
        "id": "m9-laminate-propane-2tier-pah",
        "label": "Frozen M8 Laminate-Crack + M9 Propane 2-Tier PAH (M1 adaptive)",
        "microstructureModel": "m8-laminate-crack",
        "kineticsModel": "m9-propane-2tier-pah",
        "wallReactionMode": "off",
        "supportedGases": ["propane"],
    },
    "m10-methane-creck-pah-wall-overcoat": {
        "id": "m10-methane-creck-pah-wall-overcoat",
        "label": "Frozen TS-Bosanquet + M9 Methane 2-Tier PAH CRECK + Graphite Wall + M10 Overcoat Crust (M1 adaptive)",
        "microstructureModel": "ts-bosanquet",
        "kineticsModel": "m9-methane-creck-pah",
        "wallReactionMode": "graphite-wall",
        "overcoatModel": "external-crust",
        "supportedGases": ["methane"],
    },
    "m10-dual-scale-propane-2tier-pah-wall-overcoat": {
        "id": "m10-dual-scale-propane-2tier-pah-wall-overcoat",
        "label": "Frozen M7 Dual-Scale Tow + M9 Propane 2-Tier PAH + Graphite Wall + M10 Overcoat Crust (M1 adaptive)",
        "microstructureModel": "m7-dual-scale-tow",
        "kineticsModel": "m9-propane-2tier-pah",
        "wallReactionMode": "graphite-wall",
        "overcoatModel": "external-crust",
        "supportedGases": ["propane"],
    },
    "m10-laminate-propane-2tier-pah-overcoat": {
        "id": "m10-laminate-propane-2tier-pah-overcoat",
        "label": "Frozen M8 Laminate-Crack + M9 Propane 2-Tier PAH + M10 Overcoat Crust (M1 adaptive)",
        "microstructureModel": "m8-laminate-crack",
        "kineticsModel": "m9-propane-2tier-pah",
        "wallReactionMode": "off",
        "overcoatModel": "external-crust",
        "supportedGases": ["propane"],
    },
}

_METHANE_SUPPORTED_PRESETS: list[str] = [
    pid for pid, p in FROZEN_BLIND_MODEL_PRESETS.items() if "methane" in p["supportedGases"]
]
_PROPANE_SUPPORTED_PRESETS: list[str] = [
    pid for pid, p in FROZEN_BLIND_MODEL_PRESETS.items() if "propane" in p["supportedGases"]
]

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

# Phase M5-A Dataset 1: Vignoles et al. (2012) — CNRS / LCTS Bordeaux (pure C3H8, direct tabular)
_VIGNOLES2012_RUNS: list[dict[str, Any]] = [
    {"id": "P5-1", "type": "2.5d-preform", "T_K": 1323.0, "T_C": 1050.0, "P_kPa": 5.0, "tau_s": 0.1, "hours": 28.5, "cvdRateUgCm2Min": 2.1, "borderThicknessUm": 12.0, "centerThicknessUm": 7.0, "textureExp": "SL-RL"},
    {"id": "P5-2", "type": "2.5d-preform", "T_K": 1323.0, "T_C": 1050.0, "P_kPa": 5.0, "tau_s": 0.35, "hours": 18.0, "cvdRateUgCm2Min": 1.7, "borderThicknessUm": 6.0, "centerThicknessUm": 3.0, "textureExp": "SL"},
    {"id": "P5-3", "type": "2.5d-preform", "T_K": 1323.0, "T_C": 1050.0, "P_kPa": 5.0, "tau_s": 3.0, "hours": 15.0, "cvdRateUgCm2Min": 1.4, "borderThicknessUm": 13.0, "centerThicknessUm": 3.0, "textureExp": "ReL-SL"},
    {"id": "P2-3", "type": "2.5d-preform", "T_K": 1323.0, "T_C": 1050.0, "P_kPa": 2.0, "tau_s": 3.0, "hours": 14.5, "cvdRateUgCm2Min": 3.8, "borderThicknessUm": 4.0, "centerThicknessUm": 1.0, "textureExp": "ReL-SL"},
    {"id": "P0.5-1", "type": "2.5d-preform", "T_K": 1323.0, "T_C": 1050.0, "P_kPa": 0.5, "tau_s": 0.065, "hours": 22.0, "cvdRateUgCm2Min": 0.9, "borderThicknessUm": 4.0, "centerThicknessUm": 1.0, "textureExp": "RL"},
    {"id": "F1", "type": "carbon-foam-60ppi", "T_K": 1223.0, "T_C": 950.0, "P_kPa": 5.0, "tau_s": 0.2, "hours": 19.0, "cvdRateUgCm2Min": 4.9, "borderThicknessUm": 25.0, "centerThicknessUm": 25.0, "textureExp": "SL"},
    {"id": "F2", "type": "carbon-foam-60ppi", "T_K": 1223.0, "T_C": 950.0, "P_kPa": 5.0, "tau_s": 3.0, "hours": 11.916666666666666, "cvdRateUgCm2Min": 22.3, "borderThicknessUm": 37.0, "centerThicknessUm": 37.0, "textureExp": "ReL"},
]

# Phase M5-A Dataset 2: Park et al. (1994) — KRICT/KAIST/ADD South Korea (C3H8/N2 L8 matrix + 64 slices)
_PARK1994_SLICE_POS_MM: list[int] = [0, 2, 4, 6, 8, 10, 12, 14]
_PARK1994_RUNS: list[dict[str, Any]] = [
    {"id": "No.1", "T_C": 900.0, "c3h8Pct": 100.0, "flowSccm": 100.0, "P_torr": 50.0, "P_kPa": 6.6661, "bulkDensityExp": 1.39, "apparentPorosityExpPct": 17.2, "crustBottomUm": 2.0, "crustTopUm": 0.5, "surfaceDepositPct": 1.0, "sliceDensityExp": [1.483, 1.452, 1.445, 1.434, 1.441, 1.453, 1.429, 1.495]},
    {"id": "No.2", "T_C": 900.0, "c3h8Pct": 100.0, "flowSccm": 10.0, "P_torr": 5.0, "P_kPa": 0.6666, "bulkDensityExp": 1.36, "apparentPorosityExpPct": 19.3, "crustBottomUm": 1.0, "crustTopUm": None, "surfaceDepositPct": 1.0, "sliceDensityExp": [1.442, 1.419, 1.409, 1.412, 1.419, 1.418, 1.432, 1.458]},
    {"id": "No.3", "T_C": 900.0, "c3h8Pct": 5.0, "flowSccm": 100.0, "P_torr": 5.0, "P_kPa": 0.6666, "bulkDensityExp": 1.35, "apparentPorosityExpPct": 20.8, "crustBottomUm": None, "crustTopUm": None, "surfaceDepositPct": None, "sliceDensityExp": [1.434, 1.423, 1.412, 1.416, 1.411, 1.411, 1.408, 1.443]},
    {"id": "No.4", "T_C": 900.0, "c3h8Pct": 5.0, "flowSccm": 10.0, "P_torr": 50.0, "P_kPa": 6.6661, "bulkDensityExp": 1.34, "apparentPorosityExpPct": 21.0, "crustBottomUm": None, "crustTopUm": None, "surfaceDepositPct": None, "sliceDensityExp": [1.406, 1.38, 1.404, 1.397, 1.411, 1.395, 1.398, 1.433]},
    {"id": "No.5", "T_C": 1100.0, "c3h8Pct": 100.0, "flowSccm": 100.0, "P_torr": 5.0, "P_kPa": 0.6666, "bulkDensityExp": 1.46, "apparentPorosityExpPct": 13.4, "crustBottomUm": 15.0, "crustTopUm": 2.0, "surfaceDepositPct": 5.8, "sliceDensityExp": [1.53, 1.481, 1.476, 1.457, 1.459, 1.457, 1.448, 1.503]},
    {"id": "No.6", "T_C": 1100.0, "c3h8Pct": 100.0, "flowSccm": 10.0, "P_torr": 50.0, "P_kPa": 6.6661, "bulkDensityExp": 1.4, "apparentPorosityExpPct": 17.0, "crustBottomUm": 2.0, "crustTopUm": 1.0, "surfaceDepositPct": 2.5, "sliceDensityExp": [1.473, 1.432, 1.441, 1.431, 1.447, 1.443, 1.433, 1.5]},
    {"id": "No.7", "T_C": 1100.0, "c3h8Pct": 5.0, "flowSccm": 100.0, "P_torr": 50.0, "P_kPa": 6.6661, "bulkDensityExp": 1.39, "apparentPorosityExpPct": 17.2, "crustBottomUm": 2.0, "crustTopUm": 1.0, "surfaceDepositPct": 2.8, "sliceDensityExp": [1.473, 1.444, 1.445, 1.449, 1.448, 1.446, 1.449, 1.505]},
    {"id": "No.8", "T_C": 1100.0, "c3h8Pct": 5.0, "flowSccm": 10.0, "P_torr": 5.0, "P_kPa": 0.6666, "bulkDensityExp": 1.36, "apparentPorosityExpPct": 19.2, "crustBottomUm": 0.8, "crustTopUm": 0.4, "surfaceDepositPct": 1.5, "sliceDensityExp": [1.466, 1.444, 1.441, 1.448, 1.442, 1.447, 1.451, 1.52]},
]

# Phase M5-A Dataset 3: Sohda & Diefendorf (1997) — Nippon Oil / Clemson (pure CH4, 45 axial pts + 3 felt + 4 MS)
_SOHDA1997_FELT_CASES: list[dict[str, Any]] = [
    {"id": "Felt-1100C-100h", "T_C": 1100.0, "hours": 100.0, "rhoExpGcm3": 1.075, "surfaceDepositUm": 16.0, "outOfWindow": False},
    {"id": "Felt-1300C-18h", "T_C": 1300.0, "hours": 18.0, "rhoExpGcm3": 1.245, "surfaceDepositUm": 100.0, "outOfWindow": False},
    {"id": "Felt-1400C-15h", "T_C": 1400.0, "hours": 15.0, "rhoExpGcm3": 0.972, "surfaceDepositUm": 95.5, "outOfWindow": True},
]

_SOHDA1997_AXIAL_PROFILES: dict[str, dict[str, Any]] = {
    "T1100-P20Torr": {
        "T_C": 1100.0, "P_torr": 20.0, "P_kPa": 2.6664, "outOfWindow": False,
        "pts": [(12.0, 0.22), (34.0, 0.2), (50.0, 0.17), (80.0, 0.16), (112.0, 0.14), (143.0, 0.13), (160.0, 0.12), (190.0, 0.08)],
    },
    "T1300-P2Torr": {
        "T_C": 1300.0, "P_torr": 2.0, "P_kPa": 0.2666, "outOfWindow": False,
        "pts": [(12.0, 0.88), (34.0, 1.13), (50.0, 1.27), (80.0, 1.44), (112.0, 1.48), (143.0, 1.45), (160.0, 1.4), (190.0, 1.02)],
    },
    "T1300-P10Torr": {
        "T_C": 1300.0, "P_torr": 10.0, "P_kPa": 1.3332, "outOfWindow": False,
        "pts": [(12.0, 1.54), (34.0, 2.7), (50.0, 3.45), (80.0, 3.82), (112.0, 3.63), (143.0, 3.05), (160.0, 3.05), (190.0, 1.65)],
    },
    "T1300-P20Torr": {
        "T_C": 1300.0, "P_torr": 20.0, "P_kPa": 2.6664, "outOfWindow": False,
        "pts": [(12.0, 5.42), (50.0, 6.4), (80.0, 5.6), (112.0, 5.4), (143.0, 5.48), (160.0, 5.38), (190.0, 4.1)],
    },
    "T1300-P50Torr": {
        "T_C": 1300.0, "P_torr": 50.0, "P_kPa": 6.6661, "outOfWindow": False,
        "pts": [(12.0, 7.18), (34.0, 9.32), (50.0, 8.54), (80.0, 6.57), (112.0, 3.85), (143.0, 3.08), (160.0, 2.58), (190.0, 1.02)],
    },
    "T1400-P20Torr": {
        "T_C": 1400.0, "P_torr": 20.0, "P_kPa": 2.6664, "outOfWindow": True,
        "pts": [(12.0, 3.32), (34.0, 5.45), (50.0, 6.12), (112.0, 6.38), (143.0, 5.58), (190.0, 2.48)],
    },
}

_SOHDA1997_SPECIATION_PTS: list[dict[str, float]] = [
    {"tau_s": 0.12, "CH4": 0.42, "C2H2": 0.17, "C6H6": 0.00053, "C6H6_over_C2H2": 0.003},
    {"tau_s": 0.17, "CH4": 0.51, "C2H2": 0.091, "C6H6": 0.00035, "C6H6_over_C2H2": 0.0036},
    {"tau_s": 0.26, "CH4": 0.25, "C2H2": 0.044, "C6H6": 0.000135, "C6H6_over_C2H2": 0.003},
    {"tau_s": 0.43, "CH4": 0.096, "C2H2": 0.016, "C6H6": 3.0e-6, "C6H6_over_C2H2": 0.00018},
]

# Phase M8-B Dataset 7: Burgio et al. (2014) — ENEA Italy Pilot Large-Tube (ID=300 mm, H=700 mm, direct Table 3)
_BURGIO2014_RUNS: list[dict[str, Any]] = [
    {"id": "CVI1", "T_C": 1100.0, "hours": 100.0, "tau_s": 3.3, "v_ms": 0.21, "innerRateUmH": 0.06, "outerRateUmH": 0.12, "outerOverInner": 2.00},
    {"id": "CVI2", "T_C": 1200.0, "hours": 50.0, "tau_s": 3.1, "v_ms": 0.23, "innerRateUmH": 0.11, "outerRateUmH": 0.13, "outerOverInner": 1.18},
    {"id": "CVI3", "T_C": 1300.0, "hours": 50.0, "tau_s": 2.9, "v_ms": 0.24, "innerRateUmH": 0.02, "outerRateUmH": 0.70, "outerOverInner": 35.0},
]

# Phase M8-B Dataset 8: Sohda & Diefendorf (1998) — TANSO No. 182 Fig. 8 (400-DPI crosshair-verified, 1300 C)
_SOHDA1998_GAP_CASES: list[dict[str, Any]] = [
    {"id": "G9-2Torr", "gapMm": 9.0, "tubeIdMm": 74.0, "flowSlm": 0.270, "P_torr": 2.0, "P_kPa": 0.2666, "expCenterRateUmH": 1.54},
    {"id": "G9-10Torr", "gapMm": 9.0, "tubeIdMm": 74.0, "flowSlm": 0.270, "P_torr": 10.0, "P_kPa": 1.3332, "expCenterRateUmH": 3.70},
    {"id": "G9-20Torr", "gapMm": 9.0, "tubeIdMm": 74.0, "flowSlm": 0.270, "P_torr": 20.0, "P_kPa": 2.6664, "expCenterRateUmH": 5.36},
    {"id": "G9-50Torr", "gapMm": 9.0, "tubeIdMm": 74.0, "flowSlm": 0.270, "P_torr": 50.0, "P_kPa": 6.6661, "expCenterRateUmH": 3.89},
    {"id": "G15-2Torr", "gapMm": 15.0, "tubeIdMm": 86.0, "flowSlm": 0.450, "P_torr": 2.0, "P_kPa": 0.2666, "expCenterRateUmH": 1.28},
    {"id": "G15-10Torr", "gapMm": 15.0, "tubeIdMm": 86.0, "flowSlm": 0.450, "P_torr": 10.0, "P_kPa": 1.3332, "expCenterRateUmH": 7.25},
    {"id": "G15-20Torr", "gapMm": 15.0, "tubeIdMm": 86.0, "flowSlm": 0.450, "P_torr": 20.0, "P_kPa": 2.6664, "expCenterRateUmH": 2.78},
]

BLIND_DATASETS: dict[str, dict[str, Any]] = {
    "jeong2019-kicet": {
        "sourceId": "jeong2019-kicet",
        "title": "Jeong, Choi & Yoon (2019) — KICET 2.5D PAN Carbon Felt Vacuum ICVI",
        "paper": "Jeong, Choi & Yoon, J. Korean Ceram. Soc. 56(3) (2019) 291–297",
        "citation": "Jeong, Choi & Yoon, J. Korean Ceram. Soc. 56(3) (2019) 291–297",
        "doi": "10.4191/kcers.2019.56.3.09",
        "lab": "Korea Institute of Ceramic Engineering and Technology (KICET), Icheon, South Korea",
        "labLineage": "independent-lab",
        "furnace": "Vertical hot-wall tubular ICVI furnace (reconstructed isothermal zone D=120 mm, H=240 mm matching tau=1.3 s)",
        "specimens": ["P5 (5% CH4 / 95% H2)", "P100 (100% CH4)"],
        "material": "2.5D needle-punched PAN carbon felt disc, D=50 mm x 10 mm, rho0=0.45 g/cm3 (PAN rho_f=1.76 -> eps0=0.7443, nominal r_f=3.5 um)",
        "substrate": "2.5d-pan-carbon-felt",
        "precursor": "CH4 / H2",
        "precursorGas": "methane",
        "supportedPresets": list(_METHANE_SUPPORTED_PRESETS),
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
        "spatialReadingCount": 6,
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
        "citation": "Nam, Thu, Hong, Dung, Thanh & Huong, Chem. Eng. Trans. 78 (2020) 211–216",
        "doi": "10.3303/CET2078036",
        "lab": "Vietnam Academy of Science and Technology (VAST), Hanoi, Vietnam",
        "labLineage": "independent-lab",
        "furnace": "Nabertherm tubular furnace (L=1000 mm; modeled isothermal hot zone D=45 mm, H=200 mm consistent with Eq. 5 residence time)",
        "specimens": [c["id"] for c in _NAM2020_CASES],
        "material": "Pre-carbonized carbon cloth + nanographite + coal-tar pitch C/C cube 1x1x1 cm3 (equiv cylinder D=11.284 mm, H=10 mm), rho0=1.604-1.616 g/cm3, open porosity 14.64-15.39%, closed porosity 13.71-14.12%",
        "substrate": "pre-carbonized-cc-cloth-pitch",
        "precursor": "CH4 / H2 (1:2)",
        "precursorGas": "methane",
        "supportedPresets": list(_METHANE_SUPPORTED_PRESETS),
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
        "spatialReadingCount": 0,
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
        "citation": "Benzinger & Hüttinger, Carbon 36 (1998) 1033–1042 & Carbon 37 (1999) 181–193",
        "doi": "10.1016/S0008-6223(97)00238-8; 10.1016/S0008-6223(97)00239-X",
        "lab": "Universität Karlsruhe (TH), Germany (same PI lineage as CVI-7/1 Part V felt, separate Parts II & III on sintered Al2O3 ceramic)",
        "labLineage": "same-lab-karlsruhe-ceramic",
        "furnace": "Vertical thermobalance tubular reactor (D=22 mm, H=80 mm hot zone proxy, tau=1.0 s)",
        "specimens": [s["id"] for s in _BENZINGER_PART23_SPECS],
        "material": "Porous sintered alpha-Al2O3 cylinder (NON-FELT ceramic substrate), D=16 mm x H=20 mm, rho0=1.40 g/cm3, eps0=0.23, mean pore diameter d_p=30 um (r_f_eq=15 um)",
        "substrate": "sintered-al2o3-domain-boundary",
        "precursor": "CH4 / Ar",
        "precursorGas": "methane",
        "supportedPresets": list(_METHANE_SUPPORTED_PRESETS),
        "fixture": "Vertical microbalance-suspended cylinder in 22 mm tubular reactor (suspension wire omitted)",
        "gasBasis": "Constant tau=1.0 s at 1100 C (0.01554-0.31085 SLM); Part II: P_tot=20 kPa CH4/Ar (p_CH4=2.5, 5, 10, 20 kPa); Part III: pure CH4 at P_tot=5, 10, 30, 50, 100 kPa + Akhare P_tot=100 kPa check",
        "tpHistory": "Isothermal 1100 C (1373.15 K), isobaric per curve, 8–80 h continuous thermobalance curves (69 digitized points)",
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
        "spatialReadingCount": 0,
        "referenceSummary": {
            "totalCurves": len(_BENZINGER_PART23_SPECS),
            "totalTimePoints": sum(len(_BENZINGER_PART23_CURVES[s["curveKey"]]) for s in _BENZINGER_PART23_SPECS[:9]),
            "frozenAuditHighlights": {
                "experimentalAsymptoteDmOverM0": [0.145, 0.155],
                "feltSolverCeilingDmOverM0": 0.255,
                "honestGap": "All carbon-felt models overshoot (+86%..+101%) because sintered Al2O3 closes at eps_res~12.7% vs felt EPS_CLOSED=6.0% and felt Sv is ~3.4x higher than ceramic capillary 4*eps/d_p.",
            },
        },
    },
    "vignoles2012-lcts-propane": {
        "sourceId": "vignoles2012-lcts-propane",
        "title": "Vignoles et al. (2012) — CNRS/LCTS Bordeaux Pure Propane ICVI (5 Fibrous 2.5D + 2 Foam)",
        "paper": "Vignoles et al., Ceram. Eng. Sci. Proc. 33(8) (2012) 153–165; CNRS PYROMAN Carbon 2012 #133 OA companion",
        "citation": "Vignoles et al., Ceram. Eng. Sci. Proc. 33(8) (2012) 153–165",
        "doi": "10.1002/9781118217528.ch16",
        "lab": "CNRS / LCTS (UMR 5801), Université de Bordeaux, Pessac, France",
        "labLineage": "independent-lab",
        "furnace": "Vertical hot-wall tubular ICVI reactor: inner diameter D=34 mm, isothermal hot-zone length H=30 mm (+/-10 K)",
        "specimens": [r["id"] for r in _VIGNOLES2012_RUNS],
        "material": "5 fibrous 2.5D needle-punched carbon preforms (D=10x10 mm, eps0=0.82, rho0=0.3168 g/cm3, r_f=3.5 um) + 2 vitreous 60-ppi carbon foam stress tests (D=10x10 mm, eps0=0.98, rho0=0.030 g/cm3)",
        "substrate": "2.5d-carbon-preform-and-foam-domain-boundary",
        "precursor": "100% C3H8",
        "precursorGas": "propane",
        "supportedPresets": list(_PROPANE_SUPPORTED_PRESETS),
        "fixture": "Single D=10x10 mm cylinder coaxially suspended at center of 30 mm hot zone inside D=34 mm tube",
        "gasBasis": "100% pure propane (C3H8); residence time tau=0.065–3.0 s in 27.238 cm3 hot zone -> Q_STP in [0.00216, 0.1617] SLM",
        "tpHistory": "Isothermal, isobaric: P-series 1050 C (1323 K), P in {0.5, 2.0, 5.0} kPa, 14.5–28.5 h; F-series 950 C (1223 K), 5.0 kPa, 11.9–19.0 h",
        "measurementMethod": "Table 1 flat-substrate gravimetric CVD rate [ug/(cm2*min)]; Table 2 PLOM/SEM Border & Center PyC thickness [um] (10 fibrous + 2 foam direct tabular readings)",
        "uncertainty": "Temperature +/-10 K; Table 2 optical PyC thicknesses rounded to nearest 1 um (+/-0.5 to +/-1.0 um)",
        "digitizedFlag": False,
        "missingItems": [
            "Upstream preheat length beyond the 30 mm +/-10 K zone (audited via H=60 mm sensitivity)",
            "Exact fiber radius & bimodal tow/inter-tow pore split (r_f=3.5 vs 4.5 um sensitivity)",
            "Exact 60 ppi foam strut diameter and final bulk preform density",
        ],
        "duplicateCheck": "Confirmed absent from CVI-7/1, Li 2008 transfer, CONTEXTUAL_PAPER_DATA, and M4 blind datasets; 100% independent French lab",
        "split": "blind",
        "caseCount": len(_VIGNOLES2012_RUNS),
        "spatialReadingCount": 10,
        "referenceSummary": {
            "fibrousPreformCases": 5,
            "foamStressTestCases": 2,
            "fibrousSpatialReadings": 10,
            "frozenAuditHighlights": {
                "legacyFibrousBorderMapeCylPct": 65.94,
                "legacyFibrousCenterMapeCylPct": 38.22,
                "rikvoldFibrousBorderMapeCylPct": 62.80,
                "foamUnderpredictionPct": -88.5,
                "honestGap": "Built-in frozen propane kinetics retains legacy H-stoichiometry (C3H8 -> 1.5 C2H4 + 2.5 H2) and omits C2H2 (c5_s=0), causing ~88% foam thickness underprediction at 950 C and near-zero Border-Center gradients; single-scale felt closure also caps delta_cyl <= 4.5 um vs 12-13 um bimodal inter-tow coatings.",
            },
        },
    },
    "park1994-krict-propane": {
        "sourceId": "park1994-krict-propane",
        "title": "Park et al. (1994) — KRICT/KAIST C3H8/N2 L8 Orthogonal Matrix & 64 Spatial Density Slices",
        "paper": "Park et al., Korean J. Mater. Res. 4(3) (1994) 259–267 (KoreaScience JAKO199411920332295)",
        "citation": "Park et al., Korean J. Mater. Res. 4(3) (1994) 259–267",
        "doi": "KoreaScience:JAKO199411920332295",
        "persistentId": "KoreaScience:JAKO199411920332295",
        "lab": "Korea Research Institute of Chemical Technology (KRICT), KAIST, ADD & Daewoo Heavy Industries, South Korea",
        "labLineage": "independent-lab",
        "furnace": "Vertical cylindrical hot-wall graphite furnace: ID=150 mm, hot-zone height H=200 mm, upward bottom-to-top gas flow",
        "specimens": [r["id"] for r in _PARK1994_RUNS],
        "material": "8-harness satin PAN cloth / phenolic 1st-carbonized C/C block 50x40x15 mm (area-equiv cylinder D_eq=50.46 mm x 15 mm), rho0=1.34 g/cm3, open porosity 27.4% (rho_skel=1.8457 g/cm3)",
        "substrate": "1st-carbonized-pan-cloth-phenolic-block",
        "precursor": "C3H8 / N2 (5% & 100%)",
        "precursorGas": "propane",
        "supportedPresets": list(_PROPANE_SUPPORTED_PRESETS),
        "fixture": "Horizontal 50x40x15 mm block centered in D=150x200 mm hot zone; bottom surface faces upward gas inlet (thicker bottom crust in Table 4)",
        "gasBasis": "C3H8 + N2 at 5% or 100% C3H8; total MFC flow 10 or 100 SCCM (0.010 or 0.100 SLM STP); P_tot = 5 Torr (0.6666 kPa) or 50 Torr (6.6661 kPa)",
        "tpHistory": "Isothermal, isobaric: 900 C (No.1–4) or 1100 C (No.5–8), fixed 100 h across all 8 L8 runs",
        "measurementMethod": "Table 3 (direct tabular): ASTM C20-87 bulk density & open porosity; Table 4: Bottom/Top crust thickness; Fig. 2 (crosshair-verified digitized): 8x8=64 through-thickness 2 mm slice densities",
        "uncertainty": "Table 3 +/-0.01 g/cm3, +/-0.1% porosity; Fig. 2 digitization +/-0.004 g/cm3 (wafer slicing opens closed voids +0.04..0.06 g/cm3, so bulk rho and surface-core contrast dSC are scored separately)",
        "digitizedFlag": True,
        "digitizedFlagTables": False,
        "digitizedFlagProfiles": True,
        "missingItems": [
            "Pre-DOI 1994 publication (persistent KoreaScience ID verified)",
            "Exact pore-size distribution / specific surface area Sv of 1st-carbonized phenolic-cloth laminate (r_f=3.5 vs 7.0 um audited)",
            "Exact specimen holder geometry (2D equivalent cylinder vs 3D heated rectangular box cross-checked)",
        ],
        "duplicateCheck": "Confirmed absent from CVI-7/1, Li 2008 transfer, CONTEXTUAL_PAPER_DATA, and Jeong 2019 (distinct institution, 25 years earlier)",
        "split": "blind",
        "caseCount": len(_PARK1994_RUNS),
        "spatialReadingCount": 64,
        "referenceSummary": {
            "bulkTabularReadings": 16,
            "spatialSliceReadings": 64,
            "frozenAuditHighlights": {
                "legacyAll8RhoRmseGcm3": 0.1800,
                "tsBosanquetAll8RhoRmseGcm3": 0.1373,
                "rikvoldAll8RhoMaeGcm3": 0.1117,
                "tsBosanquetSpearmanRankR": 0.5422,
                "no6LegacyFrozenCarbonImbalancePct": 4.4626,
                "no6ReconcileOutletCarbonImbalancePct": 2.92e-10,
                "honestGap": "All frozen propane models overpredict phenolic-cloth laminate bulk density (clean-fiber Sv exceeds laminate Sv) and invert No.1 vs No.5 rank; at 10 SCCM (No.6), legacy-frozen shows 4.46-6.33% carbon leakage (reconcile-outlet reduces it to 2.92e-10%).",
            },
        },
    },
    "sohda1997-tanso-methane": {
        "sourceId": "sohda1997-tanso-methane",
        "title": "Sohda & Diefendorf (1997) — Nippon Oil/Clemson Pure CH4 Axial Profiles, Rayon Felt & Exhaust MS",
        "paper": "Sohda & Diefendorf, TANSO 1997, No. 179, pp. 153–158 (J-STAGE Gold OA)",
        "citation": "Sohda & Diefendorf, TANSO 1997, No. 179, pp. 153–158",
        "doi": "10.7209/tanso.1997.153",
        "lab": "Central Technical Research Laboratory, Nippon Oil Co., Ltd. (Yokohama, Japan) & Clemson University (SC, USA)",
        "labLineage": "independent-lab",
        "furnace": "Vertical hot-wall graphite tube ID=74 mm with concentric D=56x220 mm graphite block leaving exact 9 mm annular gap (bottom-to-top flow; computed tau=0.410 s matches printed 0.42 s)",
        "specimens": [
            "3A: 6 axial wall deposition profiles (45 spatial pts, 1100–1400 C, 2–50 Torr)",
            "3B: 3 rayon carbon-felt runs (1100 C x 100 h, 1300 C x 18 h, 1400 C x 15 h OOW)",
            "3C: 4 exhaust MS speciation pts (1300 C, 20 Torr, tau=0.12–0.43 s)",
        ],
        "material": "3A: dense graphite coupons along 9 mm annulus; 3B: rayon-based carbon felt (rho0=0.080 g/cm3, rho_f=1.50 g/cm3 -> eps0=0.9467, nominal r_f=5.0 um)",
        "substrate": "rayon-carbon-felt-and-graphite-annulus",
        "precursor": "100% CH4",
        "precursorGas": "methane",
        "supportedPresets": list(_METHANE_SUPPORTED_PRESETS),
        "fixture": "Concentric solid graphite block D=56x220 mm inside ID=74 mm tube; 3B felt seated in mid-height 10 mm annular pocket preserving 9 mm flow gap",
        "gasBasis": "100% pure CH4, upward bottom-to-top flow 270 sccm (0.270 SLM STP) for 3A/3B; 0.258–0.924 SLM for 3C residence-time sweep",
        "tpHistory": "1100 / 1300 / 1400 C (1400 C explicitly tagged outOfWindow > 1300 C nominal ceiling), P in {2, 10, 20, 50} Torr (0.267–6.666 kPa)",
        "measurementMethod": "Figs. 4 & 10: optical axial PyC deposition rate [um/h] (45 pts); Fig. 7: rayon felt bulk density [g/cm3]; Fig. 6: quadrupole MS exhaust mole fractions (CH4, C2H2, C6H6)",
        "uncertainty": "400 DPI crosshair-verified digitization: +/-0.05 um/h (Figs. 4/10), +/-0.015 g/cm3 (Fig. 7), +/-10% rel. (log-scale Fig. 6)",
        "digitizedFlag": True,
        "missingItems": [
            "Exact machined pocket geometry for Fig. 7 rayon felt (10 mm annular pocket vs 20 mm free cylinder audited)",
            "Exact rayon fiber radius & skeletal density (r_f=5.0 vs 3.5 um audited)",
            "Upstream preheater length below y=0 mm (Fig. 2 shows 1245 C already at y=10 mm)",
            "1400 C sits 100 C above Config.temperature nominal ceiling (1300 C) and is tagged outOfWindow=True",
        ],
        "duplicateCheck": "Confirmed absent from CVI-7/1, Li 2008 transfer, CONTEXTUAL_PAPER_DATA, and all M4/M5 datasets; 100% independent Japan/USA lab",
        "split": "blind",
        "caseCount": len(_SOHDA1997_AXIAL_PROFILES) + len(_SOHDA1997_FELT_CASES),
        "spatialReadingCount": sum(len(v["pts"]) for v in _SOHDA1997_AXIAL_PROFILES.values()),
        "referenceSummary": {
            "axialProfileCases": len(_SOHDA1997_AXIAL_PROFILES),
            "axialSpatialReadings": sum(len(v["pts"]) for v in _SOHDA1997_AXIAL_PROFILES.values()),
            "feltCases": len(_SOHDA1997_FELT_CASES),
            "speciationPoints": len(_SOHDA1997_SPECIATION_PTS),
            "frozenAuditHighlights": {
                "felt1300CLegacyGcm3": 0.4742,
                "felt1300CM3PathwayGcm3": 0.9889,
                "felt1300CGtGcm3": 1.245,
                "axialAll45M3PathwayRmseUmH": 3.860,
                "honestGap": "GRI/Norinaga tables clamp at 1250 C and 6 kPa, non-porous graphite walls lack surface radical initiation (2-7% vs 50-90% MS CH4 conversion), and M3 lacks a homogeneous PAH-to-soot turnover sink above 1300 C (overshooting 1400 C OOW felt).",
            },
        },
    },
    "burgio2014-enea-pilot-methane": {
        "sourceId": "burgio2014-enea-pilot-methane",
        "title": "Burgio et al. (2014) — ENEA Italy Pilot Large-Tube (ID=300 mm) CH4/H2 ICVI",
        "paper": "Burgio, Pilloni, Scafe, Brentari, Mingazzini & Donato, Frattura ed Integrita Strutturale 30 (2014) 68-74 (Diamond OA)",
        "citation": "Burgio et al., Frattura ed Integrita Strutturale 30 (2014) 68-74",
        "doi": "10.3221/IGF-ESIS.30.10",
        "lab": "ENEA Faenza Technical Unit & University of Bologna, Italy",
        "labLineage": "independent-lab",
        "furnace": "Vertical cylindrical graphite hot-wall resistance furnace: pilot-scale ID=300 mm (>=200 mm), H=700 mm, top-down multi-hole distributor (route='top')",
        "specimens": [f"{r['id']} ({r['T_C']:.0f} C, {r['hours']:.0f} h)" for r in _BURGIO2014_RUNS],
        "material": "PAN carbon fiber preform (skeletal density 1.80 g/cm3, p. 72); representative D=50x15 mm coupon, eps0=0.80 (rho0=0.36 g/cm3, r_f=3.5 um) — exact coupon dims & eps0 referenced to Burgio et al. ECCM15 (2012, Ref [10])",
        "substrate": "pan-carbon-fiber-preform-pilot-large-tube",
        "precursor": "CH4 / H2 (25% / 75%)",
        "precursorGas": "methane",
        "supportedPresets": list(_METHANE_SUPPORTED_PRESETS),
        "fixture": "Preforms placed at 4 axial positions (250, 375, 500, 625 mm from top inlet) in vertical ID=300x700 mm pilot tube; representative coupon modeled at y=0 (350 mm from top inlet)",
        "gasBasis": "800 sccm CH4 + 2400 sccm H2 = 3.20 SLM STP (25% CH4 / 75% H2), P_tot=18 mbar (1.80 kPa); computed v=0.214-0.245 m/s & tau=2.86-3.28 s match printed Table 1",
        "tpHistory": "Isothermal, isobaric at 1.80 kPa: CVI1 1100 C x 100 h, CVI2 1200 C x 50 h, CVI3 1300 C x 50 h",
        "measurementMethod": "Table 3 (direct tabular): optical microscopy PyC radial growth rate [um/h] on inner vs outer fibers (6 spatial readings); PLOM Ae=4-8 deg (Dark Laminar)",
        "uncertainty": "Direct tabular rates printed to 0.01 um/h; coupon geometry sensitivity (t=10-20 mm, eps0=0.70-0.80) shifts predicted rates by <15%. Caveat: Fig. 6 reports He-pycnometer skeletal density (1.80->1.52-1.70 g/cm3), NOT bulk density.",
        "digitizedFlag": False,
        "caveatTags": ["preform_dims_from_ref10", "fig6_he_skeletal_density_not_bulk"],
        "missingItems": [
            "preform_dims_from_ref10: exact preform coupon dimensions and initial bulk porosity eps0 are referenced to Burgio et al. ECCM15 (2012, Ref [10], unavailable via non-RG OA); audited across t=10-20 mm and eps0=0.70-0.80 (<15% rate shift)",
            "fig6_he_skeletal_density_not_bulk: Figure 6 reports He-pycnometer skeletal density (1.80->1.52-1.70 g/cm3 due to porous DL-PyC), NOT bulk preform density; evaluator uses Table 3 optical PyC rates [um/h] exclusively",
        ],
        "duplicateCheck": "Confirmed absent from CVI-7/1, Li 2008 transfer, CONTEXTUAL_PAPER_DATA, and all prior M4/M5 blind datasets; 6th independent international lab (Italy)",
        "split": "blind",
        "caseCount": len(_BURGIO2014_RUNS),
        "spatialReadingCount": 2 * len(_BURGIO2014_RUNS),
        "referenceSummary": {
            "pilotScaleTubeIdMm": 300.0,
            "tubeHeightMm": 700.0,
            "table3Runs": _BURGIO2014_RUNS,
            "frozenAuditHighlights": {
                "cvi3ExpInnerOuterUmH": [0.02, 0.70],
                "cvi3M3PathwayInnerOuterUmH": [0.1042, 0.1334],
                "cvi3M7PahWallInnerOuterUmH": [0.0457, 0.0481],
                "honestGap": "All frozen methane models underpredict 1100-1300 C outer rates by 5-30x and miss the 35x outer/inner choking ratio at 1300 C due to strong 75% H2 inhibition at 1.8 kPa.",
            },
        },
    },
    "sohda1998-tanso-part2-gap-flow": {
        "sourceId": "sohda1998-tanso-part2-gap-flow",
        "title": "Sohda & Diefendorf (1998) — TANSO Part II Wall-Block Gap Scaling (9 mm vs 15 mm @ 1300 C)",
        "paper": "Sohda & Diefendorf, TANSO 1998, No. 182, pp. 109-114 (J-STAGE Gold OA)",
        "citation": "Sohda & Diefendorf, TANSO 1998, No. 182, pp. 109-114",
        "doi": "10.7209/tanso.1998.109",
        "lab": "Central Technical Research Laboratory, Nippon Oil Co., Ltd. (Yokohama, Japan) & Clemson University (SC, USA) (same-lab extension of sohda1997-tanso-methane)",
        "labLineage": "same-lab-extension",
        "furnace": "Vertical hot-wall graphite tube (ID=74 mm for 9 mm gap; ID=86 mm for 15 mm gap; H=240 mm) with concentric D=56x220 mm graphite block, matched gas residence time",
        "specimens": [c["id"] for c in _SOHDA1998_GAP_CASES],
        "material": "Dense graphite wall deposition coupons at mid-height of concentric D=56x220 mm graphite block across 9 mm vs 15 mm annular wall-block gaps",
        "substrate": "graphite-annulus-gap-scaling",
        "precursor": "100% CH4",
        "precursorGas": "methane",
        "supportedPresets": list(_METHANE_SUPPORTED_PRESETS),
        "fixture": "Concentric solid graphite block D=56x220 mm inside ID=74 mm (9 mm gap) or ID=86 mm (15 mm gap) hot-wall tube; upward bottom-to-top flow",
        "gasBasis": "100% pure CH4 at matched residence time: 270 sccm (0.270 SLM STP) in 9 mm gap vs 450 sccm (0.450 SLM STP) in 15 mm gap; P_tot in {2, 10, 20, 50} Torr (0.267-6.666 kPa)",
        "tpHistory": "Isothermal 1300 C (1573.15 K), isobaric per Fig. 8 point; companion Figs. 1 & 3 report 90-700 sccm flow sweep and carbon balance at 1300 C, 20 Torr",
        "measurementMethod": "Fig. 8 (400-DPI frame-calibrated crosshair-verified digitization): mid-height graphite wall PyC deposition rate [um/h] across 9 mm vs 15 mm gaps (7 spatial wall readings)",
        "uncertainty": "400-DPI crosshair digitization accuracy <= +/-0.05 um/h; 15 mm gap doubles the 10 Torr peak (7.25 vs 3.70 um/h) and shifts soot turnover earlier to 20 Torr (2.78 vs 5.36 um/h)",
        "digitizedFlag": True,
        "missingItems": [
            "Same reactor lineage as sohda1997-tanso-methane (explicitly tagged same-lab-extension; adds 0 to independent-lab count)",
            "Companion Figs. 1/3/4 (90-700 sccm capillary sweep, tar/deposit balance, C2H2/C6H6 source comparison) archived in metadata while Fig. 8 7-point gap sweep runs live",
        ],
        "duplicateCheck": "Distinct Part II gap-scaling experiments from sohda1997-tanso-methane (adds 15 mm gap @ 450 sccm V/S sweep); tagged same-lab-extension so independent-lab count is never inflated",
        "split": "blind",
        "caseCount": len(_SOHDA1998_GAP_CASES),
        "spatialReadingCount": len(_SOHDA1998_GAP_CASES),
        "referenceSummary": {
            "gap9mmPoints": [c for c in _SOHDA1998_GAP_CASES if c["gapMm"] == 9.0],
            "gap15mmPoints": [c for c in _SOHDA1998_GAP_CASES if c["gapMm"] == 15.0],
            "exp10TorrRatio15Over9": round(7.25 / 3.70, 2),
            "frozenAuditHighlights": {
                "m7PahWall9mm20TorrUmH": 3.122,
                "m7PahWall15mm20TorrUmH": 3.434,
                "m7PahWallSootAt20TorrPct": [43.06, 42.68],
                "honestGap": "Frozen M7-B predicts nearly identical rate and ~43% soot loss for 9 mm vs 15 mm gaps at matched residence time, missing the experimental V/S scaling that doubles the 10 Torr peak and shifts soot turnover down to 10-20 Torr.",
            },
        },
    },
}

INDEPENDENT_GT_GAP_LEDGER: dict[str, Any] = {
    "cumulativeCases": 55,
    "independentLabCases": 38,
    "fibrousIndependentCases": 36,
    "cumulativeSpatialReadings": 138,
    "fibrousSpatialReadings": 86,
    "propaneCases": 15,
    "targets": [
        {
            "id": "blind_cases",
            "required": 30,
            "achieved": 55,
            "status": "met",
            "detail": "55 reproducible blind cases (38 strictly independent-lab across 6 labs; 36 fibrous excluding Al2O3/foam stress tests; +7 Sohda 1998 same-lab gap-scaling cases).",
        },
        {
            "id": "spatial_readings",
            "required": 100,
            "achieved": 138,
            "status": "met",
            "detail": "138 spatial readings (86 inside fibrous preforms + 52 Sohda 1997/1998 annular-wall readings).",
        },
        {
            "id": "propane_cases",
            "required": 10,
            "achieved": 15,
            "status": "met",
            "detail": "Closed 0 -> 15 quantitative propane (C3H8) blind cases across 2 independent labs (CNRS/LCTS France + KRICT/KAIST Korea).",
        },
        {
            "id": "multilayer_furnace",
            "required": 3,
            "achieved": 0,
            "status": "open",
            "detail": "Open gap: no open-access peer-reviewed primary experimental multi-layer rack dataset provides full furnace geometry and per-layer measured densities.",
        },
        {
            "id": "large_tube_experimental",
            "required": 3,
            "achieved": 3,
            "status": "pilot-met",
            "detail": "Pilot-scale met (3/3 via ENEA Italy burgio2014-enea-pilot-methane, ID=300 mm, H=700 mm, 6 tabular inner/outer PyC rates, digitizedFlag=false); explicit caveat: preform coupon dims/eps0 are referenced to ECCM15 2012 Ref [10] and Fig. 6 reports He skeletal density (not bulk density).",
        },
        {
            "id": "industrial_blind",
            "required": 10,
            "achieved": 0,
            "status": "open",
            "detail": "Open gap: public blind datasets cover lab-to-pilot scales (D=22-300 mm) without multi-batch industrial bulk-density holdouts; closing this requires partner industrial campaigns via /api/calibrate/multi holdout split.",
        },
    ],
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
    {
        "paper": "Ramanuj et al., J. Am. Ceram. Soc. (2021, 2022, 2024)",
        "doi": "10.1111/jace.18207; 10.1111/jace.18407; 10.1111/jace.19986",
        "reason": "MTS/SiC CVI or pore-resolved/numerical simulation without reproducible hydrocarbon felt PyC CVI experimental table.",
    },
    {
        "paper": "Chen & Xiong, Carbon Letters 8(1) (2007) 25–29",
        "doi": "pre-DOI",
        "reason": "Propene PG-CVI brake disc omitting flow rate, pressure-drop boundary, and initial porosity.",
    },
    {
        "paper": "Kim et al., Composites Research 32(1) (2019) 56–64",
        "doi": "10.7234/composres.2019.32.1.056",
        "reason": "COMSOL multi-step CH4 CVI numerical simulation with zero new experimental furnace runs.",
    },
    {
        "paper": "Closed-access Carbon/JMR classics (Becker 1998, Féron 1999, Lavenac 2001, Zhang 2002, Coindreau 2005, Kim 2021)",
        "doi": "10.1016/S0008-6223(97)00175-9; 10.1016/j.carbon.2020.10.036",
        "reason": "Verified paywalled (Unpaywall is_oa=False); strictly excluded per zero-fabrication & sanctioned-access policy.",
    },
    {
        "paper": "CNRS HAL preprints (hal.science, Vignoles / Coindreau / Descamps)",
        "doi": "hal-00353831; hal-00465196; hal-00501325",
        "reason": "Anti-bot Anubis PoW challenge on hal.science not bypassed; LCTS propane GT sourced cleanly from un-gated pyroman.cnrs.fr.",
    },
    {
        "paper": "M8-B OA audit exclusions (M8-EX-01..M8-EX-13: Yu & Zhang 2010 JIM, Li 2015 JIM, Liu 2017 SciRep, Inagaki TANSO 1976/1988/2008, Akron 2011 thesis, Vaidyaraman 1995 FCVI, Burgio 2012 ECCM15 SSL-unavailable, closed Carbon/JMR propane & cloth laminate classics)",
        "doi": "10.3724/SP.J.1077.2010.00315; 10.1038/s41598-017-13569-9; 10.1557/JMR.1995.1469; 10.1016/S0008-6223(98)00193-6",
        "reason": "Inspected via sanctioned OA APIs only; excluded for post-CVI/non-fibrous/FCVI/simulation-only scope, host SSL failure, or verified paywall/403 without bypass.",
    },
]


class BlindValidationRequest(BaseModel):
    datasetIds: Optional[list[str]] = Field(default=None, max_length=24)
    modelPresets: Optional[list[str]] = Field(default=None, max_length=32)
    grid: BlindGridResolution = "standard"
    locale: Optional[Literal["en", "zh-CN"]] = None

    @model_validator(mode="before")
    @classmethod
    def accept_grid_resolution_alias(cls, data: Any) -> Any:
        if isinstance(data, dict) and "grid" not in data and "gridResolution" in data:
            updated = dict(data)
            updated["grid"] = updated["gridResolution"]
            return updated
        return data


def _check_blind_cancel(cancel_event: Optional[threading.Event]) -> None:
    if cancel_event is not None and cancel_event.is_set():
        raise SimulationCancelledError("独立盲测验证已中止")


def _slm_for_residence_time(vol_free_m3: float, tau_s: float, p_pa: float, t_k: float) -> float:
    q_hot_m3_s = vol_free_m3 / tau_s
    q_std_m3_s = q_hot_m3_s * (T_STD_K / t_k) * (p_pa / P_STD_PA)
    return q_std_m3_s / SLM_TO_STD_M3_S


def _extract_stage_slice_field(
    result: dict[str, Any], field_key: str, stage_idx: int = -1
) -> Optional[np.ndarray]:
    sec = result.get("slice2d") or {}
    stages = sec.get("stages") or []
    if not stages:
        return None
    stage = stages[stage_idx]
    encoded = stage.get(field_key)
    if not encoded:
        return None
    nx, ny = int(sec["nx"]), int(sec["ny"])
    return np.frombuffer(base64.b64decode(encoded), dtype=np.float32).reshape(ny, nx)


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


def _rho_to_cyl_thickness_um(
    rho: float, rho0: float, eps0: float, rf_um: float, rho_pyc_gcm3: float = 2.10
) -> float:
    """Cylindrical fiber coating thickness delta [um] for non-overlapping radial growth."""
    phi0 = max(1.0 - eps0, 1.0e-6)
    dv = max(rho - rho0, 0.0) / rho_pyc_gcm3
    return rf_um * (math.sqrt(1.0 + dv / phi0) - 1.0)


def _rho_to_sv_thickness_um(
    rho: float, rho0: float, eps0: float, rf_um: float, micro_model: str, orientation: str
) -> float:
    """Specific-surface-area integrated coating thickness delta = delta_V / S_v_avg [um]."""
    drho_kg = max(rho - rho0, 0.0) * 1000.0
    eps_floor = effective_closure_porosity(micro_model, orientation, eps0=eps0)
    eps_end = max(eps_floor, eps0 - drho_kg / RHO_PYC)
    _, sv0 = felt_surface_area(
        np.array([eps0]), eps0, fiber_radius_m=rf_um * 1.0e-6, model=micro_model, fiber_orientation=orientation
    )
    _, sv1 = felt_surface_area(
        np.array([eps_end]), eps0, fiber_radius_m=rf_um * 1.0e-6, model=micro_model, fiber_orientation=orientation
    )
    sv_avg = 0.5 * (float(sv0[0]) + float(sv1[0]))
    return (drho_kg / (RHO_PYC * max(sv_avg, 1.0))) * 1.0e6


def _spearman_rank_corr(x: np.ndarray, y: np.ndarray) -> float | None:
    """Pure-NumPy tie-aware Spearman rank correlation."""
    n = x.size
    if n < 2:
        return None

    def _avg_ranks(arr: np.ndarray) -> np.ndarray:
        order = np.argsort(arr, kind="mergesort")
        ranks = np.empty(n, dtype=np.float64)
        sorted_arr = arr[order]
        i = 0
        while i < n:
            j = i + 1
            while j < n and sorted_arr[j] == sorted_arr[i]:
                j += 1
            avg_rank = 0.5 * (i + j - 1) + 1.0
            ranks[order[i:j]] = avg_rank
            i = j
        return ranks

    rx = _avg_ranks(x)
    ry = _avg_ranks(y)
    dx = rx - float(np.mean(rx))
    dy = ry - float(np.mean(ry))
    denom = math.sqrt(float(np.sum(dx * dx)) * float(np.sum(dy * dy)))
    if denom <= 1.0e-18:
        return None
    val = float(np.sum(dx * dy)) / denom
    return round(val, 4) if math.isfinite(val) else None


def _max_finite(values: list[float | None]) -> float | None:
    finite = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    return round(max(finite), 6) if finite else None


def _make_skipped_preset_row(preset: dict[str, Any], dataset_gas: str) -> dict[str, Any]:
    wall_mode = preset.get("wallReactionMode", "off")
    overcoat_mode = preset.get("overcoatModel", "off")
    pid = str(preset["id"])
    km = str(preset["kineticsModel"])
    if dataset_gas == "methane" and "methane" not in preset.get("supportedGases", []):
        skip_code = "PRESET_PROPANE_ONLY"
        if pid.startswith("m10-"):
            prefix = "M10 propane overcoat crust preset"
        elif km == "m9-propane-2tier-pah":
            prefix = "M9 propane 2-tier PAH preset"
        elif km == "m8-propane-pah":
            prefix = "M8 propane heavy-PAH preset"
        elif pid.startswith("m7-"):
            prefix = "M7 dual-scale propane preset"
        else:
            prefix = "M6 propane kinetics preset"
        skip_reason = (
            f"{prefix} '{pid}' ({km}) supports propane (C3H8) only; "
            f"skipped automatically on {dataset_gas} dataset."
        )
    else:
        skip_code = "PRESET_METHANE_ONLY"
        if pid.startswith("m10-"):
            prefix = "M10 methane overcoat crust preset"
        elif km == "m9-methane-creck-pah":
            prefix = "M9 methane 2-tier PAH CRECK preset"
        elif pid.startswith("m8-laminate-"):
            prefix = "M8 laminate-crack methane preset"
        elif km == "m7-high-t-pah-soot":
            prefix = "M7 heavy-PAH soot preset"
        elif pid.startswith("m7-"):
            prefix = "M7 dual-scale methane preset"
        elif km.startswith("m6-"):
            prefix = "M6 methane kinetics preset"
        else:
            prefix = "M3 kinetics preset"
        skip_reason = (
            f"{prefix} '{pid}' ({km}) supports methane (CH4) only; "
            f"skipped automatically on {dataset_gas} dataset."
        )
    row: dict[str, Any] = {
        "modelPreset": preset["id"],
        "microstructureModel": preset["microstructureModel"],
        "kineticsModel": preset["kineticsModel"],
        "wallReactionMode": wall_mode,
        "skipped": True,
        "skipCode": skip_code,
        "skipReason": skip_reason,
        "failedSteps": 0,
        "elapsedSec": 0.0,
        "cases": [],
        "displaySummary": None,
        "displayCases": [],
    }
    if overcoat_mode != "off":
        row["overcoatModel"] = overcoat_mode
    return row


def _eval_jeong2019(
    presets: list[dict[str, Any]],
    grid: BlindGridResolution,
    cancel_event: Optional[threading.Event] = None,
) -> dict[str, Any]:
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
        _check_blind_cancel(cancel_event)
        if "methane" not in preset.get("supportedGases", []):
            rows.append(_make_skipped_preset_row(preset, "methane"))
            continue
        wall_mode = preset.get("wallReactionMode", "off")
        overcoat_mode = preset.get("overcoatModel", "off")
        pair: dict[str, Any] = {}
        display_cases: list[dict[str, Any]] = []
        for case_id, ch4_pct, carrier in (("P5", 5.0, "hydrogen"), ("P100", 100.0, "nitrogen")):
            _check_blind_cancel(cancel_event)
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
                wallReactionMode=wall_mode,
                overcoatModel=overcoat_mode,
                **_M1_FROZEN_KWARGS,
            )
            mesh = build_axisymmetric_grid(cfg, objs, bare_dimensions=dims)
            res = run_simulation(cfg, objs, cancel_event=cancel_event, isothermal_grid=mesh)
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
            rel_err = round((mean_growth_nm_h - target_mean) / target_mean * 100.0, 2)
            failed_steps = int((na.get("speciesConvergence") or {}).get("failedSteps", 0))
            c_imb = na.get("carbonImbalancePct")
            pair[case_id] = {
                "caseId": case_id,
                "meanGrowthNmH": round(mean_growth_nm_h, 2),
                "inletSideNmH": _band_growth(b_bot),
                "centerNmH": _band_growth(b_mid),
                "outletSideNmH": _band_growth(b_top),
                "targetMeanNmH": target_mean,
                "relErrorPct": rel_err,
                "finalMeanDensityGcm3": round(mean_rho, 5),
                "failedSteps": failed_steps,
                "carbonImbalancePct": c_imb,
                "elapsedSec": round(elapsed, 3),
            }
            if overcoat_mode == "external-crust":
                oc = res["diagnostics"].get("overcoat") or {}
                pair[case_id]["overcoatMeanUm"] = round(float(oc.get("meanThicknessUm") or 0.0), 4)
            cond_str = "1200 °C, 1.33 kPa, 5% CH4/95% H2" if case_id == "P5" else "1200 °C, 1.33 kPa, 100% CH4"
            display_cases.append({
                "caseId": case_id,
                "condition": cond_str,
                "metricLabel": "Mean PyC growth rate",
                "observed": f"{target_mean:.1f} nm/h",
                "predicted": f"{mean_growth_nm_h:.2f} nm/h",
                "error": f"{rel_err:+.1f}%",
                "failedSteps": failed_steps,
                "carbonImbalancePct": c_imb,
                "elapsedSec": round(elapsed, 3),
                "outOfWindow": False,
            })
        ratio = pair["P100"]["meanGrowthNmH"] / max(pair["P5"]["meanGrowthNmH"], 1.0e-6)
        total_failed = pair["P5"]["failedSteps"] + pair["P100"]["failedSteps"]
        total_elapsed = round(pair["P5"]["elapsedSec"] + pair["P100"]["elapsedSec"], 3)
        max_c = _max_finite([pair["P5"]["carbonImbalancePct"], pair["P100"]["carbonImbalancePct"]])
        jeong_row: dict[str, Any] = {
            "modelPreset": preset["id"],
            "microstructureModel": preset["microstructureModel"],
            "kineticsModel": preset["kineticsModel"],
            "wallReactionMode": wall_mode,
            "skipped": False,
            "failedSteps": total_failed,
            "elapsedSec": total_elapsed,
            "P5": pair["P5"],
            "P100": pair["P100"],
            "predictedRatioP100OverP5": round(ratio, 2),
            "targetRatioP100OverP5": round(float(_JEONG2019_GT["ratioP100OverP5"]), 2),
            "cases": [pair["P5"], pair["P100"]],
            "displaySummary": {
                "primaryMetrics": [
                    {"key": "p5NmH", "label": "P5 Mean Rate (Exp 18.0)", "value": pair["P5"]["meanGrowthNmH"], "unit": "nm/h"},
                    {"key": "p100NmH", "label": "P100 Mean Rate (Exp 179.7)", "value": pair["P100"]["meanGrowthNmH"], "unit": "nm/h"},
                    {"key": "ratioP100P5", "label": "P100/P5 Ratio (Exp 10.0x)", "value": round(ratio, 2), "unit": "x"},
                ],
                "failedSteps": total_failed,
                "maxCarbonImbalancePct": max_c,
                "elapsedSec": total_elapsed,
            },
            "displayCases": display_cases,
        }
        if overcoat_mode != "off":
            jeong_row["overcoatModel"] = overcoat_mode
        rows.append(jeong_row)
    return {
        "sourceId": "jeong2019-kicet",
        "split": "blind",
        "metadata": BLIND_DATASETS["jeong2019-kicet"],
        "groundTruth": _JEONG2019_GT,
        "results": rows,
        "presets": rows,
    }


def _eval_nam2020(
    presets: list[dict[str, Any]],
    grid: BlindGridResolution,
    cancel_event: Optional[threading.Event] = None,
) -> dict[str, Any]:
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
        _check_blind_cancel(cancel_event)
        if "methane" not in preset.get("supportedGases", []):
            model_summaries.append(_make_skipped_preset_row(preset, "methane"))
            continue
        wall_mode = preset.get("wallReactionMode", "off")
        overcoat_mode = preset.get("overcoatModel", "off")
        case_rows: list[dict[str, Any]] = []
        display_cases: list[dict[str, Any]] = []
        rho_errs: list[float] = []
        drho_abs_rel: list[float] = []
        open_rho_errs: list[float] = []
        open_drho_abs_rel: list[float] = []
        c_imbs: list[float | None] = []
        for c in _NAM2020_CASES:
            _check_blind_cancel(cancel_event)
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
                wallReactionMode=wall_mode,
                overcoatModel=overcoat_mode,
                **_M1_FROZEN_KWARGS,
            )
            cfg = base_cfg.model_copy(update={"initialDensity": c["rho0"], "fiberDensity": rho_skel})
            mesh = build_axisymmetric_grid(cfg, objs, bare_dimensions=dims)
            res = run_simulation(cfg, objs, cancel_event=cancel_event, isothermal_grid=mesh)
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
            failed_steps = int((na.get("speciesConvergence") or {}).get("failedSteps", 0))
            c_imb = na.get("carbonImbalancePct")
            c_imbs.append(c_imb)
            nam_case_row: dict[str, Any] = {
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
                "failedSteps": failed_steps,
                "carbonImbalancePct": c_imb,
                "elapsedSec": round(elapsed, 3),
            }
            if overcoat_mode == "external-crust":
                oc = res["diagnostics"].get("overcoat") or {}
                nam_case_row["overcoatMeanUm"] = round(float(oc.get("meanThicknessUm") or 0.0), 4)
            case_rows.append(nam_case_row)
            display_cases.append({
                "caseId": c["id"],
                "condition": f"{c['T_C']:.0f} °C, {c['P_kPa']:g} kPa, 33% CH4/H2, 10 h",
                "metricLabel": "Bulk density",
                "observed": f"{c['rhoExp']:.3f} g/cm³",
                "predicted": f"{rho_pred:.4f} g/cm³",
                "error": f"{rho_pred - c['rhoExp']:+.4f} g/cm³ ({rel_drho_err:+.1f}% Δρ)",
                "failedSteps": failed_steps,
                "carbonImbalancePct": c_imb,
                "elapsedSec": round(elapsed, 3),
                "outOfWindow": False,
            })
        all_rmse = round(float(np.sqrt(np.mean(np.square(rho_errs)))), 4)
        all_mae = round(float(np.mean(np.abs(rho_errs))), 4)
        all_mape = round(float(np.mean(drho_abs_rel)), 2)
        open_rmse = round(float(np.sqrt(np.mean(np.square(open_rho_errs)))), 4)
        open_mape = round(float(np.mean(open_drho_abs_rel)), 2)
        total_failed = sum(r["failedSteps"] for r in case_rows)
        total_elapsed = round(sum(r["elapsedSec"] for r in case_rows), 3)
        nam_summary: dict[str, Any] = {
            "modelPreset": preset["id"],
            "microstructureModel": preset["microstructureModel"],
            "kineticsModel": preset["kineticsModel"],
            "wallReactionMode": wall_mode,
            "skipped": False,
            "failedSteps": total_failed,
            "elapsedSec": total_elapsed,
            "allCasesRhoRmseGcm3": all_rmse,
            "allCasesRhoMaeGcm3": all_mae,
            "allCasesDeltaRhoMapePct": all_mape,
            "openPoreRhoRmseGcm3": open_rmse,
            "openPoreDeltaRhoMapePct": open_mape,
            "cases": case_rows,
            "displaySummary": {
                "primaryMetrics": [
                    {"key": "allRhoRmse", "label": "All-9 ρ RMSE", "value": all_rmse, "unit": "g/cm³"},
                    {"key": "allDeltaRhoMape", "label": "All-9 Δρ MAPE", "value": all_mape, "unit": "%"},
                    {"key": "openRhoRmse", "label": "Open-Pore ρ RMSE", "value": open_rmse, "unit": "g/cm³"},
                    {"key": "openDeltaRhoMape", "label": "Open-Pore Δρ MAPE", "value": open_mape, "unit": "%"},
                ],
                "failedSteps": total_failed,
                "maxCarbonImbalancePct": _max_finite(c_imbs),
                "elapsedSec": total_elapsed,
            },
            "displayCases": display_cases,
        }
        if overcoat_mode != "off":
            nam_summary["overcoatModel"] = overcoat_mode
        model_summaries.append(nam_summary)
    return {
        "sourceId": "nam2020-vast",
        "split": "blind",
        "metadata": BLIND_DATASETS["nam2020-vast"],
        "results": model_summaries,
        "presets": model_summaries,
    }


def _eval_benzinger_part23(
    presets: list[dict[str, Any]],
    grid: BlindGridResolution,
    cancel_event: Optional[threading.Event] = None,
) -> dict[str, Any]:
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
        _check_blind_cancel(cancel_event)
        if "methane" not in preset.get("supportedGases", []):
            model_summaries.append(_make_skipped_preset_row(preset, "methane"))
            continue
        wall_mode = preset.get("wallReactionMode", "off")
        overcoat_mode = preset.get("overcoatModel", "off")
        case_rows: list[dict[str, Any]] = []
        display_cases: list[dict[str, Any]] = []
        b2_end: list[float] = []
        b2_tr: list[float] = []
        b3_end: list[float] = []
        b3_tr: list[float] = []
        c_imbs: list[float | None] = []
        for s in _BENZINGER_PART23_SPECS:
            _check_blind_cancel(cancel_event)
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
                wallReactionMode=wall_mode,
                overcoatModel=overcoat_mode,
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
            res = run_simulation(cfg, objs, cancel_event=cancel_event, isothermal_grid=mesh)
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
            failed_steps = int((na.get("speciesConvergence") or {}).get("failedSteps", 0))
            c_imb = na.get("carbonImbalancePct")
            c_imbs.append(c_imb)

            if s["series"] == "Part-II":
                b2_end.append(abs(end_rel_err))
                b2_tr.append(tr_rmse)
            elif s["series"] == "Part-III-pure":
                b3_end.append(abs(end_rel_err))
                b3_tr.append(tr_rmse)
            benz_row: dict[str, Any] = {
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
                "failedSteps": failed_steps,
                "carbonImbalancePct": c_imb,
                "elapsedSec": round(elapsed, 3),
            }
            if overcoat_mode == "external-crust":
                oc = res["diagnostics"].get("overcoat") or {}
                benz_row["overcoatMeanUm"] = round(float(oc.get("meanThicknessUm") or 0.0), 4)
            case_rows.append(benz_row)
            display_cases.append({
                "caseId": s["id"],
                "condition": f"1100 °C, pCH4={p_ch4_kpa:g}/P={p_tot_kpa:g} kPa, {t_max} h",
                "metricLabel": "End dm/m0",
                "observed": f"{end_exp:.4f}",
                "predicted": f"{end_pred:.4f}",
                "error": f"{end_rel_err:+.1f}% (RMSE {tr_rmse:.4f})",
                "failedSteps": failed_steps,
                "carbonImbalancePct": c_imb,
                "elapsedSec": round(elapsed, 3),
                "outOfWindow": False,
            })
        p2_end_m = round(float(np.mean(b2_end)), 2) if b2_end else None
        p2_tr_m = round(float(np.mean(b2_tr)), 4) if b2_tr else None
        p3_end_m = round(float(np.mean(b3_end)), 2) if b3_end else None
        p3_tr_m = round(float(np.mean(b3_tr)), 4) if b3_tr else None
        total_failed = sum(r["failedSteps"] for r in case_rows)
        total_elapsed = round(sum(r["elapsedSec"] for r in case_rows), 3)
        benz_summary: dict[str, Any] = {
            "modelPreset": preset["id"],
            "microstructureModel": preset["microstructureModel"],
            "kineticsModel": preset["kineticsModel"],
            "wallReactionMode": wall_mode,
            "skipped": False,
            "failedSteps": total_failed,
            "elapsedSec": total_elapsed,
            "part2MeanAbsEndErrPct": p2_end_m,
            "part2MeanTransientDmRmse": p2_tr_m,
            "part3PureMeanAbsEndErrPct": p3_end_m,
            "part3PureMeanTransientDmRmse": p3_tr_m,
            "cases": case_rows,
            "displaySummary": {
                "primaryMetrics": [
                    {"key": "part2EndErr", "label": "Part II End Err", "value": p2_end_m if p2_end_m is not None else "—", "unit": "%"},
                    {"key": "part2TrRmse", "label": "Part II Tr. RMSE", "value": p2_tr_m if p2_tr_m is not None else "—", "unit": "dm/m0"},
                    {"key": "part3EndErr", "label": "Part III End Err", "value": p3_end_m if p3_end_m is not None else "—", "unit": "%"},
                    {"key": "part3TrRmse", "label": "Part III Tr. RMSE", "value": p3_tr_m if p3_tr_m is not None else "—", "unit": "dm/m0"},
                ],
                "failedSteps": total_failed,
                "maxCarbonImbalancePct": _max_finite(c_imbs),
                "elapsedSec": total_elapsed,
            },
            "displayCases": display_cases,
        }
        if overcoat_mode != "off":
            benz_summary["overcoatModel"] = overcoat_mode
        model_summaries.append(benz_summary)
    return {
        "sourceId": "benzinger1998-1999-part23",
        "split": "blind",
        "metadata": BLIND_DATASETS["benzinger1998-1999-part23"],
        "results": model_summaries,
        "presets": model_summaries,
    }


def _eval_vignoles2012(
    presets: list[dict[str, Any]],
    grid: BlindGridResolution,
    cancel_event: Optional[threading.Event] = None,
) -> dict[str, Any]:
    d_tube = 34.0
    h_tube = 30.0
    v_hot_free = math.pi * ((0.017 ** 2) * 0.030 - (0.005 ** 2) * 0.010)
    dims = _bare_dims(grid, (34, 60))
    macro_steps = 4 if grid == "fast" else 8

    felt = ArrangementObject(
        id="lcts-sample",
        kind="felt",
        shape="cylinder",
        role="porous",
        material="carbon-felt",
        x=0.0,
        y=0.0,
        z=0.0,
        diameter=10.0,
        thickness=10.0,
    )
    objs = [felt]

    model_summaries: list[dict[str, Any]] = []
    for preset in presets:
        _check_blind_cancel(cancel_event)
        if "propane" not in preset.get("supportedGases", []):
            model_summaries.append(_make_skipped_preset_row(preset, "propane"))
            continue

        micro_model = preset["microstructureModel"]
        wall_mode = preset.get("wallReactionMode", "off")
        overcoat_mode = preset.get("overcoatModel", "off")
        case_rows: list[dict[str, Any]] = []
        display_cases: list[dict[str, Any]] = []
        border_errs_cyl: list[float] = []
        center_errs_cyl: list[float] = []
        border_errs_sv: list[float] = []
        center_errs_sv: list[float] = []
        foam_errs_cyl: list[float] = []
        border_errs_macro: list[float] = []
        center_errs_macro: list[float] = []
        grad_errs_macro: list[float] = []
        pos_grad_macro_count = 0
        foam_errs_macro: list[float] = []
        has_dual_macro = False
        c_imbs: list[float | None] = []

        for r in _VIGNOLES2012_RUNS:
            _check_blind_cancel(cancel_event)
            is_foam = r["type"] == "carbon-foam-60ppi"
            eps0 = 0.98 if is_foam else 0.82
            rho_f = 1.50 if is_foam else 1.76
            rho0 = rho_f * (1.0 - eps0)
            rf_um = 25.0 if is_foam else 3.5
            run_orient = "isotropic" if is_foam else "planar-xy"
            flow_slm = _slm_for_residence_time(v_hot_free, r["tau_s"], r["P_kPa"] * 1000.0, r["T_K"])

            t0 = time.perf_counter()
            base_cfg = Config(
                diameter=d_tube,
                height=50.0,
                layout="single",
                layers=1,
                thickness=10.0,
                gap=5.0,
                initialDensity=0.30,
                fiberDensity=rho_f,
                fiberRadiusUm=min(rf_um, 15.0),
                route="bottom",
                gas="propane",
                carrier="nitrogen",
                fraction=100.0,
                flow=max(flow_slm, 0.1),
                temperature=r["T_C"],
                pressure=max(r["P_kPa"], 1.0),
                hours=r["hours"],
                heatingMode="resistance",
                solverMode="axisymmetric",
                gridResolution=grid,
                macroSteps=macro_steps,
                inletOpeningMm=d_tube / 2.0,
                outletOpeningMm=d_tube / 2.0,
                inletRadiusMm=0.0,
                outletRadiusMm=0.0,
                fiberOrientation=run_orient,
                microstructureModel=micro_model,
                kineticsModel=preset["kineticsModel"],
                wallReactionMode=wall_mode,
                overcoatModel=overcoat_mode,
                **_M1_FROZEN_KWARGS,
            )
            cfg = base_cfg.model_copy(update={
                "height": h_tube,
                "initialDensity": rho0,
                "fiberRadiusUm": rf_um,
                "flow": flow_slm,
                "pressure": r["P_kPa"],
            })
            mesh = build_axisymmetric_grid(cfg, objs, bare_dimensions=dims)
            res = run_simulation(cfg, objs, cancel_event=cancel_event, isothermal_grid=mesh)
            elapsed = time.perf_counter() - t0

            rho_grid, x_mm, y_mm = _extract_stage_density_grid(res, -1)
            m_felt = (np.abs(x_mm)[None, :] <= 5.0) & (np.abs(y_mm)[:, None] <= 5.0)
            m_center = (np.abs(x_mm)[None, :] <= 1.5) & (np.abs(y_mm)[:, None] <= 1.5)
            m_all_border = m_felt & ((np.abs(x_mm)[None, :] >= 4.0) | (np.abs(y_mm)[:, None] >= 4.0))

            rho_mean = float(res["frames"][-1]["mean"])
            rho_center = float(np.mean(rho_grid[m_center])) if np.any(m_center) else rho_mean
            rho_border = float(np.mean(rho_grid[m_all_border])) if np.any(m_all_border) else rho_mean

            d_border_cyl = _rho_to_cyl_thickness_um(rho_border, rho0, eps0, rf_um)
            d_center_cyl = _rho_to_cyl_thickness_um(rho_center, rho0, eps0, rf_um)
            d_border_sv = _rho_to_sv_thickness_um(rho_border, rho0, eps0, rf_um, micro_model, run_orient)
            d_center_sv = _rho_to_sv_thickness_um(rho_center, rho0, eps0, rf_um, micro_model, run_orient)

            b_exp = float(r["borderThicknessUm"])
            c_exp = float(r["centerThicknessUm"])
            b_err = (d_border_cyl - b_exp) / b_exp * 100.0
            c_err = (d_center_cyl - c_exp) / c_exp * 100.0

            dual_diag = res["diagnostics"].get("dualScale")
            delta_macro_grid = _extract_stage_slice_field(res, "deltaMacroUm", -1) if dual_diag is not None else None
            d_border_macro: Optional[float] = None
            d_center_macro: Optional[float] = None
            b_err_macro: Optional[float] = None
            c_err_macro: Optional[float] = None
            if dual_diag is not None and delta_macro_grid is not None:
                has_dual_macro = True
                mean_dm = float(dual_diag.get("meanMacroCoatingUm") or 0.0)
                d_border_macro = float(np.mean(delta_macro_grid[m_all_border])) if np.any(m_all_border) else mean_dm
                d_center_macro = float(np.mean(delta_macro_grid[m_center])) if np.any(m_center) else mean_dm
                b_err_macro = (d_border_macro - b_exp) / b_exp * 100.0
                c_err_macro = (d_center_macro - c_exp) / c_exp * 100.0
                if is_foam:
                    foam_errs_macro.append(abs(b_err_macro))
                else:
                    border_errs_macro.append(abs(b_err_macro))
                    center_errs_macro.append(abs(c_err_macro))
                    grad_errs_macro.append(abs((d_border_macro - d_center_macro) - (b_exp - c_exp)))
                    if (d_border_macro - d_center_macro) > 0.0:
                        pos_grad_macro_count += 1

            if is_foam:
                foam_errs_cyl.append(abs(b_err))
            else:
                border_errs_cyl.append(abs(b_err))
                center_errs_cyl.append(abs(c_err))
                border_errs_sv.append(abs((d_border_sv - b_exp) / b_exp * 100.0))
                center_errs_sv.append(abs((d_center_sv - c_exp) / c_exp * 100.0))

            na = res["diagnostics"]["numericalAudit"]
            sc = na.get("speciesConvergence") or {}
            failed_steps = int(sc.get("failedSteps", 0))
            c_imb = na.get("carbonImbalancePct")
            c_imbs.append(c_imb)
            row_entry: dict[str, Any] = {
                "caseId": r["id"],
                "type": r["type"],
                "T_C": r["T_C"],
                "P_kPa": r["P_kPa"],
                "tau_s": r["tau_s"],
                "flowSlm": round(flow_slm, 5),
                "hours": round(r["hours"], 3),
                "rho0": round(rho0, 4),
                "rhoMeanPred": round(rho_mean, 4),
                "finalPorosityPct": round(float(res["frames"][-1]["porosity"]), 2),
                "borderExpUm": b_exp,
                "centerExpUm": c_exp,
                "borderPredCylUm": round(d_border_cyl, 3),
                "centerPredCylUm": round(d_center_cyl, 3),
                "borderPredSvUm": round(d_border_sv, 3),
                "centerPredSvUm": round(d_center_sv, 3),
                "borderRelErrCylPct": round(b_err, 2),
                "centerRelErrCylPct": round(c_err, 2),
                "predGradUm": round(d_border_cyl - d_center_cyl, 3),
                "expGradUm": round(b_exp - c_exp, 3),
                "failedSteps": failed_steps,
                "carbonImbalancePct": c_imb,
                "elapsedSec": round(elapsed, 3),
            }
            if d_border_macro is not None and d_center_macro is not None and b_err_macro is not None and c_err_macro is not None:
                row_entry["borderPredMacroUm"] = round(d_border_macro, 3)
                row_entry["centerPredMacroUm"] = round(d_center_macro, 3)
                row_entry["borderRelErrMacroPct"] = round(b_err_macro, 2)
                row_entry["centerRelErrMacroPct"] = round(c_err_macro, 2)
                row_entry["predGradMacroUm"] = round(d_border_macro - d_center_macro, 3)
                row_entry["dualScale"] = dual_diag
            if is_m8_propane_pah_kinetics(preset["kineticsModel"]) or is_m9_propane_2tier_kinetics(preset["kineticsModel"]):
                row_entry["outletCh4MolPct"] = round(float(na.get("outletCh4MolPct") or 0.0), 4)
                row_entry["outletPahPpm"] = round(float(na.get("outletPahPpm") or 0.0), 4)
                if is_m9_propane_2tier_kinetics(preset["kineticsModel"]):
                    row_entry["outletLightPahPpm"] = round(float(na.get("outletLightPahPpm") or 0.0), 4)
                row_entry["sootCarbonLossPct"] = round(float(na.get("sootCarbonLossPct") or 0.0), 4)
                row_entry["wallDepositionPct"] = round(float(na.get("wallDepositionPct") or 0.0), 4)
            if overcoat_mode == "external-crust":
                oc = res["diagnostics"].get("overcoat") or {}
                row_entry["overcoatMeanUm"] = round(float(oc.get("meanThicknessUm") or 0.0), 4)
                row_entry["sealedExternalAreaFractionPct"] = round(float(oc.get("sealedExternalAreaFractionPct") or 0.0), 2)
            case_rows.append(row_entry)
            if d_border_macro is not None and d_center_macro is not None and b_err_macro is not None and c_err_macro is not None:
                pred_str = f"{d_border_macro:.2f} / {d_center_macro:.2f} µm (δ_macro; Cyl {d_border_cyl:.2f}/{d_center_cyl:.2f})"
                err_str = f"{b_err_macro:+.1f}% / {c_err_macro:+.1f}% (δ_macro)"
            else:
                pred_str = f"{d_border_cyl:.2f} / {d_center_cyl:.2f} µm (Sv {d_border_sv:.2f}/{d_center_sv:.2f})"
                err_str = f"{b_err:+.1f}% / {c_err:+.1f}%"
            display_cases.append({
                "caseId": r["id"],
                "condition": f"{r['T_C']:.0f} °C, {r['P_kPa']:g} kPa, τ={r['tau_s']:g} s, {r['hours']:.1f} h ({'Foam' if is_foam else '2.5D'})",
                "metricLabel": "Border / Center PyC",
                "observed": f"{b_exp:.1f} / {c_exp:.1f} µm",
                "predicted": pred_str,
                "error": err_str,
                "failedSteps": failed_steps,
                "carbonImbalancePct": c_imb,
                "elapsedSec": round(elapsed, 3),
                "outOfWindow": False,
            })

        b_mape_cyl = round(float(np.mean(border_errs_cyl)), 2)
        c_mape_cyl = round(float(np.mean(center_errs_cyl)), 2)
        b_mape_sv = round(float(np.mean(border_errs_sv)), 2)
        c_mape_sv = round(float(np.mean(center_errs_sv)), 2)
        foam_mape = round(float(np.mean(foam_errs_cyl)), 2) if foam_errs_cyl else None
        total_failed = sum(r["failedSteps"] for r in case_rows)
        total_elapsed = round(sum(r["elapsedSec"] for r in case_rows), 3)
        primary_metrics_v = [
            {"key": "borderMapeCyl", "label": "5-Preform Border MAPE (δ_cyl)", "value": b_mape_cyl, "unit": "%"},
            {"key": "centerMapeCyl", "label": "5-Preform Center MAPE (δ_cyl)", "value": c_mape_cyl, "unit": "%"},
            {"key": "borderMapeSv", "label": "5-Preform Border MAPE (δ_Sv)", "value": b_mape_sv, "unit": "%"},
            {"key": "foamMapeCyl", "label": "2-Foam Stress MAPE (δ_cyl)", "value": foam_mape if foam_mape is not None else "—", "unit": "%"},
        ]
        summary_entry: dict[str, Any] = {
            "modelPreset": preset["id"],
            "microstructureModel": micro_model,
            "kineticsModel": preset["kineticsModel"],
            "wallReactionMode": wall_mode,
            "skipped": False,
            "failedSteps": total_failed,
            "elapsedSec": total_elapsed,
            "fibrous5BorderMapeCylPct": b_mape_cyl,
            "fibrous5CenterMapeCylPct": c_mape_cyl,
            "fibrous5BorderMapeSvPct": b_mape_sv,
            "fibrous5CenterMapeSvPct": c_mape_sv,
            "foam2MapeCylPct": foam_mape,
            "cases": case_rows,
            "displaySummary": {
                "primaryMetrics": primary_metrics_v,
                "failedSteps": total_failed,
                "maxCarbonImbalancePct": _max_finite(c_imbs),
                "elapsedSec": total_elapsed,
            },
            "displayCases": display_cases,
        }
        if has_dual_macro and border_errs_macro and center_errs_macro:
            b_mape_mac = round(float(np.mean(border_errs_macro)), 2)
            c_mape_mac = round(float(np.mean(center_errs_macro)), 2)
            grad_mae_mac = round(float(np.mean(grad_errs_macro)), 3)
            foam_mape_mac = round(float(np.mean(foam_errs_macro)), 2) if foam_errs_macro else None
            summary_entry["fibrous5BorderMapeMacroPct"] = b_mape_mac
            summary_entry["fibrous5CenterMapeMacroPct"] = c_mape_mac
            summary_entry["fibrous5GradMaeMacroUm"] = grad_mae_mac
            summary_entry["fibrous5PosGradSignMacro"] = f"{pos_grad_macro_count}/{len(border_errs_macro)}"
            summary_entry["foam2MapeMacroPct"] = foam_mape_mac
            summary_entry["displaySummary"]["primaryMetrics"] = [
                {"key": "borderMapeMacro", "label": "5-Preform Border MAPE (δ_macro)", "value": b_mape_mac, "unit": "%"},
                {"key": "centerMapeMacro", "label": "5-Preform Center MAPE (δ_macro)", "value": c_mape_mac, "unit": "%"},
                *primary_metrics_v,
            ]
        if overcoat_mode != "off":
            summary_entry["overcoatModel"] = overcoat_mode
        model_summaries.append(summary_entry)
    return {
        "sourceId": "vignoles2012-lcts-propane",
        "split": "blind",
        "metadata": BLIND_DATASETS["vignoles2012-lcts-propane"],
        "results": model_summaries,
        "presets": model_summaries,
    }


def _eval_park1994(
    presets: list[dict[str, Any]],
    grid: BlindGridResolution,
    cancel_event: Optional[threading.Event] = None,
) -> dict[str, Any]:
    d_tube = 150.0
    h_tube = 200.0
    d_eq = math.sqrt(4.0 * 50.0 * 40.0 / math.pi)
    rho0 = 1.34
    eps_open0 = 0.274
    rho_skel = rho0 / (1.0 - eps_open0)
    dims = _bare_dims(grid, (40, 160))
    macro_steps = 4 if grid == "fast" else 8

    felt_ax = ArrangementObject(
        id="park1994-block-eq",
        kind="felt",
        shape="cylinder",
        role="porous",
        material="carbon-felt",
        x=0.0,
        y=0.0,
        z=0.0,
        diameter=d_eq,
        thickness=15.0,
    )
    objs = [felt_ax]

    model_summaries: list[dict[str, Any]] = []
    for preset in presets:
        _check_blind_cancel(cancel_event)
        if "propane" not in preset.get("supportedGases", []):
            model_summaries.append(_make_skipped_preset_row(preset, "propane"))
            continue

        micro_model = preset["microstructureModel"]
        wall_mode = preset.get("wallReactionMode", "off")
        overcoat_mode = preset.get("overcoatModel", "off")
        case_rows: list[dict[str, Any]] = []
        display_cases: list[dict[str, Any]] = []
        rho_errs: list[float] = []
        drho_abs_rel: list[float] = []
        grad_errs: list[float] = []
        c_imbs: list[float | None] = []

        for r in _PARK1994_RUNS:
            _check_blind_cancel(cancel_event)
            flow_slm = r["flowSccm"] / 1000.0
            p_kpa = float(r["P_kPa"])
            t0 = time.perf_counter()
            base_cfg = Config(
                diameter=d_tube,
                height=h_tube,
                layout="single",
                layers=1,
                thickness=15.0,
                gap=5.0,
                initialDensity=0.45,
                fiberDensity=rho_skel,
                fiberRadiusUm=3.5,
                route="bottom",
                gas="propane",
                carrier="nitrogen",
                fraction=r["c3h8Pct"],
                flow=max(flow_slm, 0.1),
                temperature=r["T_C"],
                pressure=max(p_kpa, 1.0),
                hours=100.0,
                heatingMode="resistance",
                solverMode="axisymmetric",
                gridResolution=grid,
                macroSteps=macro_steps,
                inletOpeningMm=d_tube / 2.0,
                outletOpeningMm=d_tube / 2.0,
                inletRadiusMm=0.0,
                outletRadiusMm=0.0,
                fiberOrientation="planar-xy",
                microstructureModel=micro_model,
                kineticsModel=preset["kineticsModel"],
                wallReactionMode=wall_mode,
                overcoatModel=overcoat_mode,
                **_M1_FROZEN_KWARGS,
            )
            cfg = base_cfg.model_copy(update={
                "initialDensity": rho0,
                "fiberDensity": rho_skel,
                "flow": flow_slm,
                "pressure": p_kpa,
            })
            mesh = build_axisymmetric_grid(cfg, objs, bare_dimensions=dims)
            res = run_simulation(cfg, objs, cancel_event=cancel_event, isothermal_grid=mesh)
            elapsed = time.perf_counter() - t0

            rho_pred = float(res["frames"][-1]["mean"])
            eps_pred_pct = float(res["frames"][-1]["porosity"])
            drho_pred = rho_pred - rho0
            drho_exp = float(r["bulkDensityExp"]) - rho0
            rel_drho = ((drho_pred - drho_exp) / drho_exp * 100.0) if drho_exp > 1.0e-6 else None
            rho_errs.append(rho_pred - float(r["bulkDensityExp"]))
            if rel_drho is not None:
                drho_abs_rel.append(abs(rel_drho))

            rho_grid, x_mm, y_mm = _extract_stage_density_grid(res, -1)
            r_mask = np.abs(x_mm) <= (d_eq / 2.0)
            r_w = np.abs(x_mm[r_mask])
            y_felt_mask = (y_mm >= -7.5) & (y_mm <= 7.5)
            y_felt = y_mm[y_felt_mask]
            rad_avg_y = (
                np.average(rho_grid[np.ix_(y_felt_mask, r_mask)], axis=1, weights=r_w)
                if (np.any(y_felt_mask) and np.any(r_mask) and np.any(r_w > 0))
                else np.array([], dtype=np.float64)
            )
            slice_pred: list[float] = []
            for sp_idx in range(8):
                y_lo = -7.5 + sp_idx * (15.0 / 8.0)
                y_hi = -7.5 + (sp_idx + 1) * (15.0 / 8.0)
                ym = (y_mm >= y_lo) & (y_mm < y_hi) if sp_idx < 7 else (y_mm >= y_lo) & (y_mm <= y_hi)
                sub = rho_grid[np.ix_(ym, r_mask)]
                if sub.size and np.any(r_w > 0):
                    val = float(np.average(np.mean(sub, axis=0), weights=r_w))
                elif rad_avg_y.size > 0:
                    val = float(np.interp(0.5 * (y_lo + y_hi), y_felt, rad_avg_y))
                else:
                    val = rho_pred
                slice_pred.append(round(val, 4))

            exp_slices = r["sliceDensityExp"]
            exp_surf_core = 0.5 * (exp_slices[0] + exp_slices[-1]) - float(np.mean(exp_slices[2:6]))
            pred_surf_core = 0.5 * (slice_pred[0] + slice_pred[-1]) - float(np.mean(slice_pred[2:6]))
            grad_errs.append(pred_surf_core - exp_surf_core)

            na = res["diagnostics"]["numericalAudit"]
            sc = na.get("speciesConvergence") or {}
            failed_steps = int(sc.get("failedSteps", 0))
            c_imb = na.get("carbonImbalancePct")
            c_imbs.append(c_imb)
            park_row: dict[str, Any] = {
                "caseId": r["id"],
                "T_C": r["T_C"],
                "c3h8Pct": r["c3h8Pct"],
                "flowSccm": r["flowSccm"],
                "P_torr": r["P_torr"],
                "P_kPa": p_kpa,
                "rhoExp": r["bulkDensityExp"],
                "rhoPred": round(rho_pred, 4),
                "deltaRhoExp": round(drho_exp, 4),
                "deltaRhoPred": round(drho_pred, 4),
                "deltaRhoRelErrPct": round(rel_drho, 2) if rel_drho is not None else None,
                "epsOpenExpPct": r["apparentPorosityExpPct"],
                "epsOpenPredPct": round(eps_pred_pct, 2),
                "slicePositionsMm": _PARK1994_SLICE_POS_MM,
                "sliceExp": exp_slices,
                "slicePred": slice_pred,
                "expSurfMinusCoreGcm3": round(exp_surf_core, 4),
                "predSurfMinusCoreGcm3": round(pred_surf_core, 4),
                "failedSteps": failed_steps,
                "carbonImbalancePct": c_imb,
                "elapsedSec": round(elapsed, 3),
            }
            if is_m8_propane_pah_kinetics(preset["kineticsModel"]) or is_m9_propane_2tier_kinetics(preset["kineticsModel"]):
                park_row["outletCh4MolPct"] = round(float(na.get("outletCh4MolPct") or 0.0), 4)
                park_row["outletPahPpm"] = round(float(na.get("outletPahPpm") or 0.0), 4)
                if is_m9_propane_2tier_kinetics(preset["kineticsModel"]):
                    park_row["outletLightPahPpm"] = round(float(na.get("outletLightPahPpm") or 0.0), 4)
                park_row["sootCarbonLossPct"] = round(float(na.get("sootCarbonLossPct") or 0.0), 4)
            if overcoat_mode == "external-crust":
                oc = res["diagnostics"].get("overcoat") or {}
                park_row["bottomOvercoatUm"] = round(float(oc.get("bottomThicknessUm") or 0.0), 4)
                park_row["topOvercoatUm"] = round(float(oc.get("topThicknessUm") or 0.0), 4)
                park_row["overcoatMeanUm"] = round(float(oc.get("meanThicknessUm") or 0.0), 4)
                park_row["sealedExternalAreaFractionPct"] = round(float(oc.get("sealedExternalAreaFractionPct") or 0.0), 2)
            case_rows.append(park_row)
            err_txt = (
                f"{rho_pred - r['bulkDensityExp']:+.4f} g/cm³ ({rel_drho:+.0f}% Δρ)"
                if rel_drho is not None
                else f"{rho_pred - r['bulkDensityExp']:+.4f} g/cm³"
            )
            pred_txt = f"{rho_pred:.4f} g/cm³ (ΔSC {pred_surf_core:+.3f})"
            if overcoat_mode == "external-crust":
                pred_txt += f" · B/T {park_row['bottomOvercoatUm']:.2f}/{park_row['topOvercoatUm']:.2f} µm"
            display_cases.append({
                "caseId": r["id"],
                "condition": f"{r['T_C']:.0f} °C, {r['c3h8Pct']:.0f}% C3H8, {r['flowSccm']:.0f} sccm, {r['P_torr']:.0f} Torr",
                "metricLabel": "Bulk density / Δρ_S-C",
                "observed": f"{r['bulkDensityExp']:.2f} g/cm³ (ΔSC {exp_surf_core:+.3f})",
                "predicted": pred_txt,
                "error": err_txt,
                "failedSteps": failed_steps,
                "carbonImbalancePct": c_imb,
                "elapsedSec": round(elapsed, 3),
                "outOfWindow": False,
            })

        exp_vec = np.array([c["rhoExp"] for c in case_rows], dtype=np.float64)
        pred_vec = np.array([c["rhoPred"] for c in case_rows], dtype=np.float64)
        sp_r = _spearman_rank_corr(exp_vec, pred_vec)
        all_rmse = round(float(np.sqrt(np.mean(np.square(rho_errs)))), 4)
        all_mae = round(float(np.mean(np.abs(rho_errs))), 4)
        nz7_mape = round(float(np.mean(drho_abs_rel)), 2)
        dsc_rmse = round(float(np.sqrt(np.mean(np.square(grad_errs)))), 4)
        total_failed = sum(r["failedSteps"] for r in case_rows)
        total_elapsed = round(sum(r["elapsedSec"] for r in case_rows), 3)
        park_primary_metrics = [
            {"key": "all8RhoRmse", "label": "All-8 ρ RMSE", "value": all_rmse, "unit": "g/cm³"},
            {"key": "all8RhoMae", "label": "All-8 ρ MAE", "value": all_mae, "unit": "g/cm³"},
            {"key": "spearmanR", "label": "Spearman Rank r", "value": sp_r if sp_r is not None else "—", "unit": ""},
            {"key": "dScRmse", "label": "64-Slice Δρ_S-C RMSE", "value": dsc_rmse, "unit": "g/cm³"},
        ]
        park_summary: dict[str, Any] = {
            "modelPreset": preset["id"],
            "microstructureModel": micro_model,
            "kineticsModel": preset["kineticsModel"],
            "wallReactionMode": wall_mode,
            "skipped": False,
            "failedSteps": total_failed,
            "elapsedSec": total_elapsed,
            "all8RhoRmseGcm3": all_rmse,
            "all8RhoMaeGcm3": all_mae,
            "nonzero7DeltaRhoMapePct": nz7_mape,
            "spearmanRankRho": sp_r,
            "surfMinusCoreRmseGcm3": dsc_rmse,
            "cases": case_rows,
            "displaySummary": {
                "primaryMetrics": park_primary_metrics,
                "failedSteps": total_failed,
                "maxCarbonImbalancePct": _max_finite(c_imbs),
                "elapsedSec": total_elapsed,
            },
            "displayCases": display_cases,
        }
        if overcoat_mode == "external-crust":
            exp_bot_vec = np.array([float(r.get("crustBottomUm") or 0.0) for r in _PARK1994_RUNS], dtype=np.float64)
            pred_bot_vec = np.array([float(c.get("bottomOvercoatUm") or 0.0) for c in case_rows], dtype=np.float64)
            bot_sp_r = _spearman_rank_corr(exp_bot_vec, pred_bot_vec)
            park_summary["overcoatModel"] = overcoat_mode
            park_summary["table4BottomSpearmanR"] = bot_sp_r
            park_primary_metrics.append(
                {"key": "table4BottomSpearmanR", "label": "Table 4 Bottom Crust Spearman r", "value": bot_sp_r if bot_sp_r is not None else "—", "unit": ""}
            )
        model_summaries.append(park_summary)
    return {
        "sourceId": "park1994-krict-propane",
        "split": "blind",
        "metadata": BLIND_DATASETS["park1994-krict-propane"],
        "results": model_summaries,
        "presets": model_summaries,
    }


def _eval_sohda1997(
    presets: list[dict[str, Any]],
    grid: BlindGridResolution,
    cancel_event: Optional[threading.Event] = None,
) -> dict[str, Any]:
    d_tube = 74.0
    h_tube = 220.0
    p_felt_kpa = 2.6664
    rho0 = 0.08
    rho_f = 1.50
    rf_um = 5.0
    dims = _bare_dims(grid, (37, 110))
    macro_steps = 4 if grid == "fast" else 8

    block = ArrangementObject(
        id="sohda-graphite-block",
        kind="baffle",
        shape="cylinder",
        role="solid",
        material="graphite",
        x=0.0,
        y=0.0,
        z=0.0,
        diameter=56.0,
        thickness=220.0,
    )
    objs_pocket = [
        ArrangementObject(
            id="block-bot", kind="baffle", shape="cylinder", role="solid", material="graphite",
            x=0.0, y=-58.75, z=0.0, diameter=56.0, thickness=102.5,
        ),
        ArrangementObject(
            id="block-top", kind="baffle", shape="cylinder", role="solid", material="graphite",
            x=0.0, y=+58.75, z=0.0, diameter=56.0, thickness=102.5,
        ),
        ArrangementObject(
            id="block-core", kind="baffle", shape="cylinder", role="solid", material="graphite",
            x=0.0, y=0.0, z=0.0, diameter=36.0, thickness=15.0,
        ),
        ArrangementObject(
            id="rayon-felt-ring", kind="felt", shape="annulus", role="porous", material="carbon-felt",
            x=0.0, y=0.0, z=0.0, diameter=56.0, innerDiameter=36.0, height=15.0,
        ),
    ]
    v_ann_m3 = math.pi * (0.037 ** 2 - 0.028 ** 2) * 0.220

    # Cache 3A/3C by (kineticsModel, wallReactionMode) since empty annular channel has no porous felt microstructure dependence
    axial_cache: dict[tuple[str, str], dict[str, Any]] = {}

    def _run_axial_and_speciation(kin_id: str, micro_id: str, wall_mode: str) -> dict[str, Any]:
        cache_key = (kin_id, wall_mode)
        if cache_key in axial_cache:
            return axial_cache[cache_key]
        cond_rows: list[dict[str, Any]] = []
        all_errs: list[float] = []
        nr, ny = dims
        for cond_id, cdata in _SOHDA1997_AXIAL_PROFILES.items():
            _check_blind_cancel(cancel_event)
            t_c = float(cdata["T_C"])
            p_kpa = float(cdata["P_kPa"])
            t0 = time.perf_counter()
            if kin_id in HIGH_T_METHANE_KINETICS_MODELS:
                cfg = Config(
                    diameter=d_tube, height=h_tube, layout="single", layers=1, thickness=20.0, gap=5.0,
                    initialDensity=0.20, fiberDensity=1.80, fiberRadiusUm=rf_um,
                    route="bottom", gas="methane", carrier="nitrogen", fraction=100.0, flow=0.270,
                    temperature=t_c, pressure=p_kpa, hours=10.0,
                    heatingMode="resistance", solverMode="axisymmetric", gridResolution=grid, macroSteps=4,
                    inletRadiusMm=0.0, outletRadiusMm=0.0, inletOpeningMm=d_tube / 2.0, outletOpeningMm=d_tube / 2.0,
                    microstructureModel=micro_id,
                    kineticsModel=kin_id,
                    wallReactionMode=wall_mode,
                    **_M1_FROZEN_KWARGS,
                )
            else:
                base_cfg = Config(
                    diameter=d_tube, height=h_tube, layout="single", layers=1, thickness=20.0, gap=5.0,
                    initialDensity=0.20, fiberDensity=1.80, fiberRadiusUm=rf_um,
                    route="bottom", gas="methane", carrier="nitrogen", fraction=100.0, flow=0.270,
                    temperature=min(t_c, 1300.0), pressure=max(p_kpa, 1.0), hours=10.0,
                    heatingMode="resistance", solverMode="axisymmetric", gridResolution=grid, macroSteps=4,
                    inletRadiusMm=0.0, outletRadiusMm=0.0, inletOpeningMm=d_tube / 2.0, outletOpeningMm=d_tube / 2.0,
                    microstructureModel=micro_id,
                    kineticsModel=kin_id,
                    wallReactionMode=wall_mode,
                    **_M1_FROZEN_KWARGS,
                )
                cfg = base_cfg.model_copy(update={"temperature": t_c, "pressure": p_kpa})
            mesh = build_axisymmetric_grid(cfg, [block], bare_dimensions=dims)
            T_K = np.full((ny, nr), t_c + 273.15, dtype=np.float64)
            eps_init = np.ones((ny, nr), dtype=np.float64)
            gas = mixture_gas_properties(T_K, p_kpa * 1000.0, cfg.gas, cfg.carrier, cfg.fraction)
            micro = felt_microstructure(
                eps_init, 1.0, T_K, gas, cfg.gas, cfg.fiberRadiusUm * 1.0e-6, cfg.poreDiameterLogStd,
                model=cfg.microstructureModel, fiber_orientation=cfg.fiberOrientation,
            )
            flow_res = solve_flow_2d(
                cfg, mesh, gas, micro.kappa, T_K, max_iters=6,
                kappa_radial=micro.kappa_radial, kappa_axial=micro.kappa_axial,
            )
            j_zero = np.zeros((ny, nr), dtype=np.float64)
            sp_res = solve_species_2d(
                cfg, mesh, gas, micro, T_K, flow_res.ur_face, flow_res.uy_face, j_zero,
                cancel_event=cancel_event,
            )
            elapsed = time.perf_counter() - t0

            y_bot_mm = (mesh.y_centers + h_tube * 0.5e-3) * 1000.0
            # First gas column adjacent to concentric Ø56 mm graphite block (r >= 28 mm)
            gas_cols = np.where(mesh.r_centers * 1000.0 >= 28.0)[0]
            wall_col = int(gas_cols[0]) if gas_cols.size > 0 else int(np.argmin(np.abs(mesh.r_centers * 1000.0 - 28.5)))
            is_m7_pah_run = is_m7_pah_kinetics(kin_id)
            is_m9_methane_run = is_m9_methane_kinetics(kin_id)
            if sp_res.r_wall_flux_m2 is not None:
                r_flux_mol_m2_s = sp_res.r_wall_flux_m2
            else:
                zero_mask = np.zeros((ny, nr), dtype=bool)
                kin = _reaction_rates(cfg, T_K, micro, j_zero, porous_mask=zero_mask)
                ones_p = np.ones((ny, nr), dtype=np.float64)
                d_eff6_r_wall = m7_pyrene_diffusivity(cfg, micro, T_K)[1] if is_m7_pah_run else None
                terms = _surface_terms(
                    cfg, micro, ones_p, zero_mask, 0.01,
                    sp_res.c1, sp_res.c2, sp_res.c3, sp_res.c4, sp_res.c5, kin,
                    d_eff6_r=d_eff6_r_wall,
                )
                r_flux_mol_m2_s = (
                    terms["base1"] * 1.0 * kin["k_s1"] * sp_res.c1
                    + terms["base2"] * 2.0 * kin["k_s2"] * sp_res.c2
                    + terms["base5"] * 2.0 * kin["k_s5"] * sp_res.c5
                    + terms["base3"] * 6.0 * kin["k_s3"] * sp_res.c3
                )
                if sp_res.c6 is not None and "k_s6" in kin:
                    r_flux_mol_m2_s = r_flux_mol_m2_s + terms["base3"] * 16.0 * kin["k_s6"] * sp_res.c6
            v_um_h = r_flux_mol_m2_s[:, wall_col] * (M_CARBON / RHO_PYC) * 3600.0 * 1.0e6

            exp_y = np.array([p[0] for p in cdata["pts"]], dtype=np.float64)
            exp_v = np.array([p[1] for p in cdata["pts"]], dtype=np.float64)
            pred_v = np.interp(exp_y, y_bot_mm, v_um_h)
            rmse = float(np.sqrt(np.mean((pred_v - exp_v) ** 2)))
            mae = float(np.mean(np.abs(pred_v - exp_v)))
            all_errs.extend((pred_v - exp_v).tolist())
            conv = sp_res.convergence or {}
            failed = 0 if conv.get("converged", False) else 1
            cond_entry: dict[str, Any] = {
                "caseId": cond_id,
                "subBenchmark": "3A-axial-profile",
                "T_C": t_c,
                "P_torr": cdata["P_torr"],
                "P_kPa": p_kpa,
                "outOfWindow": bool(cdata["outOfWindow"]),
                "nPts": len(exp_y),
                "expPeakUmH": round(float(np.max(exp_v)), 3),
                "predPeakUmH": round(float(np.max(pred_v)), 3),
                "rmseUmH": round(rmse, 3),
                "maeUmH": round(mae, 3),
                "sootCarbonLossPct": round(float(sp_res.soot_carbon_loss_pct), 4),
                "wallDepositionPct": round(float(sp_res.wall_deposition_pct), 4),
                "failedSteps": failed,
                "carbonImbalancePct": sp_res.instantaneous_carbon_imbalance_pct,
                "elapsedSec": round(elapsed, 3),
            }
            if is_m7_pah_run or is_m9_methane_run:
                cond_entry["outletPahPpm"] = round(float(sp_res.outlet_pah_ppm), 4)
                cond_entry["peakPahMolM3"] = float(sp_res.peak_pah_mol_m3)
                cond_entry["hImbalancePct"] = sp_res.h_imbalance_pct
            if is_m9_methane_run:
                cond_entry["outletLightPahPpm"] = round(float(sp_res.outlet_light_pah_ppm or 0.0), 4)
            cond_rows.append(cond_entry)

        # 3C exhaust MS speciation checkpoints at 1300 C, 20 Torr
        spec_rows: list[dict[str, Any]] = []
        t_c_sp = 1300.0
        t_k_sp = t_c_sp + 273.15
        for pt in _SOHDA1997_SPECIATION_PTS:
            _check_blind_cancel(cancel_event)
            tau_s = pt["tau_s"]
            flow_slm = _slm_for_residence_time(v_ann_m3, tau_s, p_felt_kpa * 1000.0, t_k_sp)
            cfg = Config(
                diameter=d_tube, height=h_tube, layout="single", layers=1, thickness=20.0, gap=5.0,
                initialDensity=0.20, fiberDensity=1.80, fiberRadiusUm=rf_um,
                route="bottom", gas="methane", carrier="nitrogen", fraction=100.0, flow=flow_slm,
                temperature=t_c_sp, pressure=p_felt_kpa, hours=10.0,
                heatingMode="resistance", solverMode="axisymmetric", gridResolution=grid, macroSteps=4,
                inletRadiusMm=0.0, outletRadiusMm=0.0, inletOpeningMm=d_tube / 2.0, outletOpeningMm=d_tube / 2.0,
                microstructureModel=micro_id,
                kineticsModel=kin_id,
                wallReactionMode=wall_mode,
                **_M1_FROZEN_KWARGS,
            )
            mesh = build_axisymmetric_grid(cfg, [block], bare_dimensions=dims)
            T_K = np.full((ny, nr), t_k_sp, dtype=np.float64)
            eps_init = np.ones((ny, nr), dtype=np.float64)
            gas = mixture_gas_properties(T_K, p_felt_kpa * 1000.0, cfg.gas, cfg.carrier, cfg.fraction)
            micro = felt_microstructure(
                eps_init, 1.0, T_K, gas, cfg.gas, cfg.fiberRadiusUm * 1.0e-6, cfg.poreDiameterLogStd,
                model=cfg.microstructureModel, fiber_orientation=cfg.fiberOrientation,
            )
            flow_res = solve_flow_2d(
                cfg, mesh, gas, micro.kappa, T_K, max_iters=6,
                kappa_radial=micro.kappa_radial, kappa_axial=micro.kappa_axial,
            )
            sp_res = solve_species_2d(
                cfg, mesh, gas, micro, T_K, flow_res.ur_face, flow_res.uy_face, np.zeros((ny, nr)),
                cancel_event=cancel_event,
            )
            out_m = mesh.outlet_mask[-1, :]
            c1_o = float(np.mean(sp_res.c1[-1, out_m]))
            c2_o = float(np.mean(sp_res.c2[-1, out_m]))
            c3_o = float(np.mean(sp_res.c3[-1, out_m]))
            c4_o = float(np.mean(sp_res.c4[-1, out_m]))
            c5_o = float(np.mean(sp_res.c5[-1, out_m]))
            c_a2_o = float(np.mean(sp_res.c_a2[-1, out_m])) if sp_res.c_a2 is not None else 0.0
            c6_o = float(np.mean(sp_res.c6[-1, out_m])) if sp_res.c6 is not None else 0.0
            c_tot = max(c1_o + c2_o + c3_o + c4_o + c5_o + c_a2_o + c6_o, 1.0e-12)
            x_ch4, x_c2h2, x_c6h6 = c1_o / c_tot, c5_o / c_tot, c3_o / c_tot
            spec_entry: dict[str, Any] = {
                "tau_s": tau_s,
                "flowSlm": round(flow_slm, 4),
                "expCH4": pt["CH4"],
                "predCH4": round(x_ch4, 4),
                "expC2H2": pt["C2H2"],
                "predC2H2": round(x_c2h2, 5),
                "expC6H6": pt["C6H6"],
                "predC6H6": round(x_c6h6, 6),
                "expRatioC6H6OverC2H2": pt["C6H6_over_C2H2"],
                "predRatioC6H6OverC2H2": round(x_c6h6 / max(x_c2h2, 1.0e-12), 5),
                "sootCarbonLossPct": round(float(sp_res.soot_carbon_loss_pct), 4),
                "wallDepositionPct": round(float(sp_res.wall_deposition_pct), 4),
            }
            if sp_res.c_a2 is not None:
                spec_entry["predLightPahPpm"] = round(c_a2_o / c_tot * 1.0e6, 3)
            if sp_res.c6 is not None:
                spec_entry["predHeavyPahPpm"] = round(c6_o / c_tot * 1.0e6, 3)
            spec_rows.append(spec_entry)

        out = {
            "all45PtsRmseUmH": round(float(np.sqrt(np.mean(np.square(all_errs)))), 3),
            "all45PtsMaeUmH": round(float(np.mean(np.abs(all_errs))), 3),
            "conditions": cond_rows,
            "speciationPoints": spec_rows,
        }
        axial_cache[cache_key] = out
        return out

    model_summaries: list[dict[str, Any]] = []
    for preset in presets:
        _check_blind_cancel(cancel_event)
        if "methane" not in preset.get("supportedGases", []):
            model_summaries.append(_make_skipped_preset_row(preset, "methane"))
            continue
        wall_mode = preset.get("wallReactionMode", "off")
        overcoat_mode = preset.get("overcoatModel", "off")
        axial_bundle = _run_axial_and_speciation(preset["kineticsModel"], preset["microstructureModel"], wall_mode)

        felt_rows: list[dict[str, Any]] = []
        display_cases: list[dict[str, Any]] = []
        errs_in_scope: list[float] = []
        errs_all3: list[float] = []
        c_imbs: list[float | None] = []
        soot_losses: list[float] = []
        wall_deps: list[float] = []
        pah_ppms: list[float] = []
        light_pah_ppms: list[float] = []
        is_m7_pah_preset = is_m7_pah_kinetics(preset["kineticsModel"])
        is_m9_methane_preset = is_m9_methane_kinetics(preset["kineticsModel"])
        is_pah_preset = is_m7_pah_preset or is_m9_methane_preset

        # Append 3A axial profile cases first
        for ac in axial_bundle["conditions"]:
            c_imbs.append(ac["carbonImbalancePct"])
            soot_losses.append(float(ac.get("sootCarbonLossPct", 0.0)))
            wall_deps.append(float(ac.get("wallDepositionPct", 0.0)))
            if is_pah_preset:
                pah_ppms.append(float(ac.get("outletPahPpm", 0.0)))
            if is_m9_methane_preset:
                light_pah_ppms.append(float(ac.get("outletLightPahPpm", 0.0)))
            display_cases.append({
                "caseId": ac["caseId"],
                "condition": f"{ac['T_C']:.0f} °C, {ac['P_torr']:.0f} Torr, 0.27 SLM CH4 ({ac['nPts']} axial pts)",
                "metricLabel": "Peak wall rate",
                "observed": f"{ac['expPeakUmH']:.2f} µm/h",
                "predicted": f"{ac['predPeakUmH']:.3f} µm/h",
                "error": f"RMSE {ac['rmseUmH']:.2f} µm/h",
                "sootCarbonLossPct": ac.get("sootCarbonLossPct", 0.0),
                "wallDepositionPct": ac.get("wallDepositionPct", 0.0),
                "failedSteps": ac["failedSteps"],
                "carbonImbalancePct": ac["carbonImbalancePct"],
                "elapsedSec": ac["elapsedSec"],
                "outOfWindow": ac["outOfWindow"],
            })

        # Evaluate 3B rayon carbon-felt cases (1100, 1300, 1400 C OOW)
        for c in _SOHDA1997_FELT_CASES:
            _check_blind_cancel(cancel_event)
            t_c = float(c["T_C"])
            hrs = float(c["hours"])
            t0 = time.perf_counter()
            if preset["kineticsModel"] in HIGH_T_METHANE_KINETICS_MODELS:
                base_cfg = Config(
                    diameter=d_tube, height=h_tube, layout="single", layers=1, thickness=15.0, gap=5.0,
                    initialDensity=0.10, fiberDensity=rho_f, fiberRadiusUm=rf_um,
                    route="bottom", gas="methane", carrier="nitrogen", fraction=100.0, flow=0.270,
                    temperature=t_c, pressure=p_felt_kpa, hours=hrs,
                    heatingMode="resistance", solverMode="axisymmetric", gridResolution=grid, macroSteps=macro_steps,
                    inletRadiusMm=0.0, outletRadiusMm=0.0, inletOpeningMm=d_tube / 2.0, outletOpeningMm=d_tube / 2.0,
                    fiberOrientation="isotropic",
                    microstructureModel=preset["microstructureModel"],
                    kineticsModel=preset["kineticsModel"],
                    wallReactionMode=wall_mode,
                    overcoatModel=overcoat_mode,
                    **_M1_FROZEN_KWARGS,
                )
                cfg = base_cfg.model_copy(update={"initialDensity": rho0})
            else:
                base_cfg = Config(
                    diameter=d_tube, height=h_tube, layout="single", layers=1, thickness=15.0, gap=5.0,
                    initialDensity=0.10, fiberDensity=rho_f, fiberRadiusUm=rf_um,
                    route="bottom", gas="methane", carrier="nitrogen", fraction=100.0, flow=0.270,
                    temperature=min(t_c, 1300.0), pressure=p_felt_kpa, hours=hrs,
                    heatingMode="resistance", solverMode="axisymmetric", gridResolution=grid, macroSteps=macro_steps,
                    inletRadiusMm=0.0, outletRadiusMm=0.0, inletOpeningMm=d_tube / 2.0, outletOpeningMm=d_tube / 2.0,
                    fiberOrientation="isotropic",
                    microstructureModel=preset["microstructureModel"],
                    kineticsModel=preset["kineticsModel"],
                    wallReactionMode=wall_mode,
                    overcoatModel=overcoat_mode,
                    **_M1_FROZEN_KWARGS,
                )
                cfg = base_cfg.model_copy(update={"initialDensity": rho0, "temperature": t_c})
            mesh = build_axisymmetric_grid(cfg, objs_pocket, bare_dimensions=dims)
            res = run_simulation(cfg, objs_pocket, cancel_event=cancel_event, isothermal_grid=mesh)
            elapsed = time.perf_counter() - t0

            rho_pred = float(res["frames"][-1]["mean"])
            eps_pred = float(res["frames"][-1]["porosity"])
            drho_pred = rho_pred - rho0
            drho_exp = float(c["rhoExpGcm3"]) - rho0
            rel_err = (drho_pred - drho_exp) / drho_exp * 100.0
            errs_all3.append(rho_pred - float(c["rhoExpGcm3"]))
            if not c["outOfWindow"]:
                errs_in_scope.append(rho_pred - float(c["rhoExpGcm3"]))

            na = res["diagnostics"]["numericalAudit"]
            sc = na.get("speciesConvergence") or {}
            failed_steps = int(sc.get("failedSteps", 0))
            c_imb = na.get("carbonImbalancePct")
            soot_pct = round(float(na.get("sootCarbonLossPct") or 0.0), 4)
            wall_pct = round(float(na.get("wallDepositionPct") or 0.0), 4)
            c_imbs.append(c_imb)
            soot_losses.append(soot_pct)
            wall_deps.append(wall_pct)
            if is_pah_preset:
                pah_ppms.append(float(na.get("outletPahPpm") or 0.0))
            if is_m9_methane_preset:
                light_pah_ppms.append(float(na.get("outletLightPahPpm") or 0.0))
            felt_entry: dict[str, Any] = {
                "caseId": c["id"],
                "subBenchmark": "3B-rayon-felt",
                "T_C": t_c,
                "hours": hrs,
                "outOfWindow": bool(c["outOfWindow"]),
                "rho0": rho0,
                "rhoExpGcm3": c["rhoExpGcm3"],
                "rhoPredGcm3": round(rho_pred, 4),
                "deltaRhoRelErrPct": round(rel_err, 2),
                "finalPorosityPct": round(eps_pred, 2),
                "sootCarbonLossPct": soot_pct,
                "wallDepositionPct": wall_pct,
                "failedSteps": failed_steps,
                "carbonImbalancePct": c_imb,
                "elapsedSec": round(elapsed, 3),
            }
            if overcoat_mode == "external-crust":
                oc = res["diagnostics"].get("overcoat") or {}
                felt_entry["overcoatMeanUm"] = round(float(oc.get("meanThicknessUm") or 0.0), 4)
                felt_entry["sealedExternalAreaFractionPct"] = round(float(oc.get("sealedExternalAreaFractionPct") or 0.0), 2)
            felt_rows.append(felt_entry)
            pred_txt = f"{rho_pred:.4f} g/cm³"
            if overcoat_mode == "external-crust":
                pred_txt += f" · oc {felt_entry['overcoatMeanUm']:.2f} µm"
            display_cases.append({
                "caseId": c["id"],
                "condition": f"{t_c:.0f} °C, 20 Torr, 0.27 SLM CH4, {hrs:.0f} h{' (OOW)' if c['outOfWindow'] else ''}",
                "metricLabel": "Rayon felt density",
                "observed": f"{c['rhoExpGcm3']:.3f} g/cm³",
                "predicted": pred_txt,
                "error": f"{rel_err:+.1f}% Δρ",
                "sootCarbonLossPct": soot_pct,
                "wallDepositionPct": wall_pct,
                "failedSteps": failed_steps,
                "carbonImbalancePct": c_imb,
                "elapsedSec": round(elapsed, 3),
                "outOfWindow": bool(c["outOfWindow"]),
            })

        in_scope_rmse = round(float(np.sqrt(np.mean(np.square(errs_in_scope)))), 4)
        all3_rmse = round(float(np.sqrt(np.mean(np.square(errs_all3)))), 4)
        felt_1300 = next(r for r in felt_rows if r["caseId"] == "Felt-1300C-18h")
        felt_1400 = next(r for r in felt_rows if r["caseId"] == "Felt-1400C-15h")
        max_soot_pct = round(max(soot_losses), 4) if soot_losses else 0.0
        max_wall_pct = round(max(wall_deps), 4) if wall_deps else 0.0
        all_cases = axial_bundle["conditions"] + felt_rows
        total_failed = sum(r["failedSteps"] for r in all_cases)
        total_elapsed = round(sum(r["elapsedSec"] for r in all_cases), 3)
        primary_metrics = [
            {"key": "felt1300C", "label": "Felt 1300 °C ρ (Exp 1.245)", "value": felt_1300["rhoPredGcm3"], "unit": "g/cm³"},
            {"key": "feltInScopeRmse", "label": "Felt In-Scope RMSE", "value": in_scope_rmse, "unit": "g/cm³"},
            {"key": "axial45Rmse", "label": "Axial 45-Pt RMSE", "value": axial_bundle["all45PtsRmseUmH"], "unit": "µm/h"},
        ]
        if preset["kineticsModel"] in HIGH_T_METHANE_KINETICS_MODELS or wall_mode != "off":
            primary_metrics.extend([
                {"key": "felt1400C", "label": "Felt 1400 °C ρ (Exp 0.972)", "value": felt_1400["rhoPredGcm3"], "unit": "g/cm³"},
                {"key": "maxSootLoss", "label": "Max Soot Carbon Loss", "value": max_soot_pct, "unit": "%"},
                {"key": "maxWallDep", "label": "Max Wall Deposition", "value": max_wall_pct, "unit": "%"},
            ])
        max_pah_ppm = round(max(pah_ppms), 4) if pah_ppms else None
        max_light_pah_ppm = round(max(light_pah_ppms), 4) if light_pah_ppms else None
        if is_pah_preset and max_pah_ppm is not None:
            primary_metrics.append(
                {"key": "maxPahPpm", "label": "Max Heavy-PAH (C₁₆H₁₀)", "value": max_pah_ppm, "unit": "ppm"}
            )
        if is_m9_methane_preset and max_light_pah_ppm is not None:
            primary_metrics.append(
                {"key": "maxLightPahPpm", "label": "Max Light-PAH (C₁₀H₈)", "value": max_light_pah_ppm, "unit": "ppm"}
            )
        sohda_summary: dict[str, Any] = {
            "modelPreset": preset["id"],
            "microstructureModel": preset["microstructureModel"],
            "kineticsModel": preset["kineticsModel"],
            "wallReactionMode": wall_mode,
            "skipped": False,
            "failedSteps": total_failed,
            "elapsedSec": total_elapsed,
            "feltInScope1100_1300RmseGcm3": in_scope_rmse,
            "feltAll3RmseGcm3": all3_rmse,
            "felt1300CPredGcm3": felt_1300["rhoPredGcm3"],
            "felt1400CPredGcm3": felt_1400["rhoPredGcm3"],
            "maxSootCarbonLossPct": max_soot_pct,
            "maxWallDepositionPct": max_wall_pct,
            "axialAll45PtsRmseUmH": axial_bundle["all45PtsRmseUmH"],
            "axialAll45PtsMaeUmH": axial_bundle["all45PtsMaeUmH"],
            "cases": all_cases,
            "feltCases": felt_rows,
            "axialConditions": axial_bundle["conditions"],
            "speciationPoints": axial_bundle["speciationPoints"],
            "displaySummary": {
                "primaryMetrics": primary_metrics,
                "failedSteps": total_failed,
                "maxCarbonImbalancePct": _max_finite(c_imbs),
                "elapsedSec": total_elapsed,
            },
            "displayCases": display_cases,
        }
        if is_pah_preset and max_pah_ppm is not None:
            sohda_summary["maxOutletPahPpm"] = max_pah_ppm
        if is_m9_methane_preset and max_light_pah_ppm is not None:
            sohda_summary["maxOutletLightPahPpm"] = max_light_pah_ppm
        if overcoat_mode == "external-crust":
            sohda_summary["overcoatModel"] = overcoat_mode
            sohda_summary["felt1400OvercoatUm"] = felt_1400["overcoatMeanUm"]
            primary_metrics.append(
                {"key": "felt1400OvercoatUm", "label": "Felt 1400 °C Overcoat (Exp 95.5)", "value": felt_1400["overcoatMeanUm"], "unit": "µm"}
            )
        model_summaries.append(sohda_summary)
    return {
        "sourceId": "sohda1997-tanso-methane",
        "split": "blind",
        "metadata": BLIND_DATASETS["sohda1997-tanso-methane"],
        "results": model_summaries,
        "presets": model_summaries,
    }


def _eval_burgio2014(
    presets: list[dict[str, Any]],
    grid: BlindGridResolution,
    cancel_event: Optional[threading.Event] = None,
) -> dict[str, Any]:
    d_tube = 300.0
    h_tube = 700.0
    p_kpa = 1.80
    flow_slm = 3.20
    rho0 = 0.36
    rho_f = 1.80
    eps0 = 1.0 - rho0 / rho_f  # 0.80
    rf_um = 3.5
    dims = _bare_dims(grid, (24, 56))
    macro_steps = 2 if grid == "fast" else 4

    felt = ArrangementObject(
        id="burgio2014-pan-felt",
        kind="felt",
        shape="cylinder",
        role="porous",
        material="carbon-felt",
        x=0.0,
        y=0.0,
        z=0.0,
        diameter=50.0,
        thickness=15.0,
    )
    objs = [felt]

    model_summaries: list[dict[str, Any]] = []
    for preset in presets:
        _check_blind_cancel(cancel_event)
        if "methane" not in preset.get("supportedGases", []):
            model_summaries.append(_make_skipped_preset_row(preset, "methane"))
            continue
        micro_model = preset["microstructureModel"]
        kin_model = preset["kineticsModel"]
        wall_mode = preset.get("wallReactionMode", "off")
        overcoat_mode = preset.get("overcoatModel", "off")
        eps_floor = effective_closure_porosity(micro_model, "isotropic")
        case_rows: list[dict[str, Any]] = []
        display_cases: list[dict[str, Any]] = []
        inner_errs: list[float] = []
        outer_errs: list[float] = []
        c_imbs: list[float | None] = []

        for r in _BURGIO2014_RUNS:
            _check_blind_cancel(cancel_event)
            t_c = float(r["T_C"])
            hrs = float(r["hours"])
            t0 = time.perf_counter()
            cfg = Config(
                diameter=d_tube,
                height=h_tube,
                layout="single",
                layers=1,
                thickness=15.0,
                gap=10.0,
                initialDensity=rho0,
                fiberDensity=rho_f,
                fiberRadiusUm=rf_um,
                route="top",
                gas="methane",
                carrier="hydrogen",
                fraction=25.0,
                flow=flow_slm,
                temperature=t_c,
                pressure=p_kpa,
                hours=hrs,
                heatingMode="resistance",
                solverMode="axisymmetric",
                gridResolution=grid,
                macroSteps=macro_steps,
                inletOpeningMm=d_tube / 2.0,
                outletOpeningMm=d_tube / 2.0,
                inletRadiusMm=0.0,
                outletRadiusMm=0.0,
                fiberOrientation="isotropic",
                microstructureModel=micro_model,
                kineticsModel=kin_model,
                wallReactionMode=wall_mode,
                overcoatModel=overcoat_mode,
                **_M1_FROZEN_KWARGS,
            )
            mesh = build_axisymmetric_grid(cfg, objs, bare_dimensions=dims)
            res = run_simulation(cfg, objs, cancel_event=cancel_event, isothermal_grid=mesh)
            elapsed = time.perf_counter() - t0

            rho_grid, x_mm, y_mm = _extract_stage_density_grid(res, -1)
            if overcoat_mode == "external-crust" and rho_grid.shape == (mesh.ny, 2 * mesh.nr):
                sub = rho_grid[:, mesh.nr:][mesh.region == POROUS]
            else:
                r_mask = np.abs(x_mm) <= 25.0
                half_y = max(7.5, 0.5 * (h_tube / float(mesh.ny)) + 0.5)
                y_mask = (y_mm >= -half_y) & (y_mm <= half_y)
                sub_raw = rho_grid[np.ix_(y_mask, r_mask)]
                sub = sub_raw[sub_raw > 1.0e-6]
                if sub.size == 0:
                    sub = rho_grid[:, r_mask]
                    sub = sub[sub > 1.0e-6]
            rho_mean = float(res["frames"][-1]["mean"])
            rho_outer = float(np.percentile(sub, 95)) if sub.size else rho_mean
            rho_inner = float(np.percentile(sub, 10)) if sub.size else rho_mean

            def _to_rate_um_h(rho_val: float) -> float:
                eps_end = max(eps_floor, eps0 - max(rho_val - rho0, 0.0) / 2.10)
                rf_end = rf_um * math.sqrt(max(math.log(eps_end) / math.log(eps0), 1.0))
                return (rf_end - rf_um) / hrs

            r_out = _to_rate_um_h(rho_outer)
            r_in = _to_rate_um_h(rho_inner)
            exp_in = float(r["innerRateUmH"])
            exp_out = float(r["outerRateUmH"])
            inner_errs.append(r_in - exp_in)
            outer_errs.append(r_out - exp_out)

            na = res["diagnostics"]["numericalAudit"]
            sc = na.get("speciesConvergence") or {}
            failed_steps = int(sc.get("failedSteps", 0))
            c_imb = na.get("carbonImbalancePct")
            c_imbs.append(c_imb)
            pred_ratio = round(r_out / max(r_in, 1.0e-6), 2)
            burgio_case: dict[str, Any] = {
                "caseId": r["id"],
                "T_C": t_c,
                "hours": hrs,
                "P_kPa": p_kpa,
                "flowSlm": flow_slm,
                "expInnerUmH": exp_in,
                "expOuterUmH": exp_out,
                "expOuterOverInner": float(r["outerOverInner"]),
                "predInnerUmH": round(r_in, 4),
                "predOuterUmH": round(r_out, 4),
                "predOuterOverInner": pred_ratio,
                "finalMeanDensityGcm3": round(rho_mean, 4),
                "sootCarbonLossPct": round(float(na.get("sootCarbonLossPct") or 0.0), 4),
                "wallDepositionPct": round(float(na.get("wallDepositionPct") or 0.0), 4),
                "failedSteps": failed_steps,
                "carbonImbalancePct": c_imb,
                "elapsedSec": round(elapsed, 3),
            }
            if overcoat_mode == "external-crust":
                oc = res["diagnostics"].get("overcoat") or {}
                oc_mean_um = float(oc.get("meanThicknessUm") or 0.0)
                oc_max_um = float(oc.get("maxThicknessUm") or 0.0)
                oc_sealed_pct = float(oc.get("sealedExternalAreaFractionPct") or 0.0)
                outer_comb_um_h = r_out + oc_mean_um / hrs
                outer_comb_ratio = round(outer_comb_um_h / max(r_in, 1.0e-6), 2)
                burgio_case["outerCombinedUmH"] = round(outer_comb_um_h, 4)
                burgio_case["outerCombinedMaxUmH"] = round(r_out + oc_max_um / hrs, 4)
                burgio_case["overcoatMeanUm"] = round(oc_mean_um, 4)
                burgio_case["sealedExternalAreaFractionPct"] = round(oc_sealed_pct, 2)
                burgio_case["predOuterCombinedOverInner"] = outer_comb_ratio
            case_rows.append(burgio_case)
            pred_txt = f"{r_in:.4f} / {r_out:.4f} µm/h ({pred_ratio:.2f}x)"
            if overcoat_mode == "external-crust":
                pred_txt += (
                    f" · comb {burgio_case['outerCombinedUmH']:.4f} µm/h"
                    f" ({burgio_case['predOuterCombinedOverInner']:.2f}x,"
                    f" oc {burgio_case['overcoatMeanUm']:.2f} µm)"
                )
            display_cases.append({
                "caseId": r["id"],
                "condition": f"{t_c:.0f} °C, 1.8 kPa, 25% CH4/75% H2, 3.2 SLM, {hrs:.0f} h (ID 300 mm)",
                "metricLabel": "Inner / Outer PyC rate",
                "observed": f"{exp_in:.2f} / {exp_out:.2f} µm/h ({r['outerOverInner']:.1f}x)",
                "predicted": pred_txt,
                "error": f"{r_in - exp_in:+.3f} / {r_out - exp_out:+.3f} µm/h",
                "failedSteps": failed_steps,
                "carbonImbalancePct": c_imb,
                "elapsedSec": round(elapsed, 3),
                "outOfWindow": False,
            })

        inner_mae = round(float(np.mean(np.abs(inner_errs))), 4)
        outer_mae = round(float(np.mean(np.abs(outer_errs))), 4)
        cvi3 = next(c for c in case_rows if c["caseId"] == "CVI3")
        total_failed = sum(c["failedSteps"] for c in case_rows)
        total_elapsed = round(sum(c["elapsedSec"] for c in case_rows), 3)
        burgio_primary_metrics = [
            {"key": "innerMae", "label": "3-Run Inner Rate MAE", "value": inner_mae, "unit": "µm/h"},
            {"key": "outerMae", "label": "3-Run Outer Rate MAE", "value": outer_mae, "unit": "µm/h"},
            {"key": "cvi3Outer", "label": "CVI3 1300 °C Outer (Exp 0.70)", "value": cvi3["predOuterUmH"], "unit": "µm/h"},
            {"key": "cvi3Ratio", "label": "CVI3 O/I Ratio (Exp 35x)", "value": cvi3["predOuterOverInner"], "unit": "x"},
        ]
        burgio_summary: dict[str, Any] = {
            "modelPreset": preset["id"],
            "microstructureModel": micro_model,
            "kineticsModel": kin_model,
            "wallReactionMode": wall_mode,
            "skipped": False,
            "failedSteps": total_failed,
            "elapsedSec": total_elapsed,
            "innerRateMaeUmH": inner_mae,
            "outerRateMaeUmH": outer_mae,
            "cvi3OuterPredUmH": cvi3["predOuterUmH"],
            "cvi3OuterOverInnerPred": cvi3["predOuterOverInner"],
            "cases": case_rows,
            "displaySummary": {
                "primaryMetrics": burgio_primary_metrics,
                "failedSteps": total_failed,
                "maxCarbonImbalancePct": _max_finite(c_imbs),
                "elapsedSec": total_elapsed,
            },
            "displayCases": display_cases,
        }
        if overcoat_mode == "external-crust":
            burgio_summary["overcoatModel"] = overcoat_mode
            burgio_summary["cvi3OuterCombinedUmH"] = cvi3["outerCombinedUmH"]
            burgio_summary["cvi3OvercoatMeanUm"] = cvi3["overcoatMeanUm"]
            burgio_summary["cvi3OuterCombinedOverInner"] = cvi3["predOuterCombinedOverInner"]
            burgio_primary_metrics.extend([
                {"key": "cvi3OuterCombined", "label": "CVI3 Outer Combined (Exp 0.70)", "value": cvi3["outerCombinedUmH"], "unit": "µm/h"},
                {"key": "cvi3OvercoatMean", "label": "CVI3 Overcoat Mean", "value": cvi3["overcoatMeanUm"], "unit": "µm"},
                {"key": "cvi3CombinedRatio", "label": "CVI3 Combined O/I (Exp 35x)", "value": cvi3["predOuterCombinedOverInner"], "unit": "x"},
            ])
        model_summaries.append(burgio_summary)
    return {
        "sourceId": "burgio2014-enea-pilot-methane",
        "split": "blind",
        "metadata": BLIND_DATASETS["burgio2014-enea-pilot-methane"],
        "results": model_summaries,
        "presets": model_summaries,
    }


def _eval_sohda1998(
    presets: list[dict[str, Any]],
    grid: BlindGridResolution,
    cancel_event: Optional[threading.Event] = None,
) -> dict[str, Any]:
    h_tube = 220.0
    t_c = 1300.0
    block = ArrangementObject(
        id="sohda98-block",
        kind="baffle",
        shape="cylinder",
        role="solid",
        material="graphite",
        x=0.0,
        y=0.0,
        z=0.0,
        diameter=56.0,
        thickness=220.0,
    )

    # Cache by (kineticsModel, wallReactionMode) since empty annular channel has no porous felt dependence
    gap_cache: dict[tuple[str, str], dict[str, Any]] = {}

    def _run_gap_sweep(kin_id: str, micro_id: str, wall_mode: str) -> dict[str, Any]:
        cache_key = (kin_id, wall_mode)
        if cache_key in gap_cache:
            return gap_cache[cache_key]
        case_rows: list[dict[str, Any]] = []
        errs_all: list[float] = []
        errs_9: list[float] = []
        errs_15: list[float] = []
        is_m7_pah_run = is_m7_pah_kinetics(kin_id)
        is_m9_methane_run = is_m9_methane_kinetics(kin_id)

        for item in _SOHDA1998_GAP_CASES:
            _check_blind_cancel(cancel_event)
            d_tube = float(item["tubeIdMm"])
            flow_slm = float(item["flowSlm"])
            p_kpa = float(item["P_kPa"])
            t0 = time.perf_counter()
            if kin_id in HIGH_T_METHANE_KINETICS_MODELS:
                cfg = Config(
                    diameter=d_tube, height=h_tube, layout="single", layers=1, thickness=20.0, gap=5.0,
                    initialDensity=0.20, fiberDensity=1.80, fiberRadiusUm=3.5,
                    route="bottom", gas="methane", carrier="nitrogen", fraction=100.0, flow=flow_slm,
                    temperature=t_c, pressure=p_kpa, hours=10.0,
                    heatingMode="resistance", solverMode="axisymmetric", gridResolution=grid, macroSteps=4,
                    inletRadiusMm=0.0, outletRadiusMm=0.0, inletOpeningMm=d_tube / 2.0, outletOpeningMm=d_tube / 2.0,
                    microstructureModel=micro_id, kineticsModel=kin_id, wallReactionMode=wall_mode,
                    **_M1_FROZEN_KWARGS,
                )
            else:
                base_cfg = Config(
                    diameter=d_tube, height=h_tube, layout="single", layers=1, thickness=20.0, gap=5.0,
                    initialDensity=0.20, fiberDensity=1.80, fiberRadiusUm=3.5,
                    route="bottom", gas="methane", carrier="nitrogen", fraction=100.0, flow=flow_slm,
                    temperature=t_c, pressure=max(p_kpa, 1.0), hours=10.0,
                    heatingMode="resistance", solverMode="axisymmetric", gridResolution=grid, macroSteps=4,
                    inletRadiusMm=0.0, outletRadiusMm=0.0, inletOpeningMm=d_tube / 2.0, outletOpeningMm=d_tube / 2.0,
                    microstructureModel=micro_id, kineticsModel=kin_id, wallReactionMode=wall_mode,
                    **_M1_FROZEN_KWARGS,
                )
                cfg = base_cfg.model_copy(update={"pressure": p_kpa})
            # 1 mm-aligned standard radial mesh (nr=37 for ID=74 mm, nr=43 for ID=86 mm) puts a grid face cleanly at r=28.0 mm
            case_dims = _bare_dims(grid, (int(round(d_tube / 2.0)), 60))
            mesh = build_axisymmetric_grid(cfg, [block], bare_dimensions=case_dims)
            ny, nr = mesh.ny, mesh.nr
            T_K = np.full((ny, nr), t_c + 273.15, dtype=np.float64)
            eps_init = np.ones((ny, nr), dtype=np.float64)
            gas = mixture_gas_properties(T_K, p_kpa * 1000.0, cfg.gas, cfg.carrier, cfg.fraction)
            micro = felt_microstructure(
                eps_init, 1.0, T_K, gas, cfg.gas, 3.5e-6, 0.0,
                model=cfg.microstructureModel, fiber_orientation=cfg.fiberOrientation,
            )
            flow_res = solve_flow_2d(
                cfg, mesh, gas, micro.kappa, T_K, max_iters=6,
                kappa_radial=micro.kappa_radial, kappa_axial=micro.kappa_axial,
            )
            j_zero = np.zeros((ny, nr), dtype=np.float64)
            sp_res = solve_species_2d(
                cfg, mesh, gas, micro, T_K, flow_res.ur_face, flow_res.uy_face, j_zero,
                cancel_event=cancel_event,
            )
            elapsed = time.perf_counter() - t0

            y_mid_idx = int(np.argmin(np.abs(mesh.y_centers)))
            gas_cols = np.where((mesh.region[y_mid_idx, :] == GAS) & (mesh.r_centers * 1000.0 >= 28.0))[0]
            if gas_cols.size == 0:
                gas_cols = np.where(mesh.region[y_mid_idx, :] == GAS)[0]
            wall_col = int(gas_cols[0]) if gas_cols.size > 0 else int(np.argmin(np.abs(mesh.r_centers * 1000.0 - 28.5)))
            if sp_res.r_wall_flux_m2 is not None:
                r_flux = sp_res.r_wall_flux_m2
            else:
                zero_mask = np.zeros((ny, nr), dtype=bool)
                kin = _reaction_rates(cfg, T_K, micro, j_zero, porous_mask=zero_mask)
                ones_p = np.ones((ny, nr), dtype=np.float64)
                d_eff6_r_wall = m7_pyrene_diffusivity(cfg, micro, T_K)[1] if is_m7_pah_run else None
                terms = _surface_terms(
                    cfg, micro, ones_p, zero_mask, 0.01,
                    sp_res.c1, sp_res.c2, sp_res.c3, sp_res.c4, sp_res.c5, kin,
                    d_eff6_r=d_eff6_r_wall,
                )
                r_flux = (
                    terms["base1"] * 1.0 * kin["k_s1"] * sp_res.c1
                    + terms["base2"] * 2.0 * kin["k_s2"] * sp_res.c2
                    + terms["base5"] * 2.0 * kin["k_s5"] * sp_res.c5
                    + terms["base3"] * 6.0 * kin["k_s3"] * sp_res.c3
                )
                if sp_res.c6 is not None and "k_s6" in kin:
                    r_flux = r_flux + terms["base3"] * 16.0 * kin["k_s6"] * sp_res.c6
            v_um_h = r_flux[:, wall_col] * (M_CARBON / RHO_PYC) * 3600.0 * 1.0e6
            pred_center = float(v_um_h[y_mid_idx])
            gas_rows = mesh.region[:, wall_col] == GAS
            pred_peak = float(np.max(v_um_h[gas_rows])) if np.any(gas_rows) else pred_center
            exp_center = float(item["expCenterRateUmH"])
            err = pred_center - exp_center
            errs_all.append(err)
            if item["gapMm"] == 9.0:
                errs_9.append(err)
            else:
                errs_15.append(err)
            conv = sp_res.convergence or {}
            failed = 0 if conv.get("converged", False) else 1
            entry: dict[str, Any] = {
                "caseId": item["id"],
                "gapMm": item["gapMm"],
                "tubeIdMm": d_tube,
                "flowSlm": flow_slm,
                "P_torr": item["P_torr"],
                "P_kPa": p_kpa,
                "expCenterRateUmH": exp_center,
                "predCenterRateUmH": round(pred_center, 3),
                "predPeakRateUmH": round(pred_peak, 3),
                "errUmH": round(err, 3),
                "sootCarbonLossPct": round(float(sp_res.soot_carbon_loss_pct), 4),
                "wallDepositionPct": round(float(sp_res.wall_deposition_pct), 4),
                "failedSteps": failed,
                "carbonImbalancePct": sp_res.instantaneous_carbon_imbalance_pct,
                "elapsedSec": round(elapsed, 3),
            }
            if is_m7_pah_run or is_m9_methane_run:
                entry["outletPahPpm"] = round(float(sp_res.outlet_pah_ppm), 4)
            if is_m9_methane_run:
                entry["outletLightPahPpm"] = round(float(sp_res.outlet_light_pah_ppm or 0.0), 4)
            case_rows.append(entry)

        r9_10 = next(c for c in case_rows if c["caseId"] == "G9-10Torr")["predCenterRateUmH"]
        r15_10 = next(c for c in case_rows if c["caseId"] == "G15-10Torr")["predCenterRateUmH"]
        out = {
            "cases": case_rows,
            "all7RmseUmH": round(float(np.sqrt(np.mean(np.square(errs_all)))), 3),
            "gap9mmRmseUmH": round(float(np.sqrt(np.mean(np.square(errs_9)))), 3),
            "gap15mmRmseUmH": round(float(np.sqrt(np.mean(np.square(errs_15)))), 3),
            "pred10TorrRatio15Over9": round(r15_10 / max(r9_10, 1.0e-6), 2),
        }
        gap_cache[cache_key] = out
        return out

    model_summaries: list[dict[str, Any]] = []
    for preset in presets:
        _check_blind_cancel(cancel_event)
        if "methane" not in preset.get("supportedGases", []):
            model_summaries.append(_make_skipped_preset_row(preset, "methane"))
            continue
        wall_mode = preset.get("wallReactionMode", "off")
        overcoat_mode = preset.get("overcoatModel", "off")
        bundle = _run_gap_sweep(preset["kineticsModel"], preset["microstructureModel"], wall_mode)
        case_rows = bundle["cases"]
        display_cases = [
            {
                "caseId": c["caseId"],
                "condition": f"1300 °C, gap {c['gapMm']:.0f} mm (ID {c['tubeIdMm']:.0f} mm), {c['flowSlm']*1000:.0f} sccm, {c['P_torr']:.0f} Torr",
                "metricLabel": "Mid-height wall PyC rate",
                "observed": f"{c['expCenterRateUmH']:.2f} µm/h",
                "predicted": f"{c['predCenterRateUmH']:.3f} µm/h (peak {c['predPeakRateUmH']:.2f})",
                "error": f"{c['errUmH']:+.3f} µm/h",
                "sootCarbonLossPct": c["sootCarbonLossPct"],
                "wallDepositionPct": c["wallDepositionPct"],
                "failedSteps": c["failedSteps"],
                "carbonImbalancePct": c["carbonImbalancePct"],
                "elapsedSec": c["elapsedSec"],
                "outOfWindow": False,
            }
            for c in case_rows
        ]
        total_failed = sum(c["failedSteps"] for c in case_rows)
        total_elapsed = round(sum(c["elapsedSec"] for c in case_rows), 3)
        c_imbs = [c["carbonImbalancePct"] for c in case_rows]
        max_soot = round(max(float(c["sootCarbonLossPct"]) for c in case_rows), 4)
        max_wall = round(max(float(c["wallDepositionPct"]) for c in case_rows), 4)
        sohda98_summary: dict[str, Any] = {
            "modelPreset": preset["id"],
            "microstructureModel": preset["microstructureModel"],
            "kineticsModel": preset["kineticsModel"],
            "wallReactionMode": wall_mode,
            "skipped": False,
            "failedSteps": total_failed,
            "elapsedSec": total_elapsed,
            "all7RmseUmH": bundle["all7RmseUmH"],
            "gap9mmRmseUmH": bundle["gap9mmRmseUmH"],
            "gap15mmRmseUmH": bundle["gap15mmRmseUmH"],
            "pred10TorrRatio15Over9": bundle["pred10TorrRatio15Over9"],
            "maxSootCarbonLossPct": max_soot,
            "maxWallDepositionPct": max_wall,
            "cases": case_rows,
            "displaySummary": {
                "primaryMetrics": [
                    {"key": "all7Rmse", "label": "All-7 Gap RMSE", "value": bundle["all7RmseUmH"], "unit": "µm/h"},
                    {"key": "gap9Rmse", "label": "9 mm Gap RMSE", "value": bundle["gap9mmRmseUmH"], "unit": "µm/h"},
                    {"key": "gap15Rmse", "label": "15 mm Gap RMSE", "value": bundle["gap15mmRmseUmH"], "unit": "µm/h"},
                    {"key": "ratio10T", "label": "10 Torr 15/9 mm Ratio (Exp 1.96x)", "value": bundle["pred10TorrRatio15Over9"], "unit": "x"},
                ],
                "failedSteps": total_failed,
                "maxCarbonImbalancePct": _max_finite(c_imbs),
                "elapsedSec": total_elapsed,
            },
            "displayCases": display_cases,
        }
        if overcoat_mode != "off":
            sohda98_summary["overcoatModel"] = overcoat_mode
        model_summaries.append(sohda98_summary)
    return {
        "sourceId": "sohda1998-tanso-part2-gap-flow",
        "split": "blind",
        "metadata": BLIND_DATASETS["sohda1998-tanso-part2-gap-flow"],
        "results": model_summaries,
        "presets": model_summaries,
    }


def list_blind_datasets() -> dict[str, Any]:
    """Return read-only catalog of all independent peer-reviewed blind validation datasets."""
    return {
        "status": "ok",
        "protocol": BlindProtocolVersion,
        "catalogVersion": BlindCatalogVersion,
        "split": "blind",
        "scored": False,
        "scorecard": None,
        "frozenParameters": True,
        "zeroFitting": True,
        "datasetCount": len(BLIND_DATASETS),
        "datasets": list(BLIND_DATASETS.values()),
        "frozenModelPresets": list(FROZEN_BLIND_MODEL_PRESETS.values()),
        "excludedCandidates": EXCLUDED_BLIND_CANDIDATES,
        "gapLedger": INDEPENDENT_GT_GAP_LEDGER,
        "note": (
            "Read-only independent international-journal blind validation split (8 datasets, 55 cases, 138 spatial readings). "
            "Strictly excluded from CVI-7/1 scoring and any inverse parameter fitting; "
            "all runs execute frozen nominal models (kineticScale=1.0, M1 adaptive)."
        ),
    }


def run_blind_validation(
    dataset_ids: Optional[list[str]] = None,
    model_presets: Optional[list[str]] = None,
    grid: BlindGridResolution = "standard",
    cancel_event: Optional[threading.Event] = None,
) -> dict[str, Any]:
    """Execute frozen-parameter blind validation on selected independent peer-reviewed datasets."""
    _check_blind_cancel(cancel_event)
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
        "vignoles2012-lcts-propane": _eval_vignoles2012,
        "park1994-krict-propane": _eval_park1994,
        "sohda1997-tanso-methane": _eval_sohda1997,
        "burgio2014-enea-pilot-methane": _eval_burgio2014,
        "sohda1998-tanso-part2-gap-flow": _eval_sohda1998,
    }

    t0_all = time.perf_counter()
    dataset_results: list[dict[str, Any]] = []
    for ds_id in selected_datasets:
        _check_blind_cancel(cancel_event)
        dataset_results.append(evaluators[ds_id](presets, grid, cancel_event=cancel_event))
    return {
        "status": "ok",
        "protocol": BlindProtocolVersion,
        "catalogVersion": BlindCatalogVersion,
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
        "results": {ds["sourceId"]: ds for ds in dataset_results},
        "elapsedSec": round(time.perf_counter() - t0_all, 3),
    }
