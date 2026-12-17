"""Phase M7-B 6-Species Heavy-PAH (Pyrene C16H10) + Pure PAH-Dimerization Soot Kinetics (`m7-high-t-pah-soot`).

Canonical zero-fitting closure: `P6-pure-pah`.
Zero runtime dependency on Cantera: embeds static Cantera 3.1.0 CRECK CVICVD_2210
(Serse et al., Carbon Trends 11:100263, 2023, DOI: 10.1016/j.cartre.2023.100263) lookup tables
alongside GRI-Mech 3.0 (Smith et al. 1999), Norinaga & Deutschmann (2007/2008), Appel, Bockhorn
& Frenklach (ABF 2000), Frenklach & Wang (1991), Pejpichestakul et al. (2019), Leung, Lindstedt
& Jones (LLJ 1991), Becker & Huttinger (1998), and Li et al. (2007/2008).

Stateless and thread-safe: zero global mutable state.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from .m6_methane_kinetics import (
    LLJ_A2_M05_S,
    LLJ_CA_COAG,
    LLJ_RHO_SOOT,
    LLJ_TA2_K,
    gas_kinetic_collision_vel,
)
from .m7_dual_scale import _CMT_YARN_TRANSVERSE
from .materials import (
    R_GAS,
    SPECIES_DB,
    SpeciesProps,
    _ORIENTATION_TS_MAP,
    _ts_bosanquet_deff,
    fuller_binary_diffusivity,
)

# =============================================================================
# 1. VERBATIM PRIMARY-LITERATURE & STATIC CANTERA CRECK CVICVD_2210 CONSTANTS
#    (Zero runtime Cantera dependency!)
# =============================================================================

# Heavy PAH surrogate: Pyrene (A4, C16H10)
PYRENE_MOLAR_MASS: float = 0.202255          # kg/mol (IUPAC C16H10)
PYRENE_FULLER_V: float = 204.30              # Fuller-Ensley-Giddings (1969): 16*15.9 + 10*2.31 - 4*18.3
PYRENE_LJ_DIAMETER_M: float = 7.24e-10       # Wang & Frenklach (1994), Combust. Flame 96:163; ABF (2000); CRECK TRAN
ABF_VDW_ENHANCEMENT: float = 2.2             # Harris & Kennedy (1988); Frenklach & Wang (1991); ABF (2000)
PYRENE_SPECIES = SpeciesProps(
    "C16H10", PYRENE_MOLAR_MASS, 6.0e-6, 293.15, 360.0, 0.008, 1.25, 950.0, 1.60, PYRENE_FULLER_V,
)

# Exact CRECK CVICVD_2210 neutral pyrene dimerization: 2 C16H10 => BIN1/BIN2
# Verbatim from CVICVD_2210.cki (Serse et al., Carbon Trends 11:100263, 2023;
# Pejpichestakul et al., Combust. Flame 205:135-146, 2019):
#   k_dim(T) = 1.1206e3 * T^0.5 [m^3/(mol*s)]  (4.445e4 m^3/(mol*s) at 1573.15 K)
CRECK_PYRENE_DIMER_A_M3_MOL_S: float = 1.1206e3

# Exact CRECK CVICVD_2210.surface (Serse et al. 2023) PAH vs benzene surface dehydrogenation ratio:
#   Group 10 (C10H8(1)(S) => 10 C(B) + 6 H(S) + H2): A=2.51e13 s^-1, Ea=59034 cal/mol
#   Group 8  (C6H6(S) => C6H5.(S) + H):              A=2.60e14 s^-1, Ea=77100 cal/mol
#   k_s6_raw / k_s3_raw = (2.51e13 / 2.60e14) * exp((77100 - 59034) * 4.184 / (R * T))
CRECK_SURF_PAH_RATIO_A: float = 2.51e13 / 2.60e14
CRECK_SURF_PAH_DELTA_EA_J_MOL: float = (77100.0 - 59034.0) * 4.184

# Static Cantera 3.1.0 CRECK CVICVD_2210 (452 sp, 24041 rxns) isothermal lookup tables:
# (a) Isolated C6H6 unimolecular/radical ring-growth disappearance rate K_C6_BASE(T, P) [1/s]
#     at reference composition x_C6H6=1e-3, x_C2H2=1e-3, x_H2=0.30, balance N2
CRECK_T_K = np.array(
    [1073.15, 1173.15, 1273.15, 1343.15, 1373.15, 1423.15, 1473.15, 1523.15, 1573.15, 1623.15, 1673.15, 1723.15],
    dtype=np.float64,
)
CRECK_P_KPA = np.array([0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 20.0, 30.0, 60.0, 100.0], dtype=np.float64)
CRECK_LOG_P = np.log(CRECK_P_KPA)
CRECK_K_C6_BASE = np.array([
    [1.8143e-07, 1.8924e-07, 2.0854e-07, 2.9074e-07, 5.0717e-07, 1.2488e-06, 4.1144e-06, 9.0775e-06, 3.8945e-05, 1.1891e-04],  # 800 C
    [1.4210e-05, 1.4953e-05, 1.6573e-05, 2.2142e-05, 3.3466e-05, 6.2964e-05, 1.4998e-04, 2.7496e-04, 8.8183e-04, 2.3992e-03],  # 900 C
    [4.1045e-04, 4.5775e-04, 5.5336e-04, 8.4722e-04, 1.3580e-03, 2.3916e-03, 4.3990e-03, 6.3095e-03, 1.2375e-02, 2.2204e-02],  # 1000 C
    [3.7893e-03, 4.6167e-03, 5.9162e-03, 8.8414e-03, 1.2471e-02, 1.7352e-02, 2.3344e-02, 2.7572e-02, 3.7399e-02, 4.6950e-02],  # 1070 C
    [1.2340e-02, 1.5328e-02, 1.9117e-02, 2.5063e-02, 3.0124e-02, 3.5754e-02, 4.2752e-02, 4.7924e-02, 5.9493e-02, 7.0687e-02],  # 1100 C
    [9.2896e-02, 1.1733e-01, 1.3514e-01, 1.3798e-01, 1.3069e-01, 1.2618e-01, 1.3078e-01, 1.3836e-01, 1.6046e-01, 1.8789e-01],  # 1150 C
    [6.0913e-01, 7.6968e-01, 8.1219e-01, 7.0653e-01, 5.9644e-01, 5.1732e-01, 4.9247e-01, 5.0431e-01, 5.7083e-01, 6.7441e-01],  # 1200 C
    [3.1077e+00, 3.7868e+00, 3.8730e+00, 3.2371e+00, 2.6361e+00, 2.2041e+00, 2.0159e+00, 2.0223e+00, 2.2412e+00, 2.6293e+00],  # 1250 C
    [7.5243e+00, 9.7335e+00, 1.1529e+01, 1.2033e+01, 1.0783e+01, 9.1489e+00, 8.1602e+00, 8.0210e+00, 8.5506e+00, 9.6301e+00],  # 1300 C
    [1.5599e+01, 2.1463e+01, 2.7692e+01, 3.4175e+01, 3.5790e+01, 3.3919e+01, 3.1067e+01, 3.0254e+01, 3.1172e+01, 3.4150e+01],  # 1350 C
    [3.0890e+01, 4.3108e+01, 5.8668e+01, 8.0112e+01, 9.4122e+01, 1.0279e+02, 1.0338e+02, 1.0282e+02, 1.0570e+02, 1.1377e+02],  # 1400 C
    [6.1556e+01, 8.3808e+01, 1.1536e+02, 1.6744e+02, 2.1105e+02, 2.5586e+02, 2.8844e+02, 3.0159e+02, 3.2302e+02, 3.4896e+02],  # 1450 C
], dtype=np.float64)
CRECK_LOG_K_C6_BASE = np.log(CRECK_K_C6_BASE)

# (b) CRECK CVICVD_2210 H2 inhibition multiplier on C6H6 -> heavy PAH (normalized to x_H2 = 0.30)
CRECK_H2_AXIS = np.array([0.0, 0.05, 0.15, 0.3, 0.6, 0.9], dtype=np.float64)
CRECK_P_H2_REF = np.array([2.5, 30.0], dtype=np.float64)
CRECK_H2_CORR = np.array([
    # ip=0 (2.5 kPa)
    [
        [0.6053, 0.8508, 0.9524, 1.0000, 1.0385, 1.0602],
        [2.9553, 1.5773, 1.1500, 1.0000, 0.9181, 0.8917],
        [6.3978, 2.6410, 1.4372, 1.0000, 0.7480, 0.6570],
        [5.8199, 2.7480, 1.5173, 1.0000, 0.6745, 0.5500],
        [5.1972, 2.6019, 1.4972, 1.0000, 0.6678, 0.5350],
        [4.5368, 2.4189, 1.4560, 1.0000, 0.6762, 0.5389],
        [3.9820, 2.2579, 1.4139, 1.0000, 0.7000, 0.5706],
        [3.4105, 2.1943, 1.3933, 1.0000, 0.7458, 0.6357],
        [2.2873, 1.7588, 1.3036, 1.0000, 0.7531, 0.6471],
        [1.6558, 1.4310, 1.1890, 1.0000, 0.8112, 0.7121],
        [1.3546, 1.2579, 1.1251, 1.0000, 0.8600, 0.7764],
        [1.1655, 1.1346, 1.0718, 1.0000, 0.8997, 0.8359],
    ],
    # ip=1 (30.0 kPa)
    [
        [0.0716, 0.6492, 0.8986, 1.0000, 1.0405, 1.0294],
        [0.7466, 1.1149, 1.0895, 1.0000, 0.8657, 0.7535],
        [2.2582, 1.5209, 1.1811, 1.0000, 0.7973, 0.5555],
        [3.5540, 2.0656, 1.3882, 1.0000, 0.5911, 0.3183],
        [4.4066, 2.4522, 1.5213, 1.0000, 0.5324, 0.2898],
        [5.2529, 3.0093, 1.6699, 1.0000, 0.5166, 0.3178],
        [5.9697, 3.1257, 1.6933, 1.0000, 0.5670, 0.4043],
        [5.9141, 2.9947, 1.6604, 1.0000, 0.6146, 0.4913],
        [4.9509, 2.6515, 1.5190, 1.0000, 0.6789, 0.5715],
        [3.7947, 2.2901, 1.4267, 1.0000, 0.7266, 0.6333],
        [2.7569, 1.9092, 1.3309, 1.0000, 0.7639, 0.6737],
        [2.0389, 1.5945, 1.2377, 1.0000, 0.7981, 0.7091],
    ],
], dtype=np.float64).transpose(1, 0, 2)  # shape (12, 2, 6)

# (c) Pressure-invariant CRECK CVICVD_2210 CH4-pyrolysis HACA bimolecular rate k_HACA_16 [m^3/(mol*s)]
#     for C6H6 + 5 C2H2 -> C16H10 + 3 H2 across 0.5..30 kPa (1100..1450 C directly from CRECK,
#     800..1000 C extrapolated along exact 1100-1200 C Arrhenius slope Ea = 226 kJ/mol).
_HACA_T_K = np.array(
    [1073.15, 1173.15, 1273.15, 1373.15, 1473.15, 1573.15, 1623.15, 1673.15, 1723.15],
    dtype=np.float64,
)
_HACA_K16_HI = np.array([34.0, 131.0, 356.0, 488.0, 788.0, 1238.0], dtype=np.float64)
_SLOPE_LO = (math.log(131.0) - math.log(34.0)) / (1.0 / 1473.15 - 1.0 / 1373.15)
_HACA_K16_LO = np.array(
    [math.exp(math.log(34.0) + _SLOPE_LO * (1.0 / tk - 1.0 / 1373.15)) for tk in _HACA_T_K[:3]],
    dtype=np.float64,
)
CRECK_HACA_LOG_K16 = np.log(np.concatenate([_HACA_K16_LO, _HACA_K16_HI]))

M7_PAH_KINETICS_PROVENANCE: dict[str, Any] = {
    "modelId": "m7-high-t-pah-soot",
    "canonicalVariant": "P6-pure-pah",
    "zeroFitting": True,
    "runtimeCanteraRequired": False,
    "temperatureWindowC": [800.0, 1450.0],
    "pressureWindowKPa": [0.25, 100.0],
    "species": ["CH4", "C2H4", "C2H2", "C6H6", "C16H10", "H2", "C_soot", "N_soot"],
    "gasPhase": {
        "initiationAndC2": "Static Cantera GRI-Mech 3.0 12x10 (T,P) & 12x10x8 (T,P,r_H2) tables (inherited from M6-B)",
        "aromatization": "Norinaga & Deutschmann (2007/2008) Arrhenius-extended C2H2 -> C6H6",
        "pahGrowth": "Static Cantera 3.1.0 CRECK CVICVD_2210 (452 sp, 24041 rxns) C6H6 ring-growth + HACA C6H6 + 5 C2H2 -> C16H10 + 3 H2",
        "runtimeCanteraRequired": False,
    },
    "surfaceKinetics": {
        "c2AndBenzene": "Li & Deutschmann (2007/2008) collision-capped k_s2, k_s5, k_s3 + M3 LH theta",
        "heavyPah": "CRECK CVICVD_2210.surface Group 10 / Group 8 ratio applied to k_s3_raw, Hertz-Knudsen collision capped by Z_coll(C16H10)",
    },
    "sootAerosol": {
        "nucleation": "Pure mechanistic pyrene dimerization 2 C16H10 -> 32 C_soot + 10 H2 (CRECK CVICVD_2210 k_dim = 1.1206e3 * T^0.5 m^3/(mol*s), use_llj_nuc=False)",
        "surfaceGrowth": "LLJ (1991) C2H2 growth + LH C6H6 scavenging + graphitic C16H10 condensation onto A_s",
        "constants": {
            "kDimA_m3_mol_s": CRECK_PYRENE_DIMER_A_M3_MOL_S,
            "pyreneMolarMassKgMol": PYRENE_MOLAR_MASS,
            "pyreneFullerV": PYRENE_FULLER_V,
            "A2_m05_s": LLJ_A2_M05_S,
            "Ta2_K": LLJ_TA2_K,
            "rhoSoot_kg_m3": LLJ_RHO_SOOT,
            "CaCoag": LLJ_CA_COAG,
        },
        "conservation": "exact-4-channel-carbon-and-exact-hydrogen (E @ nu == 0.0)",
    },
    "references": [
        "Serse et al., Carbon Trends 11 (2023) 100263 (DOI: 10.1016/j.cartre.2023.100263) [CRECK CVICVD_2210]",
        "Pejpichestakul et al., Combust. Flame 205 (2019) 135-146 (DOI: 10.1016/j.combustflame.2019.04.001)",
        "Smith et al., GRI-Mech 3.0 (1999)",
        "Norinaga & Deutschmann, Ind. Eng. Chem. Res. 46(11) (2007) 3547-3557 (DOI: 10.1021/ie061207p)",
        "Appel, Bockhorn & Frenklach, Combust. Flame 121 (2000) 122-136 (DOI: 10.1016/S0010-2180(99)00135-2)",
        "Frenklach & Wang, Proc. Combust. Inst. 23 (1991) 1559-1566 (DOI: 10.1016/S0082-0784(06)80426-1)",
        "Leung, Lindstedt & Jones, Combust. Flame 87(3-4) (1991) 289-305 (DOI: 10.1016/0010-2180(91)90114-Q)",
        "Li & Deutschmann, Chem. Eng. Sci. 62 (2007) 4976-4982 (DOI: 10.1016/j.ces.2007.01.069)",
        "Becker & Huttinger, Carbon 36(3) (1998) 213-224 (DOI: 10.1016/S0008-6223(97)00177-2)",
    ],
}


def is_m7_pah_kinetics(config_or_model: Any) -> bool:
    """Return True when the given Config or kineticsModel string selects M7 heavy-PAH + soot kinetics."""
    model = (
        config_or_model
        if isinstance(config_or_model, str)
        else getattr(config_or_model, "kineticsModel", "")
    )
    return model == "m7-high-t-pah-soot"


def m7_creck_c6_base_rate(T_K: np.ndarray | float, pressure_kpa: float) -> np.ndarray:
    """Arrhenius (1/T, ln P) bilinear lookup of CRECK CVICVD_2210 isolated C6H6 ring-growth rate [1/s]."""
    t = np.clip(np.asarray(T_K, dtype=np.float64), CRECK_T_K[0], CRECK_T_K[-1])
    lp = math.log(float(np.clip(float(pressure_kpa), CRECK_P_KPA[0], CRECK_P_KPA[-1])))
    ip = int(np.clip(np.searchsorted(CRECK_LOG_P, lp) - 1, 0, len(CRECK_LOG_P) - 2))
    wp = float(np.clip((lp - CRECK_LOG_P[ip]) / max(CRECK_LOG_P[ip + 1] - CRECK_LOG_P[ip], 1.0e-12), 0.0, 1.0))
    it = np.clip(np.searchsorted(CRECK_T_K, t) - 1, 0, len(CRECK_T_K) - 2)
    wt = np.clip(
        (1.0 / t - 1.0 / CRECK_T_K[it]) / np.minimum(1.0 / CRECK_T_K[it + 1] - 1.0 / CRECK_T_K[it], -1.0e-12),
        0.0,
        1.0,
    )
    v0 = (1.0 - wp) * CRECK_LOG_K_C6_BASE[it, ip] + wp * CRECK_LOG_K_C6_BASE[it, ip + 1]
    v1 = (1.0 - wp) * CRECK_LOG_K_C6_BASE[it + 1, ip] + wp * CRECK_LOG_K_C6_BASE[it + 1, ip + 1]
    return np.exp((1.0 - wt) * v0 + wt * v1)


def m7_creck_c6_h2_inhibition(
    T_K: np.ndarray | float,
    pressure_kpa: float,
    x_h2: np.ndarray | float,
) -> np.ndarray:
    """Trilinear (T, ln P, x_H2) lookup of CRECK CVICVD_2210 H2 inhibition multiplier on C6H6 -> PAH."""
    t = np.clip(np.asarray(T_K, dtype=np.float64), CRECK_T_K[0], CRECK_T_K[-1])
    xh = np.clip(np.asarray(x_h2, dtype=np.float64), CRECK_H2_AXIS[0], CRECK_H2_AXIS[-1])
    t_b, xh_b = np.broadcast_arrays(t, xh)
    lp = math.log(float(np.clip(float(pressure_kpa), CRECK_P_H2_REF[0], CRECK_P_H2_REF[-1])))
    wp = float(
        np.clip(
            (lp - math.log(CRECK_P_H2_REF[0])) / (math.log(CRECK_P_H2_REF[1]) - math.log(CRECK_P_H2_REF[0])),
            0.0,
            1.0,
        )
    )
    it = np.clip(np.searchsorted(CRECK_T_K, t_b) - 1, 0, len(CRECK_T_K) - 2)
    wt = np.clip((t_b - CRECK_T_K[it]) / np.maximum(CRECK_T_K[it + 1] - CRECK_T_K[it], 1.0e-12), 0.0, 1.0)
    ih = np.clip(np.searchsorted(CRECK_H2_AXIS, xh_b) - 1, 0, len(CRECK_H2_AXIS) - 2)
    wh = np.clip((xh_b - CRECK_H2_AXIS[ih]) / np.maximum(CRECK_H2_AXIS[ih + 1] - CRECK_H2_AXIS[ih], 1.0e-12), 0.0, 1.0)
    out = np.zeros_like(t_b, dtype=np.float64)
    for ap in (0, 1):
        w_p = wp if ap else (1.0 - wp)
        for ah in (0, 1):
            w_h = wh if ah else (1.0 - wh)
            v0 = CRECK_H2_CORR[it, ap, ih + ah]
            v1 = CRECK_H2_CORR[it + 1, ap, ih + ah]
            out += w_p * w_h * ((1.0 - wt) * v0 + wt * v1)
    return np.clip(out, 0.05, 10.0)


def m7_creck_haca_rate(T_K: np.ndarray | float) -> np.ndarray:
    """Arrhenius 1/T lookup of CRECK CVICVD_2210 bimolecular HACA rate k_HACA_16 [m^3/(mol*s)]."""
    t = np.clip(np.asarray(T_K, dtype=np.float64), _HACA_T_K[0], _HACA_T_K[-1])
    it = np.clip(np.searchsorted(_HACA_T_K, t) - 1, 0, len(_HACA_T_K) - 2)
    wt = np.clip(
        (1.0 / t - 1.0 / _HACA_T_K[it]) / np.minimum(1.0 / _HACA_T_K[it + 1] - 1.0 / _HACA_T_K[it], -1.0e-12),
        0.0,
        1.0,
    )
    return np.exp((1.0 - wt) * CRECK_HACA_LOG_K16[it] + wt * CRECK_HACA_LOG_K16[it + 1])


def m7_pyrene_surface_velocity(T_K: np.ndarray | float, k_s3_raw: np.ndarray | float) -> np.ndarray:
    """Collision-capped heavy-PAH (C16H10) heterogeneous PyC velocity k_s6 [m/s].

    Derived verbatim from CRECK CVICVD_2210.surface (Serse et al. 2023) Group 10 / Group 8
    dehydrogenation ratio multiplied by Li et al. (2007/2008) k_s3_raw, capped by Hertz-Knudsen
    collision velocity Z_coll(C16H10).
    """
    T = np.maximum(np.asarray(T_K, dtype=np.float64), 250.0)
    ratio = CRECK_SURF_PAH_RATIO_A * np.exp(CRECK_SURF_PAH_DELTA_EA_J_MOL / (R_GAS * T))
    k_s6_raw = np.asarray(k_s3_raw, dtype=np.float64) * ratio
    z6 = gas_kinetic_collision_vel(T, PYRENE_MOLAR_MASS)
    return (k_s6_raw * z6) / np.maximum(k_s6_raw + z6, 1.0e-30)


def m7_pyrene_dimerization_rate(T_K: np.ndarray | float) -> np.ndarray:
    """CRECK CVICVD_2210 neutral pyrene dimerization rate k_dim [m^3/(mol*s)] for 2 C16H10 -> Soot."""
    return CRECK_PYRENE_DIMER_A_M3_MOL_S * np.sqrt(np.maximum(np.asarray(T_K, dtype=np.float64), 250.0))


def _pyrene_mol_diffusivity(config: Any, T_K: np.ndarray) -> np.ndarray:
    P = max(float(config.pressure) * 1000.0, 100.0)
    x_g = 0.0 if config.gas == "argon" else float(np.clip(config.fraction / 100.0, 0.0, 1.0))
    x_c = 1.0 - x_g
    d_ig = fuller_binary_diffusivity(PYRENE_SPECIES, SPECIES_DB[config.gas], T_K, P)
    d_ic = fuller_binary_diffusivity(PYRENE_SPECIES, SPECIES_DB[config.carrier], T_K, P)
    return np.asarray(1.0 / (x_g / np.maximum(d_ig, 1.0e-9) + x_c / np.maximum(d_ic, 1.0e-9)), dtype=np.float64)


def _dual_scale_pyrene_dir(
    micro: Any,
    d_mol6: np.ndarray,
    d_kn6_macro: np.ndarray,
    d_kn6_micro: np.ndarray,
    params: Any,
    pore_log_std: float,
) -> np.ndarray:
    part = micro.dual_part
    geom = micro.dual_geom
    e_mac_c = np.clip(np.asarray(micro.eps_macro, dtype=np.float64), max(part.eps_macro_closed, 1.0e-4), 0.995)
    g_mac = geom["gate_macro"]
    d_mac = _ts_bosanquet_deff(e_mac_c, d_mol6, d_kn6_macro, params, pore_log_std=pore_log_std)
    d_mac = np.where(e_mac_c <= part.eps_macro_closed + 1.0e-6, 1.0e-12, d_mac * np.maximum(g_mac, 1.0e-3))
    if part.v_tow > 1.0e-9:
        d_mic = (
            part.v_tow
            * _ts_bosanquet_deff(geom["eps_in_tow"], d_mol6, d_kn6_micro, _CMT_YARN_TRANSVERSE, pore_log_std=0.0)
            * np.maximum(geom["gate_micro"], 1.0e-3)
        )
        return np.maximum(d_mac + d_mic, 1.0e-12)
    return np.maximum(d_mac, 1.0e-12)


def m7_pyrene_in_tow_diffusivity(micro: Any, d_mol6: np.ndarray, T_K: np.ndarray) -> np.ndarray | None:
    """Intrinsic transverse intra-tow Bosanquet diffusivity [m^2/s] of C16H10 for joint M7-A x M7-B."""
    if getattr(micro, "microstructure_model", "") != "m7-dual-scale-tow":
        return None
    part = getattr(micro, "dual_part", None)
    geom = getattr(micro, "dual_geom", None)
    if part is None or geom is None:
        return None
    if part.v_tow <= 1.0e-9:
        return np.full_like(d_mol6, 1.0e-12, dtype=np.float64)
    T = np.maximum(np.asarray(T_K, dtype=np.float64), 250.0)
    d_kn6_micro = (1.0 / 3.0) * geom["dp_micro"] * np.sqrt(8.0 * R_GAS * T / (math.pi * PYRENE_MOLAR_MASS))
    return np.maximum(
        _ts_bosanquet_deff(geom["eps_in_tow"], d_mol6, d_kn6_micro, _CMT_YARN_TRANSVERSE, pore_log_std=0.0)
        * np.maximum(geom["gate_micro"], 1.0e-3),
        1.0e-12,
    )


def m7_pyrene_diffusivity(config: Any, micro: Any, T_K: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute (d_mol6, d_eff6_radial, d_eff6_axial) for C16H10 without mutating GasMixtureFields."""
    T = np.maximum(np.asarray(T_K, dtype=np.float64), 250.0)
    d_mol6 = _pyrene_mol_diffusivity(config, T)
    if micro.microstructure_model == "m8-laminate-crack":
        from .m8_laminate import laminate_species_diffusivity

        d_eff_r, d_eff_a, _ = laminate_species_diffusivity(config, micro, d_mol6, PYRENE_MOLAR_MASS, T)
        return d_mol6, d_eff_r, d_eff_a
    if micro.microstructure_model == "m7-dual-scale-tow" and micro.dual_geom is not None and micro.dual_part is not None:
        geom = micro.dual_geom
        d_kn6_macro = (1.0 / 3.0) * geom["dp_macro"] * np.sqrt(8.0 * R_GAS * T / (math.pi * PYRENE_MOLAR_MASS))
        d_kn6_micro = (1.0 / 3.0) * geom["dp_micro"] * np.sqrt(8.0 * R_GAS * T / (math.pi * PYRENE_MOLAR_MASS))
        p_rad, p_ax, _ = _ORIENTATION_TS_MAP[config.fiberOrientation]
        d_eff_r = _dual_scale_pyrene_dir(micro, d_mol6, d_kn6_macro, d_kn6_micro, p_rad, config.poreDiameterLogStd)
        d_eff_a = (
            d_eff_r
            if p_ax == p_rad
            else _dual_scale_pyrene_dir(micro, d_mol6, d_kn6_macro, d_kn6_micro, p_ax, config.poreDiameterLogStd)
        )
        return d_mol6, d_eff_r, d_eff_a

    d_kn6 = (1.0 / 3.0) * micro.d_p * np.sqrt(8.0 * R_GAS * T / (math.pi * PYRENE_MOLAR_MASS))
    if micro.microstructure_model == "legacy":
        d_pore = 1.0 / (1.0 / np.maximum(d_mol6, 1.0e-10) + 1.0 / np.maximum(d_kn6, 1.0e-10))
        d_eff_r = (micro.eps_eff / micro.tau) * d_pore
        d_eff_a = d_eff_r
    else:
        p_rad, p_ax, _ = _ORIENTATION_TS_MAP[config.fiberOrientation]
        d_eff_r = _ts_bosanquet_deff(micro.eps, d_mol6, d_kn6, p_rad, pore_log_std=config.poreDiameterLogStd)
        d_eff_a = (
            d_eff_r
            if p_ax == p_rad
            else _ts_bosanquet_deff(micro.eps, d_mol6, d_kn6, p_ax, pore_log_std=config.poreDiameterLogStd)
        )
    return d_mol6, d_eff_r, d_eff_a


def m7_pyrene_diffusivity_3d(
    config: Any,
    micro: Any,
    T_K: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute (d_mol6, d_eff6_radial, d_eff6_axial, d_eff6_theta) for 3D cylindrical-radial support."""
    if micro.microstructure_model == "m8-laminate-crack":
        from .m8_laminate import laminate_species_diffusivity

        T = np.maximum(np.asarray(T_K, dtype=np.float64), 250.0)
        d_mol6 = _pyrene_mol_diffusivity(config, T)
        d_eff_r, d_eff_a, d_eff_th = laminate_species_diffusivity(config, micro, d_mol6, PYRENE_MOLAR_MASS, T)
        return d_mol6, d_eff_r, d_eff_a, d_eff_th
    d_mol6, d_eff_r, d_eff_a = m7_pyrene_diffusivity(config, micro, T_K)
    if micro.microstructure_model == "legacy":
        return d_mol6, d_eff_r, d_eff_a, d_eff_r
    p_rad, p_ax, p_th = _ORIENTATION_TS_MAP[config.fiberOrientation]
    if p_th == p_rad:
        return d_mol6, d_eff_r, d_eff_a, d_eff_r
    if p_th == p_ax:
        return d_mol6, d_eff_r, d_eff_a, d_eff_a
    T = np.maximum(np.asarray(T_K, dtype=np.float64), 250.0)
    if micro.microstructure_model == "m7-dual-scale-tow" and micro.dual_geom is not None and micro.dual_part is not None:
        geom = micro.dual_geom
        d_kn6_macro = (1.0 / 3.0) * geom["dp_macro"] * np.sqrt(8.0 * R_GAS * T / (math.pi * PYRENE_MOLAR_MASS))
        d_kn6_micro = (1.0 / 3.0) * geom["dp_micro"] * np.sqrt(8.0 * R_GAS * T / (math.pi * PYRENE_MOLAR_MASS))
        d_eff_th = _dual_scale_pyrene_dir(micro, d_mol6, d_kn6_macro, d_kn6_micro, p_th, config.poreDiameterLogStd)
    else:
        d_kn6 = (1.0 / 3.0) * micro.d_p * np.sqrt(8.0 * R_GAS * T / (math.pi * PYRENE_MOLAR_MASS))
        d_eff_th = _ts_bosanquet_deff(micro.eps, d_mol6, d_kn6, p_th, pore_log_std=config.poreDiameterLogStd)
    return d_mol6, d_eff_r, d_eff_a, d_eff_th


# =============================================================================
# 2. EXACT STOICHIOMETRIC CONSERVATION MATRIX VERIFICATION (E @ nu == 0.0)
# =============================================================================

def m7_verify_stoichiometry() -> dict[str, Any]:
    """Verify exact C-atom and H-atom conservation across all 15 M7-B reactions (E @ nu == 0.0)."""
    # Species order: [CH4, C2H4, C2H2, C6H6, C16H10, H2, C_felt, C_wall, C_soot]
    E = np.array([
        [1, 2, 2, 6, 16, 0, 1, 1, 1],  # C atoms
        [4, 4, 2, 6, 10, 2, 0, 0, 0],  # H atoms
    ], dtype=np.float64)
    reactions = {
        "R1_gas_CH4_to_C2H4":        [-1.0,  0.5,  0.0,  0.0,  0.0,   1.0, 0.0, 0.0,  0.0],
        "R2_gas_C2H4_to_C2H2":       [ 0.0, -1.0,  1.0,  0.0,  0.0,   1.0, 0.0, 0.0,  0.0],
        "R3_gas_C2H2_to_C6H6":       [ 0.0,  0.0, -1.0, 1/3.,  0.0,   0.0, 0.0, 0.0,  0.0],
        "R4a_gas_C6H6_to_C16H10":    [ 0.0,  0.0,  0.0, -1.0, 3/8.,  9/8., 0.0, 0.0,  0.0],
        "R4b_gas_C2H2_to_C16H10":    [ 0.0,  0.0, -1.0,  0.0, 1/8.,  3/8., 0.0, 0.0,  0.0],
        "S2_felt_C2H4_to_PyC":       [ 0.0, -1.0,  0.0,  0.0,  0.0,   2.0, 2.0, 0.0,  0.0],
        "S5_felt_C2H2_to_PyC":       [ 0.0,  0.0, -1.0,  0.0,  0.0,   1.0, 2.0, 0.0,  0.0],
        "S3_felt_C6H6_to_PyC":       [ 0.0,  0.0,  0.0, -1.0,  0.0,   3.0, 6.0, 0.0,  0.0],
        "S6_felt_C16H10_to_PyC":     [ 0.0,  0.0,  0.0,  0.0, -1.0,   5.0,16.0, 0.0,  0.0],
        "S_wall_C16H10_to_PyC":      [ 0.0,  0.0,  0.0,  0.0, -1.0,   5.0, 0.0,16.0,  0.0],
        "Nuc_C2H2_to_soot":          [ 0.0,  0.0, -1.0,  0.0,  0.0,   1.0, 0.0, 0.0,  2.0],
        "Grw_C2H2_on_soot":          [ 0.0,  0.0, -1.0,  0.0,  0.0,   1.0, 0.0, 0.0,  2.0],
        "Scav_C6H6_on_soot":         [ 0.0,  0.0,  0.0, -1.0,  0.0,   3.0, 0.0, 0.0,  6.0],
        "Nuc_A4_2C16H10_to_soot":    [ 0.0,  0.0,  0.0,  0.0, -2.0,  10.0, 0.0, 0.0, 32.0],
        "Cond_A4_C16H10_on_soot":    [ 0.0,  0.0,  0.0,  0.0, -1.0,   5.0, 0.0, 0.0, 16.0],
    }
    nu = np.column_stack([np.array(v, dtype=np.float64) for v in reactions.values()])
    res = E @ nu
    max_abs_c = float(np.max(np.abs(res[0])))
    max_abs_h = float(np.max(np.abs(res[1])))
    max_abs_all = float(np.max(np.abs(res)))
    # Check combined HACA stoichiometry: R4a + 5*R4b == C6H6 + 5 C2H2 -> C16H10 + 3 H2
    haca_comb = np.array(reactions["R4a_gas_C6H6_to_C16H10"]) + 5.0 * np.array(reactions["R4b_gas_C2H2_to_C16H10"])
    haca_expected = np.array([0.0, 0.0, -5.0, -1.0, 1.0, 3.0, 0.0, 0.0, 0.0])
    haca_err = float(np.max(np.abs(haca_comb - haca_expected)))
    return {
        "nReactions": len(reactions),
        "maxAbsC": max_abs_c,
        "maxAbsH": max_abs_h,
        "maxAbsAll": max_abs_all,
        "hacaCombinedErr": haca_err,
        "passed": (max_abs_all <= 1.0e-14 and haca_err <= 1.0e-14),
    }
