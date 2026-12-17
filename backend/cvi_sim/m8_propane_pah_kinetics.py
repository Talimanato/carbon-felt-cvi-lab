"""Phase M8-A First-Principles Propane Heavy-PAH + Slow-CH4 Bypass + Soot Kinetics (`m8-propane-pah`).

Zero-fitting, strictly opt-in 7-gas-species + 2-equation soot aerosol propane kinetics:
  - Active gas species (acyclic lower-triangular M-matrix DAG):
      c1(C3H8) -> c_ch4(CH4) -> c2(C2H4) -> c5(C2H2) -> c3(C6H6) -> c6(C16H10)
      -> (c_soot, n_soot) -> c4(H2).
  - Exact analytical C & H conservation across all 20 reactions (E @ nu == 0.0, arbitrary f_ch4 in [0, 1]).
  - Zero runtime Cantera dependency: embeds static Cantera 3.1.0 CRECK CVICVD_2210
    12x10 (T=800..1450 C, P=0.25..100 kPa) isothermal lookup tables alongside GRI-Mech 3.0
    secondary CH4 cracking, Norinaga & Deutschmann (2007) C2H2 aromatization, CRECK CVICVD_2210
    C6H6 ring-growth + HACA, verbatim CRECK neutral pyrene dimerization (use_llj_nuc=False),
    LLJ (1991) soot surface growth & coagulation, Li & Deutschmann (2007) + Becker & Huttinger (1998)
    competitive single-site LH inhibition, and CRECK Group 10 / Group 8 collision-capped k_s6.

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
    m6_gri_ch4_rate,
)
from .m7_dual_scale import _CMT_YARN_TRANSVERSE
from .m7_pah_kinetics import (
    CRECK_PYRENE_DIMER_A_M3_MOL_S,
    PYRENE_FULLER_V,
    PYRENE_MOLAR_MASS,
)
from .m8_laminate import laminate_species_diffusivity
from .materials import (
    R_GAS,
    SPECIES_DB,
    _ORIENTATION_TS_MAP,
    _ts_bosanquet_deff,
    fuller_binary_diffusivity,
)

# =============================================================================
# 1. EMBEDDED STATIC CANTERA 3.1.0 CRECK CVICVD_2210 TABLES (ZERO RUNTIME CANTERA!)
#    Extracted on 12x10 (T=800..1450 C, P=0.25..100 kPa) isothermal grid from
#    Serse et al. (Carbon Trends 11:100263, 2023) CVICVD_2210 (452 sp, 24041 rxns).
# =============================================================================

M8_PROPANE_T_K: np.ndarray = np.array(
    [1073.15, 1123.15, 1173.15, 1223.15, 1273.15, 1323.15, 1373.15, 1423.15, 1473.15, 1573.15, 1673.15, 1723.15],
    dtype=np.float64,
)
M8_PROPANE_P_KPA: np.ndarray = np.array(
    [0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 20.0, 30.0, 60.0, 100.0],
    dtype=np.float64,
)
_M8_LOG_P: np.ndarray = np.log(M8_PROPANE_P_KPA)

M8_PROPANE_K1: np.ndarray = np.array([
    [5.2273e-01, 6.2739e-01, 7.7619e-01, 1.0600e+00, 1.3691e+00, 1.7088e+00, 2.0973e+00, 2.3494e+00, 2.8309e+00, 3.2367e+00],  # 800 C
    [2.1096e+00, 2.5112e+00, 3.0829e+00, 4.2202e+00, 5.5245e+00, 7.0295e+00, 8.7858e+00, 9.9242e+00, 1.2063e+01, 1.3809e+01],  # 850 C
    [7.5335e+00, 8.8867e+00, 1.0790e+01, 1.4663e+01, 1.9302e+01, 2.4948e+01, 3.1786e+01, 3.6299e+01, 4.4826e+01, 5.1754e+01],  # 900 C
    [2.4107e+01, 2.8244e+01, 3.3962e+01, 4.5602e+01, 5.9882e+01, 7.8096e+01, 1.0102e+02, 1.1646e+02, 1.4592e+02, 1.6982e+02],  # 950 C
    [7.0074e+01, 8.1694e+01, 9.7561e+01, 1.2937e+02, 1.6841e+02, 2.1985e+02, 2.8657e+02, 3.3206e+02, 4.1854e+02, 4.8724e+02],  # 1000 C
    [1.8693e+02, 2.1656e+02, 2.5738e+02, 3.3835e+02, 4.3681e+02, 5.7005e+02, 7.5114e+02, 8.8011e+02, 1.1369e+03, 1.3516e+03],  # 1050 C
    [4.6540e+02, 5.3372e+02, 6.3154e+02, 8.2519e+02, 1.0549e+03, 1.3672e+03, 1.8007e+03, 2.1148e+03, 2.7445e+03, 3.2660e+03],  # 1100 C
    [1.0962e+03, 1.2376e+03, 1.4541e+03, 1.8898e+03, 2.3903e+03, 3.0635e+03, 3.9984e+03, 4.6777e+03, 6.0293e+03, 7.1221e+03],  # 1150 C
    [2.4539e+03, 2.7064e+03, 3.1242e+03, 4.0261e+03, 5.0855e+03, 6.5139e+03, 8.5392e+03, 1.0074e+04, 1.3337e+04, 1.6201e+04],  # 1200 C
    [1.0927e+04, 1.1599e+04, 1.2808e+04, 1.5804e+04, 1.9589e+04, 2.4849e+04, 3.2351e+04, 3.8139e+04, 5.1080e+04, 6.3332e+04],  # 1300 C
    [4.1982e+04, 4.3625e+04, 4.6510e+04, 5.4115e+04, 6.4604e+04, 8.0284e+04, 1.0332e+05, 1.2115e+05, 1.6131e+05, 2.0028e+05],  # 1400 C
    [7.8273e+04, 8.0823e+04, 8.5169e+04, 9.6698e+04, 1.1305e+05, 1.3843e+05, 1.7646e+05, 2.0572e+05, 2.7057e+05, 3.3246e+05],  # 1450 C
], dtype=np.float64)

M8_PROPANE_F_CH4: np.ndarray = np.array([
    [0.4023, 0.4627, 0.5157, 0.5688, 0.5902, 0.6160, 0.6441, 0.6634, 0.7049, 0.9000],  # 800 C
    [0.4441, 0.5087, 0.5655, 0.7149, 0.7334, 0.7520, 0.7762, 0.8046, 0.8543, 0.9000],  # 850 C
    [0.4620, 0.5227, 0.6783, 0.6969, 0.7114, 0.7280, 0.7515, 0.7775, 0.8244, 0.8848],  # 900 C
    [0.6304, 0.6521, 0.6690, 0.6813, 0.6938, 0.7100, 0.7341, 0.7591, 0.8061, 0.8636],  # 950 C
    [0.6095, 0.6295, 0.6450, 0.6562, 0.6675, 0.6817, 0.7027, 0.7172, 0.7695, 0.8129],  # 1000 C
    [0.5743, 0.5938, 0.6082, 0.6238, 0.6326, 0.6435, 0.6595, 0.6783, 0.7165, 0.7656],  # 1050 C
    [0.5378, 0.5580, 0.5720, 0.5851, 0.5935, 0.6047, 0.6202, 0.6377, 0.6762, 0.7163],  # 1100 C
    [0.4907, 0.5130, 0.5287, 0.5429, 0.5536, 0.5679, 0.5854, 0.6031, 0.6419, 0.6811],  # 1150 C
    [0.4635, 0.4893, 0.5121, 0.5293, 0.5396, 0.5512, 0.5625, 0.5749, 0.6006, 0.6283],  # 1200 C
    [0.3903, 0.4270, 0.4626, 0.4871, 0.4974, 0.5065, 0.5195, 0.5226, 0.5442, 0.5618],  # 1300 C
    [0.3351, 0.3745, 0.4118, 0.4494, 0.4681, 0.4863, 0.4984, 0.5078, 0.5199, 0.5285],  # 1400 C
    [0.3030, 0.3442, 0.3871, 0.4368, 0.4615, 0.4820, 0.4942, 0.5033, 0.5133, 0.5194],  # 1450 C
], dtype=np.float64)

M8_PROPANE_K2A: np.ndarray = np.array([
    [6.2528e-03, 7.8342e-03, 9.2874e-03, 1.0814e-02, 1.1970e-02, 1.2741e-02, 1.4503e-02, 1.6969e-02, 2.7786e-02, 3.3484e-02],  # 800 C
    [1.6543e-02, 1.8103e-02, 1.9364e-02, 1.6331e-02, 1.8109e-02, 2.1555e-02, 3.2827e-02, 4.6362e-02, 8.5825e-02, 1.2730e-01],  # 850 C
    [5.4230e-02, 5.6409e-02, 5.0157e-02, 5.5878e-02, 6.3301e-02, 7.9411e-02, 1.1537e-01, 1.4814e-01, 2.3712e-01, 3.4010e-01],  # 900 C
    [1.1891e-01, 1.2168e-01, 1.2826e-01, 1.5357e-01, 1.9716e-01, 2.6054e-01, 3.4507e-01, 4.2395e-01, 6.5612e-01, 9.3886e-01],  # 950 C
    [2.6002e-01, 2.8215e-01, 3.2969e-01, 4.6421e-01, 6.1573e-01, 7.8156e-01, 1.0151e+00, 1.2325e+00, 1.8339e+00, 2.5201e+00],  # 1000 C
    [6.5023e-01, 7.5539e-01, 9.6092e-01, 1.4010e+00, 1.8330e+00, 2.3420e+00, 3.0436e+00, 3.6323e+00, 5.0828e+00, 6.7291e+00],  # 1050 C
    [1.7304e+00, 2.1686e+00, 2.7889e+00, 3.9018e+00, 5.0658e+00, 6.5323e+00, 8.6915e+00, 1.0459e+01, 1.4201e+01, 1.8074e+01],  # 1100 C
    [4.5929e+00, 5.5768e+00, 6.9716e+00, 9.6683e+00, 1.2531e+01, 1.6073e+01, 2.1371e+01, 2.5740e+01, 3.4659e+01, 4.3402e+01],  # 1150 C
    [1.0236e+01, 1.2272e+01, 1.5407e+01, 2.1761e+01, 2.8427e+01, 3.6395e+01, 4.7386e+01, 5.5935e+01, 7.3740e+01, 9.0886e+01],  # 1200 C
    [4.5063e+01, 5.1788e+01, 6.3142e+01, 9.1031e+01, 1.2255e+02, 1.6216e+02, 2.1692e+02, 2.5873e+02, 3.5185e+02, 4.4306e+02],  # 1300 C
    [1.5492e+02, 1.8246e+02, 2.1762e+02, 3.0273e+02, 4.0829e+02, 5.5795e+02, 7.7776e+02, 9.4767e+02, 1.3357e+03, 1.7266e+03],  # 1400 C
    [2.5279e+02, 3.0989e+02, 3.7199e+02, 5.0049e+02, 6.6872e+02, 9.3518e+02, 1.3401e+03, 1.6581e+03, 2.3735e+03, 3.1095e+03],  # 1450 C
], dtype=np.float64)

M8_PROPANE_K2B_PURE: np.ndarray = np.array([
    [4.7596e-03, 6.4353e-03, 8.6478e-03, 1.2857e-02, 1.7575e-02, 2.3648e-02, 3.2249e-02, 3.8719e-02, 5.2544e-02, 6.1870e-02],  # 800 C
    [1.6894e-02, 1.9523e-02, 2.2587e-02, 2.6247e-02, 3.4916e-02, 4.8161e-02, 6.8771e-02, 8.5219e-02, 1.2053e-01, 1.4944e-01],  # 850 C
    [4.9372e-02, 5.2144e-02, 5.0901e-02, 6.1949e-02, 8.1612e-02, 1.1687e-01, 1.7450e-01, 2.2011e-01, 3.1854e-01, 4.0552e-01],  # 900 C
    [9.2731e-02, 9.1742e-02, 9.7119e-02, 1.2452e-01, 1.7291e-01, 2.5084e-01, 3.7255e-01, 4.7362e-01, 7.0892e-01, 9.4166e-01],  # 950 C
    [1.6705e-01, 1.7425e-01, 2.0422e-01, 2.8413e-01, 3.7406e-01, 5.1750e-01, 7.8776e-01, 1.0155e+00, 1.5394e+00, 2.0779e+00],  # 1000 C
    [3.7780e-01, 4.2432e-01, 5.3302e-01, 7.2992e-01, 9.1013e-01, 1.1991e+00, 1.7402e+00, 2.2097e+00, 3.3441e+00, 4.5337e+00],  # 1050 C
    [9.0464e-01, 1.0974e+00, 1.3442e+00, 1.6937e+00, 2.1010e+00, 2.7344e+00, 3.7608e+00, 4.6281e+00, 6.7899e+00, 9.2343e+00],  # 1100 C
    [2.1857e+00, 2.5779e+00, 3.0047e+00, 3.7007e+00, 4.6336e+00, 5.9854e+00, 8.0806e+00, 9.8433e+00, 1.4207e+01, 1.9448e+01],  # 1150 C
    [4.7371e+00, 5.8460e+00, 7.0312e+00, 8.4401e+00, 9.8583e+00, 1.2127e+01, 1.6261e+01, 2.0004e+01, 2.9339e+01, 4.0720e+01],  # 1200 C
    [1.3490e+01, 1.6884e+01, 2.1866e+01, 2.9473e+01, 3.4875e+01, 4.1961e+01, 5.4042e+01, 6.4324e+01, 8.8750e+01, 1.1698e+02],  # 1300 C
    [2.4372e+01, 2.8795e+01, 3.5966e+01, 5.5007e+01, 7.7508e+01, 1.0885e+02, 1.5325e+02, 1.8818e+02, 2.6277e+02, 3.3769e+02],  # 1400 C
    [2.5315e+01, 2.8378e+01, 3.0886e+01, 4.0104e+01, 6.4909e+01, 1.1909e+02, 2.0375e+02, 2.6820e+02, 4.0149e+02, 5.2893e+02],  # 1450 C
], dtype=np.float64)

_M8_LOG_K1: np.ndarray = np.log(np.maximum(M8_PROPANE_K1, 1.0e-30))
_M8_LOG_K2A: np.ndarray = np.log(np.maximum(M8_PROPANE_K2A, 1.0e-30))
_M8_LOG_K2B: np.ndarray = np.log(np.maximum(M8_PROPANE_K2B_PURE, 1.0e-30))

# Pure 0D CRECK CVICVD_2210 dilution laws (derived strictly from 5%/N2 & 50%/H2 vs 100% C3H8)
M8_F_CH4_XHC_EXP: float = 0.115082
M8_F_CH4_H2_ALPHA: float = 0.577434
M8_K2B_XHC_EXP: float = 0.436420

M8_COLD_CUTOFF_K: float = 550.0
M8_EXTRAP_EA1_J_MOL: float = 260000.0
M8_EXTRAP_EA2_J_MOL: float = 250000.0
M8_EXTRAP_EA_CH4_J_MOL: float = 430000.0

M8_PROPANE_PAH_KINETICS_PROVENANCE: dict[str, Any] = {
    "modelId": "m8-propane-pah",
    "zeroFitting": True,
    "runtimeCanteraRequired": False,
    "temperatureWindowC": [800.0, 1450.0],
    "pressureWindowKPa": [0.25, 100.0],
    "species": ["C3H8", "CH4", "C2H4", "C2H2", "C6H6", "C16H10", "H2", "C_soot", "N_soot"],
    "gasPhase": {
        "primaryCracking": (
            "Static Cantera 3.1.0 CRECK CVICVD_2210 12x10 (T,P) tables with primary demethanation "
            "C3H8 -> CH4 + C2H4 vs dehydrogenation C3H8 -> 1.5 C2H4 + H2 branching f_ch4(T,P,x_hc,x_H2,in)"
        ),
        "ch4Bypass": "Isothermal GRI-Mech 3.0 CH4 secondary cracking + CRECK/Hu surface activation",
        "aromatization": "CRECK direct C3/C4 aromatization (x_hc^0.436420) + Norinaga & Deutschmann (2007) C2H2 -> C6H6",
        "pahGrowth": "Static Cantera 3.1.0 CRECK CVICVD_2210 C6H6 ring-growth + HACA C6H6 + 5 C2H2 -> C16H10 + 3 H2",
        "dilutionExponents": {
            "fCh4XhcExp": M8_F_CH4_XHC_EXP,
            "fCh4H2Alpha": M8_F_CH4_H2_ALPHA,
            "k2bXhcExp": M8_K2B_XHC_EXP,
        },
        "runtimeCanteraRequired": False,
    },
    "surfaceKinetics": {
        "c2AndBenzene": "Li & Deutschmann (2007) collision-capped k_s2, k_s5, k_s3 + Becker & Huttinger (1998) competitive LH theta",
        "heavyPah": "CRECK CVICVD_2210.surface Group 10 / Group 8 ratio applied to k_s3_raw, Hertz-Knudsen collision capped by Z_coll(C16H10)",
    },
    "sootAerosol": {
        "nucleation": (
            "Pure mechanistic pyrene dimerization 2 C16H10 -> 32 C_soot + 10 H2 "
            "(CRECK CVICVD_2210 k_dim = 1.1206e3 * T^0.5 m^3/(mol*s), use_llj_nuc=False)"
        ),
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
        "conservation": "exact-4-channel-carbon-and-exact-hydrogen (E @ nu == 0.0 across 20 reactions)",
    },
    "references": [
        "Serse et al., Carbon Trends 11 (2023) 100263, DOI: 10.1016/j.cartre.2023.100263 [CRECK CVICVD_2210]",
        "Pejpichestakul et al., Combust. Flame 205 (2019) 135-146, DOI: 10.1016/j.combustflame.2019.04.001",
        "Smith et al., GRI-Mech 3.0 (1999)",
        "Norinaga & Deutschmann, Ind. Eng. Chem. Res. 46(11) (2007) 3547-3557, DOI: 10.1021/ie061207p",
        "Appel, Bockhorn & Frenklach, Combust. Flame 121 (2000) 122-136, DOI: 10.1016/S0010-2180(99)00135-2",
        "Leung, Lindstedt & Jones, Combust. Flame 87(3-4) (1991) 289-305, DOI: 10.1016/0010-2180(91)90114-Q",
        "Li & Deutschmann, Chem. Eng. Sci. 62 (2007) 4976-4982, DOI: 10.1016/j.ces.2007.01.069",
        "Becker & Huttinger, Carbon 36(3) (1998) 213-224, DOI: 10.1016/S0008-6223(97)00177-2",
    ],
}


def is_m8_propane_pah_kinetics(config_or_model: Any) -> bool:
    """Return True when the given Config or kineticsModel string selects M8 propane heavy-PAH kinetics."""
    model = (
        config_or_model
        if isinstance(config_or_model, str)
        else getattr(config_or_model, "kineticsModel", "")
    )
    return model == "m8-propane-pah"


def _arrhenius_bilinear_tp(
    T_K: np.ndarray,
    pressure_kpa: float,
    t_axis: np.ndarray,
    log_p_axis: np.ndarray,
    log_mat: np.ndarray,
) -> np.ndarray:
    t = np.clip(np.asarray(T_K, dtype=np.float64), t_axis[0], t_axis[-1])
    lp = math.log(float(np.clip(float(pressure_kpa), math.exp(log_p_axis[0]), math.exp(log_p_axis[-1]))))
    it = np.clip(np.searchsorted(t_axis, t) - 1, 0, len(t_axis) - 2)
    ip = int(np.clip(np.searchsorted(log_p_axis, lp) - 1, 0, len(log_p_axis) - 2))
    wt = np.clip(
        (1.0 / t - 1.0 / t_axis[it]) / np.minimum(1.0 / t_axis[it + 1] - 1.0 / t_axis[it], -1.0e-12),
        0.0,
        1.0,
    )
    wp = float(np.clip((lp - log_p_axis[ip]) / max(log_p_axis[ip + 1] - log_p_axis[ip], 1.0e-12), 0.0, 1.0))
    v0 = (1.0 - wp) * log_mat[it, ip] + wp * log_mat[it, ip + 1]
    v1 = (1.0 - wp) * log_mat[it + 1, ip] + wp * log_mat[it + 1, ip + 1]
    return np.exp((1.0 - wt) * v0 + wt * v1)


def _linear_bilinear_tp(
    T_K: np.ndarray,
    pressure_kpa: float,
    t_axis: np.ndarray,
    log_p_axis: np.ndarray,
    mat: np.ndarray,
) -> np.ndarray:
    t = np.clip(np.asarray(T_K, dtype=np.float64), t_axis[0], t_axis[-1])
    lp = math.log(float(np.clip(float(pressure_kpa), math.exp(log_p_axis[0]), math.exp(log_p_axis[-1]))))
    it = np.clip(np.searchsorted(t_axis, t) - 1, 0, len(t_axis) - 2)
    ip = int(np.clip(np.searchsorted(log_p_axis, lp) - 1, 0, len(log_p_axis) - 2))
    wt = np.clip((t - t_axis[it]) / np.maximum(t_axis[it + 1] - t_axis[it], 1.0e-12), 0.0, 1.0)
    wp = float(np.clip((lp - log_p_axis[ip]) / max(log_p_axis[ip + 1] - log_p_axis[ip], 1.0e-12), 0.0, 1.0))
    v0 = (1.0 - wp) * mat[it, ip] + wp * mat[it, ip + 1]
    v1 = (1.0 - wp) * mat[it + 1, ip] + wp * mat[it + 1, ip + 1]
    return (1.0 - wt) * v0 + wt * v1


def m8_propane_homogeneous_rates(
    T_K: np.ndarray | float,
    pressure_kpa: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return CRECK CVICVD_2210 (k_g1, f_ch4_pure, k_g2a, k_g2b_pure) with smooth cold Arrhenius decay."""
    T = np.clip(np.asarray(T_K, dtype=np.float64), 280.0, 2600.0)
    k_g1 = _arrhenius_bilinear_tp(T, pressure_kpa, M8_PROPANE_T_K, _M8_LOG_P, _M8_LOG_K1)
    f_ch4_pure = np.clip(_linear_bilinear_tp(T, pressure_kpa, M8_PROPANE_T_K, _M8_LOG_P, M8_PROPANE_F_CH4), 0.05, 0.95)
    k_g2a = _arrhenius_bilinear_tp(T, pressure_kpa, M8_PROPANE_T_K, _M8_LOG_P, _M8_LOG_K2A)
    k_g2b_pure = _arrhenius_bilinear_tp(T, pressure_kpa, M8_PROPANE_T_K, _M8_LOG_P, _M8_LOG_K2B)

    below_800 = T < M8_PROPANE_T_K[0]
    if np.any(below_800):
        t_cold_gate = np.where(T > M8_COLD_CUTOFF_K, 1.0, 0.0)
        inv_delta = 1.0 / np.maximum(T, 280.0) - 1.0 / M8_PROPANE_T_K[0]
        extrap_1 = np.exp(-M8_EXTRAP_EA1_J_MOL / R_GAS * inv_delta)
        extrap_2 = np.exp(-M8_EXTRAP_EA2_J_MOL / R_GAS * inv_delta)
        k_g1 = np.where(below_800, k_g1 * extrap_1, k_g1) * t_cold_gate
        k_g2a = np.where(below_800, k_g2a * extrap_2, k_g2a) * t_cold_gate
        k_g2b_pure = np.where(below_800, k_g2b_pure * extrap_2, k_g2b_pure) * t_cold_gate
    return k_g1, f_ch4_pure, k_g2a, k_g2b_pure


def m8_propane_ch4_rate(T_K: np.ndarray | float, pressure_kpa: float) -> np.ndarray:
    """Isothermal GRI-3.0 CH4 secondary cracking rate [1/s] with smooth cold decay below 800 C."""
    T = np.clip(np.asarray(T_K, dtype=np.float64), 280.0, 2600.0)
    k_ch4 = m6_gri_ch4_rate(T, pressure_kpa)
    below_800 = T < M8_PROPANE_T_K[0]
    if np.any(below_800):
        t_cold_gate = np.where(T > M8_COLD_CUTOFF_K, 1.0, 0.0)
        inv_delta = 1.0 / np.maximum(T, 280.0) - 1.0 / M8_PROPANE_T_K[0]
        k_ch4 = np.where(below_800, k_ch4 * np.exp(-M8_EXTRAP_EA_CH4_J_MOL / R_GAS * inv_delta), k_ch4) * t_cold_gate
    return k_ch4


def m8_propane_f_ch4(
    f_ch4_pure: np.ndarray,
    T_K: np.ndarray,
    pressure_kpa: float,
    c1: np.ndarray,
    c_ch4: np.ndarray,
    c2: np.ndarray,
    c5: np.ndarray,
    c3: np.ndarray,
    c6: np.ndarray,
    x_h2_in: float,
) -> np.ndarray:
    """Scale CRECK demethanation branching fraction by local hydrocarbon mole fraction & feed H2."""
    T = np.asarray(T_K, dtype=np.float64)
    c_tot = max(float(pressure_kpa) * 1000.0, 100.0) / (R_GAS * np.maximum(T, 300.0))
    c_hc = (
        np.maximum(c1, 0.0)
        + np.maximum(c_ch4, 0.0)
        + np.maximum(c2, 0.0)
        + np.maximum(c5, 0.0)
        + np.maximum(c3, 0.0)
        + np.maximum(c6, 0.0)
    )
    x_hc = np.clip(c_hc / np.maximum(c_tot, 1.0e-9), 1.0e-4, 1.0)
    h2_boost = 1.0 + M8_F_CH4_H2_ALPHA * float(np.clip(x_h2_in, 0.0, 0.95))
    return np.clip(np.asarray(f_ch4_pure, dtype=np.float64) * np.power(x_hc, M8_F_CH4_XHC_EXP) * h2_boost, 0.05, 0.95)


def m8_propane_k2b_rate(
    k_g2b_pure: np.ndarray,
    T_K: np.ndarray,
    pressure_kpa: float,
    c1: np.ndarray,
    c_ch4: np.ndarray,
    c2: np.ndarray,
    c5: np.ndarray,
    c3: np.ndarray,
    c6: np.ndarray,
) -> np.ndarray:
    """Scale CRECK direct C3-propargyl/C4 aromatization rate by local hydrocarbon mole fraction."""
    T = np.asarray(T_K, dtype=np.float64)
    c_tot = max(float(pressure_kpa) * 1000.0, 100.0) / (R_GAS * np.maximum(T, 300.0))
    c_hc = (
        np.maximum(c1, 0.0)
        + np.maximum(c_ch4, 0.0)
        + np.maximum(c2, 0.0)
        + np.maximum(c5, 0.0)
        + np.maximum(c3, 0.0)
        + np.maximum(c6, 0.0)
    )
    x_hc = np.clip(c_hc / np.maximum(c_tot, 1.0e-9), 1.0e-4, 1.0)
    return np.asarray(k_g2b_pure, dtype=np.float64) * np.power(x_hc, M8_K2B_XHC_EXP)


# =============================================================================
# 2. CH4 BYPRODUCT DIFFUSIVITY (WITHOUT MUTATING GasMixtureFields / Micro)
# =============================================================================

def _ch4_mol_diffusivity(config: Any, T_K: np.ndarray) -> np.ndarray:
    P = max(float(config.pressure) * 1000.0, 100.0)
    x_g = 0.0 if config.gas == "argon" else float(np.clip(config.fraction / 100.0, 0.0, 1.0))
    x_c = 1.0 - x_g
    sp_ch4 = SPECIES_DB["methane"]
    d_ig = fuller_binary_diffusivity(sp_ch4, SPECIES_DB[config.gas], T_K, P)
    d_ic = fuller_binary_diffusivity(sp_ch4, SPECIES_DB[config.carrier], T_K, P)
    return np.asarray(1.0 / (x_g / np.maximum(d_ig, 1.0e-9) + x_c / np.maximum(d_ic, 1.0e-9)), dtype=np.float64)


def _dual_scale_ch4_dir(
    micro: Any,
    d_mol: np.ndarray,
    d_kn_macro: np.ndarray,
    d_kn_micro: np.ndarray,
    params: Any,
    pore_log_std: float,
) -> np.ndarray:
    part = micro.dual_part
    geom = micro.dual_geom
    e_mac_c = np.clip(np.asarray(micro.eps_macro, dtype=np.float64), max(part.eps_macro_closed, 1.0e-4), 0.995)
    g_mac = geom["gate_macro"]
    d_mac = _ts_bosanquet_deff(e_mac_c, d_mol, d_kn_macro, params, pore_log_std=pore_log_std)
    d_mac = np.where(e_mac_c <= part.eps_macro_closed + 1.0e-6, 1.0e-12, d_mac * np.maximum(g_mac, 1.0e-3))
    if part.v_tow > 1.0e-9:
        d_mic = (
            part.v_tow
            * _ts_bosanquet_deff(geom["eps_in_tow"], d_mol, d_kn_micro, _CMT_YARN_TRANSVERSE, pore_log_std=0.0)
            * np.maximum(geom["gate_micro"], 1.0e-3)
        )
        return np.maximum(d_mac + d_mic, 1.0e-12)
    return np.maximum(d_mac, 1.0e-12)


def m8_ch4_diffusivity(config: Any, micro: Any, T_K: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute (d_mol_ch4, d_eff_ch4_radial, d_eff_ch4_axial) without mutating GasMixtureFields."""
    T = np.maximum(np.asarray(T_K, dtype=np.float64), 250.0)
    m_ch4 = SPECIES_DB["methane"].molar_mass
    d_mol = _ch4_mol_diffusivity(config, T)
    if micro.microstructure_model == "m8-laminate-crack":
        d_eff_r, d_eff_a, _ = laminate_species_diffusivity(config, micro, d_mol, m_ch4, T)
        return d_mol, d_eff_r, d_eff_a
    if micro.microstructure_model == "m7-dual-scale-tow" and micro.dual_geom is not None and micro.dual_part is not None:
        geom = micro.dual_geom
        d_kn_mac = (1.0 / 3.0) * geom["dp_macro"] * np.sqrt(8.0 * R_GAS * T / (math.pi * m_ch4))
        d_kn_mic = (1.0 / 3.0) * geom["dp_micro"] * np.sqrt(8.0 * R_GAS * T / (math.pi * m_ch4))
        p_rad, p_ax, _ = _ORIENTATION_TS_MAP[config.fiberOrientation]
        d_eff_r = _dual_scale_ch4_dir(micro, d_mol, d_kn_mac, d_kn_mic, p_rad, config.poreDiameterLogStd)
        d_eff_a = (
            d_eff_r
            if p_ax == p_rad
            else _dual_scale_ch4_dir(micro, d_mol, d_kn_mac, d_kn_mic, p_ax, config.poreDiameterLogStd)
        )
        return d_mol, d_eff_r, d_eff_a

    d_kn = (1.0 / 3.0) * micro.d_p * np.sqrt(8.0 * R_GAS * T / (math.pi * m_ch4))
    if micro.microstructure_model == "legacy":
        d_pore = 1.0 / (1.0 / np.maximum(d_mol, 1.0e-10) + 1.0 / np.maximum(d_kn, 1.0e-10))
        d_eff_r = (micro.eps_eff / micro.tau) * d_pore
        return d_mol, d_eff_r, d_eff_r
    p_rad, p_ax, _ = _ORIENTATION_TS_MAP[config.fiberOrientation]
    d_eff_r = _ts_bosanquet_deff(micro.eps, d_mol, d_kn, p_rad, pore_log_std=config.poreDiameterLogStd)
    d_eff_a = (
        d_eff_r
        if p_ax == p_rad
        else _ts_bosanquet_deff(micro.eps, d_mol, d_kn, p_ax, pore_log_std=config.poreDiameterLogStd)
    )
    return d_mol, d_eff_r, d_eff_a


def m8_ch4_diffusivity_3d(
    config: Any,
    micro: Any,
    T_K: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute (d_mol_ch4, d_eff_ch4_radial, d_eff_ch4_axial, d_eff_ch4_theta) for 3D cylindrical-radial support."""
    if micro.microstructure_model == "m8-laminate-crack":
        T = np.maximum(np.asarray(T_K, dtype=np.float64), 250.0)
        m_ch4 = SPECIES_DB["methane"].molar_mass
        d_mol = _ch4_mol_diffusivity(config, T)
        d_eff_r, d_eff_a, d_eff_th = laminate_species_diffusivity(config, micro, d_mol, m_ch4, T)
        return d_mol, d_eff_r, d_eff_a, d_eff_th
    d_mol, d_eff_r, d_eff_a = m8_ch4_diffusivity(config, micro, T_K)
    if micro.microstructure_model == "legacy":
        return d_mol, d_eff_r, d_eff_a, d_eff_r
    p_rad, p_ax, p_th = _ORIENTATION_TS_MAP[config.fiberOrientation]
    if p_th == p_rad:
        return d_mol, d_eff_r, d_eff_a, d_eff_r
    if p_th == p_ax:
        return d_mol, d_eff_r, d_eff_a, d_eff_a
    T = np.maximum(np.asarray(T_K, dtype=np.float64), 250.0)
    m_ch4 = SPECIES_DB["methane"].molar_mass
    if micro.microstructure_model == "m7-dual-scale-tow" and micro.dual_geom is not None and micro.dual_part is not None:
        geom = micro.dual_geom
        d_kn_mac = (1.0 / 3.0) * geom["dp_macro"] * np.sqrt(8.0 * R_GAS * T / (math.pi * m_ch4))
        d_kn_mic = (1.0 / 3.0) * geom["dp_micro"] * np.sqrt(8.0 * R_GAS * T / (math.pi * m_ch4))
        d_eff_th = _dual_scale_ch4_dir(micro, d_mol, d_kn_mac, d_kn_mic, p_th, config.poreDiameterLogStd)
    else:
        d_kn = (1.0 / 3.0) * micro.d_p * np.sqrt(8.0 * R_GAS * T / (math.pi * m_ch4))
        d_eff_th = _ts_bosanquet_deff(micro.eps, d_mol, d_kn, p_th, pore_log_std=config.poreDiameterLogStd)
    return d_mol, d_eff_r, d_eff_a, d_eff_th


# =============================================================================
# 3. EXACT STOICHIOMETRY MATRIX VERIFICATION (E @ nu == 0.0)
# =============================================================================

def m8_verify_stoichiometry() -> dict[str, Any]:
    """Verify exact C-atom and H-atom conservation across all 20 M8-A reactions (E @ nu == 0.0)."""
    # Species order: [C3H8, CH4, C2H4, C2H2, C6H6, C16H10, H2, C_felt, C_wall, C_soot]
    E = np.array([
        [3, 1, 2, 2, 6, 16, 0, 1, 1, 1],  # C atoms
        [8, 4, 4, 2, 6, 10, 2, 0, 0, 0],  # H atoms
    ], dtype=np.float64)
    reactions = {
        "G1a_C3H8_to_CH4_C2H4":      [-1.0,  1.0,  1.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0],
        "G1b_C3H8_to_1.5C2H4_H2":    [-1.0,  0.0,  1.5,  0.0,  0.0,  0.0,  1.0,  0.0,  0.0,  0.0],
        "G_ch4_CH4_to_0.5C2H4_H2":   [ 0.0, -1.0,  0.5,  0.0,  0.0,  0.0,  1.0,  0.0,  0.0,  0.0],
        "G2a_C2H4_to_C2H2_H2":       [ 0.0,  0.0, -1.0,  1.0,  0.0,  0.0,  1.0,  0.0,  0.0,  0.0],
        "G2b_C2H4_to_C6H6_H2":       [ 0.0,  0.0, -1.0,  0.0, 1/3.,  0.0,  1.0,  0.0,  0.0,  0.0],
        "G3_C2H2_to_C6H6":           [ 0.0,  0.0,  0.0, -1.0, 1/3.,  0.0,  0.0,  0.0,  0.0,  0.0],
        "R4a_C6H6_to_C16H10_H2":     [ 0.0,  0.0,  0.0,  0.0, -1.0, 3/8., 9/8.,  0.0,  0.0,  0.0],
        "R4b_C2H2_to_C16H10_H2":     [ 0.0,  0.0,  0.0, -1.0,  0.0, 1/8., 3/8.,  0.0,  0.0,  0.0],
        "S2_felt_C2H4_to_PyC":       [ 0.0,  0.0, -1.0,  0.0,  0.0,  0.0,  2.0,  2.0,  0.0,  0.0],
        "S5_felt_C2H2_to_PyC":       [ 0.0,  0.0,  0.0, -1.0,  0.0,  0.0,  1.0,  2.0,  0.0,  0.0],
        "S3_felt_C6H6_to_PyC":       [ 0.0,  0.0,  0.0,  0.0, -1.0,  0.0,  3.0,  6.0,  0.0,  0.0],
        "S6_felt_C16H10_to_PyC":     [ 0.0,  0.0,  0.0,  0.0,  0.0, -1.0,  5.0, 16.0,  0.0,  0.0],
        "Sw2_wall_C2H4_to_PyC":      [ 0.0,  0.0, -1.0,  0.0,  0.0,  0.0,  2.0,  0.0,  2.0,  0.0],
        "Sw5_wall_C2H2_to_PyC":      [ 0.0,  0.0,  0.0, -1.0,  0.0,  0.0,  1.0,  0.0,  2.0,  0.0],
        "Sw3_wall_C6H6_to_PyC":      [ 0.0,  0.0,  0.0,  0.0, -1.0,  0.0,  3.0,  0.0,  6.0,  0.0],
        "Sw6_wall_C16H10_to_PyC":    [ 0.0,  0.0,  0.0,  0.0,  0.0, -1.0,  5.0,  0.0, 16.0,  0.0],
        "Grw_C2H2_on_soot":          [ 0.0,  0.0,  0.0, -1.0,  0.0,  0.0,  1.0,  0.0,  0.0,  2.0],
        "Scav_C6H6_on_soot":         [ 0.0,  0.0,  0.0,  0.0, -1.0,  0.0,  3.0,  0.0,  0.0,  6.0],
        "Nuc_A4_2C16H10_to_soot":    [ 0.0,  0.0,  0.0,  0.0,  0.0, -2.0, 10.0,  0.0,  0.0, 32.0],
        "Cond_A4_C16H10_on_soot":    [ 0.0,  0.0,  0.0,  0.0,  0.0, -1.0,  5.0,  0.0,  0.0, 16.0],
    }
    nu = np.column_stack([np.array(v, dtype=np.float64) for v in reactions.values()])
    res = E @ nu
    max_c = float(np.max(np.abs(res[0])))
    max_h = float(np.max(np.abs(res[1])))
    max_all = float(np.max(np.abs(res)))
    g1_errs = []
    for f in (0.0, 0.25, 0.5, 0.6326, 0.75, 1.0):
        v = np.array([-1.0, f, 1.5 - 0.5 * f, 0.0, 0.0, 0.0, 1.0 - f, 0.0, 0.0, 0.0])
        g1_errs.append(float(np.max(np.abs(E @ v))))
    haca_comb = np.array(reactions["R4a_C6H6_to_C16H10_H2"]) + 5.0 * np.array(reactions["R4b_C2H2_to_C16H10_H2"])
    haca_exp = np.array([0.0, 0.0, 0.0, -5.0, -1.0, 1.0, 3.0, 0.0, 0.0, 0.0])
    haca_err = float(np.max(np.abs(haca_comb - haca_exp)))
    return {
        "nReactions": len(reactions),
        "maxAbsC": max_c,
        "maxAbsH": max_h,
        "maxAbsAll": max_all,
        "maxG1ParametricErr": max(g1_errs),
        "hacaCombinedErr": haca_err,
        "passed": (max_all <= 1.0e-14 and max(g1_errs) <= 1.0e-14 and haca_err <= 1.0e-14),
    }
