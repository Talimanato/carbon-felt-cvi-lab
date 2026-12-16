"""Phase M6-A first-principles C- and H-conserving propane CVI kinetics (`m6-propane-pathway`).

All homogeneous rate tables derive strictly from Cantera 3.1.0 isothermal integration of
CRECK C1-C3 HT (`C1_C3_HT_114_1999`, Serse et al., Carbon Trends 11 (2023) 100263)
cross-checked against GRI-Mech 3.0 (`gri30.yaml`), Norinaga & Deutschmann (2007/2008),
Li et al. (2008 Table 1), and the frozen M3 `m3-lh-pathway` (F4) competitive single-site
Langmuir-Hinshelwood surface closure. Zero runtime dependency on Cantera; zero blind-split fitting.
"""
from __future__ import annotations

import math
from typing import Any
import numpy as np

from .m3_kinetics import m3_lh_site_fraction
from .materials import R_GAS
from .p0_physics import _LOG_K_AROM, _LOG_X_AXIS, _T_AXIS_K, _X_C2H2_AXIS

# ---------------------------------------------------------------------------
# Exact 5-species + solid-carbon stoichiometry matrix:
# Species basis: [C3H8, C2H4, C6H6, H2, C2H2, C(s)]
# Reactions:     [G1, G2a, G2b, G3, S1, S2, S5, S3]
# ---------------------------------------------------------------------------
M6_PROPANE_ELEMENT_MATRIX = np.array(
    [
        [3.0, 2.0, 6.0, 0.0, 2.0, 1.0],  # C atoms
        [8.0, 4.0, 6.0, 2.0, 2.0, 0.0],  # H atoms
    ],
    dtype=np.float64,
)

M6_PROPANE_STOICH_MATRIX = np.array(
    [
        # G1    G2a   G2b       G3        S1    S2    S5    S3
        [-1.0,  0.0,  0.0,      0.0,     -1.0,  0.0,  0.0,  0.0],  # C3H8
        [ 1.5, -1.0, -1.0,      0.0,      0.0, -1.0,  0.0,  0.0],  # C2H4
        [ 0.0,  0.0,  1.0/3.0,  1.0/3.0,  0.0,  0.0,  0.0, -1.0],  # C6H6
        [ 1.0,  1.0,  1.0,      0.0,      4.0,  2.0,  1.0,  3.0],  # H2
        [ 0.0,  1.0,  0.0,     -1.0,      0.0,  0.0, -1.0,  0.0],  # C2H2
        [ 0.0,  0.0,  0.0,      0.0,      3.0,  2.0,  2.0,  6.0],  # C(s)
    ],
    dtype=np.float64,
)

# ---------------------------------------------------------------------------
# Precomputed 10x5 CRECK C1-C3 HT isothermal (T, P) homogeneous rate tables
# Zero Cantera dependency at runtime.
# ---------------------------------------------------------------------------
M6_PROPANE_T_K = np.array(
    [1073.15, 1123.15, 1173.15, 1223.15, 1273.15, 1323.15, 1373.15, 1423.15, 1473.15, 1523.15],
    dtype=np.float64,
)
M6_PROPANE_P_KPA = np.array([0.5, 2.0, 5.0, 20.0, 50.0], dtype=np.float64)
_M6_PROPANE_LOG_P = np.log(M6_PROPANE_P_KPA)

# G1: C3H8 -> 1.5 C2H4 + H2  [1/s]
M6_PROPANE_K1 = np.array(
    [
        [0.6341863415158198, 0.9770232620948598, 1.3560640429686257, 2.0648424230050786, 2.6493574566220808],
        [2.4960090576448826, 3.8702892397749706, 5.488331653277952, 8.705315964094556, 11.345962910567767],
        [8.836144591325183, 13.466365648639844, 19.214928526618948, 31.60710455166214, 42.178978694253125],
        [28.0917160639249, 41.98747116610883, 59.662211127613965, 100.61120397915693, 137.1030739752031],
        [81.29370233445412, 119.47709331808912, 167.77965954386872, 285.33401815519494, 392.48861150530155],
        [216.73396862997365, 313.76968841315704, 432.53466387847294, 725.365317037839, 988.792205196173],
        [538.416507813074, 762.761530455604, 1021.8919396222503, 1646.7784655260073, 2193.713763411748],
        [1254.5733203229854, 1711.0472237889066, 2205.5841085950065, 3368.193681864196, 4393.463859190827],
        [2754.753574149284, 3575.6673680611707, 4439.9627302304125, 6465.557154434246, 8184.173651405266],
        [5757.441361035102, 7135.0821106375715, 8533.846091224197, 10553.702948788658, 10687.466881548089],
    ],
    dtype=np.float64,
)

# G2a: C2H4 -> C2H2 + H2  [1/s]
M6_PROPANE_K2A = np.array(
    [
        [0.0035011128820220173, 0.005415923168570138, 0.006870616920975785, 0.008332769463771235, 0.008768188538345089],
        [0.017995041766895644, 0.02270996969247364, 0.025725746317892408, 0.027864762646095945, 0.027672747947897144],
        [0.059466677396339755, 0.06439411092633177, 0.07127589010651185, 0.08251784453096124, 0.08892309779808977],
        [0.13910969912978605, 0.15374061877145573, 0.1829639784432404, 0.24632773055939153, 0.30290276651525855],
        [0.3111301469637031, 0.3908630180424518, 0.5127394104055223, 0.8303332945381579, 1.122385331184044],
        [0.8171208593756604, 1.1665773109762692, 1.6120519702427345, 2.6751387932801975, 3.6808376899687],
        [2.3911489130211936, 3.472978478268343, 4.780345654433319, 7.73942921236709, 10.896528326321809],
        [6.628564536595484, 9.490548965968994, 12.955269506473838, 20.614154547428104, 29.54568992444549],
        [16.69644351579646, 23.700441546957776, 32.08064259739004, 50.82545865713598, 73.36312388987709],
        [32.97437507254438, 48.041122385304696, 70.46151838408665, 115.18160963226639, 166.8259053970352],
    ],
    dtype=np.float64,
)

# G2b (pure C3H8 limit): C2H4 -> (1/3) C6H6 + H2  [1/s] (C3-propargyl/C4 parallel channel)
M6_PROPANE_K2B_PURE = np.array(
    [
        [0.0005388117874154623, 0.0017099482730797498, 0.0035105556759819872, 0.009818896097815694, 0.022219855163770133],
        [0.00839932019498591, 0.014094378301015767, 0.02095851448721464, 0.04418658246089051, 0.0885098057786073],
        [0.040430850365436005, 0.044042334072628926, 0.05747202200364826, 0.12714756168077143, 0.25157745794589637],
        [0.09267341814164261, 0.10103868075572177, 0.14197194618521153, 0.32412982202054313, 0.5995569171945515],
        [0.19255023719904812, 0.2525159021119739, 0.35873138011354605, 0.7501182031266123, 1.4091428098662087],
        [0.490558021261163, 0.7114627751555607, 0.9495110152377353, 1.7676571497993228, 3.3701313827749697],
        [1.3706047523626836, 1.9494239058299265, 2.4295667420758043, 4.18200995287264, 7.763028714715958],
        [3.2547044170955686, 4.664730064670416, 5.742632308414688, 9.659365003192889, 17.097262034591534],
        [5.153141731003027, 8.498315493073022, 11.781603094969316, 21.223682739839962, 36.087418492052485],
        [4.010519814315124, 8.281183585198216, 17.85572469047656, 41.23532271895522, 70.02730424576046],
    ],
    dtype=np.float64,
)

_M6_PROPANE_LOG_K1 = np.log(np.maximum(M6_PROPANE_K1, 1.0e-20))
_M6_PROPANE_LOG_K2A = np.log(np.maximum(M6_PROPANE_K2A, 1.0e-20))
_M6_PROPANE_LOG_K2B = np.log(np.maximum(M6_PROPANE_K2B_PURE, 1.0e-20))

M6_PROPANE_K2B_XHC_EXP: float = 0.38
M6_PROPANE_COLD_CUTOFF_K: float = 550.0
M6_PROPANE_EXTRAP_EA1_J_MOL: float = 260000.0
M6_PROPANE_EXTRAP_EA2_J_MOL: float = 250000.0
M6_PROPANE_NORINAGA_LOW_P_FLOOR: float = 0.015  # 0.45 kPa / 30 kPa

M6_PROPANE_KINETICS_PROVENANCE: dict[str, Any] = {
    "modelId": "m6-propane-pathway",
    "candidateCode": "P-B",
    "zeroFitting": True,
    "speciesBasis": ["C3H8", "C2H4", "C6H6", "H2", "C2H2"],
    "stoichiometry": {
        "reactions": [
            "G1: C3H8 -> 1.5 C2H4 + H2",
            "G2a: C2H4 -> C2H2 + H2",
            "G2b: C2H4 -> (1/3) C6H6 + H2",
            "G3: C2H2 -> (1/3) C6H6",
            "S1: C3H8 -> 3 C(s) + 4 H2 (k_s1 = 0)",
            "S2: C2H4 -> 2 C(s) + 2 H2",
            "S5: C2H2 -> 2 C(s) + H2",
            "S3: C6H6 -> 6 C(s) + 3 H2",
        ],
        "maxAbsElementalDefect": float(np.max(np.abs(M6_PROPANE_ELEMENT_MATRIX @ M6_PROPANE_STOICH_MATRIX))),
    },
    "gasPhase": {
        "source": "CRECK C1-C3 HT (C1_C3_HT_114_1999) 10x5 (T, P) isothermal tables + Norinaga C2H2 aromatization",
        "gridTK": [float(M6_PROPANE_T_K[0]), float(M6_PROPANE_T_K[-1])],
        "gridPKPa": [float(M6_PROPANE_P_KPA[0]), float(M6_PROPANE_P_KPA[-1])],
        "k2bHydrocarbonMoleFracExponent": M6_PROPANE_K2B_XHC_EXP,
        "norinagaLowPFloorRatio": M6_PROPANE_NORINAGA_LOW_P_FLOOR,
        "coldCutoffK": M6_PROPANE_COLD_CUTOFF_K,
        "runtimeCanteraRequired": False,
        "references": [
            "Serse et al., Carbon Trends 11 (2023) 100263 (DOI: 10.1016/j.cartre.2023.100263)",
            "Smith et al., GRI-Mech 3.0 (1999) cross-check via Cantera gri30.yaml",
            "Norinaga & Deutschmann, Ind. Eng. Chem. Res. 46(11) (2007) 3547-3557 (DOI: 10.1021/ie061207p)",
            "Norinaga, Janardhanan & Deutschmann, Int. J. Chem. Kinet. 40(4) (2008) 199-208 (DOI: 10.1002/kin.20302)",
            "Ziegler, Fournet & Marquaire, J. Anal. Appl. Pyrolysis 73(1) (2005) 107-115 (DOI: 10.1016/j.jaap.2004.12.005)",
            "Sundaram & Froment, Chem. Eng. Sci. 32(6) (1977) 601-607 (DOI: 10.1016/0009-2509(77)80225-X)",
            "Laidler, Sagert & Wojciechowski, Proc. R. Soc. A 270 (1962) 242-253 (DOI: 10.1098/rspa.1962.0215)",
        ],
    },
    "surfacePhase": {
        "source": "Li et al. (2008 Table 1) C2H4/C2H2/C6H6 velocities + frozen M3 m3-lh-pathway (F4) competitive LH",
        "directAlkaneDeposition": False,
        "kH2M3PerMol": 3.8,
        "kHcM3PerMol": 2.5,
        "references": [
            "Li, Norinaga, Zhang & Deutschmann, Compos. Sci. Technol. 68(5) (2008) 1097-1104 (DOI: 10.1016/j.compscitech.2007.07.007)",
            "Li & Deutschmann, Chem. Eng. Sci. 62 (2007) 4976-4982 (DOI: 10.1016/j.ces.2007.01.069)",
            "Becker & Huttinger, Carbon 36(3) (1998) 213-224 (DOI: 10.1016/S0008-6223(97)00177-2)",
            "Zhang, Hu & Huttinger, Carbon 40(14) (2002) 2529-2545 (DOI: 10.1016/S0008-6223(02)00206-3)",
        ],
    },
}


def is_m6_propane_kinetics(config_or_model: Any) -> bool:
    """Return True when the given Config or kineticsModel string selects M6 propane pathway."""
    model = config_or_model if isinstance(config_or_model, str) else getattr(config_or_model, "kineticsModel", "")
    return model == "m6-propane-pathway"


def _log_bilinear_tp(
    T_K: np.ndarray,
    pressure_kpa: float,
    t_axis: np.ndarray,
    log_p_axis: np.ndarray,
    log_mat: np.ndarray,
) -> np.ndarray:
    t_arr = np.clip(np.asarray(T_K, dtype=np.float64), t_axis[0], t_axis[-1])
    lp = float(np.clip(math.log(max(float(pressure_kpa), 1.0e-3)), log_p_axis[0], log_p_axis[-1]))
    ti = np.clip(np.searchsorted(t_axis, t_arr) - 1, 0, len(t_axis) - 2)
    pi = int(np.clip(np.searchsorted(log_p_axis, lp) - 1, 0, len(log_p_axis) - 2))
    wt = np.clip((t_arr - t_axis[ti]) / np.maximum(t_axis[ti + 1] - t_axis[ti], 1.0e-12), 0.0, 1.0)
    wp = float(np.clip((lp - log_p_axis[pi]) / max(log_p_axis[pi + 1] - log_p_axis[pi], 1.0e-12), 0.0, 1.0))
    v0 = (1.0 - wp) * log_mat[ti, pi] + wp * log_mat[ti, pi + 1]
    v1 = (1.0 - wp) * log_mat[ti + 1, pi] + wp * log_mat[ti + 1, pi + 1]
    return np.exp((1.0 - wt) * v0 + wt * v1)


def m6_propane_homogeneous_rates(
    T_K: np.ndarray | float,
    pressure_kpa: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return CRECK C1-C3 HT (k_g1, k_g2a, k_g2b_pure) [1/s] with smooth cold Arrhenius decay."""
    T = np.clip(np.asarray(T_K, dtype=np.float64), 280.0, 2600.0)
    k_g1 = _log_bilinear_tp(T, pressure_kpa, M6_PROPANE_T_K, _M6_PROPANE_LOG_P, _M6_PROPANE_LOG_K1)
    k_g2a = _log_bilinear_tp(T, pressure_kpa, M6_PROPANE_T_K, _M6_PROPANE_LOG_P, _M6_PROPANE_LOG_K2A)
    k_g2b_pure = _log_bilinear_tp(T, pressure_kpa, M6_PROPANE_T_K, _M6_PROPANE_LOG_P, _M6_PROPANE_LOG_K2B)

    below_800 = T < M6_PROPANE_T_K[0]
    if np.any(below_800):
        t_cold_gate = np.where(T > M6_PROPANE_COLD_CUTOFF_K, 1.0, 0.0)
        inv_delta = 1.0 / np.maximum(T, 280.0) - 1.0 / M6_PROPANE_T_K[0]
        extrap_1 = np.exp(-M6_PROPANE_EXTRAP_EA1_J_MOL / R_GAS * inv_delta)
        extrap_2 = np.exp(-M6_PROPANE_EXTRAP_EA2_J_MOL / R_GAS * inv_delta)
        k_g1 = np.where(below_800, k_g1 * extrap_1, k_g1) * t_cold_gate
        k_g2a = np.where(below_800, k_g2a * extrap_2, k_g2a) * t_cold_gate
        k_g2b_pure = np.where(below_800, k_g2b_pure * extrap_2, k_g2b_pure) * t_cold_gate
    return k_g1, k_g2a, k_g2b_pure


def m6_propane_k2b_rate(
    k_g2b_pure: np.ndarray,
    T_K: np.ndarray,
    pressure_kpa: float,
    c1: np.ndarray,
    c2: np.ndarray,
    c3: np.ndarray,
    c5: np.ndarray,
) -> np.ndarray:
    """Scale CRECK direct C3-propargyl/C4 aromatization rate by local hydrocarbon mole fraction."""
    T = np.asarray(T_K, dtype=np.float64)
    c_tot = max(float(pressure_kpa) * 1000.0, 100.0) / (R_GAS * np.maximum(T, 300.0))
    c_hc = np.maximum(c1, 0.0) + np.maximum(c2, 0.0) + np.maximum(c5, 0.0) + np.maximum(c3, 0.0)
    x_hc = np.clip(c_hc / np.maximum(c_tot, 1.0e-9), 1.0e-4, 1.0)
    return np.asarray(k_g2b_pure, dtype=np.float64) * np.power(x_hc, M6_PROPANE_K2B_XHC_EXP)


def m6_propane_norinaga_k3_rate(
    T_K: np.ndarray,
    pressure_kpa: float,
    c5: np.ndarray,
) -> np.ndarray:
    """Norinaga & Deutschmann (2007/2008) C2H2 aromatization rate [1/s] with 0.45 kPa low-P floor."""
    T = np.asarray(T_K, dtype=np.float64)
    c_tot = max(float(pressure_kpa) * 1000.0, 100.0) / (R_GAS * np.maximum(T, 300.0))
    x_arr = np.clip(np.maximum(c5, 0.0) / np.maximum(c_tot, 1.0e-9), _X_C2H2_AXIS[0], _X_C2H2_AXIS[-1])
    t_arr = np.clip(T, _T_AXIS_K[0], _T_AXIS_K[-1])
    t_b, x_b = np.broadcast_arrays(t_arr, x_arr)
    log_x = np.log(x_b)
    ti = np.clip(np.searchsorted(_T_AXIS_K, t_b) - 1, 0, len(_T_AXIS_K) - 2)
    xi = np.clip(np.searchsorted(_LOG_X_AXIS, log_x) - 1, 0, len(_LOG_X_AXIS) - 2)
    wt = np.clip((t_b - _T_AXIS_K[ti]) / np.maximum(_T_AXIS_K[ti + 1] - _T_AXIS_K[ti], 1.0e-12), 0.0, 1.0)
    wx = np.clip((log_x - _LOG_X_AXIS[xi]) / np.maximum(_LOG_X_AXIS[xi + 1] - _LOG_X_AXIS[xi], 1.0e-12), 0.0, 1.0)
    v00 = _LOG_K_AROM[ti, xi]
    v01 = _LOG_K_AROM[ti, xi + 1]
    v10 = _LOG_K_AROM[ti + 1, xi]
    v11 = _LOG_K_AROM[ti + 1, xi + 1]
    log_k = (1.0 - wt) * ((1.0 - wx) * v00 + wx * v01) + wt * ((1.0 - wx) * v10 + wx * v11)
    p_factor = float(np.clip(float(pressure_kpa) / 30.0, M6_PROPANE_NORINAGA_LOW_P_FLOOR, 5.0)) ** 0.95
    k3 = np.exp(log_k) * p_factor
    return np.where(T > M6_PROPANE_COLD_CUTOFF_K, k3, 0.0)


def m6_propane_lh_site_fraction(
    c2: np.ndarray,
    c4: np.ndarray,
    c5: np.ndarray,
    hydrogen_inhibition_scale: float = 1.0,
) -> np.ndarray:
    """Delegate competitive LH site fraction to frozen M3 `m3-lh-pathway` (F4) single source of truth."""
    return m3_lh_site_fraction(
        "m3-lh-pathway",
        c2,
        c4,
        c5,
        hydrogen_inhibition_scale=hydrogen_inhibition_scale,
    )
