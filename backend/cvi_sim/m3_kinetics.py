"""Opt-in Phase M3 methane CVI kinetics closures and provenance metadata.

All closures are strictly state-local (T, P, c_i, S_v) with ZERO fiber-volume-fraction,
elapsed-time, or axial-coordinate multipliers.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import numpy as np

from .materials import R_GAS

M3_CH4_WALL_EA_JMOL = 471100.0  # CRECK thermal active-site formation scale [J/mol]
M3_CH4_WALL_TREF_K = 1368.0     # Reference temperature [K]

# Cantera GRI-Mech 3.0 constant-pressure isothermal batch extraction (0.2 s, 1% C2H4 / 99% N2)
# at 30 kPa with pressure scaling exponent ln(1.0406/0.7932)/ln(30/22.5) = 0.94 and
# exact H- and C-conserving stoichiometric yield y_C2H2 = 1.0 (C2H4 -> C2H2 + H2).
GRI_C2H4_1PCT_T_K = np.array([1073.0, 1173.0, 1273.0, 1343.0, 1368.0, 1423.0, 1523.0], dtype=np.float64)
GRI_C2H4_1PCT_K30_S = np.array([2.0e-4, 4.4e-3, 0.0900, 0.5867, 1.0406, 2.9960, 13.0440], dtype=np.float64)
GRI_C2H4_1PCT_PEXP = 0.94


@dataclass(frozen=True)
class M3KineticsSpec:
    model_id: str
    candidate_code: str
    k_h2_m3_per_mol: float
    k_hc_m3_per_mol: float
    s_sat_m_inv: float
    k_max_1368_s: float
    ea_ch4_j_per_mol: float
    t_ref_k: float
    use_gri_1pct_c2h4: bool
    y_c2h2_fixed: float | None


M3_KINETICS_SPECS: dict[str, M3KineticsSpec] = {
    "m3-lh-saturated": M3KineticsSpec(
        model_id="m3-lh-saturated",
        candidate_code="F1",
        k_h2_m3_per_mol=4.0,
        k_hc_m3_per_mol=0.0,
        s_sat_m_inv=25000.0,
        k_max_1368_s=4.2,
        ea_ch4_j_per_mol=M3_CH4_WALL_EA_JMOL,
        t_ref_k=M3_CH4_WALL_TREF_K,
        use_gri_1pct_c2h4=False,
        y_c2h2_fixed=None,
    ),
    "m3-lh-pathway": M3KineticsSpec(
        model_id="m3-lh-pathway",
        candidate_code="F4",
        k_h2_m3_per_mol=3.8,
        k_hc_m3_per_mol=2.5,
        s_sat_m_inv=18000.0,
        k_max_1368_s=2.8,
        ea_ch4_j_per_mol=M3_CH4_WALL_EA_JMOL,
        t_ref_k=M3_CH4_WALL_TREF_K,
        use_gri_1pct_c2h4=True,
        y_c2h2_fixed=1.0,
    ),
}

M3_KINETICS_PROVENANCE: dict[str, dict[str, Any]] = {
    "m3-lh-saturated": {
        "candidateCode": "F1",
        "tier": "tier-1-conservative",
        "lhSiteInhibition": {
            "form": "theta = 1 / (1 + (K_H2 / h_scale) * c_H2)",
            "appliedUniformlyTo": ["i1", "i2", "i5", "i3"],
            "kH2M3PerMol": 4.0,
            "kHcM3PerMol": 0.0,
            "formProvenance": "primary-analytical",
            "valueProvenance": "phenomenological-calibrated",
            "references": [
                "Becker & Huttinger, Carbon 36(3) (1998) 213-224 (10.1016/S0008-6223(97)00177-2)",
                "Benzinger & Huttinger, Carbon 37(6) (1999) 931-940 (10.1016/S0008-6223(98)00248-6)",
            ],
        },
        "methaneWallActivation": {
            "form": "act_scale * k_max_1368 * exp(Ea/R * (1/1368 - 1/T)) * (S_v / (S_sat + S_v)) * I_CRECK",
            "kMax1368S": 4.2,
            "sSatMInv": 25000.0,
            "eaJPerMol": M3_CH4_WALL_EA_JMOL,
            "eaProvenance": "primary-table",
            "ceilingProvenance": "phenomenological-calibrated",
            "references": [
                "Serse et al., Carbon Trends 11 (2023) 100263 (10.1016/j.cartre.2023.100263)",
                "Hu et al., Sci. China Mater. 62(6) (2019) 840-852 (10.1007/s40843-018-9379-7)",
            ],
        },
        "c2h4Pathway": {
            "source": "legacy-norinaga",
            "provenance": "phenomenological-calibrated",
            "passiveByproductCarbon": True,
        },
    },
    "m3-lh-pathway": {
        "candidateCode": "F4",
        "tier": "tier-2-full-pathway",
        "lhSiteInhibition": {
            "form": "theta = 1 / (1 + (K_H2 / h_scale) * c_H2 + K_HC * (c_C2H4 + c_C2H2))",
            "appliedUniformlyTo": ["i1", "i2", "i5", "i3"],
            "kH2M3PerMol": 3.8,
            "kHcM3PerMol": 2.5,
            "formProvenance": "primary-analytical",
            "valueProvenance": "phenomenological-calibrated",
            "references": [
                "Becker & Huttinger, Carbon 36(3) (1998) 213-224 (10.1016/S0008-6223(97)00177-2)",
                "Zhang, Hu & Huttinger, Carbon 40(14) (2002) 2529-2545 (10.1016/S0008-6223(02)00206-3)",
            ],
        },
        "methaneWallActivation": {
            "form": "act_scale * k_max_1368 * exp(Ea/R * (1/1368 - 1/T)) * (S_v / (S_sat + S_v)) * I_CRECK",
            "kMax1368S": 2.8,
            "sSatMInv": 18000.0,
            "eaJPerMol": M3_CH4_WALL_EA_JMOL,
            "eaProvenance": "primary-table",
            "ceilingProvenance": "phenomenological-calibrated",
            "references": [
                "Serse et al., Carbon Trends 11 (2023) 100263 (10.1016/j.cartre.2023.100263)",
                "Hu et al., Sci. China Mater. 62(6) (2019) 840-852 (10.1007/s40843-018-9379-7)",
            ],
        },
        "c2h4Pathway": {
            "source": "cantera-gri30-1pct-c2h4-0.2s",
            "provenance": "cantera-gri30",
            "pressureExponent": GRI_C2H4_1PCT_PEXP,
            "yC2H2": 1.0,
            "passiveByproductCarbon": False,
            "references": [
                "Smith et al., GRI-Mech 3.0 (1999) via Cantera gri30.yaml",
            ],
        },
    },
}


def get_m3_kinetics_spec(kinetics_model: str) -> M3KineticsSpec:
    try:
        return M3_KINETICS_SPECS[kinetics_model]
    except KeyError as exc:
        raise ValueError(f"Unknown M3 kinetics model: {kinetics_model}") from exc


def uses_m3_c2h4_pathway(kinetics_model: str) -> bool:
    spec = M3_KINETICS_SPECS.get(kinetics_model)
    return bool(spec and spec.use_gri_1pct_c2h4)


def gri_1pct_c2h4_rate(T_K: np.ndarray | float, pressure_kpa: float) -> np.ndarray:
    """Cantera GRI-Mech 3.0 1% C2H4 / 99% N2 0.2 s apparent cracking rate [1/s]."""
    log_k = np.interp(np.asarray(T_K, dtype=np.float64), GRI_C2H4_1PCT_T_K, np.log(GRI_C2H4_1PCT_K30_S))
    p_fac = float(np.clip(pressure_kpa / 30.0, 0.2, 5.0)) ** GRI_C2H4_1PCT_PEXP
    return np.exp(log_k) * p_fac


def m3_wall_saturated_ch4_rate(
    kinetics_model: str,
    T_K: np.ndarray,
    s_v: np.ndarray,
    porous_mask: np.ndarray,
    activation_scale: float = 1.0,
) -> np.ndarray:
    """Bounded wall-radical-pool CH4 activation rate [1/s] (multiplied by CRECK I_CRECK during assembly)."""
    spec = get_m3_kinetics_spec(kinetics_model)
    T = np.clip(np.asarray(T_K, dtype=np.float64), 280.0, 2600.0)
    act_scale = float(np.clip(activation_scale, 0.0, 10.0))
    k_max_t = spec.k_max_1368_s * np.exp(spec.ea_ch4_j_per_mol / R_GAS * (1.0 / spec.t_ref_k - 1.0 / T))
    sv = np.maximum(np.asarray(s_v, dtype=np.float64), 0.0)
    return act_scale * k_max_t * (sv / np.maximum(spec.s_sat_m_inv + sv, 1.0)) * porous_mask


def m3_lh_site_fraction(
    kinetics_model: str,
    c2: np.ndarray,
    c4: np.ndarray,
    c5: np.ndarray,
    hydrogen_inhibition_scale: float = 1.0,
) -> np.ndarray:
    """Single-active-site Langmuir-Hinshelwood free-site fraction theta in (0, 1]."""
    spec = get_m3_kinetics_spec(kinetics_model)
    h_scale = float(np.clip(hydrogen_inhibition_scale, 0.1, 10.0))
    c4_pos = np.maximum(np.asarray(c4, dtype=np.float64), 0.0)
    denom = 1.0 + (spec.k_h2_m3_per_mol / h_scale) * c4_pos
    if spec.k_hc_m3_per_mol > 0.0:
        c2_pos = np.maximum(np.asarray(c2, dtype=np.float64), 0.0)
        c5_pos = np.maximum(np.asarray(c5, dtype=np.float64), 0.0)
        denom = denom + spec.k_hc_m3_per_mol * (c2_pos + c5_pos)
    return 1.0 / denom
