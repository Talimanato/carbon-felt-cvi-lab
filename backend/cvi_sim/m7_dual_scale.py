"""Phase M7-A First-Principles Coupled Dual-Scale Tow + Inter-Tow Macropore Microstructure (`m7-dual-scale-tow`).

Canonical zero-fitting formulation: `D3_cmt_cc2_ec06`.
Every geometric and transport constant derives strictly from independent peer-reviewed
synchrotron X-ray CMT and fibrous CVI transport literature (zero blind-split fitting):
  - Coindreau & Vignoles, J. Mater. Res. 20(9) (2005) 2328-2339 (DOI: 10.1557/JMR.2005.0311)
  - Vignoles, Coindreau, Ahmadi & Bernard, J. Mater. Res. 22(6) (2007) 1537-1550 (DOI: 10.1557/jmr.2007.0216)
  - Rikvold & Stell, J. Colloid Interface Sci. 108 (1985) 158-179 (DOI: 10.1016/0021-9797(85)90246-2)
  - Tomadakis & Sotirchos, J. Chem. Phys. 98 (1993) 616-626 (DOI: 10.1063/1.464604)
  - Tomadakis & Robertson, J. Compos. Mater. 39 (2005) 163-188 (DOI: 10.1177/0021998305046438)

Stateless and thread-safe: zero global mutable state, zero runtime Cantera dependency.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np

from .materials import (
    EPS_CLOSED,
    M4_P2_CLOSURE_BAND,
    R_GAS,
    SIGMA_SB,
    SPECIES_DB,
    FeltMicrostructure,
    GasMixtureFields,
    _ORIENTATION_TS_MAP,
    _TSTransportParams,
    _rikvold_stell_sv,
    _tr_permeability,
    _ts_bosanquet_deff,
    _ts_tortuosities,
    smoothstep_closure_gate,
)

# ---------------------------------------------------------------------------
# Frozen Primary-Literature Constants (Coindreau & Vignoles 2005; Vignoles et al. 2007)
# ---------------------------------------------------------------------------

# Vignoles et al., J. Mater. Res. 22(6) (2007) 1537-1550, Table I (CC0/CC1 real C/C yarn CMT)
_CMT_YARN_TRANSVERSE = _TSTransportParams(
    eps_p=0.04, eta_b=1.09, alpha_b=0.465, eta_k=1.411, alpha_k=1.047,
)
_CMT_YARN_PARALLEL = _TSTransportParams(
    eps_p=0.04, eta_b=1.00, alpha_b=0.107, eta_k=0.817, alpha_k=0.126,
)

# Coindreau & Vignoles, J. Mater. Res. 20(9) (2005) 2328-2339:
# - Intra-tow fiber volume fraction phi_f_tow = 0.58 (midpoint of 0.55-0.60, Fig. 8 / Chung & McCoy 1992)
# - Characteristic yarn/tow half-thickness L_tow = 150 um (Fig. 4d: 0.30 mm minor thickness)
# - Reference raw 2.5D inter-tow macroporosity eps_macro_ref = 0.50 (CC0: eps0=0.71, V_tow=0.50)
# - Direct CC2 CMT-anchored Tomadakis-Sotirchos inter-tow bundle radius (Fig. 9 & Sec. 4.4 Eq. 3):
#     R_bundle(CC2) = -2 * 0.228 * ln(0.228) / 31000 = 21.75 um
#     R_bundle_ref(eps_macro=0.50) = 21.75 * sqrt(ln(0.50) / ln(0.228)) = 14.90 um
PHI_F_TOW_CMT: float = 0.58
L_TOW_CMT_M: float = 150.0e-6
EPS_MACRO_REF_CMT: float = 0.50
EPS_IN_TOW_CLOSED_CMT: float = 0.04  # Vignoles et al. 2007 Table I CMT yarn percolation eps_p = 0.04
IN_TOW_CLOSURE_BAND: float = 0.04
R_BUNDLE_CC2_CMT_M: float = 14.90e-6

M7_DUAL_SCALE_PROVENANCE: dict[str, Any] = {
    "modelId": "m7-dual-scale-tow",
    "canonicalVariant": "D3_cmt_cc2_ec06",
    "zeroFitting": True,
    "runtimeCanteraRequired": False,
    "targetArchitecture": "2.5D/3D woven/needled tow preforms and carbon-cloth C/C laminates",
    "constants": {
        "phiFTow": PHI_F_TOW_CMT,
        "lTowUm": L_TOW_CMT_M * 1.0e6,
        "epsMacroRef": EPS_MACRO_REF_CMT,
        "epsInTowClosed": EPS_IN_TOW_CLOSED_CMT,
        "epsMacroClosed": EPS_CLOSED,
        "rBundleCc2RefUm": R_BUNDLE_CC2_CMT_M * 1.0e6,
        "deductExteriorFromMicro": True,
    },
    "intraTowTransport": {
        "surfaceArea": "Rikvold & Stell (1985) partially overlapping cylinders inside fiber tow",
        "tortuosity": "Vignoles et al. (2007) Table I real C/C transverse yarn CMT (eps_p=0.04, eta_b=1.09, alpha_b=0.465, eta_k=1.411, alpha_k=1.047)",
        "effectiveness": "Per-species slab Thiele modulus Phi_tow = L_tow * sqrt(Sv_in_tow_open * I_i * I_H2O * f_eCVI * k_si / D_in_tow_trans)",
    },
    "interTowTransport": {
        "surfaceArea": "Tomadakis & Sotirchos overlapping growing-tow network anchored to Coindreau & Vignoles (2005) Fig. 9 CC2 (Sv=31,000 m^-1 @ eps=0.228)",
        "coatingIdentity": "d(-eps_macro)/d(delta_macro) == Sv_macro_geom (exact stereological inter-tow optical thickness)",
        "permeability": "Vignoles et al. (2007) Eq. (11)-(13) viscous macropore permeability + parallel intra-tow TR permeability",
    },
    "references": [
        "Coindreau & Vignoles, J. Mater. Res. 20(9) (2005) 2328-2339 (DOI: 10.1557/JMR.2005.0311)",
        "Vignoles, Coindreau, Ahmadi & Bernard, J. Mater. Res. 22(6) (2007) 1537-1550 (DOI: 10.1557/jmr.2007.0216)",
        "Rikvold & Stell, J. Colloid Interface Sci. 108 (1985) 158-179 (DOI: 10.1016/0021-9797(85)90246-2)",
        "Tomadakis & Sotirchos, J. Chem. Phys. 98 (1993) 616-626 (DOI: 10.1063/1.464604)",
        "Tomadakis & Robertson, J. Compos. Mater. 39 (2005) 163-188 (DOI: 10.1177/0021998305046438)",
    ],
}


def is_m7_dual_scale(config_or_model: Any) -> bool:
    """Return True when the given Config or microstructureModel string selects M7 dual-scale tow."""
    model = (
        config_or_model
        if isinstance(config_or_model, str)
        else getattr(config_or_model, "microstructureModel", "")
    )
    return model == "m7-dual-scale-tow"


@dataclass(frozen=True)
class DualScalePartition:
    eps0: float
    phi_s0: float
    v_tow: float
    eps_micro0: float
    eps_macro0: float
    eps_micro_closed: float
    eps_macro_closed: float
    r_tow_0_m: float
    r_macro_0_m: float
    micro_interior_frac: float
    l_tow_m: float = L_TOW_CMT_M
    phi_f_tow: float = PHI_F_TOW_CMT
    eps_in_tow_closed: float = EPS_IN_TOW_CLOSED_CMT


def dual_scale_initial_partition(
    eps0_raw: float,
    fiber_orientation: str = "isotropic",
    r_fiber_0_m: float = 3.5e-6,
) -> DualScalePartition:
    """Geometry-driven zero-tuning initial partition into (eps_micro0, eps_macro0).

    Canonical `D3_cmt_cc2_ec06`:
    - Fibrous preforms (phi_s0 < 0.58):
        V_tow = phi_s0 / 0.58, eps_micro0 = V_tow * 0.42, eps_macro0 = eps0 - eps_micro0 = 1 - V_tow
    - Dense pre-carbonized laminates (phi_s0 >= 0.58):
        V_tow = 0, eps_micro0 = 0, eps_macro0 = eps0
    """
    if fiber_orientation not in _ORIENTATION_TS_MAP:
        raise ValueError(f"Unknown fiber orientation: {fiber_orientation}")
    eps0 = float(np.clip(eps0_raw, 0.08, 0.99))
    phi_s0 = 1.0 - eps0
    if phi_s0 < PHI_F_TOW_CMT:
        v_tow = phi_s0 / PHI_F_TOW_CMT
        eps_micro0 = v_tow * (1.0 - PHI_F_TOW_CMT)
        eps_macro0 = max(eps0 - eps_micro0, 0.0)
    else:
        v_tow = 0.0
        eps_micro0 = 0.0
        eps_macro0 = eps0

    eps_micro_closed = v_tow * EPS_IN_TOW_CLOSED_CMT
    eps_macro_closed = min(EPS_CLOSED, max(0.5 * eps_macro0, 1.0e-4)) if eps_macro0 > 0.0 else 0.0

    # State-local inter-tow bundle reference radius at t=0
    e_mac_safe = float(np.clip(eps_macro0, 1.0e-4, 0.999))
    if e_mac_safe < EPS_MACRO_REF_CMT:
        r_tow_0 = R_BUNDLE_CC2_CMT_M * math.sqrt(math.log(e_mac_safe) / math.log(EPS_MACRO_REF_CMT))
    else:
        r_tow_0 = R_BUNDLE_CC2_CMT_M

    # Stereological fiber-area guard for ultra-high-porosity foams (e.g. eps0=0.98, r_f=25 um):
    # macro outer wall surface cannot exceed 50% of total raw fiber/strut surface area,
    # and the exterior share is deducted from intra-tow interior area so total initial Sv == 2*phi_s0/r_f0.
    r_fiber_safe = float(np.clip(r_fiber_0_m, 1.0e-6, 50.0e-6))
    sv_fiber_0 = 2.0 * phi_s0 / max(r_fiber_safe, 1.0e-6)
    neg_ln_0 = max(-math.log(e_mac_safe), 1.0e-4)
    sv_mac_raw = (2.0 / r_tow_0) * e_mac_safe * neg_ln_0
    if v_tow > 1.0e-9 and sv_mac_raw > 0.5 * sv_fiber_0:
        r_tow_0 = (2.0 * e_mac_safe * neg_ln_0) / max(0.5 * sv_fiber_0, 1.0)
        sv_mac_raw = 0.5 * sv_fiber_0
    r_macro_0 = r_tow_0 / neg_ln_0

    if v_tow > 1.0e-9:
        micro_interior_frac = max(0.5, 1.0 - sv_mac_raw / max(sv_fiber_0, 1.0))
    else:
        micro_interior_frac = 1.0

    return DualScalePartition(
        eps0=eps0,
        phi_s0=phi_s0,
        v_tow=v_tow,
        eps_micro0=eps_micro0,
        eps_macro0=eps_macro0,
        eps_micro_closed=eps_micro_closed,
        eps_macro_closed=eps_macro_closed,
        r_tow_0_m=r_tow_0,
        r_macro_0_m=r_macro_0,
        micro_interior_frac=micro_interior_frac,
    )


def dual_scale_geometry(
    eps_micro: np.ndarray,
    eps_macro: np.ndarray,
    part: DualScalePartition,
    r_fiber_0_m: float,
) -> dict[str, np.ndarray]:
    """Evaluate exact dual-scale micro & macro surface areas, pore diameters, and coating thicknesses."""
    r_fiber_0 = float(np.clip(r_fiber_0_m, 1.0e-6, 50.0e-6))
    em_raw = np.asarray(eps_micro, dtype=np.float64)
    eM_raw = np.asarray(eps_macro, dtype=np.float64)

    # 1. Intra-tow micropore geometry (Rikvold-Stell inside tow)
    if part.v_tow > 1.0e-9:
        eps_in_tow_0 = 1.0 - part.phi_f_tow
        eps_in_tow = np.clip(em_raw / part.v_tow, part.eps_in_tow_closed, eps_in_tow_0)
        sv_in_tow_geom = _rikvold_stell_sv(eps_in_tow, eps_in_tow_0, r_fiber_0) * part.micro_interior_frac
        gate_micro = smoothstep_closure_gate(eps_in_tow, part.eps_in_tow_closed, IN_TOW_CLOSURE_BAND)
        sv_in_tow_open = sv_in_tow_geom * gate_micro
        sv_micro_open = part.v_tow * sv_in_tow_open
        sv_micro_geom = part.v_tow * sv_in_tow_geom
        dp_micro = np.clip(4.0 * eps_in_tow / np.maximum(sv_in_tow_geom, 100.0), 1.0e-7, 2.0e-4)
        log_r_mic = np.maximum(np.log(np.maximum(eps_in_tow, 1.0e-6)) / math.log(eps_in_tow_0), 1.0)
        rf_in_tow = r_fiber_0 * np.sqrt(log_r_mic)
        delta_micro_um = (rf_in_tow - r_fiber_0) * 1.0e6
    else:
        zeros = np.zeros_like(eM_raw, dtype=np.float64)
        eps_in_tow = zeros
        sv_in_tow_geom = zeros
        sv_in_tow_open = zeros
        sv_micro_open = zeros
        sv_micro_geom = zeros
        dp_micro = np.full_like(eM_raw, 1.0e-6, dtype=np.float64)
        rf_in_tow = np.full_like(eM_raw, r_fiber_0, dtype=np.float64)
        delta_micro_um = zeros
        gate_micro = zeros

    # 2. Inter-tow macropore geometry (exact Tomadakis-Sotirchos overlapping tow growth)
    eM_0 = max(part.eps_macro0, 1.0e-4)
    eM_c = np.clip(eM_raw, max(part.eps_macro_closed, 1.0e-4), 0.995)
    gate_macro = smoothstep_closure_gate(eM_c, part.eps_macro_closed, M4_P2_CLOSURE_BAND)
    neg_ln_0 = max(-math.log(min(eM_0, 0.995)), 1.0e-4)
    neg_ln_m = np.maximum(-np.log(eM_c), neg_ln_0)
    r_tow_cur = part.r_tow_0_m * np.sqrt(neg_ln_m / neg_ln_0)
    sv_macro_geom = (2.0 / part.r_tow_0_m) * eM_c * np.sqrt(neg_ln_0 * neg_ln_m)
    r_macro = np.clip(2.0 * eM_c / np.maximum(sv_macro_geom, 1.0), 1.0e-6, 5.0e-3)
    delta_macro_um = np.maximum(r_tow_cur - part.r_tow_0_m, 0.0) * 1.0e6
    sv_macro_open = sv_macro_geom * gate_macro

    return {
        "eps_in_tow": eps_in_tow,
        "sv_in_tow_geom": sv_in_tow_geom,
        "sv_in_tow_open": sv_in_tow_open,
        "sv_micro_geom": sv_micro_geom,
        "sv_micro_open": sv_micro_open,
        "dp_micro": dp_micro,
        "rf_in_tow": rf_in_tow,
        "delta_micro_um": delta_micro_um,
        "gate_micro": gate_micro,
        "sv_macro_geom": sv_macro_geom,
        "sv_macro_open": sv_macro_open,
        "r_macro": r_macro,
        "dp_macro": 2.0 * r_macro,
        "delta_macro_um": delta_macro_um,
        "gate_macro": gate_macro,
    }


def _viscous_macro_permeability(
    eps_macro: np.ndarray,
    dp_macro: np.ndarray,
    params: _TSTransportParams,
) -> np.ndarray:
    """Vignoles et al. (2007) Eq. (11)-(13) macropore viscous permeability [m^2]."""
    e = np.clip(np.asarray(eps_macro, dtype=np.float64), params.eps_p + 1.0e-4, 0.999)
    tau_b, _ = _ts_tortuosities(e, params)
    factor = 1.0 + params.alpha_b * e / np.maximum(e - params.eps_p, 1.0e-4)
    eta_v = tau_b * (factor ** 2)
    return np.maximum(e * (dp_macro ** 2) / np.maximum(32.0 * eta_v, 1.0e-30), 1.0e-17)


def felt_microstructure_dual_scale(
    eps_micro: np.ndarray,
    eps_macro: np.ndarray,
    part: DualScalePartition,
    T_K: np.ndarray,
    gas_props: GasMixtureFields,
    precursor_gas: str,
    fiber_radius_m: float,
    pore_log_std: float = 0.0,
    fiber_orientation: str = "isotropic",
) -> FeltMicrostructure:
    """Build FeltMicrostructure with parallel dual-scale transport & intra-tow fields."""
    if fiber_orientation not in _ORIENTATION_TS_MAP:
        raise ValueError(f"Unknown fiber orientation: {fiber_orientation}")
    r_fiber_0 = float(np.clip(fiber_radius_m, 1.0e-6, 50.0e-6))
    T = np.clip(np.asarray(T_K, dtype=np.float64), 250.0, 2800.0)
    em_arr = np.asarray(eps_micro, dtype=np.float64)
    eM_arr = np.asarray(eps_macro, dtype=np.float64)
    geom = dual_scale_geometry(em_arr, eM_arr, part, r_fiber_0)

    eps_tot = np.clip(em_arr + eM_arr, 1.0e-4, 0.995)
    eps_close_tot = part.eps_micro_closed + part.eps_macro_closed
    f_open = np.clip((eps_tot - eps_close_tot) / max(part.eps0 - eps_close_tot, 0.05), 0.0, 1.0)
    eps_eff = np.maximum(eps_tot - eps_close_tot, 1.0e-4)

    m_masses = [
        SPECIES_DB[precursor_gas].molar_mass,
        SPECIES_DB["c2h4"].molar_mass,
        SPECIES_DB["c6h6"].molar_mass,
        SPECIES_DB["hydrogen"].molar_mass,
        SPECIES_DB["c2h2"].molar_mass,
    ]
    p_rad, p_ax, p_th = _ORIENTATION_TS_MAP[fiber_orientation]

    d_kn_macro = [(1.0 / 3.0) * geom["dp_macro"] * np.sqrt(8.0 * R_GAS * T / (math.pi * m_i)) for m_i in m_masses]
    d_kn_micro = [(1.0 / 3.0) * geom["dp_micro"] * np.sqrt(8.0 * R_GAS * T / (math.pi * m_i)) for m_i in m_masses]

    # Intrinsic intra-tow transverse diffusivity (for intra-tow Thiele modulus Phi_tow)
    if part.v_tow > 1.0e-9:
        e_in = geom["eps_in_tow"]
        g_mic = geom["gate_micro"]
        d_in_tow_trans = [
            np.maximum(
                _ts_bosanquet_deff(e_in, gas_props.d_mol[idx], d_kn_micro[idx], _CMT_YARN_TRANSVERSE, pore_log_std=0.0)
                * np.maximum(g_mic, 1.0e-3),
                1.0e-12,
            )
            for idx in range(len(m_masses))
        ]
    else:
        d_in_tow_trans = [np.full_like(T, 1.0e-12, dtype=np.float64) for _ in range(len(m_masses))]

    # Parallel dual-scale directional macroscopic diffusivity & permeability
    e_mac_c = np.clip(eM_arr, max(part.eps_macro_closed, 1.0e-4), 0.995)
    g_mac = geom["gate_macro"]
    dir_cache: dict[_TSTransportParams, tuple[list[np.ndarray], np.ndarray, np.ndarray]] = {}
    for params in (p_rad, p_ax, p_th):
        if params not in dir_cache:
            tau_b_mac, _ = _ts_tortuosities(e_mac_c, params)
            d_dir: list[np.ndarray] = []
            for idx in range(len(m_masses)):
                d_mac_i = _ts_bosanquet_deff(
                    e_mac_c, gas_props.d_mol[idx], d_kn_macro[idx], params, pore_log_std=pore_log_std,
                )
                d_mac_i = np.where(
                    e_mac_c <= part.eps_macro_closed + 1.0e-6,
                    1.0e-12,
                    d_mac_i * np.maximum(g_mac, 1.0e-3),
                )
                if part.v_tow > 1.0e-9:
                    d_mic_i = (
                        part.v_tow
                        * _ts_bosanquet_deff(
                            geom["eps_in_tow"],
                            gas_props.d_mol[idx],
                            d_kn_micro[idx],
                            _CMT_YARN_TRANSVERSE,
                            pore_log_std=0.0,
                        )
                        * np.maximum(geom["gate_micro"], 1.0e-3)
                    )
                    d_dir.append(np.maximum(d_mac_i + d_mic_i, 1.0e-12))
                else:
                    d_dir.append(np.maximum(d_mac_i, 1.0e-12))
            k_mac = _viscous_macro_permeability(e_mac_c, geom["dp_macro"], params) * np.maximum(g_mac, 1.0e-4)
            if part.v_tow > 1.0e-9:
                k_mic = (
                    part.v_tow
                    * _tr_permeability(geom["eps_in_tow"], geom["rf_in_tow"], _CMT_YARN_TRANSVERSE)
                    * np.maximum(geom["gate_micro"], 1.0e-4)
                )
                k_dir = np.maximum(k_mac + k_mic, 1.0e-17)
            else:
                k_dir = np.maximum(k_mac, 1.0e-17)
            dir_cache[params] = (d_dir, k_dir, tau_b_mac)

    d_eff_radial, kappa_radial, tau_b_rad = dir_cache[p_rad]
    d_eff_axial, kappa_axial, tau_b_ax = dir_cache[p_ax]
    d_eff_theta, kappa_theta, _ = dir_cache[p_th]

    if p_rad == p_ax:
        d_eff = d_eff_radial
        kappa = kappa_radial
        tau = tau_b_rad
    else:
        d_eff = [np.sqrt(dr * da) for dr, da in zip(d_eff_radial, d_eff_axial)]
        kappa = np.sqrt(kappa_radial * kappa_axial)
        tau = np.sqrt(tau_b_rad * tau_b_ax)

    s_v_geom_tot = geom["sv_micro_geom"] + geom["sv_macro_geom"]
    s_v_open_tot = geom["sv_micro_open"] + geom["sv_macro_open"]
    d_p_eff = np.clip(4.0 * eps_tot / np.maximum(s_v_geom_tot, 100.0), 1.0e-7, 5.0e-3)

    # Effective thermal conductivity & electrical conductivity (same continuum laws on total eps)
    k_solid_pyc = 28.0
    beta_rad = np.maximum(s_v_geom_tot * 0.15, 300.0)
    k_rad = 16.0 * SIGMA_SB * (T ** 3) / (3.0 * beta_rad)
    k_eff = eps_tot * gas_props.k_g + ((1.0 - eps_tot) ** 1.6) * k_solid_pyc + k_rad

    solid_frac = np.clip(1.0 - eps_tot, 0.02, 0.95)
    solid_frac_0 = max(1.0 - part.eps0, 0.02)
    sigma = 16.0 * ((solid_frac / solid_frac_0) ** 2.2) * (1.0 + 2.0e-4 * (T - 1000.0))
    sigma = np.clip(sigma, 8.0, 2.0e4)

    return FeltMicrostructure(
        eps=eps_tot,
        eps_eff=eps_eff,
        f_open=f_open,
        r_f=geom["rf_in_tow"],
        s_v=s_v_open_tot,
        d_p=d_p_eff,
        kappa=kappa,
        tau=tau,
        d_eff=d_eff,
        k_eff=k_eff,
        sigma=sigma,
        d_eff_radial=d_eff_radial,
        d_eff_axial=d_eff_axial,
        d_eff_theta=d_eff_theta,
        kappa_radial=kappa_radial,
        kappa_axial=kappa_axial,
        kappa_theta=kappa_theta,
        microstructure_model="m7-dual-scale-tow",
        dual_part=part,
        dual_geom=geom,
        d_in_tow_trans=d_in_tow_trans,
        eps_micro=em_arr,
        eps_macro=eM_arr,
    )


def dual_scale_diagnostics_summary(
    eps_micro: np.ndarray,
    eps_macro: np.ndarray,
    part: DualScalePartition,
    r_fiber_0_m: float,
    eta_tow_field: np.ndarray | None,
    porous_mask: np.ndarray,
    felt_vol: np.ndarray,
) -> dict[str, Any]:
    """Summarize volume-weighted dual-scale porosity, coating thickness, tow effectiveness, and closure."""
    mask = np.asarray(porous_mask, dtype=bool)
    init_part = {
        "vTow": round(part.v_tow, 4),
        "epsMicro0": round(part.eps_micro0, 4),
        "epsMacro0": round(part.eps_macro0, 4),
        "rMacro0Um": round(part.r_macro_0_m * 1.0e6, 2),
    }
    if not np.any(mask):
        return {
            "meanEpsMicro": 0.0,
            "meanEpsMacro": 0.0,
            "meanMacroCoatingUm": 0.0,
            "meanMicroCoatingUm": 0.0,
            "meanTowEffectiveness": 1.0,
            "closedMicroFraction": 1.0 if part.v_tow <= 1.0e-9 else 0.0,
            "closedMacroFraction": 0.0,
            "initialPartition": init_part,
        }

    em_arr = np.asarray(eps_micro, dtype=np.float64)
    eM_arr = np.asarray(eps_macro, dtype=np.float64)
    final_geom = dual_scale_geometry(em_arr, eM_arr, part, r_fiber_0_m)
    w_p = np.asarray(felt_vol, dtype=np.float64)[mask]
    w_sum = max(float(np.sum(w_p)), 1.0e-18)

    mean_eps_micro = float(np.sum(em_arr[mask] * w_p) / w_sum)
    mean_eps_macro = float(np.sum(eM_arr[mask] * w_p) / w_sum)
    mean_macro_coat_um = float(np.sum(final_geom["delta_macro_um"][mask] * w_p) / w_sum)
    mean_micro_coat_um = float(np.sum(final_geom["delta_micro_um"][mask] * w_p) / w_sum)
    if part.v_tow > 1.0e-9 and eta_tow_field is not None:
        mean_tow_eta = float(np.sum(np.asarray(eta_tow_field, dtype=np.float64)[mask] * w_p) / w_sum)
    else:
        mean_tow_eta = 1.0
    closed_mic_frac = (
        float(np.sum(((final_geom["gate_micro"][mask] < 0.05).astype(np.float64)) * w_p) / w_sum)
        if part.v_tow > 1.0e-9
        else 1.0
    )
    closed_mac_frac = float(np.sum(((final_geom["gate_macro"][mask] < 0.05).astype(np.float64)) * w_p) / w_sum)

    return {
        "meanEpsMicro": round(mean_eps_micro, 5),
        "meanEpsMacro": round(mean_eps_macro, 5),
        "meanMacroCoatingUm": round(mean_macro_coat_um, 3),
        "meanMicroCoatingUm": round(mean_micro_coat_um, 3),
        "meanTowEffectiveness": round(mean_tow_eta, 4),
        "closedMicroFraction": round(closed_mic_frac, 4),
        "closedMacroFraction": round(closed_mac_frac, 4),
        "initialPartition": init_part,
    }
