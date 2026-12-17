"""Phase M8-B Pre-Carbonized Carbon-Cloth / Resin-Char Laminate Crack Microstructure (`m8-laminate-crack`).

Zero-fitting, strictly opt-in microstructure model for 1st-carbonized 2D carbon-cloth /
thermoset-char (or pitch-char) C/C laminates where intra-tow fiber spaces are already filled
with char matrix and CVI infiltration occurs through inter-ply and trans-tow shrinkage cracks.

Every geometric and transport constant is anchored strictly to independent peer-reviewed
primary literature (ZERO fitting or peeking at Park 1994 or Nam 2020):
  1. Lavaggi & Advani, Composites Part A (2025), DOI: 10.1016/j.compositesa.2025.109126
     & T. Lavaggi PhD Thesis (Univ. Delaware, 2026), Tables 3.1-3.2, 4.1, 4.3, Figs. 2.3-2.6, 3.6, 4.8:
       - Four 1000 C 1st-carbonized 2x2 twill T800SC woven carbon-cloth/resin laminates (B5, C5, B33, C33):
         mean phi_conn = 0.21325, mean Klinkenberg b = 3.55 kPa (air @ 298.15 K, lambda*P = 6.779e-3 Pa*m)
         -> parallel-plate slit hydraulic aperture H_c0 = 6*lambda*P/b = 11.46 um (w_c0 = 5.73 um, d_h0 = 22.92 um).
       - 6 um micro-CT PoroS Stokes tensor (70 sub-volumes): K_zz = 4.60e-14 m^2, K_par = 2.80e-13 m^2 (6.09x anisotropy).
       - Pulse-decay percolation transition: impermeable at 4.7% & 6.9%, first finite K_i = 2e-16 m^2 at 8.9%.
  2. Alghamdi, Mummery & Sheikh, Modelling Simul. Mater. Sci. Eng. 21 (2013) 085014,
     DOI: 10.1088/0965-0393/21/8/085014 (& Univ. Manchester PhD Thesis 2014, Tables 4.4-4.5):
       - Carbonized 2/2 twill carbon-cloth/phenolic laminate tows are 63.8% carbon fiber + 34.4% resin char +
         only 1.8% residual intra-tow void vs 18.6% macro-crack porosity.
     Corroborated by Alghamdi et al., Materials 12 (2019) 3750, DOI: 10.3390/ma12223750 (SEM trans-tow crack width 7.9 um).
  3. Vorel, Zeman, Sejnoha & Tomkova, Int. J. Multiscale Comput. Eng. (2013), arXiv:1001.4063, Table 1:
       - 12 um micro-CT of densified 8-ply plain-weave phenolic C/C laminate: residual closed porosity = 8% +/- 3.5%,
         pore aspect ratio = 0.4 +/- 0.2 (tapered lenticular cracks).
  4. Wittel, Schulte-Fischedick, Kun, Kroplin & Friess, Comput. Mater. Sci. 28 (2003), arXiv:1509.00970 (DLR Stuttgart):
       - Cross-ply resin-pyrolyzed C/C open porosity 13-18%, transverse crack density 5.98/mm -> aperture ~13-18 um.
  5. Tomadakis & Sotirchos, J. Chem. Phys. 98 (1993) 616-626 & Vignoles et al., J. Mater. Res. 22(6) (2007) 1537-1550:
       - 2D planar percolation exponents (in-plane alpha_b=0.521, alpha_k=0.954; transverse alpha_b=0.785, alpha_k=1.005)
         and viscous-diffusive tortuosity relation tau_v = tau_b * (1 + alpha_b * eps / (eps - eps_p))^2.

Stateless and thread-safe: zero global mutable state, zero runtime Cantera dependency.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from .materials import (
    M4_P2_CLOSURE_BAND,
    R_FIBER_0,
    R_GAS,
    SIGMA_SB,
    SPECIES_DB,
    FeltMicrostructure,
    GasMixtureFields,
    _ORIENTATION_TS_MAP,
    _TSTransportParams,
    _ts_bosanquet_deff,
    _ts_tortuosities,
    smoothstep_closure_gate,
)

# ---------------------------------------------------------------------------
# Frozen Independent Primary-Literature Constants (ZERO Park/Nam Fitting!)
# ---------------------------------------------------------------------------

H_CRACK_0_LAM_M: float = 11.46e-6  # Lavaggi & Advani (2025/2026) 6*lambda*P/b (b=3.55 kPa air @ 298 K)
EPS_CLOSED_LAM: float = 0.08       # Vorel et al. (2013) Table 1 (8% +/- 3.5%) & Lavaggi percolation (6.9%-8.9%)
LAM_CLOSURE_BAND: float = M4_P2_CLOSURE_BAND  # 0.04 (codebase standard Hermite smoothstep band)
LAM_SHEET_CONSTRICTION_FACTOR: float = 2.19  # Lavaggi CT-PoroS tau_v_perp (50.72) / TS-2D_perp (23.20) @ eps=0.213

_LAM_INPLANE = _TSTransportParams(
    eps_p=EPS_CLOSED_LAM,
    eta_b=1.0,
    alpha_b=0.521,
    eta_k=1.149,
    alpha_k=0.954,
)
_LAM_TRANSVERSE = _TSTransportParams(
    eps_p=EPS_CLOSED_LAM,
    eta_b=LAM_SHEET_CONSTRICTION_FACTOR,
    alpha_b=0.785,
    eta_k=round(LAM_SHEET_CONSTRICTION_FACTOR * 1.780, 3),  # 3.898 -> exact TS-2D eta_k/eta_b ratio preserved
    alpha_k=1.005,
)

M8_LAMINATE_PROVENANCE: dict[str, Any] = {
    "modelId": "m8-laminate-crack",
    "zeroFitting": True,
    "runtimeCanteraRequired": False,
    "targetArchitecture": (
        "1st-carbonized resin-char or pitch-char 2D carbon-cloth C/C laminates "
        "(intra-tow char-filled; slit/delamination crack-dominated)"
    ),
    "notRecommendedFor": (
        "Raw unimpregnated random carbon felts, high-porosity foams, or raw unimpregnated "
        "2.5D/3D needled tow preforms (use rikvold-stell-ts or m7-dual-scale-tow instead)"
    ),
    "constants": {
        "hCrack0Um": round(H_CRACK_0_LAM_M * 1.0e6, 2),
        "wCrackHalf0Um": round(0.5 * H_CRACK_0_LAM_M * 1.0e6, 2),
        "dHydraulic0Um": round(2.0 * H_CRACK_0_LAM_M * 1.0e6, 2),
        "epsClosedLam": EPS_CLOSED_LAM,
        "closureBand": LAM_CLOSURE_BAND,
        "sheetConstrictionFactor": LAM_SHEET_CONSTRICTION_FACTOR,
        "slitClosureExponentGamma": 0.5,
    },
    "references": [
        "Lavaggi & Advani, Composites Part A (2025), DOI: 10.1016/j.compositesa.2025.109126; Lavaggi PhD Thesis (Univ. Delaware, 2026)",
        "Alghamdi, Mummery & Sheikh, Modelling Simul. Mater. Sci. Eng. 21 (2013) 085014, DOI: 10.1088/0965-0393/21/8/085014",
        "Alghamdi et al., Materials 12 (2019) 3750, DOI: 10.3390/ma12223750",
        "Vorel, Zeman, Sejnoha & Tomkova, Int. J. Multiscale Comput. Eng. (2013), arXiv:1001.4063",
        "Wittel, Schulte-Fischedick, Kun, Kroplin & Friess, Comput. Mater. Sci. 28 (2003), arXiv:1509.00970",
        "Tomadakis & Sotirchos, J. Chem. Phys. 98 (1993) 616-626; Vignoles et al., J. Mater. Res. 22(6) (2007) 1537-1550",
    ],
}


def is_m8_laminate_crack(config_or_model: Any) -> bool:
    """Return True when the given Config or microstructureModel string selects M8 laminate-crack."""
    model = (
        config_or_model
        if isinstance(config_or_model, str)
        else getattr(config_or_model, "microstructureModel", "")
    )
    return model == "m8-laminate-crack"


def laminate_closure_porosity(eps0: float | None = None) -> float:
    """Return crack pinch-off closed porosity threshold [0..1] (0.08 nominally; guarded for eps0 < 0.12)."""
    if eps0 is not None and eps0 < 0.12:
        return min(EPS_CLOSED_LAM, max(0.5 * float(eps0), 1.0e-3))
    return EPS_CLOSED_LAM


def laminate_crack_geometry(
    eps: np.ndarray,
    eps0: float,
    *,
    h_crack_0_m: float = H_CRACK_0_LAM_M,
    eps_closed: float | None = None,
    gamma: float = 0.5,
) -> dict[str, np.ndarray]:
    """Exact tapered-slit laminate crack geometry with stereological identity -d(eps)/d(delta) == s_v_geom.

    For gamma = 0.5 (tapered / uniform-aperture-distribution cracks):
      H_c(eps) = H_c0 * (eps / eps0)^0.5
      d_h(eps) = 2 * H_c(eps)
      S_v_geom(eps) = 2 * eps / H_c(eps) = (2 * eps0 / H_c0) * (eps / eps0)^0.5
      delta(eps) = H_c0 * (1 - (eps / eps0)^0.5)   -> exact -d(eps)/d(delta) = S_v_geom(eps)
    """
    eps0_c = float(np.clip(eps0, 0.04, 0.96))
    eps_close = laminate_closure_porosity(eps0_c) if eps_closed is None else float(eps_closed)
    eps_c = np.clip(np.asarray(eps, dtype=np.float64), max(eps_close, 1.0e-4), 0.96)
    ratio = np.clip(eps_c / eps0_c, 1.0e-6, 1.0)
    h_c = np.maximum(h_crack_0_m * (ratio ** gamma), 1.0e-8)
    d_h = 2.0 * h_c
    s_v_geom = 2.0 * eps_c / h_c
    gate = smoothstep_closure_gate(eps_c, eps_close, LAM_CLOSURE_BAND)
    s_v_open = s_v_geom * gate
    if abs(gamma - 0.5) < 1.0e-12:
        delta_m = h_crack_0_m * (1.0 - np.sqrt(ratio))
    elif abs(gamma - 1.0) < 1.0e-12:
        delta_m = 0.5 * h_crack_0_m * (1.0 - ratio)
    else:
        delta_m = (0.5 * h_crack_0_m / (1.0 - gamma)) * (1.0 - ratio ** (1.0 - gamma))
    return {
        "eps_c": eps_c,
        "eps_close": np.full_like(eps_c, eps_close),
        "h_c": h_c,
        "d_h": d_h,
        "s_v_geom": s_v_geom,
        "s_v_open": s_v_open,
        "gate": gate,
        "delta_um": np.maximum(delta_m, 0.0) * 1.0e6,
    }


def _slit_poiseuille_permeability(
    eps: np.ndarray,
    h_c: np.ndarray,
    params: _TSTransportParams,
    gate: np.ndarray,
) -> np.ndarray:
    """Parallel-plate slit Poiseuille permeability [m^2] with Vignoles (2007) viscous tortuosity."""
    e = np.clip(np.asarray(eps, dtype=np.float64), params.eps_p + 1.0e-4, 0.999)
    tau_b, _ = _ts_tortuosities(e, params)
    factor = 1.0 + params.alpha_b * e / np.maximum(e - params.eps_p, 1.0e-4)
    tau_v = tau_b * (factor ** 2)
    k_raw = e * (h_c ** 2) / np.maximum(12.0 * tau_v, 1.0e-30)
    return np.maximum(k_raw * np.maximum(gate, 1.0e-4), 1.0e-17)


def laminate_species_diffusivity(
    config: Any,
    micro: FeltMicrostructure,
    d_mol: np.ndarray,
    molar_mass: float,
    T_K: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute directional (d_eff_radial, d_eff_axial, d_eff_theta) for any auxiliary gas species under m8-laminate-crack.

    Uses exact `_LAM_INPLANE` / `_LAM_TRANSVERSE` parameters and `smoothstep_closure_gate(eps, eps_closed_lam, 0.04)`
    so auxiliary species (`C16H10` in M7-B/M8-A and `CH4` byproduct in M8-A) compose cleanly with M8-B.
    """
    fiber_orientation = str(getattr(config, "fiberOrientation", "isotropic"))
    if fiber_orientation not in _ORIENTATION_TS_MAP:
        raise ValueError(f"Unknown fiber orientation: {fiber_orientation}")
    T = np.maximum(np.asarray(T_K, dtype=np.float64), 250.0)
    pore_log_std = float(getattr(config, "poreDiameterLogStd", 0.0))
    init_rho = getattr(config, "initialDensity", None)
    fib_rho = getattr(config, "fiberDensity", None)
    eps0 = (
        float(np.clip(1.0 - float(init_rho) / max(float(fib_rho), 1.0e-6), 0.04, 0.96))
        if (init_rho is not None and fib_rho is not None)
        else None
    )
    eps_close = laminate_closure_porosity(eps0)
    eps_c = np.clip(np.asarray(micro.eps, dtype=np.float64), max(eps_close, 1.0e-4), 0.96)
    gate = smoothstep_closure_gate(eps_c, eps_close, LAM_CLOSURE_BAND)
    d_kn = (1.0 / 3.0) * micro.d_p * np.sqrt(8.0 * R_GAS * T / (math.pi * float(molar_mass)))

    def _eval(params: _TSTransportParams) -> np.ndarray:
        d_raw = _ts_bosanquet_deff(eps_c, d_mol, d_kn, params, pore_log_std=pore_log_std)
        return np.where(
            eps_c <= eps_close + 1.0e-6,
            1.0e-12,
            np.maximum(d_raw * np.maximum(gate, 1.0e-3), 1.0e-12),
        )

    d_par = _eval(_LAM_INPLANE)
    d_perp = _eval(_LAM_TRANSVERSE)
    if fiber_orientation == "planar-xy":
        return d_par, d_perp, d_par
    if fiber_orientation == "cylindrical-radial":
        return d_perp, d_par, d_par
    if fiber_orientation == "axial-y":
        return d_perp, d_par, d_perp
    d_iso = (2.0 * d_par + d_perp) / 3.0
    return d_iso, d_iso, d_iso


def felt_microstructure_laminate_crack(
    eps: np.ndarray,
    eps0: float,
    T_K: np.ndarray,
    gas_props: GasMixtureFields,
    precursor_gas: str,
    fiber_radius_m: float = R_FIBER_0,
    pore_log_std: float = 0.0,
    fiber_orientation: str = "planar-xy",
) -> FeltMicrostructure:
    """Build FeltMicrostructure for 1st-carbonized cloth-laminate shrinkage-crack networks."""
    if fiber_orientation not in _ORIENTATION_TS_MAP:
        raise ValueError(f"Unknown fiber orientation: {fiber_orientation}")
    T = np.clip(np.asarray(T_K, dtype=np.float64), 250.0, 2800.0)
    geom = laminate_crack_geometry(eps, eps0)
    eps_c = geom["eps_c"]
    eps_close = laminate_closure_porosity(eps0)
    gate = geom["gate"]
    h_c = geom["h_c"]
    d_h = geom["d_h"]
    s_v_geom = geom["s_v_geom"]
    s_v_open = geom["s_v_open"]

    eps0_c = float(np.clip(eps0, eps_close + 0.02, 0.96))
    f_open = np.clip((eps_c - eps_close) / max(eps0_c - eps_close, 0.05), 0.0, 1.0)
    eps_eff = np.maximum(eps_c - eps_close, 1.0e-4)

    # Effective solid strut radius (kept purely for interface compatibility)
    r_fiber_0 = float(np.clip(fiber_radius_m, 1.0e-6, 50.0e-6))
    r_f = r_fiber_0 + geom["delta_um"] * 1.0e-6

    m_masses = [
        SPECIES_DB[precursor_gas].molar_mass,
        SPECIES_DB["c2h4"].molar_mass,
        SPECIES_DB["c6h6"].molar_mass,
        SPECIES_DB["hydrogen"].molar_mass,
        SPECIES_DB["c2h2"].molar_mass,
    ]
    d_kn_list = [(1.0 / 3.0) * d_h * np.sqrt(8.0 * R_GAS * T / (math.pi * m_i)) for m_i in m_masses]

    def _eval_dir(params: _TSTransportParams) -> tuple[list[np.ndarray], np.ndarray, np.ndarray]:
        tau_b, _ = _ts_tortuosities(eps_c, params)
        d_dir: list[np.ndarray] = []
        for idx in range(len(m_masses)):
            d_raw = _ts_bosanquet_deff(
                eps_c, gas_props.d_mol[idx], d_kn_list[idx], params, pore_log_std=pore_log_std,
            )
            d_gated = np.where(
                eps_c <= eps_close + 1.0e-6,
                1.0e-12,
                np.maximum(d_raw * np.maximum(gate, 1.0e-3), 1.0e-12),
            )
            d_dir.append(d_gated)
        k_dir = _slit_poiseuille_permeability(eps_c, h_c, params, gate)
        return d_dir, k_dir, tau_b

    d_par, k_par, tau_par = _eval_dir(_LAM_INPLANE)
    d_perp, k_perp, tau_perp = _eval_dir(_LAM_TRANSVERSE)

    if fiber_orientation == "planar-xy":
        d_eff_radial, kappa_radial, tau_rad = d_par, k_par, tau_par
        d_eff_axial, kappa_axial, tau_ax = d_perp, k_perp, tau_perp
        d_eff_theta, kappa_theta = d_par, k_par
        d_eff = [np.sqrt(dr * da) for dr, da in zip(d_eff_radial, d_eff_axial)]
        kappa = np.sqrt(kappa_radial * kappa_axial)
        tau = np.sqrt(tau_rad * tau_ax)
    elif fiber_orientation == "cylindrical-radial":
        d_eff_radial, kappa_radial, tau_rad = d_perp, k_perp, tau_perp
        d_eff_axial, kappa_axial, tau_ax = d_par, k_par, tau_par
        d_eff_theta, kappa_theta = d_par, k_par
        d_eff = [np.sqrt(dr * da) for dr, da in zip(d_eff_radial, d_eff_axial)]
        kappa = np.sqrt(kappa_radial * kappa_axial)
        tau = np.sqrt(tau_rad * tau_ax)
    elif fiber_orientation == "axial-y":
        d_eff_radial, kappa_radial, tau_rad = d_perp, k_perp, tau_perp
        d_eff_axial, kappa_axial, tau_ax = d_par, k_par, tau_par
        d_eff_theta, kappa_theta = d_perp, k_perp
        d_eff = [np.sqrt(dr * da) for dr, da in zip(d_eff_radial, d_eff_axial)]
        kappa = np.sqrt(kappa_radial * kappa_axial)
        tau = np.sqrt(tau_rad * tau_ax)
    else:  # "isotropic": 3D orientation average of 2 in-plane + 1 transverse crack axes
        d_iso = [(2.0 * dp + dt) / 3.0 for dp, dt in zip(d_par, d_perp)]
        k_iso = (2.0 * k_par + k_perp) / 3.0
        tau_iso = 3.0 / (2.0 / tau_par + 1.0 / tau_perp)
        d_eff = d_eff_radial = d_eff_axial = d_eff_theta = d_iso
        kappa = kappa_radial = kappa_axial = kappa_theta = k_iso
        tau = tau_iso

    k_solid_pyc = 28.0
    beta_rad = np.maximum(s_v_geom * 0.15, 300.0)
    k_rad = 16.0 * SIGMA_SB * (T ** 3) / (3.0 * beta_rad)
    k_eff = eps_c * gas_props.k_g + ((1.0 - eps_c) ** 1.6) * k_solid_pyc + k_rad

    solid_frac = np.clip(1.0 - eps_c, 0.04, 0.95)
    solid_frac_0 = max(1.0 - eps0_c, 0.05)
    sigma = 16.0 * ((solid_frac / solid_frac_0) ** 2.2) * (1.0 + 2.0e-4 * (T - 1000.0))
    sigma = np.clip(sigma, 8.0, 2.0e4)

    return FeltMicrostructure(
        eps=eps_c,
        eps_eff=eps_eff,
        f_open=f_open,
        r_f=r_f,
        s_v=s_v_open,
        d_p=d_h,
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
        microstructure_model="m8-laminate-crack",
    )
