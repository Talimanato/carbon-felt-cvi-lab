from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Optional
import numpy as np

R_GAS = 8.314462618  # J/(mol*K)
T_STD_K = 273.15  # K (0 °C STP reference for SLM)
P_STD_PA = 101325.0  # Pa (1 atm STP reference for SLM)
P_STD_KPA = 101.325  # kPa
SLM_TO_STD_M3_S = 1.0 / 60000.0  # (std m^3/s) per SLM
STP_MOLAR_VOLUME_M3_PER_MOL = R_GAS * T_STD_K / P_STD_PA  # ~0.022413969545 m^3/mol
SIGMA_SB = 5.670374419e-8  # W/(m^2*K^4)
RHO_PYC = 2100.0  # kg/m^3 (2.10 g/cm^3 pyrolytic carbon skeleton)
EPS_CLOSED = 0.06  # Percolation / pore closure threshold
R_FIBER_0 = 4.5e-6  # m (9 um carbon fiber diameter)

# Tang et al. 2018 Fig. 3, randomly distributed felt: approximate digitized
# specific-surface evolution. Values are used only as a shape factor; the initial
# magnitude is computed from the configured fiber radius and initial solid fraction.
FELT_SV_EPS = np.array([0.02, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 0.93])
FELT_SV_REF = np.array([5.5e3, 1.7e4, 2.8e4, 3.25e4, 3.6e4, 3.8e4, 3.85e4, 3.8e4, 3.55e4, 2.7e4, 2.2e4])


@dataclass(frozen=True)
class SpeciesProps:
    name: str
    molar_mass: float  # kg/mol
    mu0: float         # Pa*s at T0
    t0: float          # K
    sutherland_c: float  # K
    k0: float          # W/(m*K) at 300 K
    k_exp: float       # temperature exponent
    cp0: float         # J/(kg*K) at 300 K
    cp_slope: float    # J/(kg*K^2)
    fuller_v: float    # Fuller atomic diffusion volume


SPECIES_DB: dict[str, SpeciesProps] = {
    "methane": SpeciesProps("CH4", 0.016043, 1.106e-5, 293.15, 197.8, 0.0343, 1.15, 2226.0, 2.20, 24.42),
    "propane": SpeciesProps("C3H8", 0.044096, 8.10e-6, 293.15, 240.0, 0.0183, 1.25, 1670.0, 2.05, 65.34),
    "c2h4":    SpeciesProps("C2H4", 0.028054, 1.01e-5, 293.15, 220.0, 0.0210, 1.12, 1540.0, 1.50, 42.80),
    "c2h2":    SpeciesProps("C2H2", 0.026038, 1.02e-5, 293.15, 210.0, 0.0215, 1.12, 1690.0, 1.40, 41.00),
    "c6h6":    SpeciesProps("C6H6", 0.078114, 7.50e-6, 293.15, 290.0, 0.0120, 1.25, 1050.0, 1.80, 90.90),
    "hydrogen": SpeciesProps("H2",  0.002016, 8.76e-6, 293.15, 72.0,  0.1820, 0.74, 14307.0, 0.85, 7.07),
    "nitrogen": SpeciesProps("N2",  0.028013, 1.76e-5, 293.15, 111.0, 0.0259, 0.78, 1040.0, 0.16, 17.90),
    "argon":   SpeciesProps("Ar",   0.039948, 2.23e-5, 293.15, 144.0, 0.0177, 0.74, 520.3,  0.00, 16.10),
}


def sutherland_viscosity(sp: SpeciesProps, T_K: np.ndarray | float) -> np.ndarray | float:
    T = np.maximum(T_K, 200.0)
    return sp.mu0 * ((T / sp.t0) ** 1.5) * (sp.t0 + sp.sutherland_c) / (T + sp.sutherland_c)


def species_k(sp: SpeciesProps, T_K: np.ndarray | float) -> np.ndarray | float:
    T = np.maximum(T_K, 200.0)
    return sp.k0 * ((T / 300.0) ** sp.k_exp)


def species_cp(sp: SpeciesProps, T_K: np.ndarray | float) -> np.ndarray | float:
    T = np.maximum(T_K, 200.0)
    return sp.cp0 + sp.cp_slope * (T - 300.0)


def fuller_binary_diffusivity(sp_a: SpeciesProps, sp_b: SpeciesProps, T_K: np.ndarray | float, P_Pa: float) -> np.ndarray | float:
    """Binary gas diffusion coefficient [m^2/s] via Fuller-Schettler-Giddings correlation."""
    T = np.maximum(T_K, 200.0)
    P = max(float(P_Pa), 100.0)
    ma_g = sp_a.molar_mass * 1000.0
    mb_g = sp_b.molar_mass * 1000.0
    v_term = (sp_a.fuller_v ** (1.0 / 3.0) + sp_b.fuller_v ** (1.0 / 3.0)) ** 2
    return 0.0101325 * (T ** 1.75) * math.sqrt(1.0 / ma_g + 1.0 / mb_g) / (P * v_term)


@dataclass
class GasMixtureFields:
    rho: np.ndarray         # kg/m^3
    mu: np.ndarray          # Pa*s
    k_g: np.ndarray         # W/(m*K)
    cp: np.ndarray          # J/(kg*K)
    molar_mass: float       # kg/mol (inlet average)
    d_mol: list[np.ndarray] # [precursor, c2h4, pah, h2, c2h2] in m^2/s


def mixture_gas_properties(
    T_K: np.ndarray,
    P_Pa: float,
    gas: str,
    carrier: str,
    fraction_pct: float,
) -> GasMixtureFields:
    """Compute spatially varying gas thermophysical & transport fields in SI units."""
    T = np.clip(np.asarray(T_K, dtype=np.float64), 250.0, 2800.0)
    P = max(float(P_Pa), 100.0)

    x_g = 0.0 if gas == "argon" else float(np.clip(fraction_pct / 100.0, 0.0, 1.0))
    x_c = 1.0 - x_g

    sp_g = SPECIES_DB[gas]
    sp_c = SPECIES_DB[carrier]

    m_mix = x_g * sp_g.molar_mass + x_c * sp_c.molar_mass
    rho = P * m_mix / (R_GAS * T)

    mu_g = sutherland_viscosity(sp_g, T)
    mu_c = sutherland_viscosity(sp_c, T)
    k_sp_g = species_k(sp_g, T)
    k_sp_c = species_k(sp_c, T)
    cp_g = species_cp(sp_g, T)
    cp_c = species_cp(sp_c, T)

    # Wilke-like / molar-sqrt mixing for viscosity and thermal conductivity
    w_g = x_g * math.sqrt(sp_g.molar_mass)
    w_c = x_c * math.sqrt(sp_c.molar_mass)
    w_sum = max(w_g + w_c, 1e-12)
    mu = (w_g * mu_g + w_c * mu_c) / w_sum
    k_g = (w_g * k_sp_g + w_c * k_sp_c) / w_sum
    cp = (x_g * sp_g.molar_mass * cp_g + x_c * sp_c.molar_mass * cp_c) / max(m_mix, 1e-12)

    # Effective mixture molecular diffusivity for [precursor, c2h4, c6h6, h2, c2h2]
    species_list = [sp_g, SPECIES_DB["c2h4"], SPECIES_DB["c6h6"], SPECIES_DB["hydrogen"], SPECIES_DB["c2h2"]]
    d_mol: list[np.ndarray] = []
    for sp_i in species_list:
        # Blanc's law mixture diffusion into (carrier + precursor) background
        if x_g > 0.02 and sp_i.name != sp_g.name:
            d_ig = fuller_binary_diffusivity(sp_i, sp_g, T, P)
        else:
            d_ig = fuller_binary_diffusivity(sp_i, sp_c, T, P)
        if x_c > 0.02 and sp_i.name != sp_c.name:
            d_ic = fuller_binary_diffusivity(sp_i, sp_c, T, P)
        else:
            d_ic = fuller_binary_diffusivity(sp_i, sp_g, T, P)
        d_mix = 1.0 / (x_g / np.maximum(d_ig, 1e-9) + x_c / np.maximum(d_ic, 1e-9))
        d_mol.append(np.asarray(d_mix, dtype=np.float64))

    return GasMixtureFields(rho=rho, mu=mu, k_g=k_sp_c if x_g == 0 else k_g, cp=cp, molar_mass=m_mix, d_mol=d_mol)


@dataclass
class FeltMicrostructure:
    eps: np.ndarray          # local porosity [-]
    eps_eff: np.ndarray      # effective percolating porosity [-]
    f_open: np.ndarray       # open pore accessibility fraction [0..1]
    r_f: np.ndarray          # effective fiber radius [m]
    s_v: np.ndarray          # specific surface area [1/m]
    d_p: np.ndarray          # mean pore hydraulic diameter [m]
    kappa: np.ndarray        # permeability [m^2]
    tau: np.ndarray          # tortuosity [-]
    d_eff: list[np.ndarray]  # Bosanquet effective diffusivity for 5 species [m^2/s]
    k_eff: np.ndarray        # effective thermal conductivity [W/(m*K)]
    sigma: np.ndarray        # effective electrical conductivity [S/m]
    d_eff_radial: Optional[list[np.ndarray]] = None
    d_eff_axial: Optional[list[np.ndarray]] = None
    d_eff_theta: Optional[list[np.ndarray]] = None
    kappa_radial: Optional[np.ndarray] = None
    kappa_axial: Optional[np.ndarray] = None
    kappa_theta: Optional[np.ndarray] = None
    microstructure_model: str = "legacy"
    # Phase M7-A coupled dual-scale tow + inter-tow macropore fields (None for single-scale models)
    dual_part: Any = None
    dual_geom: Optional[dict[str, np.ndarray]] = None
    d_in_tow_trans: Optional[list[np.ndarray]] = None
    eps_micro: Optional[np.ndarray] = None
    eps_macro: Optional[np.ndarray] = None


@dataclass(frozen=True)
class _TSTransportParams:
    eps_p: float
    eta_b: float
    alpha_b: float
    eta_k: float
    alpha_k: float


# Tomadakis & Sotirchos (1993) / Vignoles et al. (2007) Table I constants.
_TS_3D_RANDOM = _TSTransportParams(eps_p=0.037, eta_b=1.0, alpha_b=0.661, eta_k=1.444, alpha_k=0.921)
_TS_2D_INPLANE = _TSTransportParams(eps_p=0.11, eta_b=1.0, alpha_b=0.521, eta_k=1.149, alpha_k=0.954)
_TS_2D_TRANSVERSE = _TSTransportParams(eps_p=0.11, eta_b=1.0, alpha_b=0.785, eta_k=1.780, alpha_k=1.005)
_TS_1D_PARALLEL = _TSTransportParams(eps_p=0.0, eta_b=1.0, alpha_b=0.0, eta_k=0.549, alpha_k=0.0)
_TS_1D_TRANSVERSE = _TSTransportParams(eps_p=0.33, eta_b=1.0, alpha_b=0.707, eta_k=1.747, alpha_k=1.099)

# Mapping from Config.fiberOrientation to (radial, axial_y, azimuthal_theta) transport regimes.
_ORIENTATION_TS_MAP: dict[str, tuple[_TSTransportParams, _TSTransportParams, _TSTransportParams]] = {
    "isotropic": (_TS_3D_RANDOM, _TS_3D_RANDOM, _TS_3D_RANDOM),
    "planar-xy": (_TS_2D_INPLANE, _TS_2D_TRANSVERSE, _TS_2D_INPLANE),
    "axial-y": (_TS_1D_TRANSVERSE, _TS_1D_PARALLEL, _TS_1D_TRANSVERSE),
    "cylindrical-radial": (_TS_2D_TRANSVERSE, _TS_2D_INPLANE, _TS_2D_INPLANE),
}

# 5-point Gauss-Hermite nodes/weights for lognormal pore-diameter quadrature
# preserving the harmonic hydraulic diameter d_p = 4 * eps / S_v.
_GH5_X, _GH5_W = np.polynomial.hermite.hermgauss(5)
_GH5_Z = tuple(float(math.sqrt(2.0) * x) for x in _GH5_X)
_GH5_WEIGHTS = tuple(float(w / math.sqrt(math.pi)) for w in _GH5_W)

_VALID_MICROSTRUCTURE_MODELS = (
    "legacy",
    "ts-bosanquet",
    "rikvold-stell-ts",
    "m7-dual-scale-tow",
    "m8-laminate-crack",
)
M4_P2_CLOSURE_BAND = 0.04


def effective_closure_porosity(
    model: str,
    fiber_orientation: str = "isotropic",
    *,
    eps0: Optional[float] = None,
) -> float:
    """Return effective pore closure threshold [0..1] consistent with directional percolation."""
    if model == "m8-laminate-crack":
        from .m8_laminate import EPS_CLOSED_LAM, laminate_closure_porosity

        return laminate_closure_porosity(eps0) if eps0 is not None else EPS_CLOSED_LAM
    if model == "m7-dual-scale-tow":
        return EPS_CLOSED
    if model == "rikvold-stell-ts":
        if fiber_orientation not in _ORIENTATION_TS_MAP:
            raise ValueError(f"Unknown fiber orientation: {fiber_orientation}")
        p_rad, p_ax, p_th = _ORIENTATION_TS_MAP[fiber_orientation]
        eps_p_eff = min(p_rad.eps_p, p_ax.eps_p, p_th.eps_p)
        return max(EPS_CLOSED, eps_p_eff)
    return EPS_CLOSED


def stefan_percolation_porosity(
    model: str,
    fiber_orientation: str = "isotropic",
    *,
    eps0: Optional[float] = None,
) -> float:
    """Return percolation cutoff used by the M4-P1 Stefan-flow Darcy-percolation gate."""
    if model == "m8-laminate-crack":
        from .m8_laminate import EPS_CLOSED_LAM, laminate_closure_porosity

        return laminate_closure_porosity(eps0) if eps0 is not None else EPS_CLOSED_LAM
    if model == "m7-dual-scale-tow":
        return EPS_CLOSED
    if model != "legacy":
        if fiber_orientation not in _ORIENTATION_TS_MAP:
            raise ValueError(f"Unknown fiber orientation: {fiber_orientation}")
        p_rad, p_ax, p_th = _ORIENTATION_TS_MAP[fiber_orientation]
        return max(EPS_CLOSED, min(p_rad.eps_p, p_ax.eps_p, p_th.eps_p))
    return EPS_CLOSED


def smoothstep_closure_gate(
    eps: np.ndarray,
    eps_close: float,
    band: float = M4_P2_CLOSURE_BAND,
) -> np.ndarray:
    """C^1 Hermite smoothstep gate vanishing smoothly at eps <= eps_close."""
    u = np.clip((np.asarray(eps, dtype=np.float64) - eps_close) / max(float(band), 1.0e-4), 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


def _rikvold_stell_sv(eps: np.ndarray, eps0: float, r_fiber_0: float) -> np.ndarray:
    """Rikvold & Stell (1985) / Coindreau & Vignoles (2005) Eq. (4-6) analytical S_v [1/m].

    Inverts eps(delta) = eps0 * exp((delta^2 - 1) * a - (delta - 1)^2 * a^2)
    with a = 1 - 1/eps0 for delta = r / r_0 >= 1 using exact quadratic seed + Newton polish,
    then evaluates S_v = (2 * eps / r_0) * a * ((1 - delta) / eps0 - 1).
    """
    a = 1.0 - 1.0 / eps0
    b = -a  # (1 - eps0) / eps0 > 0
    eps_clamped = np.minimum(np.asarray(eps, dtype=np.float64), eps0)
    log_loss = np.maximum(np.log(eps0 / np.maximum(eps_clamped, 1.0e-12)), 0.0)
    u = log_loss / np.maximum(b + np.sqrt(b * b + b * (1.0 + b) * log_loss), 1.0e-30)
    delta = 1.0 + u
    for _ in range(2):
        g = (delta * delta - 1.0) * a - ((delta - 1.0) ** 2) * (a * a) + log_loss
        dg = 2.0 * a * (delta - a * (delta - 1.0))
        delta = np.maximum(1.0, delta - g / np.where(np.abs(dg) > 1.0e-30, dg, -1.0e-30))
    return (2.0 * eps_clamped / r_fiber_0) * a * ((1.0 - delta) / eps0 - 1.0)


def _ts_tortuosities(eps: np.ndarray, params: _TSTransportParams) -> tuple[np.ndarray, np.ndarray]:
    """Tomadakis & Sotirchos (1993) / Vignoles et al. (2007) Eq. (5) ordinary & Knudsen tortuosities."""
    eps_above = np.maximum(eps - params.eps_p, 1.0e-4)
    inv_ratio = np.maximum((1.0 - params.eps_p) / eps_above, 1.0)
    tau_b = params.eta_b * (inv_ratio ** params.alpha_b)
    tau_k = params.eta_k * (inv_ratio ** params.alpha_k)
    return tau_b, tau_k


def _ts_bosanquet_deff(
    eps: np.ndarray,
    d_b: np.ndarray,
    d_k: np.ndarray,
    params: _TSTransportParams,
    pore_log_std: float = 0.0,
) -> np.ndarray:
    """Separate-(tau_b, tau_K) Bosanquet effective diffusivity with total porosity numerator."""
    tau_b, tau_k = _ts_tortuosities(eps, params)
    d_b_eff = np.maximum((eps / tau_b) * d_b, 1.0e-12)
    inv_d_b = 1.0 / d_b_eff
    d_k_raw = (eps / tau_k) * d_k
    if pore_log_std <= 0.0:
        return 1.0 / (inv_d_b + 1.0 / np.maximum(d_k_raw, 1.0e-12))
    sigma = float(pore_log_std)
    half_var = 0.5 * sigma * sigma
    d_acc = np.zeros_like(d_b_eff, dtype=np.float64)
    for z_node, weight in zip(_GH5_Z, _GH5_WEIGHTS):
        scale = math.exp(sigma * z_node + half_var)
        d_k_eff = np.maximum(d_k_raw * scale, 1.0e-12)
        d_acc += weight / (inv_d_b + 1.0 / d_k_eff)
    return d_acc


def _tr_permeability(eps: np.ndarray, r_f: np.ndarray, params: _TSTransportParams) -> np.ndarray:
    """Tomadakis & Robertson (2005) / Vignoles et al. (2007) Eq. (11-13) fibrous permeability [m^2]."""
    e = np.clip(np.asarray(eps, dtype=np.float64), params.eps_p + 1.0e-4, 0.999)
    e_above = e - params.eps_p
    num = e * (r_f ** 2) * (e_above ** (params.alpha_b + 2.0))
    den = (
        8.0
        * (np.log(e) ** 2)
        * ((1.0 - params.eps_p) ** params.alpha_b)
        * (((params.alpha_b + 1.0) * e - params.eps_p) ** 2)
    )
    return np.maximum(num / np.maximum(den, 1.0e-30), 1.0e-17)


SPECIES_MOLAR_MASSES_5 = [
    None,  # replaced by precursor molar mass
    SPECIES_DB["c2h4"].molar_mass,
    SPECIES_DB["c6h6"].molar_mass,
    SPECIES_DB["hydrogen"].molar_mass,
    SPECIES_DB["c2h2"].molar_mass,
]


def felt_surface_area(
    eps: np.ndarray,
    eps0: float,
    fiber_radius_m: float,
    model: str = "legacy",
    fiber_orientation: str = "isotropic",
) -> tuple[np.ndarray, np.ndarray]:
    """Return geometric and open-access specific surface area [1/m] for random carbon felt."""
    if model not in _VALID_MICROSTRUCTURE_MODELS:
        raise ValueError(f"Unknown microstructure model: {model}")
    if model == "m8-laminate-crack":
        from .m8_laminate import laminate_crack_geometry

        geom = laminate_crack_geometry(eps, eps0)
        return geom["s_v_geom"], geom["s_v_open"]
    if model == "m7-dual-scale-tow":
        from .m7_dual_scale import dual_scale_geometry, dual_scale_initial_partition

        r_fiber_0 = float(np.clip(fiber_radius_m, 1.0e-6, 50.0e-6))
        part = dual_scale_initial_partition(eps0, fiber_orientation=fiber_orientation, r_fiber_0_m=r_fiber_0)
        eps_arr = np.asarray(eps, dtype=np.float64)
        e_mic = np.clip(eps_arr - part.eps_macro0, part.eps_micro_closed, part.eps_micro0)
        e_mac = np.clip(eps_arr - e_mic, part.eps_macro_closed, part.eps_macro0)
        geom = dual_scale_geometry(e_mic, e_mac, part, r_fiber_0)
        return geom["sv_micro_geom"] + geom["sv_macro_geom"], geom["sv_micro_open"] + geom["sv_macro_open"]
    eps_c = np.clip(np.asarray(eps, dtype=np.float64), EPS_CLOSED, 0.96)
    eps0_c = float(np.clip(eps0, EPS_CLOSED + 0.02, 0.96))
    r_fiber_0 = float(np.clip(fiber_radius_m, 2.0e-6, 15.0e-6))
    if model == "rikvold-stell-ts":
        s_v_geom = _rikvold_stell_sv(eps_c, eps0_c, r_fiber_0)
        # M4-P2 percolation-consistent Hermite smoothstep pore closure (band=0.04)
        # prevents active surface deposition inside disconnected pores eps <= eps_p.
        eps_close = effective_closure_porosity(model, fiber_orientation)
        open_gate = smoothstep_closure_gate(eps_c, eps_close, M4_P2_CLOSURE_BAND)
        return s_v_geom, s_v_geom * open_gate
    f_open = np.clip((eps_c - EPS_CLOSED) / max(eps0_c - EPS_CLOSED, 0.05), 0.0, 1.0)
    eps_for_shape = np.clip(eps_c, FELT_SV_EPS[0], FELT_SV_EPS[-1])
    eps0_shape = min(max(eps0_c, FELT_SV_EPS[0]), FELT_SV_EPS[-1])
    sv_ref = np.interp(eps_for_shape, FELT_SV_EPS, FELT_SV_REF)
    sv_ref0 = float(np.interp(eps0_shape, FELT_SV_EPS, FELT_SV_REF))
    sv_initial = 2.0 * max(1.0 - eps0_c, 1.0e-4) / r_fiber_0
    s_v_geom = sv_initial * sv_ref / max(sv_ref0, 1.0)
    return s_v_geom, s_v_geom * (f_open ** 0.35)


def felt_microstructure(
    eps: np.ndarray,
    eps0: float,
    T_K: np.ndarray,
    gas_props: GasMixtureFields,
    precursor_gas: str,
    fiber_radius_m: float = R_FIBER_0,
    pore_log_std: float = 0.0,
    model: str = "legacy",
    fiber_orientation: str = "isotropic",
) -> FeltMicrostructure:
    """Compute evolving CVI porous carbon-felt properties from local porosity."""
    if model not in _VALID_MICROSTRUCTURE_MODELS:
        raise ValueError(f"Unknown microstructure model: {model}")
    if model == "m8-laminate-crack":
        from .m8_laminate import felt_microstructure_laminate_crack

        return felt_microstructure_laminate_crack(
            eps,
            eps0,
            T_K,
            gas_props,
            precursor_gas,
            fiber_radius_m=fiber_radius_m,
            pore_log_std=pore_log_std,
            fiber_orientation=fiber_orientation,
        )
    if model == "m7-dual-scale-tow":
        from .m7_dual_scale import dual_scale_initial_partition, felt_microstructure_dual_scale

        r_fiber_0 = float(np.clip(fiber_radius_m, 1.0e-6, 50.0e-6))
        part = dual_scale_initial_partition(eps0, fiber_orientation=fiber_orientation, r_fiber_0_m=r_fiber_0)
        eps_arr = np.asarray(eps, dtype=np.float64)
        e_mic = np.clip(eps_arr - part.eps_macro0, part.eps_micro_closed, part.eps_micro0)
        e_mac = np.clip(eps_arr - e_mic, part.eps_macro_closed, part.eps_macro0)
        return felt_microstructure_dual_scale(
            e_mic,
            e_mac,
            part,
            T_K,
            gas_props,
            precursor_gas,
            fiber_radius_m=r_fiber_0,
            pore_log_std=pore_log_std,
            fiber_orientation=fiber_orientation,
        )

    eps_c = np.clip(np.asarray(eps, dtype=np.float64), EPS_CLOSED, 0.96)
    eps0_c = float(np.clip(eps0, EPS_CLOSED + 0.02, 0.96))
    T = np.clip(np.asarray(T_K, dtype=np.float64), 250.0, 2800.0)

    f_open = np.clip((eps_c - EPS_CLOSED) / max(eps0_c - EPS_CLOSED, 0.05), 0.0, 1.0)
    eps_eff = np.maximum(eps_c - EPS_CLOSED, 1e-4)

    # Overlapping cylindrical fiber growth model (Vignoles / Tomadakis-Sotirchos)
    r_fiber_0 = float(np.clip(fiber_radius_m, 2.0e-6, 15.0e-6))
    log_ratio = np.maximum(np.log(eps_c) / math.log(eps0_c), 1.0)
    r_f = r_fiber_0 * np.sqrt(log_ratio)

    s_v_geom, s_v = felt_surface_area(
        eps_c, eps0_c, r_fiber_0, model=model, fiber_orientation=fiber_orientation,
    )

    d_p = np.clip(4.0 * eps_c / np.maximum(s_v_geom, 100.0), 1.0e-7, 2.0e-4)

    m_masses = [
        SPECIES_DB[precursor_gas].molar_mass,
        SPECIES_DB["c2h4"].molar_mass,
        SPECIES_DB["c6h6"].molar_mass,
        SPECIES_DB["hydrogen"].molar_mass,
        SPECIES_DB["c2h2"].molar_mass,
    ]

    if model == "legacy":
        # Fibrous Kozeny-Carman permeability (Guan et al. / Vignoles)
        kappa = 0.16 * (r_f ** 2) * (eps_eff ** 3) / np.maximum((1.0 - eps_eff) ** 2, 1.0e-3)
        kappa = np.maximum(kappa, 1.0e-17)

        # Tortuosity (Tomadakis-Sotirchos transverse/isotropic correlation)
        tau = np.maximum((1.0 - EPS_CLOSED) / eps_eff, 1.0) ** 0.785

        d_eff: list[np.ndarray] = []
        # Two equal pore-volume classes in parallel. Preserve the harmonic
        # diameter (4 eps / surface area) as the fiber coating grows.
        contrast = math.tanh(pore_log_std)
        for idx, m_i in enumerate(m_masses):
            d_knudsen = (1.0 / 3.0) * d_p * np.sqrt(8.0 * R_GAS * T / (math.pi * m_i))
            d_mol_i = gas_props.d_mol[idx]
            d_pore = 1.0 / (1.0 / np.maximum(d_mol_i, 1e-10) + 1.0 / np.maximum(d_knudsen, 1e-10))
            if contrast:
                # Average the two Bosanquet conductances with Knudsen
                # resistances (1 ± contrast) / D_K, not their diameters.
                d_pore /= 1.0 - (contrast * d_pore / d_knudsen) ** 2
            d_eff.append((eps_eff / tau) * d_pore)

        d_eff_radial: Optional[list[np.ndarray]] = None
        d_eff_axial: Optional[list[np.ndarray]] = None
        d_eff_theta: Optional[list[np.ndarray]] = None
        kappa_radial: Optional[np.ndarray] = None
        kappa_axial: Optional[np.ndarray] = None
        kappa_theta: Optional[np.ndarray] = None
    else:
        if fiber_orientation not in _ORIENTATION_TS_MAP:
            raise ValueError(f"Unknown fiber orientation: {fiber_orientation}")
        p_rad, p_ax, p_th = _ORIENTATION_TS_MAP[fiber_orientation]
        d_kn_list = [(1.0 / 3.0) * d_p * np.sqrt(8.0 * R_GAS * T / (math.pi * m_i)) for m_i in m_masses]

        dir_cache: dict[_TSTransportParams, tuple[list[np.ndarray], np.ndarray, np.ndarray]] = {}
        for params in (p_rad, p_ax, p_th):
            if params not in dir_cache:
                tau_b_dir, _ = _ts_tortuosities(eps_c, params)
                d_dir = [
                    _ts_bosanquet_deff(eps_c, gas_props.d_mol[idx], d_kn_list[idx], params, pore_log_std=pore_log_std)
                    for idx in range(len(m_masses))
                ]
                k_dir = _tr_permeability(eps_c, r_f, params)
                dir_cache[params] = (d_dir, k_dir, tau_b_dir)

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

    # Effective thermal conductivity: gas + pyrolytic carbon matrix + Rosseland internal pore radiation
    k_solid_pyc = 28.0
    beta_rad = np.maximum(s_v_geom * 0.15, 300.0)
    k_rad = 16.0 * SIGMA_SB * (T ** 3) / (3.0 * beta_rad)
    k_eff = eps_c * gas_props.k_g + ((1.0 - eps_c) ** 1.6) * k_solid_pyc + k_rad

    # Effective electrical conductivity (S/m) for induction / E-CVI (porous carbon felt ~16 S/m -> dense C/C ~5000+ S/m)
    solid_frac = np.clip(1.0 - eps_c, 0.04, 0.95)
    solid_frac_0 = max(1.0 - eps0_c, 0.05)
    sigma = 16.0 * ((solid_frac / solid_frac_0) ** 2.2) * (1.0 + 2.0e-4 * (T - 1000.0))
    sigma = np.clip(sigma, 8.0, 2.0e4)

    return FeltMicrostructure(
        eps=eps_c,
        eps_eff=eps_eff,
        f_open=f_open,
        r_f=r_f,
        s_v=s_v,
        d_p=d_p,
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
        microstructure_model=model,
    )
