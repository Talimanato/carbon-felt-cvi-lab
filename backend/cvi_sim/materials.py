from __future__ import annotations

import math
from dataclasses import dataclass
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
    d_eff: list[np.ndarray]  # Bosanquet effective diffusivity for 4 species [m^2/s]
    k_eff: np.ndarray        # effective thermal conductivity [W/(m*K)]
    sigma: np.ndarray        # effective electrical conductivity [S/m]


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
) -> tuple[np.ndarray, np.ndarray]:
    """Return geometric and open-access specific surface area [1/m] for random carbon felt."""
    eps_c = np.clip(np.asarray(eps, dtype=np.float64), EPS_CLOSED, 0.96)
    eps0_c = float(np.clip(eps0, EPS_CLOSED + 0.02, 0.96))
    f_open = np.clip((eps_c - EPS_CLOSED) / max(eps0_c - EPS_CLOSED, 0.05), 0.0, 1.0)
    r_fiber_0 = float(np.clip(fiber_radius_m, 2.0e-6, 15.0e-6))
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
) -> FeltMicrostructure:
    """Compute evolving CVI porous carbon-felt properties from local porosity."""
    eps_c = np.clip(np.asarray(eps, dtype=np.float64), EPS_CLOSED, 0.96)
    eps0_c = float(np.clip(eps0, EPS_CLOSED + 0.02, 0.96))
    T = np.clip(np.asarray(T_K, dtype=np.float64), 250.0, 2800.0)

    f_open = np.clip((eps_c - EPS_CLOSED) / max(eps0_c - EPS_CLOSED, 0.05), 0.0, 1.0)
    eps_eff = np.maximum(eps_c - EPS_CLOSED, 1e-4)

    # Overlapping cylindrical fiber growth model (Vignoles / Tomadakis-Sotirchos)
    r_fiber_0 = float(np.clip(fiber_radius_m, 2.0e-6, 15.0e-6))
    log_ratio = np.maximum(np.log(eps_c) / math.log(eps0_c), 1.0)
    r_f = r_fiber_0 * np.sqrt(log_ratio)

    s_v_geom, s_v = felt_surface_area(eps_c, eps0_c, r_fiber_0)

    d_p = np.clip(4.0 * eps_c / np.maximum(s_v_geom, 100.0), 1.0e-7, 2.0e-4)

    # Fibrous Kozeny-Carman permeability (Guan et al. / Vignoles)
    kappa = 0.16 * (r_f ** 2) * (eps_eff ** 3) / np.maximum((1.0 - eps_eff) ** 2, 1.0e-3)
    kappa = np.maximum(kappa, 1.0e-17)

    # Tortuosity (Tomadakis-Sotirchos transverse/isotropic correlation)
    tau = np.maximum((1.0 - EPS_CLOSED) / eps_eff, 1.0) ** 0.785

    m_masses = [
        SPECIES_DB[precursor_gas].molar_mass,
        SPECIES_DB["c2h4"].molar_mass,
        SPECIES_DB["c6h6"].molar_mass,
        SPECIES_DB["hydrogen"].molar_mass,
        SPECIES_DB["c2h2"].molar_mass,
    ]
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
    )
