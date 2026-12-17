from __future__ import annotations

import math
from dataclasses import dataclass, field
import threading
from typing import Any
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from .boundary_audit import (
    inlet_face_areas,
    resolve_inlet_flow_slm,
    slm_to_actual_volumetric_flow,
    slm_to_carbon_molar_flow,
)
from .config import Config
from .geometry import (
    CONDUCTIVE_SPACER,
    DISTRIBUTOR,
    GRATE,
    ELECTRODE_BOT,
    ELECTRODE_TOP,
    GAS,
    HEATER,
    OUTSIDE,
    POROUS,
    SOLID_GRAPHITE,
    SUSCEPTOR,
    CartesianGrid3D,
    CylindricalGrid,
)
from .materials import (
    EPS_CLOSED,
    M4_P2_CLOSURE_BAND,
    R_GAS,
    FeltMicrostructure,
    GasMixtureFields,
    effective_closure_porosity,
    smoothstep_closure_gate,
    stefan_percolation_porosity,
)
from .m3_kinetics import (
    gri_1pct_c2h4_rate,
    m3_lh_site_fraction,
    m3_wall_saturated_ch4_rate,
    uses_m3_c2h4_pathway,
)
from .m6_methane_kinetics import (
    K_BOLTZMANN,
    LLJ_CA_COAG,
    LLJ_CMIN,
    LLJ_RHO_SOOT,
    M_CARBON_KG_MOL,
    N_AVOGADRO,
    gas_kinetic_collision_vel,
    is_m6_methane_kinetics,
    m6_collision_capped_surface_velocities,
    m6_gri_c2h4_rate,
    m6_gri_ch4_rate,
    m6_gri_h2_inhibition,
    m6_methane_activation_velocity,
    m6_methane_felt_activation_rate,
    m6_norinaga_aromatization_rate,
    m6_soot_terms,
    m6_wall_sv_2d,
    m6_wall_sv_3d,
)
from .m6_propane_kinetics import (
    is_m6_propane_kinetics,
    m6_propane_homogeneous_rates,
    m6_propane_k2b_rate,
    m6_propane_lh_site_fraction,
    m6_propane_norinaga_k3_rate,
)
from .m7_pah_kinetics import (
    CRECK_PYRENE_DIMER_A_M3_MOL_S,
    PYRENE_MOLAR_MASS,
    is_m7_pah_kinetics,
    m7_creck_c6_base_rate,
    m7_creck_c6_h2_inhibition,
    m7_creck_haca_rate,
    m7_pyrene_diffusivity,
    m7_pyrene_diffusivity_3d,
    m7_pyrene_dimerization_rate,
    m7_pyrene_in_tow_diffusivity,
    m7_pyrene_surface_velocity,
)
from .m8_propane_pah_kinetics import (
    M8_COLD_CUTOFF_K,
    is_m8_propane_pah_kinetics,
    m8_ch4_diffusivity,
    m8_ch4_diffusivity_3d,
    m8_propane_ch4_rate,
    m8_propane_f_ch4,
    m8_propane_homogeneous_rates,
    m8_propane_k2b_rate,
)
from .m9_methane_creck_kinetics import (
    CRECK_SURF_NAPH_OVER_BENZ_ADS,
    CRECK_SURF_PYR_OVER_BENZ_KIN,
    M9_COLD_CUTOFF_K,
    NAPHTHALENE_MOLAR_MASS,
    eval_m9_methane_tables,
    is_m9_methane_kinetics,
    m9_naphthalene_diffusivity,
    m9_naphthalene_diffusivity_3d,
    m9_naphthalene_in_tow_diffusivity,
)
from .m9_propane_2tier_kinetics import (
    HACA_FRAC_A2,
    HACA_FRAC_A4,
    M9_F_CH4_H2_ALPHA,
    M9_F_CH4_XHC_EXP,
    M9_K2A_XHC_EXP,
    M9_K2B_XHC_EXP,
    M9_K2C_XHC_EXP,
    M9_KA12_XHC_EXP,
    M9_KA24_XHC_EXP,
    M9_KCH4_XHC_EXP,
    M9_PROPANE_COLD_CUTOFF_K,
    is_m9_propane_2tier_kinetics,
    m9_homogeneous_base_rates,
    m9_naphthalene_surface_velocity,
    m9_surface_h2_inhibition,
)
from .diagnostics import relative_residual
from .mechanism import GasMechanism
from .p0_physics import norinaga_c2h2_aromatization_rate
from .runtime import SimulationCancelledError
from .species_convergence import (
    SpeciesConvergenceDecision,
    SpeciesConvergenceTracker,
    active_species_keys,
    finite_or_none,
    make_no_reaction_record,
)

M_CARBON = 0.012011  # kg/mol


@dataclass
class SpeciesResult:
    c1: np.ndarray              # precursor [mol/m^3]
    c2: np.ndarray              # C2 intermediate [mol/m^3]
    c3: np.ndarray              # PAH [mol/m^3]
    c4: np.ndarray              # H2 [mol/m^3]
    r_c: np.ndarray             # volumetric carbon deposition rate [mol C/(m^3*s)]
    thiele: np.ndarray          # local Thiele modulus [-]
    weisz_prater: np.ndarray    # local Weisz-Prater criterion [-]
    inlet_c_flux: float         # mol C/s entering reactor
    total_c_rate: float         # mol C/s depositing in reactor
    carbon_efficiency: float    # fraction of supplied carbon deposited; unclipped mass-balance diagnostic
    effectiveness: np.ndarray | None = None  # subgrid reaction-diffusion effectiveness factor
    c5: np.ndarray | None = None       # C2H2 acetylene intermediate [mol/m^3]
    thiele_allocation: np.ndarray | None = None  # pre-effectiveness Thiele for subgrid mass allocation
    outlet_c_flux: float = 0.0  # mol C/s evaluated at the outlet boundary
    reaction_enthalpy_w_m3: np.ndarray | None = None
    residuals: list[dict[str, float]] = field(default_factory=list)
    byproduct_c_flux: float = 0.0  # passive carbon subset of outlet_c_flux, mol C/s
    byproduct_c_rate: float = 0.0  # independently integrated formation, mol C/s
    convergence: dict[str, Any] | None = None
    instantaneous_carbon_imbalance_pct: float | None = None
    inlet_vol_flow_m3_s: float = 0.0
    discrete_inlet_c_flux: float = 0.0
    effective_flow_slm: float = 0.0
    c_soot: np.ndarray | None = None
    n_soot: np.ndarray | None = None
    r_c_wall: np.ndarray | None = None
    wall_c_rate: float = 0.0
    soot_c_rate: float = 0.0
    soot_c_flux: float = 0.0
    converted_c_flux: float = 0.0
    soot_carbon_loss_pct: float = 0.0
    soot_yield_pct: float = 0.0
    wall_deposition_pct: float = 0.0
    peak_soot_area_m_inv: float = 0.0
    # Phase M7-A dual-scale micro/macro deposition split (None for single-scale models)
    r_c_micro: np.ndarray | None = None
    r_c_macro: np.ndarray | None = None
    eta_tow: np.ndarray | None = None
    # Phase M7-B heavy-PAH pyrene surrogate (C16H10) fields & diagnostics
    c6: np.ndarray | None = None
    pah_c_flux: float = 0.0
    pah_flux_mol_s: float = 0.0
    outlet_pah_ppm: float = 0.0
    peak_pah_mol_m3: float = 0.0
    h_imbalance_pct: float | None = None
    # Phase M8-A propane slow-CH4 bypass fields & diagnostics
    c_ch4: np.ndarray | None = None
    ch4_c_flux: float = 0.0
    outlet_ch4_mol_pct: float = 0.0
    # Phase M9 2-tier PAH (naphthalene C10H8) & wall carbon flux diagnostics (None for pre-M9)
    c_a2: np.ndarray | None = None
    outlet_light_pah_ppm: float | None = None
    peak_light_pah_mol_m3: float | None = None
    light_pah_carbon_flux: float | None = None
    r_wall_flux_m2: np.ndarray | None = None
    # Phase M10-B external overcoat crust deposition fields (None/0.0 when overcoatModel == "off")
    r_c_overcoat: np.ndarray | None = None
    overcoat_c_rate: float = 0.0
    overcoat_deposition_pct: float = 0.0


SPECIES_KEYS = ("precursor", "ethylene", "pah", "hydrogen", "acetylene", "byproductCarbon")


def _byproduct_carbon(config, mechanism, kin, void, c2, solve, volume, outlet):
    """Transport the non-acetylene branch of ethylene cracking as passive mol C.

    The reduced methane mechanism specifies a yield, not the identities of
    these products. Use ethylene mobility and no deposition or feedback.
    Never infer the source from a global inlet/outlet discrepancy.
    """
    if (
        mechanism is not None
        or config.gas != "methane"
        or uses_m3_c2h4_pathway(config.kineticsModel)
        or is_m6_methane_kinetics(config.kineticsModel)
        or is_m7_pah_kinetics(config.kineticsModel)
        or is_m8_propane_pah_kinetics(config.kineticsModel)
        or is_m9_methane_kinetics(config.kineticsModel)
        or is_m9_propane_2tier_kinetics(config.kineticsModel)
    ):
        return 0.0, 0.0
    source = 2.0 * (1.0 - kin["y_c2h2"]) * void * kin["k_g2"] * c2
    if not np.any(source):
        return 0.0, 0.0
    zeros = np.zeros_like(source)
    tracer = solve(5, source, zeros, 0.0, zeros)
    return float(np.sum(source * volume)), float(np.sum(tracer * outlet))


def _gas_void_fraction(region: np.ndarray, porous_frac: np.ndarray, eps_felt: np.ndarray, solid_frac: np.ndarray | None = None) -> np.ndarray:
    opaque = (
        (region == SOLID_GRAPHITE)
        | (region == HEATER)
        | (region == SUSCEPTOR)
        | (region == ELECTRODE_TOP)
        | (region == ELECTRODE_BOT)
        | (region == OUTSIDE)
    )
    void = np.where(opaque, 0.0, 1.0)
    p_mask = region == POROUS
    solid = np.zeros_like(porous_frac) if solid_frac is None else solid_frac
    void[p_mask] = porous_frac[p_mask] * eps_felt[p_mask] + np.maximum(1.0 - porous_frac[p_mask] - solid[p_mask], 0.0)
    void[(region == DISTRIBUTOR) | (region == CONDUCTIVE_SPACER)] = 0.45
    void[region == GRATE] = 0.72
    return void


def _species_effective_diff(
    region: np.ndarray,
    porous_frac: np.ndarray,
    d_mol_i: np.ndarray,
    d_eff_i: np.ndarray,
) -> np.ndarray:
    opaque = (
        (region == SOLID_GRAPHITE)
        | (region == HEATER)
        | (region == SUSCEPTOR)
        | (region == ELECTRODE_TOP)
        | (region == ELECTRODE_BOT)
        | (region == OUTSIDE)
    )
    d = np.where(opaque, 1.0e-12, d_mol_i)
    p_mask = region == POROUS
    d[p_mask] = porous_frac[p_mask] * d_eff_i[p_mask] + (1.0 - porous_frac[p_mask]) * d_mol_i[p_mask]
    d[(region == DISTRIBUTOR) | (region == CONDUCTIVE_SPACER)] = 0.35 * d_mol_i[(region == DISTRIBUTOR) | (region == CONDUCTIVE_SPACER)]
    d[region == GRATE] = 0.65 * d_mol_i[region == GRATE]
    return np.maximum(d, 1.0e-12)


def _cylindrical_projection_weights_3d(grid: CartesianGrid3D) -> tuple[np.ndarray, np.ndarray]:
    """Return (cos^2(theta), sin^2(theta)) of shape (nz, 1, nx) for 3D cylindrical-radial projection."""
    x2 = (grid.x_centers ** 2)[None, None, :]
    z2 = (grid.z_centers ** 2)[:, None, None]
    r2 = x2 + z2
    positive = r2 > 1.0e-24
    r2_safe = np.where(positive, r2, 1.0)
    cos2 = np.where(positive, x2 / r2_safe, 0.5)
    sin2 = np.where(positive, z2 / r2_safe, 0.5)
    return cos2, sin2


def _directional_diffusion(config, grid, gas, micro):
    if micro.d_eff_radial is None and micro.d_eff_axial is None:
        def fields(multiplier):
            diffusion = [
                _species_effective_diff(grid.region, grid.porous_frac, gas.d_mol[i], multiplier * micro.d_eff[i])
                for i in range(5)
            ]
            return [*diffusion, diffusion[1]]

        horizontal = fields(config.diffusivityRadial)
        axial = horizontal if config.diffusivityAxial == config.diffusivityRadial else fields(config.diffusivityAxial)
        return horizontal, axial

    d_rad_src = micro.d_eff_radial if micro.d_eff_radial is not None else micro.d_eff
    d_ax_src = micro.d_eff_axial if micro.d_eff_axial is not None else micro.d_eff

    def fields_from(src, multiplier):
        diffusion = [
            _species_effective_diff(grid.region, grid.porous_frac, gas.d_mol[i], multiplier * src[i])
            for i in range(5)
        ]
        return [*diffusion, diffusion[1]]

    horizontal = fields_from(d_rad_src, config.diffusivityRadial)
    if d_ax_src is d_rad_src and config.diffusivityAxial == config.diffusivityRadial:
        axial = horizontal
    else:
        axial = fields_from(d_ax_src, config.diffusivityAxial)
    return horizontal, axial


def _directional_diffusion_3d(config, grid: CartesianGrid3D, gas, micro):
    if micro.d_eff_radial is None and micro.d_eff_axial is None and micro.d_eff_theta is None:
        horizontal, axial = _directional_diffusion(config, grid, gas, micro)
        return horizontal, axial, horizontal

    d_rad_src = micro.d_eff_radial if micro.d_eff_radial is not None else micro.d_eff
    d_ax_src = micro.d_eff_axial if micro.d_eff_axial is not None else micro.d_eff
    d_th_src = micro.d_eff_theta if micro.d_eff_theta is not None else d_rad_src

    def fields_from(src, multiplier):
        diffusion = [
            _species_effective_diff(grid.region, grid.porous_frac, gas.d_mol[i], multiplier * src[i])
            for i in range(5)
        ]
        return [*diffusion, diffusion[1]]

    if d_th_src is d_rad_src:
        diff_x = fields_from(d_rad_src, config.diffusivityRadial)
        diff_z = diff_x
    else:
        cos2, sin2 = _cylindrical_projection_weights_3d(grid)
        dx_list = []
        dz_list = []
        for i in range(5):
            dr_i = config.diffusivityRadial * d_rad_src[i]
            dt_i = config.diffusivityRadial * d_th_src[i]
            dx_list.append(_species_effective_diff(grid.region, grid.porous_frac, gas.d_mol[i], dr_i * cos2 + dt_i * sin2))
            dz_list.append(_species_effective_diff(grid.region, grid.porous_frac, gas.d_mol[i], dr_i * sin2 + dt_i * cos2))
        diff_x = [*dx_list, dx_list[1]]
        diff_z = [*dz_list, dz_list[1]]

    if d_ax_src is d_rad_src and d_th_src is d_rad_src and config.diffusivityAxial == config.diffusivityRadial:
        diff_y = diff_x
    else:
        diff_y = fields_from(d_ax_src, config.diffusivityAxial)
    return diff_x, diff_y, diff_z


def _face_diffusion(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    return 2.0 * left * right / np.maximum(left + right, 1.0e-18)


# Apparent first-order disappearance rates of initially pure C2H4 computed from the
# Norinaga/Deutschmann detailed gas-phase mechanism (230 species/758 reactions) at 30 kPa.
# They represent the fast downstream light-hydrocarbon conversion timescale, not methane
# initiation; methane initiation remains a calibrated/surface-assisted effective step.
NORINAGA_C2H4_T_K = np.array([1073.0, 1173.0, 1273.0, 1343.0, 1423.0, 1523.0])
NORINAGA_C2H4_K_S = np.array([4.47018857e-4, 6.87950216e-3, 6.79969580e-2, 2.71559616e-1, 1.09763954, 4.97189219])
NORINAGA_C2H2_YIELD = np.array([0.50044347, 0.60540253, 0.67440441, 0.70688645, 0.73254237, 0.75215754])

# Apparent pure-methane disappearance rates [1/s] over the industrially relevant
# first 0.5 s, computed batchwise with the open GRI-Mech 3.0 gas-phase mechanism.
# The downstream C2/PAH network remains constrained by the Norinaga mechanism;
# GRI is used only for methane initiation, which the unsaturated-hydrocarbon
# Norinaga mechanism does not meaningfully activate from a pure-CH4 feed.
GRI_METHANE_T_K = np.array([1073.0, 1173.0, 1273.0, 1343.0, 1368.0, 1423.0, 1523.0])
GRI_METHANE_K30_S = np.array([1.84928538e-6, 8.25836020e-5, 2.43705368e-3, 2.31854560e-2, 4.46853798e-2, 1.22058597e-1, 2.96824146e-1])
GRI_METHANE_PRESSURE_EXPONENT = 0.65066902

# Feed-hydrogen correction to the same apparent GRI methane-initiation rate,
# computed batchwise with gri30.yaml over 0.2 s. Rows are temperature, pressure,
# and inlet H2/CH4 molar ratio. The correction is applied only to feed hydrogen;
# hydrogen generated by the reduced network is already implicit in the apparent
# batch rate and must not be counted twice there. Surface reactions still use the
# local total hydrogen concentration.
GRI_METHANE_H2_PRESSURES_KPA = np.array([20.0, 24.0, 30.0])
GRI_METHANE_H2_RATIOS = np.array([0.0, 0.1, 0.2, 0.5, 1.0])
GRI_METHANE_H2_CORRECTION = np.array([
    [[1.000000, 0.951796, 0.911092, 0.819243, 0.722375], [1.000000, 0.954238, 0.915461, 0.827385, 0.733428], [1.000000, 0.956596, 0.919742, 0.835655, 0.745108]],
    [[1.000000, 0.959633, 0.925235, 0.846308, 0.760272], [1.000000, 0.959606, 0.925053, 0.845336, 0.757747], [1.000000, 0.959437, 0.924554, 0.843473, 0.753447]],
    [[1.000000, 0.962696, 0.928154, 0.842259, 0.742335], [1.000000, 0.963365, 0.928713, 0.841030, 0.737795], [1.000000, 0.964092, 0.929107, 0.838657, 0.730829]],
    [[1.000000, 0.942205, 0.888498, 0.762809, 0.632368], [1.000000, 0.939186, 0.882927, 0.752819, 0.619591], [1.000000, 0.934631, 0.874956, 0.739501, 0.603236]],
    [[1.000000, 0.910440, 0.839111, 0.693227, 0.558121], [1.000000, 0.905022, 0.830987, 0.682163, 0.545995], [1.000000, 0.898201, 0.821046, 0.669024, 0.531695]],
    [[1.000000, 0.829185, 0.726519, 0.557012, 0.424688], [1.000000, 0.828073, 0.725225, 0.555315, 0.422259], [1.000000, 0.827865, 0.724965, 0.554349, 0.420029]],
    [[1.000000, 0.859602, 0.759206, 0.574769, 0.423773], [1.000000, 0.864907, 0.767053, 0.584495, 0.432474], [1.000000, 0.871299, 0.776594, 0.596479, 0.443233]],
])
# Nominal surface-assisted methane activation velocity [m/s]. Multiplied by the
# local felt surface area [1/m], it yields an effective first-order methane
# initiation rate [1/s]. The value is a reduced-order calibration placeholder for
# the surface/radical-assisted methane consumption reported by Hu et al. (2019);
# it is intentionally separate from the validated C2/PAH deposition constants.
METHANE_SURFACE_ACTIVATION_VELOCITY_1343 = 0.35e-4
METHANE_SURFACE_ACTIVATION_EA = 471100.0  # J/mol, CRECK thermal active-site formation scale




def _trilinear_table(values: np.ndarray, axes: tuple[np.ndarray, np.ndarray, np.ndarray], x: np.ndarray, y: float, z: float) -> np.ndarray:
    xa, ya, za = axes
    x = np.asarray(x)
    xi = np.clip(np.searchsorted(xa, x) - 1, 0, len(xa) - 2)
    yi = int(np.clip(np.searchsorted(ya, y) - 1, 0, len(ya) - 2))
    zi = int(np.clip(np.searchsorted(za, z) - 1, 0, len(za) - 2))
    tx = np.clip((x - xa[xi]) / np.maximum(xa[xi + 1] - xa[xi], 1.0e-12), 0.0, 1.0)
    ty = np.clip((y - ya[yi]) / max(ya[yi + 1] - ya[yi], 1.0e-12), 0.0, 1.0)
    tz = np.clip((z - za[zi]) / max(za[zi + 1] - za[zi], 1.0e-12), 0.0, 1.0)
    out = np.zeros_like(x, dtype=np.float64)
    for ay in (0, 1):
        for az in (0, 1):
            wy = ty if ay else 1.0 - ty
            wz = tz if az else 1.0 - tz
            v0 = values[xi, yi + ay, zi + az]
            v1 = values[xi + 1, yi + ay, zi + az]
            out += wy * wz * (v0 * (1.0 - tx) + v1 * tx)
    return out


def _gri_methane_feed_h2_inhibition(T_K: np.ndarray, pressure_kpa: float, feed_h2_ch4_ratio: float) -> np.ndarray:
    """GRI-Mech batch correction for hydrogen added to the methane feed."""
    pressure = float(np.clip(pressure_kpa, GRI_METHANE_H2_PRESSURES_KPA[0], GRI_METHANE_H2_PRESSURES_KPA[-1]))
    ratio = float(np.clip(feed_h2_ch4_ratio, GRI_METHANE_H2_RATIOS[0], GRI_METHANE_H2_RATIOS[-1]))
    corr = _trilinear_table(
        GRI_METHANE_H2_CORRECTION,
        (GRI_METHANE_T_K, GRI_METHANE_H2_PRESSURES_KPA, GRI_METHANE_H2_RATIOS),
        np.clip(np.asarray(T_K), GRI_METHANE_T_K[0], GRI_METHANE_T_K[-1]),
        pressure,
        ratio,
    )
    return np.clip(corr, 0.0, 1.0)


def _gri_methane_initiation_rate(T_K: np.ndarray, pressure_kpa: float) -> np.ndarray:
    log_k = np.interp(np.asarray(T_K), GRI_METHANE_T_K, np.log(GRI_METHANE_K30_S))
    return np.exp(log_k) * np.clip(pressure_kpa / 30.0, 0.2, 5.0) ** GRI_METHANE_PRESSURE_EXPONENT


def _norinaga_c2h4_rate(T_K: np.ndarray, pressure_kpa: float) -> np.ndarray:
    log_k = np.interp(np.asarray(T_K), NORINAGA_C2H4_T_K, np.log(NORINAGA_C2H4_K_S))
    pressure_factor = np.clip(pressure_kpa / 30.0, 0.2, 5.0) ** 0.32
    return np.exp(log_k) * pressure_factor


def _norinaga_c2h2_yield(T_K: np.ndarray) -> np.ndarray:
    return np.interp(np.asarray(T_K), NORINAGA_C2H4_T_K, NORINAGA_C2H2_YIELD)


def _norinaga_c2h2_aromatic_rate(T_K: np.ndarray, pressure_kpa: float, c_c2h2: np.ndarray) -> np.ndarray:
    """2D (T, log x_C2H2) tabulated C2H2 aromatization rate [1/s] with pressure scaling."""
    T = np.asarray(T_K, dtype=np.float64)
    c_tot = max(pressure_kpa * 1000.0, 100.0) / (R_GAS * np.maximum(T, 300.0))
    x_c2h2 = np.maximum(c_c2h2, 0.0) / np.maximum(c_tot, 1.0e-9)
    return norinaga_c2h2_aromatization_rate(T, pressure_kpa, x_c2h2)


def _reaction_rates(
    config: Config,
    T_K: np.ndarray,
    micro: FeltMicrostructure,
    j_mag: np.ndarray,
    porous_mask: np.ndarray | None = None,
) -> dict[str, np.ndarray | float]:
    T = np.clip(T_K, 280.0, 2600.0)
    rt = R_GAS * T

    if config.gas == "propane" and is_m8_propane_pah_kinetics(config.kineticsModel):
        k_g1, f_ch4_pure, k_g2a, k_g2b_pure = m8_propane_homogeneous_rates(T, config.pressure)
        k_ch4 = m8_propane_ch4_rate(T, config.pressure)
        if porous_mask is not None:
            activation_scale = float(np.clip(getattr(config, "methaneActivationScale", 1.0), 0.0, 10.0))
            k_ch4_surface = m6_methane_felt_activation_rate(
                T, micro.s_v, porous_mask, activation_scale=activation_scale,
            )
        else:
            k_ch4_surface = np.zeros_like(T)
        if config.microstructureModel in ("rikvold-stell-ts", "m8-laminate-crack") and porous_mask is not None:
            eps_close = effective_closure_porosity(config.microstructureModel, config.fiberOrientation)
            p2_gate = smoothstep_closure_gate(micro.eps, eps_close, M4_P2_CLOSURE_BAND)
            k_g1 = np.where(porous_mask, k_g1 * p2_gate, k_g1)
            k_ch4 = np.where(porous_mask, k_ch4 * p2_gate, k_ch4)
            k_ch4_surface = np.where(porous_mask, k_ch4_surface * p2_gate, k_ch4_surface)
        elif micro.microstructure_model == "m7-dual-scale-tow" and micro.dual_geom is not None and porous_mask is not None:
            open_gate = np.maximum(micro.dual_geom["gate_macro"], micro.dual_geom["gate_micro"])
            k_g1 = np.where(porous_mask, k_g1 * open_gate, k_g1)
            k_ch4 = np.where(porous_mask, k_ch4 * open_gate, k_ch4)
            k_ch4_surface = np.where(porous_mask, k_ch4_surface * open_gate, k_ch4_surface)
        kinetic_scale = float(np.clip(config.kineticScale, 0.02, 50.0))
        ea_scale = float(np.clip(config.surfaceActivationScale, 0.5, 1.5))
        k_s1 = np.zeros_like(T)
        k_s2_raw = kinetic_scale * 7.24e1 * np.exp(-155000.0 * ea_scale / rt)
        k_s5_raw = kinetic_scale * 1.35e1 * np.exp(-126000.0 * ea_scale / rt)
        k_s3_raw = kinetic_scale * 4.71e5 * np.exp(-217000.0 * ea_scale / rt)
        k_s2, k_s5, k_s3 = m6_collision_capped_surface_velocities(T, k_s2_raw, k_s5_raw, k_s3_raw)
        k_s6 = m7_pyrene_surface_velocity(T, k_s3_raw)
        k_h2_ads = 1.6 * np.exp(15000.0 / rt)
        i_h2o = 1.0 / (1.0 + config.humidityPpm / 600.0)
        f_ecvi = (
            1.0 + 0.85 * np.minimum(1.0, j_mag / 1.5e4)
            if (config.heatingMode == "ecvi" and config.electrodeCurrent > 0.0)
            else np.ones_like(T)
        )
        return {
            "saturation_scale": 1.0,
            "k_g1": k_g1,
            "k_g1_surface": np.zeros_like(T),
            "f_ch4_pure": f_ch4_pure,
            "k_ch4": k_ch4,
            "k_ch4_surface": k_ch4_surface,
            "k_g2": k_g2a,
            "k_g2a": k_g2a,
            "k_g2b_pure": k_g2b_pure,
            "y_c2h2": np.ones_like(T),
            "n_c1": 3.0,
            "nu_c2_from_1": 1.5,
            "nu_h2_from_1": 1.0,
            "nu_h2_surf1": 4.0,
            "nu_h2_surf_c2": 2.0,
            "k_s1": k_s1,
            "k_s2": k_s2,
            "k_s5": k_s5,
            "k_s3": k_s3,
            "k_s6": k_s6,
            "k_h2_ads": k_h2_ads,
            "i_h2o": i_h2o,
            "f_ecvi": f_ecvi,
        }

    if config.gas == "propane" and is_m6_propane_kinetics(config.kineticsModel):
        k_g1, k_g2a, k_g2b_pure = m6_propane_homogeneous_rates(T, config.pressure)
        k_g1_surface = np.zeros_like(T)
        if config.microstructureModel in ("rikvold-stell-ts", "m8-laminate-crack") and porous_mask is not None:
            eps_close = effective_closure_porosity(config.microstructureModel, config.fiberOrientation)
            p2_gate = smoothstep_closure_gate(micro.eps, eps_close, M4_P2_CLOSURE_BAND)
            k_g1 = np.where(porous_mask, k_g1 * p2_gate, k_g1)
        elif micro.microstructure_model == "m7-dual-scale-tow" and micro.dual_geom is not None and porous_mask is not None:
            open_gate = np.maximum(micro.dual_geom["gate_macro"], micro.dual_geom["gate_micro"])
            k_g1 = np.where(porous_mask, k_g1 * open_gate, k_g1)
        kinetic_scale = float(np.clip(config.kineticScale, 0.02, 50.0))
        ea_scale = float(np.clip(config.surfaceActivationScale, 0.5, 1.5))
        k_s1 = np.zeros_like(T)
        k_s2 = kinetic_scale * 7.24e1 * np.exp(-155000.0 * ea_scale / rt)
        k_s5 = kinetic_scale * 1.35e1 * np.exp(-126000.0 * ea_scale / rt)
        k_s3 = kinetic_scale * 4.71e5 * np.exp(-217000.0 * ea_scale / rt)
        k_h2_ads = 1.6 * np.exp(15000.0 / rt)
        i_h2o = 1.0 / (1.0 + config.humidityPpm / 600.0)
        f_ecvi = (
            1.0 + 0.85 * np.minimum(1.0, j_mag / 1.5e4)
            if (config.heatingMode == "ecvi" and config.electrodeCurrent > 0.0)
            else np.ones_like(T)
        )
        return {
            "saturation_scale": 1.0,
            "k_g1": k_g1,
            "k_g1_surface": k_g1_surface,
            "k_g2": k_g2a,
            "k_g2a": k_g2a,
            "k_g2b_pure": k_g2b_pure,
            "y_c2h2": np.ones_like(T),
            "n_c1": 3.0,
            "nu_c2_from_1": 1.5,
            "nu_h2_from_1": 1.0,
            "nu_h2_surf1": 4.0,
            "nu_h2_surf_c2": 2.0,
            "k_s1": k_s1,
            "k_s2": k_s2,
            "k_s5": k_s5,
            "k_s3": k_s3,
            "k_h2_ads": k_h2_ads,
            "i_h2o": i_h2o,
            "f_ecvi": f_ecvi,
        }

    if config.gas == "methane" and (is_m6_methane_kinetics(config.kineticsModel) or is_m7_pah_kinetics(config.kineticsModel)):
        k_g1 = m6_gri_ch4_rate(T, config.pressure)
        k_g2 = m6_gri_c2h4_rate(T, config.pressure)
        if porous_mask is not None:
            activation_scale = float(np.clip(getattr(config, "methaneActivationScale", 1.0), 0.0, 10.0))
            k_g1_surface = m6_methane_felt_activation_rate(
                T, micro.s_v, porous_mask, activation_scale=activation_scale,
            )
        else:
            k_g1_surface = np.zeros_like(T)
        if config.microstructureModel in ("rikvold-stell-ts", "m8-laminate-crack") and porous_mask is not None:
            eps_close = effective_closure_porosity(config.microstructureModel, config.fiberOrientation)
            p2_gate = smoothstep_closure_gate(micro.eps, eps_close, M4_P2_CLOSURE_BAND)
            k_g1 = np.where(porous_mask, k_g1 * p2_gate, k_g1)
            k_g1_surface = np.where(porous_mask, k_g1_surface * p2_gate, k_g1_surface)
        elif micro.microstructure_model == "m7-dual-scale-tow" and micro.dual_geom is not None and porous_mask is not None:
            open_gate = np.maximum(micro.dual_geom["gate_macro"], micro.dual_geom["gate_micro"])
            k_g1 = np.where(porous_mask, k_g1 * open_gate, k_g1)
            k_g1_surface = np.where(porous_mask, k_g1_surface * open_gate, k_g1_surface)
        kinetic_scale = float(np.clip(config.kineticScale, 0.02, 50.0))
        ea_scale = float(np.clip(config.surfaceActivationScale, 0.5, 1.5))
        k_s1 = np.zeros_like(T)
        k_s2_raw = kinetic_scale * 7.24e1 * np.exp(-155000.0 * ea_scale / rt)
        k_s5_raw = kinetic_scale * 1.35e1 * np.exp(-126000.0 * ea_scale / rt)
        k_s3_raw = kinetic_scale * 4.71e5 * np.exp(-217000.0 * ea_scale / rt)
        k_s2, k_s5, k_s3 = m6_collision_capped_surface_velocities(T, k_s2_raw, k_s5_raw, k_s3_raw)
        k_h2_ads = 1.6 * np.exp(15000.0 / rt)
        i_h2o = 1.0 / (1.0 + config.humidityPpm / 600.0)
        f_ecvi = (
            1.0 + 0.85 * np.minimum(1.0, j_mag / 1.5e4)
            if (config.heatingMode == "ecvi" and config.electrodeCurrent > 0.0)
            else np.ones_like(T)
        )
        kin_out: dict[str, np.ndarray | float] = {
            "saturation_scale": 1.0,
            "k_g1": k_g1,
            "k_g1_surface": k_g1_surface,
            "k_g2": k_g2,
            "y_c2h2": np.ones_like(T),
            "n_c1": 1.0,
            "nu_c2_from_1": 0.5,
            "nu_h2_from_1": 1.0,
            "nu_h2_surf1": 2.0,
            "nu_h2_surf_c2": 2.0,
            "k_s1": k_s1,
            "k_s2": k_s2,
            "k_s5": k_s5,
            "k_s3": k_s3,
            "k_h2_ads": k_h2_ads,
            "i_h2o": i_h2o,
            "f_ecvi": f_ecvi,
        }
        if is_m7_pah_kinetics(config.kineticsModel):
            kin_out["k_s6"] = m7_pyrene_surface_velocity(T, k_s3_raw)
        return kin_out

    if config.gas == "propane":
        k_g1 = 5.5e9 * np.exp(-225000.0 / rt)
        k_g1_surface = np.zeros_like(T)
        n_c1 = 3.0
        nu_c2_from_1 = 1.5
        nu_h2_from_1 = 2.5
        nu_h2_surf1 = 4.0
    else:
        k_g1 = _gri_methane_initiation_rate(T, config.pressure)
        if porous_mask is not None:
            activation_scale = float(np.clip(getattr(config, "methaneActivationScale", 1.0), 0.0, 10.0))
            if config.kineticsModel != "legacy":
                k_g1_surface = m3_wall_saturated_ch4_rate(
                    config.kineticsModel, T, micro.s_v, porous_mask, activation_scale=activation_scale,
                )
            else:
                # Normalize the surface-assisted velocity at Tang's 1343 K condition and
                # give it a methane C-H activation-scale temperature dependence. Without
                # this strong temperature sensitivity the same coefficient cannot span the
                # 1343 K Tang and 1368 K Li validations.
                v_act = METHANE_SURFACE_ACTIVATION_VELOCITY_1343 * np.exp(
                    METHANE_SURFACE_ACTIVATION_EA / R_GAS * (1.0 / 1343.0 - 1.0 / T)
                )
                k_g1_surface = activation_scale * v_act * micro.s_v * porous_mask
        else:
            k_g1_surface = np.zeros_like(T)
        n_c1 = 1.0
        nu_c2_from_1 = 0.5
        nu_h2_from_1 = 1.0
        nu_h2_surf1 = 2.0

    # M4-P2: Inside disconnected pores (eps <= eps_close) under rikvold-stell-ts / m8-laminate-crack,
    # homogeneous and surface-assisted CH4 activation also vanish smoothly so trapped H2
    # cannot build up inside percolation-cut crust zones.
    if config.microstructureModel in ("rikvold-stell-ts", "m8-laminate-crack") and porous_mask is not None:
        eps_close = effective_closure_porosity(config.microstructureModel, config.fiberOrientation)
        p2_gate = smoothstep_closure_gate(micro.eps, eps_close, M4_P2_CLOSURE_BAND)
        k_g1 = np.where(porous_mask, k_g1 * p2_gate, k_g1)
        k_g1_surface = np.where(porous_mask, k_g1_surface * p2_gate, k_g1_surface)
    elif micro.microstructure_model == "m7-dual-scale-tow" and micro.dual_geom is not None and porous_mask is not None:
        open_gate = np.maximum(micro.dual_geom["gate_macro"], micro.dual_geom["gate_micro"])
        k_g1 = np.where(porous_mask, k_g1 * open_gate, k_g1)
        k_g1_surface = np.where(porous_mask, k_g1_surface * open_gate, k_g1_surface)

    if config.gas == "methane":
        if uses_m3_c2h4_pathway(config.kineticsModel):
            k_g2 = gri_1pct_c2h4_rate(T, config.pressure)
        else:
            k_g2 = _norinaga_c2h4_rate(T, config.pressure)
    else:
        k_g2 = 9.7e5 * np.exp(-175000.0 / rt)

    # Heterogeneous rate velocities [m/s]. For methane CVI these are the original
    # Li/Norinaga/Zhang/Deutschmann constants (accepted manuscript Table 1, 2008),
    # fitted to pyrocarbon CVD experiments rather than to packed-bed methane
    # pyrolysis. That methane-CVI model explicitly states that direct deposition
    # from methane is unlikely and neglects it; carbon is deposited by C2H4, C2H2,
    # and C6H6/PAH intermediates.
    kinetic_scale = float(np.clip(config.kineticScale, 0.02, 50.0))
    ea_scale = float(np.clip(config.surfaceActivationScale, 0.5, 1.5))
    if config.gas == "methane":
        k_s1 = np.zeros_like(T)
    else:
        # No equally validated propane-specific surface constant is available in the
        # current reduced network; retain the former engineering value there.
        k_s1 = kinetic_scale * 4.5e2 * np.exp(-195000.0 / rt)
    k_s2 = kinetic_scale * 7.24e1 * np.exp(-155000.0 * ea_scale / rt)   # C2H4
    k_s5 = kinetic_scale * 1.35e1 * np.exp(-126000.0 * ea_scale / rt)   # C2H2
    k_s3 = kinetic_scale * 4.71e5 * np.exp(-217000.0 * ea_scale / rt)   # C6H6/PAH surrogate

    if config.gas == "methane":
        y_c2h2 = np.ones_like(T) if uses_m3_c2h4_pathway(config.kineticsModel) else _norinaga_c2h2_yield(T)
    else:
        y_c2h2 = np.ones_like(T) * 0.65

    k_h2_ads = 1.6 * np.exp(15000.0 / rt)
    i_h2o = 1.0 / (1.0 + config.humidityPpm / 600.0)

    # E-CVI electric-field enhancement ONLY in ecvi mode (Hu et al. 2017/2022)
    if config.heatingMode == "ecvi" and config.electrodeCurrent > 0.0:
        f_ecvi = 1.0 + 0.85 * np.minimum(1.0, j_mag / 1.5e4)
    else:
        f_ecvi = np.ones_like(T)

    # The local saturation hypothesis reuses the methane activation temperature
    # scale, not a measured adsorption energy. Freeze outside the study window.
    saturation_scale = 1.0
    if config.hydrogenSiteSaturation == "local":
        saturation_scale = np.exp(
            METHANE_SURFACE_ACTIVATION_EA / R_GAS * (1 / 1373.15 - 1 / np.clip(T, 1343, 1398))
        )
    return {
        "saturation_scale": saturation_scale,
        "k_g1": k_g1,
        "k_g1_surface": k_g1_surface,
        "k_g2": k_g2,
        "y_c2h2": y_c2h2,
        "n_c1": n_c1,
        "nu_c2_from_1": nu_c2_from_1,
        "nu_h2_from_1": nu_h2_from_1,
        "nu_h2_surf1": nu_h2_surf1,
        "nu_h2_surf_c2": 2.0 if config.gas == "methane" else 1.0,
        "k_s1": k_s1,
        "k_s2": k_s2,
        "k_s5": k_s5,
        "k_s3": k_s3,
        "k_h2_ads": k_h2_ads,
        "i_h2o": i_h2o,
        "f_ecvi": f_ecvi,
    }


def _ratio_inhibition(c_h2: np.ndarray, c_reactant: np.ndarray, coefficient: float) -> np.ndarray:
    ratio = c_h2 / np.maximum(c_reactant, 1.0e-30)
    return np.clip(coefficient / np.maximum(coefficient + ratio, 1.0e-30), 0.0, 1.0)


def _creck_methane_activation_h2_inhibition(T_K: np.ndarray, c_h2: np.ndarray, c_ch4: np.ndarray) -> np.ndarray:
    """Hydrogen competition factor for surface methane activation.

    CRECK/Serse et al. (Carbon Trends 11, 2023, open CVI-CVD surface mechanism)
    give the active-site consumption steps
      C.(S)+CH4 -> C(B)+H(S)+CH3,  k=4.48e8 T^1.3 exp(-8530/RT)
      C.(S)+H2  -> C(B)+H(S)+H,    k=9755 T^2.6 exp(-5453/RT)
    in cm/mol/s with activation energies in cal/mol. In a quasi-steady active-site
    balance their competition gives I=a/(a+[H2]/[CH4]) with a=k_CH4/k_H2.
    """
    T = np.clip(np.asarray(T_K), 800.0, 2000.0)
    r_cal = 1.987
    k_ch4 = 4.48e8 * T ** 1.3 * np.exp(-8530.0 / (r_cal * T))
    k_h2 = 9755.0 * T ** 2.6 * np.exp(-5453.0 / (r_cal * T))
    a = k_ch4 / np.maximum(k_h2, 1.0e-30)
    ratio = c_h2 / np.maximum(c_ch4, 1.0e-30)
    return np.clip(a / np.maximum(a + ratio, 1.0e-30), 0.0, 1.0)


def _saturating_site_fraction(config: Config) -> float:
    """Empirical Hill response to added H2, not reaction-generated H2.

    Selected using the Li profiles, not an elementary reaction order.
    Freeze at the upper end of the development range for richer H2 feeds.
    """
    if config.hydrogenSiteSaturation is not True or config.carrier != "hydrogen" or config.fraction <= 0:
        return 0.0
    ratio = min(0.5, (100.0 - config.fraction) / config.fraction)
    return ratio ** 3 / (ratio ** 3 + 0.2 ** 3)


def _species_iterations(config: Config, mechanism: GasMechanism | None, requested: int) -> int:
    if (
        mechanism is not None
        or config.hydrogenSiteSaturation == "local"
        or _saturating_site_fraction(config)
        or config.kineticsModel != "legacy"
        or config.wallReactionMode != "off"
        or config.overcoatModel != "off"
    ):
        return max(requested, 8)
    return requested


def _ethylene_factor(
    config: Config, ethylene: np.ndarray, hydrogen: np.ndarray, temperature_scale: np.ndarray | float,
) -> np.ndarray:
    """Common linearization for gas removal, H2 production and solid uptake.

    Experimental coefficients use mol/m³ concentrations and were selected on
    the development suite, not inferred independently from adsorption data.
    """
    ratio = _ratio_inhibition(hydrogen, ethylene, 1.104 * config.hydrogenInhibitionScale)
    if config.hydrogenSiteSaturation == "local":
        # Reaction-generated hydrogen competes for the saturable sites even
        # without feed hydrogen. Recompute both factors on every Picard pass.
        fraction = 1.0 / (1.0 + 0.085 * hydrogen)
        affinity = (2.5 + 19.0 * hydrogen) * temperature_scale
    else:
        fraction = _saturating_site_fraction(config)
        if not fraction:
            return ratio
        affinity = 29.0
    return (1.0 - fraction) * ratio + fraction / (1.0 + affinity * ethylene)


def _surface_terms(
    config: Config,
    micro: FeltMicrostructure,
    p_porous: np.ndarray,
    subgrid_mask: np.ndarray,
    half_thick: float,
    c1: np.ndarray,
    c2: np.ndarray,
    c3: np.ndarray,
    c4: np.ndarray,
    c5: np.ndarray,
    kin: dict[str, np.ndarray | float],
    *,
    d_eff6_r: np.ndarray | None = None,
    d_in_tow_6: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Species-specific inhibited surface factors [1/m after multiplication by k and c].

    Li/Norinaga/Zhang/Deutschmann use the ratio form
    I_i=a_i/(a_i+[H2]/[precursor_i]). The ratio form is essential: a trace
    intermediate can be strongly inhibited even when the absolute hydrogen
    concentration is moderate.
    """
    h_scale = float(np.clip(config.hydrogenInhibitionScale, 0.1, 10.0))
    if config.gas == "methane" and config.kineticsModel != "legacy":
        lh_model = (
            "m3-lh-pathway"
            if (is_m6_methane_kinetics(config.kineticsModel) or is_m7_pah_kinetics(config.kineticsModel))
            else config.kineticsModel
        )
        theta = m3_lh_site_fraction(lh_model, c2, c4, c5, hydrogen_inhibition_scale=h_scale)
        i1 = i2 = i5 = i3 = theta
    elif config.gas == "propane" and (
        is_m6_propane_kinetics(config.kineticsModel) or is_m8_propane_pah_kinetics(config.kineticsModel)
    ):
        theta = m6_propane_lh_site_fraction(c2, c4, c5, hydrogen_inhibition_scale=h_scale)
        i1 = i2 = i5 = i3 = theta
    else:
        if config.gas == "methane":
            i1 = _ratio_inhibition(c4, c1, 2.094 * h_scale)
        else:
            # Propane does not yet have a validated ratio-inhibition constant in this
            # reduced network; retain the former absolute-H2 engineering inhibition.
            i1 = 1.0 / (1.0 + kin["k_h2_ads"] * c4)
        i2 = _ethylene_factor(config, c2, c4, kin["saturation_scale"])
        i5 = _ratio_inhibition(c4, c5, 3.269 * h_scale)
        i3 = _ratio_inhibition(c4, c3, 0.5887 * h_scale)

    d_eff_subgrid = micro.d_eff_radial if micro.d_eff_radial is not None else micro.d_eff

    if (
        micro.microstructure_model == "m7-dual-scale-tow"
        and micro.dual_geom is not None
        and micro.dual_part is not None
        and micro.d_in_tow_trans is not None
    ):
        geom = micro.dual_geom
        part = micro.dual_part
        d_in_tow = micro.d_in_tow_trans
        l_tow = part.l_tow_m

        # Recover fill_frac * i_h2o * f_ecvi inside porous cells from p_porous / micro.s_v
        sv_tot = np.maximum(micro.s_v, 1.0e-18)
        scale_porous = np.where(micro.s_v > 1.0e-12, p_porous / sv_tot, 0.0)
        p_micro_raw = scale_porous * geom["sv_micro_open"]
        p_macro_raw = scale_porous * geom["sv_macro_open"]
        active_tow = (part.v_tow > 1.0e-9) & (geom["sv_in_tow_open"] > 1.0e-12)

        def branch_dual(
            k_s: np.ndarray,
            inhib: np.ndarray,
            d_sub_i: np.ndarray,
            d_tow_i: np.ndarray,
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
            if np.any(active_tow):
                k_in_tow = geom["sv_in_tow_open"] * inhib * kin["i_h2o"] * kin["f_ecvi"] * k_s
                phi_tow = np.where(
                    active_tow,
                    l_tow * np.sqrt(np.maximum(k_in_tow, 0.0) / np.maximum(d_tow_i, 1.0e-12)),
                    0.0,
                )
                eta_tow = np.where(
                    active_tow & (phi_tow > 1.0e-8),
                    np.tanh(phi_tow) / np.maximum(phi_tow, 1.0e-12),
                    1.0,
                )
                eta_tow = np.clip(eta_tow, 0.0, 1.0)
            else:
                eta_tow = np.ones_like(k_s, dtype=np.float64)

            sv_eff = geom["sv_micro_open"] * eta_tow + geom["sv_macro_open"]
            k_app = sv_eff * inhib * kin["i_h2o"] * kin["f_ecvi"] * k_s
            _, eta_tube = _effectiveness_factor(k_app, d_sub_i * config.diffusivityRadial, half_thick, subgrid_mask)
            base_mic = p_micro_raw * eta_tow * inhib
            base_mac = p_macro_raw * inhib
            base_tot = base_mic + base_mac
            return (
                base_tot * eta_tube,
                eta_tube,
                base_tot,
                base_mic * eta_tube,
                base_mac * eta_tube,
                eta_tow,
                p_micro_raw * inhib * eta_tube,
            )

        surf1, eta1, base1, s1_mic, s1_mac, _et1, s1_mic_unth = branch_dual(kin["k_s1"], i1, d_eff_subgrid[0], d_in_tow[0])
        surf2, eta2, base2, s2_mic, s2_mac, et2, s2_mic_unth = branch_dual(kin["k_s2"], i2, d_eff_subgrid[1], d_in_tow[1])
        surf5, eta5, base5, s5_mic, s5_mac, et5, s5_mic_unth = branch_dual(kin["k_s5"], i5, d_eff_subgrid[4], d_in_tow[4])
        surf3, eta3, base3, s3_mic, s3_mac, et3, s3_mic_unth = branch_dual(kin["k_s3"], i3, d_eff_subgrid[2], d_in_tow[2])
        out: dict[str, np.ndarray] = {
            "surf1": surf1,
            "surf2": surf2,
            "surf3": surf3,
            "surf5": surf5,
            "base1": base1,
            "base2": base2,
            "base3": base3,
            "base5": base5,
            "eta1": eta1,
            "eta2": eta2,
            "eta3": eta3,
            "eta5": eta5,
            "surf1_micro": s1_mic,
            "surf2_micro": s2_mic,
            "surf5_micro": s5_mic,
            "surf3_micro": s3_mic,
            "surf1_macro": s1_mac,
            "surf2_macro": s2_mac,
            "surf5_macro": s5_mac,
            "surf3_macro": s3_mac,
            "eta_tow_2": et2,
            "eta_tow_5": et5,
            "eta_tow_3": et3,
            "s1_mic_unth": s1_mic_unth,
            "s2_mic_unth": s2_mic_unth,
            "s5_mic_unth": s5_mic_unth,
            "s3_mic_unth": s3_mic_unth,
        }
        if "k_s6" in kin and d_eff6_r is not None:
            d_tow_6 = d_in_tow_6 if d_in_tow_6 is not None else d_in_tow[2]
            surf6, eta6, base6, s6_mic, s6_mac, et6, s6_mic_unth = branch_dual(kin["k_s6"], i3, d_eff6_r, d_tow_6)
            out["surf6"] = surf6
            out["base6"] = base6
            out["eta6"] = eta6
            out["surf6_micro"] = s6_mic
            out["surf6_macro"] = s6_mac
            out["eta_tow_6"] = et6
            out["s6_mic_unth"] = s6_mic_unth
        return out

    def branch(k_s: np.ndarray, inhib: np.ndarray, d_eff: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        k_app = micro.s_v * inhib * kin["i_h2o"] * kin["f_ecvi"] * k_s
        _, eta = _effectiveness_factor(k_app, d_eff * config.diffusivityRadial, half_thick, subgrid_mask)
        base = p_porous * inhib
        return base * eta, eta, base

    surf1, eta1, base1 = branch(kin["k_s1"], i1, d_eff_subgrid[0])
    surf2, eta2, base2 = branch(kin["k_s2"], i2, d_eff_subgrid[1])
    surf5, eta5, base5 = branch(kin["k_s5"], i5, d_eff_subgrid[4])
    surf3, eta3, base3 = branch(kin["k_s3"], i3, d_eff_subgrid[2])
    out = {
        "surf1": surf1,
        "surf2": surf2,
        "surf3": surf3,
        "surf5": surf5,
        "base1": base1,
        "base2": base2,
        "base3": base3,
        "base5": base5,
        "eta1": eta1,
        "eta2": eta2,
        "eta3": eta3,
        "eta5": eta5,
    }
    if "k_s6" in kin and d_eff6_r is not None:
        surf6, eta6, base6 = branch(kin["k_s6"], i3, d_eff6_r)
        out["surf6"] = surf6
        out["base6"] = base6
        out["eta6"] = eta6
    return out


def _tube_subgrid_mask(config: Config, grid: CylindricalGrid | CartesianGrid3D) -> np.ndarray:
    if config.layout != "tube" or config.feltMesh:
        return np.zeros(grid.region.shape, dtype=bool)
    wall_m = max(config.thickness / 1000.0, 1.0e-6)
    if hasattr(grid, "dx"):
        cell_scale = min(float(grid.dx), float(grid.dz))
    else:
        cell_scale = float(grid.dr)
    # Apply the thin-shell correction only when the wall is not resolved by multiple cells.
    # Under danckwerts-pid, align to wall_m < cell_scale (matching _merge_thin_wall_cuts)
    # so 2-cell resolved tube walls do not double-count radial diffusion.
    factor = 1.0 if config.thermalBoundaryMode != "legacy" else 1.2
    return (grid.region == POROUS) & (wall_m < factor * cell_scale)


def _effectiveness_factor(k_app: np.ndarray, d_eff: np.ndarray, half_thick: float, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    phi = np.where(mask, half_thick * np.sqrt(np.maximum(k_app, 0.0) / np.maximum(d_eff, 1.0e-10)), 0.0)
    eta = np.where(mask, np.where(phi > 1.0e-8, np.tanh(phi) / np.maximum(phi, 1.0e-12), 1.0), 1.0)
    return phi, np.clip(eta, 0.0, 1.0)


def _mechanism_iteration(mechanism, solve, T, pressure, reference_total, void, porous_fraction, terms, kin, fields, feed):
    c1, c2, c3, c4, c5 = fields
    production, sink = mechanism.linearize(T, pressure, reference_total, fields, void)
    activation = porous_fraction * kin["k_g1_surface"] * _creck_methane_activation_h2_inhibition(T, c4, c1)
    surface1 = terms["surf1"] * kin["k_s1"]
    surface2 = terms["surf2"] * kin["k_s2"]
    surface3 = terms["surf3"] * kin["k_s3"]
    surface5 = terms["surf5"] * kin["k_s5"]
    c1 = solve(0, production[0], sink[0] + surface1 + activation, feed[0], c1)
    c2 = solve(1, production[1] + kin["nu_c2_from_1"] * activation * c1, sink[1] + surface2, 0.0, c2)
    c3 = solve(2, production[2], sink[2] + surface3, 0.0, c3)
    c5 = solve(4, production[4], sink[4] + surface5, 0.0, c5)
    surface_h2 = (
        (kin["nu_h2_from_1"] * activation + kin["nu_h2_surf1"] * surface1) * c1
        + kin["nu_h2_surf_c2"] * surface2 * c2 + 3.0 * surface3 * c3 + surface5 * c5
    )
    c4 = solve(3, production[3] + surface_h2, sink[3], feed[1], c4)
    return c1, c2, c3, c4, c5


def _check_cancel(cancel_event: threading.Event | None) -> None:
    if cancel_event is not None and cancel_event.is_set():
        raise SimulationCancelledError("仿真任务已中止")


def _wall_surface_factors(
    config: Config,
    sv_wall: np.ndarray,
    c1: np.ndarray,
    c2: np.ndarray,
    c3: np.ndarray,
    c4: np.ndarray,
    c5: np.ndarray,
    kin: dict[str, np.ndarray | float],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Non-porous graphite wall deposition factors [1/m] matching active surface inhibition law."""
    h_scale = float(np.clip(config.hydrogenInhibitionScale, 0.1, 10.0))
    if config.gas == "methane" and config.kineticsModel != "legacy":
        lh_model = (
            "m3-lh-pathway"
            if (is_m6_methane_kinetics(config.kineticsModel) or is_m7_pah_kinetics(config.kineticsModel))
            else config.kineticsModel
        )
        theta = m3_lh_site_fraction(lh_model, c2, c4, c5, hydrogen_inhibition_scale=h_scale)
        pw = sv_wall * kin["i_h2o"] * theta
        return pw, pw, pw, pw
    if config.gas == "propane" and (
        is_m6_propane_kinetics(config.kineticsModel) or is_m8_propane_pah_kinetics(config.kineticsModel)
    ):
        theta = m6_propane_lh_site_fraction(c2, c4, c5, hydrogen_inhibition_scale=h_scale)
        pw = sv_wall * kin["i_h2o"] * theta
        return pw, pw, pw, pw
    base_w = sv_wall * kin["i_h2o"]
    if config.gas == "methane":
        i1 = _ratio_inhibition(c4, c1, 2.094 * h_scale)
    else:
        i1 = 1.0 / (1.0 + kin["k_h2_ads"] * c4)
    i2 = _ethylene_factor(config, c2, c4, kin["saturation_scale"])
    i5 = _ratio_inhibition(c4, c5, 3.269 * h_scale)
    i3 = _ratio_inhibition(c4, c3, 0.5887 * h_scale)
    return base_w * i1, base_w * i2, base_w * i5, base_w * i3


def _deposition_rate(
    terms: dict[str, np.ndarray],
    kin: dict[str, np.ndarray | float],
    n_c1: float,
    c1: np.ndarray,
    c2: np.ndarray,
    c3: np.ndarray,
    c5: np.ndarray,
    c6: np.ndarray | None = None,
) -> np.ndarray:
    rate = (
        terms["surf1"] * n_c1 * kin["k_s1"] * c1
        + terms["surf2"] * 2.0 * kin["k_s2"] * c2
        + terms["surf5"] * 2.0 * kin["k_s5"] * c5
        + terms["surf3"] * 6.0 * kin["k_s3"] * c3
    )
    if c6 is not None and "surf6" in terms and "k_s6" in kin:
        rate = rate + terms["surf6"] * 16.0 * kin["k_s6"] * c6
    return rate


def _dual_scale_deposition_split(
    terms: dict[str, np.ndarray],
    kin: dict[str, np.ndarray | float],
    n_c1: float,
    c1: np.ndarray,
    c2: np.ndarray,
    c3: np.ndarray,
    c5: np.ndarray,
    r_c: np.ndarray,
    c6: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Decompose total volumetric deposition rate r_c into exact (r_c_micro, r_c_macro, eta_tow)."""
    r_mic_raw = (
        terms["surf1_micro"] * n_c1 * kin["k_s1"] * c1
        + terms["surf2_micro"] * 2.0 * kin["k_s2"] * c2
        + terms["surf5_micro"] * 2.0 * kin["k_s5"] * c5
        + terms["surf3_micro"] * 6.0 * kin["k_s3"] * c3
    )
    r_mac_raw = (
        terms["surf1_macro"] * n_c1 * kin["k_s1"] * c1
        + terms["surf2_macro"] * 2.0 * kin["k_s2"] * c2
        + terms["surf5_macro"] * 2.0 * kin["k_s5"] * c5
        + terms["surf3_macro"] * 6.0 * kin["k_s3"] * c3
    )
    r_mic_unth = (
        terms["s1_mic_unth"] * n_c1 * kin["k_s1"] * c1
        + terms["s2_mic_unth"] * 2.0 * kin["k_s2"] * c2
        + terms["s5_mic_unth"] * 2.0 * kin["k_s5"] * c5
        + terms["s3_mic_unth"] * 6.0 * kin["k_s3"] * c3
    )
    if c6 is not None and "surf6_micro" in terms and "k_s6" in kin:
        r_mic_raw = r_mic_raw + terms["surf6_micro"] * 16.0 * kin["k_s6"] * c6
        r_mac_raw = r_mac_raw + terms["surf6_macro"] * 16.0 * kin["k_s6"] * c6
        r_mic_unth = r_mic_unth + terms["s6_mic_unth"] * 16.0 * kin["k_s6"] * c6
    r_sum = r_mic_raw + r_mac_raw
    f_mic = np.where(r_sum > 1.0e-30, r_mic_raw / np.maximum(r_sum, 1.0e-30), 0.0)
    r_c_micro = r_c * f_mic
    r_c_macro = r_c - r_c_micro
    eta_tow = np.where(r_mic_unth > 1.0e-30, np.clip(r_mic_raw / np.maximum(r_mic_unth, 1.0e-30), 0.0, 1.0), 1.0)
    return r_c_micro, r_c_macro, eta_tow


def solve_species_2d(
    config: Config,
    grid: CylindricalGrid,
    gas: GasMixtureFields,
    micro: FeltMicrostructure,
    T_K: np.ndarray,
    ur: np.ndarray,
    uy: np.ndarray,
    j_mag: np.ndarray,
    picard_iters: int = 5,
    mechanism: GasMechanism | None = None,
    cancel_event: threading.Event | None = None,
    effective_flow_slm: float | None = None,
    sv_ext: np.ndarray | None = None,
    choke_scales: dict[str, np.ndarray] | None = None,
) -> SpeciesResult:
    _check_cancel(cancel_event)
    if config.speciesConvergenceMode == "adaptive" and mechanism is not None:
        raise ValueError("自适应组分收敛暂不支持自定义 Cantera 机理，请使用固定迭代模式")
    if mechanism is None:
        if config.gas == "methane" and is_m9_methane_kinetics(config.kineticsModel):
            return _solve_m9_methane_species(
                False,
                config,
                grid,
                gas,
                micro,
                T_K,
                (ur, uy),
                j_mag,
                picard_iters=picard_iters,
                cancel_event=cancel_event,
                effective_flow_slm=effective_flow_slm,
                sv_ext=sv_ext,
                choke_scales=choke_scales,
            )
        if config.gas == "propane" and is_m9_propane_2tier_kinetics(config.kineticsModel):
            return _solve_m9_propane_species(
                False,
                config,
                grid,
                gas,
                micro,
                T_K,
                (ur, uy),
                j_mag,
                picard_iters=picard_iters,
                cancel_event=cancel_event,
                effective_flow_slm=effective_flow_slm,
                sv_ext=sv_ext,
                choke_scales=choke_scales,
            )

    ny, nr = grid.ny, grid.nr
    n_tot = ny * nr
    idx = np.arange(n_tot, dtype=np.int32).reshape(ny, nr)

    p_pa = config.pressure * 1000.0
    if np.any(grid.inlet_mask):
        t_in_vals = T_K[grid.inlet_mask]
        if float(np.max(t_in_vals) - np.min(t_in_vals)) == 0.0:
            t_in_k = float(np.mean(t_in_vals))
        else:
            in_areas = inlet_face_areas(config, grid)
            t_in_k = float(np.sum(in_areas) / np.sum(in_areas / np.maximum(t_in_vals, 1.0)))
    else:
        t_in_k = 300.0
    c_tot_in = p_pa / (R_GAS * t_in_k)
    x_prec_in = 0.0 if config.gas == "argon" else config.fraction / 100.0
    x_h2_in = (1.0 - x_prec_in) if config.carrier == "hydrogen" else 0.0

    c1_in = c_tot_in * x_prec_in
    c4_in = c_tot_in * x_h2_in

    # Physical inlet carbon molar flow rate [mol C/s] from SLM (273.15 K / 101.325 kPa)
    flow_slm = float(effective_flow_slm) if effective_flow_slm is not None else resolve_inlet_flow_slm(config, grid, t_in_k)[0]
    n_c1 = 3.0 if config.gas == "propane" else 1.0
    inlet_c_flux = slm_to_carbon_molar_flow(flow_slm, config.gas, config.fraction)
    q_in_total = slm_to_actual_volumetric_flow(flow_slm, p_pa, t_in_k)

    if config.gas == "argon" or config.fraction <= 0.0:
        zeros = np.zeros((ny, nr), dtype=np.float64)
        c4_only = np.full((ny, nr), c4_in, dtype=np.float64)
        return SpeciesResult(
            zeros, zeros, zeros, c4_only, zeros, zeros, zeros, 0.0, 0.0, 0.0,
            convergence=make_no_reaction_record(config.speciesConvergenceMode),
            instantaneous_carbon_imbalance_pct=None,
            inlet_vol_flow_m3_s=q_in_total,
            discrete_inlet_c_flux=0.0,
            effective_flow_slm=flow_slm,
        )

    opaque = (
        (grid.region == SOLID_GRAPHITE)
        | (grid.region == HEATER)
        | (grid.region == SUSCEPTOR)
        | (grid.region == ELECTRODE_TOP)
        | (grid.region == ELECTRODE_BOT)
        | (grid.region == OUTSIDE)
    )
    void = _gas_void_fraction(grid.region, grid.porous_frac, micro.eps, grid.solid_frac)
    kin = _reaction_rates(config, T_K, micro, j_mag, grid.region == POROUS)

    # Keep the species inlet concentration and the incompressible flow boundary
    # at the same inlet temperature. This preserves the imposed molar feed flux;
    # hot-zone thermal expansion remains a documented compressibility limitation.
    q_e = ur * grid.area_r[:, 1:-1]
    q_n = uy * grid.area_y[1:-1, :]
    face_opaque_r = opaque[:, :-1] | opaque[:, 1:]
    face_opaque_y = opaque[:-1, :] | opaque[1:, :]
    q_e[face_opaque_r] = 0.0
    q_n[face_opaque_y] = 0.0
    # Imposed inlet volume flux for the mass-conserving boundary source
    inlet_row = 0 if config.route == "bottom" else ny - 1
    boundary_area = np.zeros((ny, nr), dtype=np.float64)
    boundary_area[inlet_row, :] = grid.area_y[0 if config.route == "bottom" else -1, :]
    inlet_face_areas_2d = boundary_area[grid.inlet_mask]
    q_in_cell = np.zeros((ny, nr), dtype=np.float64)
    q_in_cell[grid.inlet_mask] = q_in_total * inlet_face_areas_2d / max(float(np.sum(inlet_face_areas_2d)), 1.0e-18)
    discrete_inlet_c_flux = float(np.sum(q_in_cell[grid.inlet_mask]) * c1_in * n_c1)
    outlet_row = ny - 1 if config.route == "bottom" else 0
    inlet_r_mask = grid.inlet_mask[inlet_row, :]
    outlet_r_mask = grid.outlet_mask[outlet_row, :]

    # Outlet advection uses the inward-adjacent staggered normal face flux.
    # Velocity magnitude cannot represent an outlet: it mixes tangential flow and
    # loses the sign of backflow. Negative normal flow is not treated as a feed
    # because the exhaust composition is unknown; it simply gives no outflow sink.
    q_out_cells = np.zeros((ny, nr), dtype=np.float64)
    if config.route == "bottom":
        q_out_cells[-1, :] = np.maximum(q_n[-1, :], 0.0)
    else:
        q_out_cells[0, :] = np.maximum(-q_n[0, :], 0.0)

    rows = [idx.ravel(), idx[:, :-1].ravel(), idx[:, 1:].ravel(), idx[:-1, :].ravel(), idx[1:, :].ravel()]
    cols = [idx.ravel(), idx[:, 1:].ravel(), idx[:, :-1].ravel(), idx[1:, :].ravel(), idx[:-1, :].ravel()]

    porous_mask = grid.region == POROUS
    is_m6_propane = config.gas == "propane" and is_m6_propane_kinetics(config.kineticsModel)
    is_m8_propane_pah = config.gas == "propane" and is_m8_propane_pah_kinetics(config.kineticsModel) and mechanism is None
    is_m6_methane = config.gas == "methane" and is_m6_methane_kinetics(config.kineticsModel)
    is_m7_pah = config.gas == "methane" and is_m7_pah_kinetics(config.kineticsModel) and mechanism is None
    has_heavy_pah = is_m7_pah or is_m8_propane_pah
    use_soot = (is_m6_methane and mechanism is None) or has_heavy_pah
    if is_m8_propane_pah:
        sp_keys = (*SPECIES_KEYS, "heavyPah", "methane")
    elif is_m7_pah:
        sp_keys = (*SPECIES_KEYS, "heavyPah")
    else:
        sp_keys = SPECIES_KEYS
    use_wall = config.wallReactionMode == "graphite-wall" and mechanism is None
    use_ext = sv_ext is not None and mechanism is None
    ones_arr_2d = np.ones((ny, nr), dtype=np.float64) if use_ext else None
    sv_wall = (m6_wall_sv_2d(grid) * void) if use_wall else None
    if use_wall and sv_wall is not None and config.gas == "methane":
        act_scale_wall = float(np.clip(getattr(config, "methaneActivationScale", 1.0), 0.0, 10.0))
        k_g1_wall = m6_methane_activation_velocity(T_K, activation_scale=act_scale_wall, kinetics_model=config.kineticsModel) * sv_wall
    else:
        k_g1_wall = None
    if use_wall and sv_wall is not None and is_m8_propane_pah:
        act_scale_wall = float(np.clip(getattr(config, "methaneActivationScale", 1.0), 0.0, 10.0))
        k_ch4_wall = m6_methane_activation_velocity(T_K, activation_scale=act_scale_wall, kinetics_model=config.kineticsModel) * sv_wall
    else:
        k_ch4_wall = None

    diffusion_r, diffusion_y = _directional_diffusion(config, grid, gas, micro)
    d_eff6_r: np.ndarray | None = None
    d_in_tow_6: np.ndarray | None = None
    if is_m8_propane_pah:
        d_mol6, d_eff6_r, d_eff6_a = m7_pyrene_diffusivity(config, micro, T_K)
        dr6 = _species_effective_diff(grid.region, grid.porous_frac, d_mol6, config.diffusivityRadial * d_eff6_r)
        dy6 = _species_effective_diff(grid.region, grid.porous_frac, d_mol6, config.diffusivityAxial * d_eff6_a)
        d_mol_m, d_eff_mr, d_eff_ma = m8_ch4_diffusivity(config, micro, T_K)
        drm = _species_effective_diff(grid.region, grid.porous_frac, d_mol_m, config.diffusivityRadial * d_eff_mr)
        dym = _species_effective_diff(grid.region, grid.porous_frac, d_mol_m, config.diffusivityAxial * d_eff_ma)
        d_soot = np.where(opaque, 1.0e-12, np.where(porous_mask, 1.0e-8, 1.0e-5))
        diffusion_r = [*diffusion_r, dr6, drm, d_soot]
        diffusion_y = [*diffusion_y, dy6, dym, d_soot]
        if micro.microstructure_model == "m7-dual-scale-tow":
            d_in_tow_6 = m7_pyrene_in_tow_diffusivity(micro, d_mol6, T_K)
    elif is_m7_pah:
        d_mol6, d_eff6_r, d_eff6_a = m7_pyrene_diffusivity(config, micro, T_K)
        dr6 = _species_effective_diff(grid.region, grid.porous_frac, d_mol6, config.diffusivityRadial * d_eff6_r)
        dy6 = _species_effective_diff(grid.region, grid.porous_frac, d_mol6, config.diffusivityAxial * d_eff6_a)
        d_soot = np.where(opaque, 1.0e-12, np.where(porous_mask, 1.0e-8, 1.0e-5))
        diffusion_r = [*diffusion_r, dr6, d_soot]
        diffusion_y = [*diffusion_y, dy6, d_soot]
        if micro.microstructure_model == "m7-dual-scale-tow":
            d_in_tow_6 = m7_pyrene_in_tow_diffusivity(micro, d_mol6, T_K)
    elif use_soot:
        d_soot = np.where(opaque, 1.0e-12, np.where(porous_mask, 1.0e-8, 1.0e-5))
        diffusion_r = [*diffusion_r, d_soot]
        diffusion_y = [*diffusion_y, d_soot]

    residuals: list[dict[str, float]] = []

    def solve_scalar_2d(sp_idx: int, source: np.ndarray, sink_coeff: np.ndarray, c_in_val: float) -> np.ndarray:
        if not (np.all(np.isfinite(source)) and np.all(np.isfinite(sink_coeff)) and math.isfinite(c_in_val)):
            return np.full((ny, nr), np.nan, dtype=np.float64)
        r, y = diffusion_r[sp_idx], diffusion_y[sp_idx]
        d_e = _face_diffusion(r[:, :-1], r[:, 1:])
        d_n = _face_diffusion(y[:-1, :], y[1:, :])
        diff_e = np.where(face_opaque_r, 0.0, d_e * grid.area_r[:, 1:-1] / grid.dr)
        diff_n = np.where(face_opaque_y, 0.0, d_n * grid.area_y[1:-1, :] / grid.dy)
        if choke_scales is not None:
            diff_e = diff_e * choke_scales["r"]
            diff_n = diff_n * choke_scales["y"]

        ae = diff_e + np.maximum(-q_e, 0.0)
        aw = diff_e + np.maximum(q_e, 0.0)
        an = diff_n + np.maximum(-q_n, 0.0)
        as_ = diff_n + np.maximum(q_n, 0.0)

        # Conservative divergence adjustment for thermal expansion: div(u) > 0
        # Only interior face fluxes enter the variable-coefficient divergence
        # correction; the inlet flux is a fixed boundary source in the RHS.
        div_q = np.zeros((ny, nr), dtype=np.float64)
        div_q[:, :-1] += q_e
        div_q[:, 1:] -= q_e
        div_q[:-1, :] += q_n
        div_q[1:, :] -= q_n

        ap = np.zeros((ny, nr), dtype=np.float64)
        ap[:, :-1] += ae
        ap[:, 1:] += aw
        ap[:-1, :] += an
        ap[1:, :] += as_
        # Note: in steady continuity div(rho u) = 0, div(c u) = c div(u) + u.grad(c)
        # Subtracting div_q ensures exact flux conservation sum(q_out c_out - q_in c_in) = sum(source - sink*c)
        # Wait: when div_q > 0 (thermal expansion), keeping exact FVM face balance puts (-div_q) on LHS or RHS;
        # actually exact FVM integral of div(u c) is sum(q_out_face * c_upwind) - sum(q_in_face * c_upwind),
        # which already equals ae_row * c_P - sum(a_nb c_nb) + div_q * c_P!
        ap += div_q + np.maximum(sink_coeff, 0.0) * grid.vol
        ap[grid.outlet_mask] += q_out_cells[grid.outlet_mask]
        ap = np.maximum(ap, 1.0e-18)

        rhs = source * grid.vol
        # Danckwerts-style inlet flux: the feed rate is a boundary source,
        # not a fixed concentration reservoir that can amplify feed by back-diffusion.
        rhs[grid.inlet_mask] += q_in_cell[grid.inlet_mask] * c_in_val
        fixed = opaque
        ae_m = np.where(fixed[:, :-1], 0.0, ae)
        aw_m = np.where(fixed[:, 1:], 0.0, aw)
        an_m = np.where(fixed[:-1, :], 0.0, an)
        as_m = np.where(fixed[1:, :], 0.0, as_)
        ap_m = np.where(fixed, 1.0, ap)
        rhs = np.where(opaque, 0.0, rhs)

        mat = sp.coo_matrix(
            (np.concatenate([ap_m.ravel(), -ae_m.ravel(), -aw_m.ravel(), -an_m.ravel(), -as_m.ravel()]),
             (np.concatenate(rows), np.concatenate(cols))),
            shape=(n_tot, n_tot),
        ).tocsc()
        raw_sol = spla.spsolve(mat, rhs.ravel())
        if not np.all(np.isfinite(raw_sol)):
            return raw_sol.reshape(ny, nr)
        sol = np.maximum(raw_sol, 0.0)
        if sp_idx < len(sp_keys):
            res_val = relative_residual(mat @ sol, rhs.ravel())
            if math.isfinite(res_val):
                residuals[-1][sp_keys[sp_idx]] = res_val
        return sol.reshape(ny, nr)

    c1 = np.full((ny, nr), c1_in, dtype=np.float64)
    c2 = np.zeros((ny, nr), dtype=np.float64)
    c3 = np.zeros((ny, nr), dtype=np.float64)
    c4 = np.full((ny, nr), c4_in, dtype=np.float64)
    c5 = np.zeros((ny, nr), dtype=np.float64)
    c1[opaque] = 0.0
    c4[opaque] = 0.0
    c6_lag = np.zeros((ny, nr), dtype=np.float64) if has_heavy_pah else None
    cm_lag = np.zeros((ny, nr), dtype=np.float64) if is_m8_propane_pah else None
    cs_lag = np.zeros((ny, nr), dtype=np.float64) if use_soot else None
    ns_lag = np.zeros((ny, nr), dtype=np.float64) if use_soot else None
    soot_gas_void = np.where(porous_mask | opaque, 0.0, void) if use_soot else None
    i_h2_feed_m6 = (
        m6_gri_h2_inhibition(T_K, config.pressure, x_h2_in / max(x_prec_in, 1.0e-12))
        if (is_m6_methane or has_heavy_pah)
        else None
    )
    h_scale_m6 = float(np.clip(config.hydrogenInhibitionScale, 0.1, 10.0))
    if has_heavy_pah:
        t_clip_m7 = np.clip(T_K, 280.0, 2600.0)
        k_c6_base_t = m7_creck_c6_base_rate(t_clip_m7, config.pressure)
        k_haca_bi_t = m7_creck_haca_rate(t_clip_m7)
        k_dim_t = m7_pyrene_dimerization_rate(t_clip_m7)
        if is_m8_propane_pah:
            cold_gate_m8 = np.where(t_clip_m7 > M8_COLD_CUTOFF_K, 1.0, 0.0)
            k_c6_base_t = k_c6_base_t * cold_gate_m8
            k_haca_bi_t = k_haca_bi_t * cold_gate_m8
            k_dim_t = k_dim_t * cold_gate_m8
        else:
            cold_gate_m8 = None
        c_tot_ideal_m7 = p_pa / (R_GAS * t_clip_m7)
    else:
        t_clip_m7 = k_c6_base_t = k_haca_bi_t = k_dim_t = c_tot_ideal_m7 = cold_gate_m8 = None

    p_porous = np.where(porous_mask, grid.porous_frac * micro.s_v * kin["i_h2o"] * kin["f_ecvi"], 0.0)
    subgrid_mask = _tube_subgrid_mask(config, grid)
    half_thick = max(grid.layer_thickness_m * 0.5, 0.002)
    effectiveness = np.ones_like(grid.region, dtype=np.float64)

    def solve_with_mechanism(index, source, sink, inlet, _previous):
        return solve_scalar_2d(index, source, sink, inlet)

    mode = config.speciesConvergenceMode
    omega = float(config.speciesRelaxation)
    max_iters = int(config.speciesMaxIterations) if mode == "adaptive" else _species_iterations(config, mechanism, picard_iters)
    active_species = active_species_keys(config.gas, has_mechanism=mechanism is not None, kinetics_model=config.kineticsModel)
    tracker = SpeciesConvergenceTracker(
        mode=mode,
        rtol=config.speciesRtol,
        max_iterations=max_iters,
        relaxation=omega,
        active_species=active_species,
        active_mask=~opaque,
        deposition_mask=((porous_mask | (sv_ext > 0.0)) & (~opaque)) if (use_ext and sv_ext is not None) else (porous_mask & (~opaque)),
        cell_volumes=grid.vol,
    )

    c1_lag, c2_lag, c3_lag, c4_lag, c5_lag = c1, c2, c3, c4, c5
    last_finite: tuple[Any, ...] | None = None
    decision: SpeciesConvergenceDecision | None = None

    for _ in range(max_iters):
        _check_cancel(cancel_event)
        residuals.append({})
        # CRECK's detailed homogeneous methane mechanism does not reproduce the
        # strong added-H2 inhibition assumed by the old lumped gas-phase model.
        # Hydrogen instead inhibits only the surface/radical-assisted activation
        # branch through active-site competition.
        i_h2_surface_activation = _creck_methane_activation_h2_inhibition(T_K, c4_lag, c1_lag)
        terms = _surface_terms(
            config, micro, p_porous, subgrid_mask, half_thick,
            c1_lag, c2_lag, c3_lag, c4_lag, c5_lag, kin,
            d_eff6_r=d_eff6_r, d_in_tow_6=d_in_tow_6,
        )
        effectiveness = terms["eta2"]
        c6_s: np.ndarray | None = None
        cm_s: np.ndarray | None = None
        cs_s: np.ndarray | None = None
        ns_s: np.ndarray | None = None
        a_soot_s: np.ndarray | None = None
        r_c_wall_s: np.ndarray | None = None
        r_c_ext_s: np.ndarray | None = None
        r_ext_flux_s: np.ndarray | None = None
        r_soot_c_s: np.ndarray | None = None

        if mechanism is not None:
            c_tot_local = p_pa / (R_GAS * np.maximum(T_K, 250.0))
            c1_s, c2_s, c3_s, c4_s, c5_s = _mechanism_iteration(
                mechanism, solve_with_mechanism, T_K, p_pa, c_tot_local, void, grid.porous_frac,
                terms, kin, (c1_lag, c2_lag, c3_lag, c4_lag, c5_lag), (c1_in, c4_in),
            )
        elif is_m8_propane_pah:
            assert (
                c6_lag is not None
                and cm_lag is not None
                and cs_lag is not None
                and ns_lag is not None
                and soot_gas_void is not None
                and i_h2_feed_m6 is not None
                and t_clip_m7 is not None
                and k_c6_base_t is not None
                and k_haca_bi_t is not None
                and k_dim_t is not None
                and c_tot_ideal_m7 is not None
                and cold_gate_m8 is not None
            )
            theta_w = m3_lh_site_fraction("m3-lh-pathway", c2_lag, c4_lag, c5_lag, hydrogen_inhibition_scale=h_scale_m6)
            p_wall = (sv_wall * kin["i_h2o"] * theta_w) if (use_wall and sv_wall is not None) else 0.0
            p_ext = (sv_ext * kin["i_h2o"] * theta_w) if (use_ext and sv_ext is not None) else 0.0
            p_surf_extra = (p_wall + p_ext) if use_ext else p_wall
            _, k_c5_grw, k_c3_soot, k_coag_lin, a_soot_s, _ = m6_soot_terms(
                T_K, cs_lag, ns_lag, soot_gas_void, theta_w, kin["k_s3"],
            )
            # Acyclic DAG: c1 -> c_ch4 -> c2 -> c5 -> c3 -> c6 -> (c_soot, n_soot) -> c4
            k1_eff = void * kin["k_g1"]
            c1_s = solve_scalar_2d(0, np.zeros((ny, nr)), k1_eff, c1_in)

            f_ch4 = m8_propane_f_ch4(
                kin["f_ch4_pure"], T_K, config.pressure, c1_lag, cm_lag, c2_lag, c5_lag, c3_lag, c6_lag, x_h2_in,
            )
            i_h2_ch4_act = _creck_methane_activation_h2_inhibition(T_K, c4_lag, cm_lag)
            k_ch4_surf_tot = grid.porous_frac * kin["k_ch4_surface"] + (k_ch4_wall if k_ch4_wall is not None else 0.0)
            k_ch4_eff = void * kin["k_ch4"] * i_h2_feed_m6 + k_ch4_surf_tot * i_h2_ch4_act
            cm_s = solve_scalar_2d(7, f_ch4 * k1_eff * c1_s, k_ch4_eff, 0.0)

            k_g2a = kin["k_g2a"]
            k_g2b = m8_propane_k2b_rate(
                kin["k_g2b_pure"], T_K, config.pressure, c1_lag, cm_lag, c2_lag, c5_lag, c3_lag, c6_lag,
            )
            src_2 = (1.5 - 0.5 * f_ch4) * k1_eff * c1_s + 0.5 * k_ch4_eff * cm_s
            sink_2 = void * (k_g2a + k_g2b) + (terms["surf2"] + p_surf_extra) * kin["k_s2"]
            c2_s = solve_scalar_2d(1, src_2, sink_2, 0.0)

            x_h2_loc = np.clip(c4_lag / np.maximum(c_tot_ideal_m7, 1.0e-12), 0.0, 0.95)
            f_h2_c6 = m7_creck_c6_h2_inhibition(t_clip_m7, config.pressure, x_h2_loc)
            k_g4_self = k_c6_base_t * f_h2_c6
            k_bi_eff = k_haca_bi_t * np.minimum(f_h2_c6, 1.0)
            k_g4a = k_g4_self + k_bi_eff * np.maximum(c5_lag, 0.0)
            k_g4b = 5.0 * k_bi_eff * np.maximum(c3_lag, 0.0)
            k_c6_dim = soot_gas_void * k_dim_t * np.maximum(c6_lag, 0.0)
            k_c6_cond = soot_gas_void * theta_w * kin["k_s6"] * a_soot_s

            k_g3 = m6_norinaga_aromatization_rate(t_clip_m7, config.pressure, c5_lag) * cold_gate_m8
            src_5 = void * k_g2a * c2_s
            sink_5 = void * (k_g3 + k_g4b) + (terms["surf5"] + p_surf_extra) * kin["k_s5"] + k_c5_grw
            c5_s = solve_scalar_2d(4, src_5, sink_5, 0.0)

            src_3 = void * (1.0 / 3.0) * (k_g2b * c2_s + k_g3 * c5_s)
            sink_3 = void * k_g4a + (terms["surf3"] + p_surf_extra) * kin["k_s3"] + k_c3_soot
            c3_s = solve_scalar_2d(2, src_3, sink_3, 0.0)

            src_6 = void * ((3.0 / 8.0) * k_g4a * c3_s + (1.0 / 8.0) * k_g4b * c5_s)
            sink_6 = (terms["surf6"] + p_surf_extra) * kin["k_s6"] + k_c6_dim + k_c6_cond
            c6_s = solve_scalar_2d(6, src_6, sink_6, 0.0)

            r_soot_c_s = (
                2.0 * k_c5_grw * c5_s
                + 6.0 * k_c3_soot * c3_s
                + 16.0 * (k_c6_dim + k_c6_cond) * c6_s
            )
            if np.all(np.isfinite(r_soot_c_s)) and np.any(r_soot_c_s > 0.0):
                cs_s = solve_scalar_2d(8, r_soot_c_s, np.zeros((ny, nr)), 0.0)
                ns_s = solve_scalar_2d(8, 0.5 * k_c6_dim * c6_s, k_coag_lin, 0.0)
            else:
                cs_s = np.zeros((ny, nr), dtype=np.float64)
                ns_s = np.zeros((ny, nr), dtype=np.float64)

            src_4 = (
                (1.0 - f_ch4) * k1_eff * c1_s
                + 1.0 * k_ch4_eff * cm_s
                + void * (k_g2a + k_g2b) * c2_s
                + void * ((9.0 / 8.0) * k_g4a * c3_s + (3.0 / 8.0) * k_g4b * c5_s)
                + (terms["surf2"] + p_surf_extra) * 2.0 * kin["k_s2"] * c2_s
                + (terms["surf5"] + p_surf_extra) * 1.0 * kin["k_s5"] * c5_s
                + (terms["surf3"] + p_surf_extra) * 3.0 * kin["k_s3"] * c3_s
                + (terms["surf6"] + p_surf_extra) * 5.0 * kin["k_s6"] * c6_s
                + 1.0 * k_c5_grw * c5_s
                + 3.0 * k_c3_soot * c3_s
                + 5.0 * (k_c6_dim + k_c6_cond) * c6_s
            )
            c4_s = solve_scalar_2d(3, src_4, np.zeros((ny, nr)), c4_in)
            if use_wall and sv_wall is not None:
                r_c_wall_s = p_wall * (
                    2.0 * kin["k_s2"] * c2_s
                    + 2.0 * kin["k_s5"] * c5_s
                    + 6.0 * kin["k_s3"] * c3_s
                    + 16.0 * kin["k_s6"] * c6_s
                )
            if use_ext and sv_ext is not None:
                r_ext_flux_s = (kin["i_h2o"] * theta_w) * (
                    2.0 * kin["k_s2"] * c2_s
                    + 2.0 * kin["k_s5"] * c5_s
                    + 6.0 * kin["k_s3"] * c3_s
                    + 16.0 * kin["k_s6"] * c6_s
                )
                r_c_ext_s = sv_ext * r_ext_flux_s
        elif is_m6_propane:
            if use_wall and sv_wall is not None:
                pw1, pw2, pw5, pw3 = _wall_surface_factors(config, sv_wall, c1_lag, c2_lag, c3_lag, c4_lag, c5_lag, kin)
                s1_tot = terms["surf1"] + pw1
                s2_tot = terms["surf2"] + pw2
                s5_tot = terms["surf5"] + pw5
                s3_tot = terms["surf3"] + pw3
            else:
                s1_tot, s2_tot, s5_tot, s3_tot = terms["surf1"], terms["surf2"], terms["surf5"], terms["surf3"]
            if use_ext and sv_ext is not None:
                assert ones_arr_2d is not None
                u1, u2, u5, u3 = _wall_surface_factors(config, ones_arr_2d, c1_lag, c2_lag, c3_lag, c4_lag, c5_lag, kin)
                s1_tot = s1_tot + sv_ext * u1
                s2_tot = s2_tot + sv_ext * u2
                s5_tot = s5_tot + sv_ext * u5
                s3_tot = s3_tot + sv_ext * u3

            k1_eff = void * kin["k_g1"]
            sink_1 = k1_eff + s1_tot * kin["k_s1"]
            c1_s = solve_scalar_2d(0, np.zeros((ny, nr)), sink_1, c1_in)

            k_g2a = kin["k_g2a"]
            k_g2b = m6_propane_k2b_rate(kin["k_g2b_pure"], T_K, config.pressure, c1_lag, c2_lag, c3_lag, c5_lag)
            src_2 = 1.5 * k1_eff * c1_s
            sink_2 = void * (k_g2a + k_g2b) + s2_tot * kin["k_s2"]
            c2_s = solve_scalar_2d(1, src_2, sink_2, 0.0)

            k_g3 = m6_propane_norinaga_k3_rate(T_K, config.pressure, c5_lag)
            src_5 = void * k_g2a * c2_s
            sink_5 = void * k_g3 + s5_tot * kin["k_s5"]
            c5_s = solve_scalar_2d(4, src_5, sink_5, 0.0)

            src_3 = void * (1.0 / 3.0) * (k_g2b * c2_s + k_g3 * c5_s)
            sink_3 = s3_tot * kin["k_s3"]
            c3_s = solve_scalar_2d(2, src_3, sink_3, 0.0)

            src_4 = (
                1.0 * k1_eff * c1_s
                + void * (k_g2a + k_g2b) * c2_s
                + s1_tot * 4.0 * kin["k_s1"] * c1_s
                + s2_tot * 2.0 * kin["k_s2"] * c2_s
                + s5_tot * 1.0 * kin["k_s5"] * c5_s
                + s3_tot * 3.0 * kin["k_s3"] * c3_s
            )
            c4_s = solve_scalar_2d(3, src_4, np.zeros((ny, nr)), c4_in)
            if use_wall and sv_wall is not None:
                r_c_wall_s = (
                    pw1 * n_c1 * kin["k_s1"] * c1_s
                    + pw2 * 2.0 * kin["k_s2"] * c2_s
                    + pw5 * 2.0 * kin["k_s5"] * c5_s
                    + pw3 * 6.0 * kin["k_s3"] * c3_s
                )
            if use_ext and sv_ext is not None:
                r_ext_flux_s = (
                    u1 * n_c1 * kin["k_s1"] * c1_s
                    + u2 * 2.0 * kin["k_s2"] * c2_s
                    + u5 * 2.0 * kin["k_s5"] * c5_s
                    + u3 * 6.0 * kin["k_s3"] * c3_s
                )
                r_c_ext_s = sv_ext * r_ext_flux_s
        elif is_m6_methane:
            assert cs_lag is not None and ns_lag is not None and soot_gas_void is not None and i_h2_feed_m6 is not None
            theta_w = m3_lh_site_fraction("m3-lh-pathway", c2_lag, c4_lag, c5_lag, hydrogen_inhibition_scale=h_scale_m6)
            p_wall = (sv_wall * kin["i_h2o"] * theta_w) if (use_wall and sv_wall is not None) else 0.0
            p_ext = (sv_ext * kin["i_h2o"] * theta_w) if (use_ext and sv_ext is not None) else 0.0
            p_surf_extra = (p_wall + p_ext) if use_ext else p_wall
            k_c5_nuc, k_c5_grw, k_c3_soot, k_coag_lin, a_soot_s, _ = m6_soot_terms(
                T_K, cs_lag, ns_lag, soot_gas_void, theta_w, kin["k_s3"],
            )
            k1_surf_tot = grid.porous_frac * kin["k_g1_surface"] + (k_g1_wall if k_g1_wall is not None else 0.0)
            k1_eff = void * kin["k_g1"] * i_h2_feed_m6 + k1_surf_tot * i_h2_surface_activation
            c1_s = solve_scalar_2d(0, np.zeros((ny, nr)), k1_eff, c1_in)
            c2_s = solve_scalar_2d(1, 0.5 * k1_eff * c1_s, void * kin["k_g2"] + (terms["surf2"] + p_surf_extra) * kin["k_s2"], 0.0)
            k_g3 = m6_norinaga_aromatization_rate(T_K, config.pressure, c5_lag)
            c5_s = solve_scalar_2d(
                4,
                void * kin["k_g2"] * c2_s,
                void * k_g3 + (terms["surf5"] + p_surf_extra) * kin["k_s5"] + k_c5_nuc + k_c5_grw,
                0.0,
            )
            c3_s = solve_scalar_2d(
                2,
                void * (1.0 / 3.0) * k_g3 * c5_s,
                (terms["surf3"] + p_surf_extra) * kin["k_s3"] + k_c3_soot,
                0.0,
            )
            r_soot_c_s = 2.0 * (k_c5_nuc + k_c5_grw) * c5_s + 6.0 * k_c3_soot * c3_s
            if np.all(np.isfinite(r_soot_c_s)) and np.any(r_soot_c_s > 0.0):
                cs_s = solve_scalar_2d(6, r_soot_c_s, np.zeros((ny, nr)), 0.0)
                ns_s = solve_scalar_2d(6, (2.0 * k_c5_nuc * c5_s) / LLJ_CMIN, k_coag_lin, 0.0)
            else:
                cs_s = np.zeros((ny, nr), dtype=np.float64)
                ns_s = np.zeros((ny, nr), dtype=np.float64)
            src_4 = (
                k1_eff * c1_s
                + void * kin["k_g2"] * c2_s
                + (terms["surf2"] + p_surf_extra) * 2.0 * kin["k_s2"] * c2_s
                + (terms["surf5"] + p_surf_extra) * kin["k_s5"] * c5_s
                + (terms["surf3"] + p_surf_extra) * 3.0 * kin["k_s3"] * c3_s
                + (k_c5_nuc + k_c5_grw) * c5_s
                + 3.0 * k_c3_soot * c3_s
            )
            c4_s = solve_scalar_2d(3, src_4, np.zeros((ny, nr)), c4_in)
            if use_wall and sv_wall is not None:
                r_c_wall_s = p_wall * (2.0 * kin["k_s2"] * c2_s + 2.0 * kin["k_s5"] * c5_s + 6.0 * kin["k_s3"] * c3_s)
            if use_ext and sv_ext is not None:
                r_ext_flux_s = (kin["i_h2o"] * theta_w) * (2.0 * kin["k_s2"] * c2_s + 2.0 * kin["k_s5"] * c5_s + 6.0 * kin["k_s3"] * c3_s)
                r_c_ext_s = sv_ext * r_ext_flux_s
        elif is_m7_pah:
            assert (
                c6_lag is not None
                and cs_lag is not None
                and ns_lag is not None
                and soot_gas_void is not None
                and i_h2_feed_m6 is not None
                and t_clip_m7 is not None
                and k_c6_base_t is not None
                and k_haca_bi_t is not None
                and k_dim_t is not None
                and c_tot_ideal_m7 is not None
            )
            theta_w = m3_lh_site_fraction("m3-lh-pathway", c2_lag, c4_lag, c5_lag, hydrogen_inhibition_scale=h_scale_m6)
            p_wall = (sv_wall * kin["i_h2o"] * theta_w) if (use_wall and sv_wall is not None) else 0.0
            p_ext = (sv_ext * kin["i_h2o"] * theta_w) if (use_ext and sv_ext is not None) else 0.0
            p_surf_extra = (p_wall + p_ext) if use_ext else p_wall
            _, k_c5_grw, k_c3_soot, k_coag_lin, a_soot_s, _ = m6_soot_terms(
                T_K, cs_lag, ns_lag, soot_gas_void, theta_w, kin["k_s3"],
            )
            x_h2_loc = np.clip(c4_lag / np.maximum(c_tot_ideal_m7, 1.0e-12), 0.0, 0.95)
            f_h2_c6 = m7_creck_c6_h2_inhibition(t_clip_m7, config.pressure, x_h2_loc)
            k_g4_self = k_c6_base_t * f_h2_c6
            k_bi_eff = k_haca_bi_t * np.minimum(f_h2_c6, 1.0)
            k_g4a = k_g4_self + k_bi_eff * np.maximum(c5_lag, 0.0)
            k_g4b = 5.0 * k_bi_eff * np.maximum(c3_lag, 0.0)
            k_c6_dim = soot_gas_void * k_dim_t * np.maximum(c6_lag, 0.0)
            k_c6_cond = soot_gas_void * theta_w * kin["k_s6"] * a_soot_s

            k1_surf_tot = grid.porous_frac * kin["k_g1_surface"] + (k_g1_wall if k_g1_wall is not None else 0.0)
            k1_eff = void * kin["k_g1"] * i_h2_feed_m6 + k1_surf_tot * i_h2_surface_activation
            c1_s = solve_scalar_2d(0, np.zeros((ny, nr)), k1_eff, c1_in)
            c2_s = solve_scalar_2d(1, 0.5 * k1_eff * c1_s, void * kin["k_g2"] + (terms["surf2"] + p_surf_extra) * kin["k_s2"], 0.0)
            k_g3 = m6_norinaga_aromatization_rate(T_K, config.pressure, c5_lag)
            c5_s = solve_scalar_2d(
                4,
                void * kin["k_g2"] * c2_s,
                void * (k_g3 + k_g4b) + (terms["surf5"] + p_surf_extra) * kin["k_s5"] + k_c5_grw,
                0.0,
            )
            c3_s = solve_scalar_2d(
                2,
                void * (1.0 / 3.0) * k_g3 * c5_s,
                void * k_g4a + (terms["surf3"] + p_surf_extra) * kin["k_s3"] + k_c3_soot,
                0.0,
            )
            src_6 = void * ((3.0 / 8.0) * k_g4a * c3_s + (1.0 / 8.0) * k_g4b * c5_s)
            sink_6 = (terms["surf6"] + p_surf_extra) * kin["k_s6"] + k_c6_dim + k_c6_cond
            c6_s = solve_scalar_2d(6, src_6, sink_6, 0.0)

            r_soot_c_s = (
                2.0 * k_c5_grw * c5_s
                + 6.0 * k_c3_soot * c3_s
                + 16.0 * (k_c6_dim + k_c6_cond) * c6_s
            )
            if np.all(np.isfinite(r_soot_c_s)) and np.any(r_soot_c_s > 0.0):
                cs_s = solve_scalar_2d(7, r_soot_c_s, np.zeros((ny, nr)), 0.0)
                ns_s = solve_scalar_2d(7, 0.5 * k_c6_dim * c6_s, k_coag_lin, 0.0)
            else:
                cs_s = np.zeros((ny, nr), dtype=np.float64)
                ns_s = np.zeros((ny, nr), dtype=np.float64)

            src_4 = (
                k1_eff * c1_s
                + void * kin["k_g2"] * c2_s
                + void * ((9.0 / 8.0) * k_g4a * c3_s + (3.0 / 8.0) * k_g4b * c5_s)
                + (terms["surf2"] + p_surf_extra) * 2.0 * kin["k_s2"] * c2_s
                + (terms["surf5"] + p_surf_extra) * 1.0 * kin["k_s5"] * c5_s
                + (terms["surf3"] + p_surf_extra) * 3.0 * kin["k_s3"] * c3_s
                + (terms["surf6"] + p_surf_extra) * 5.0 * kin["k_s6"] * c6_s
                + k_c5_grw * c5_s
                + 3.0 * k_c3_soot * c3_s
                + 5.0 * (k_c6_dim + k_c6_cond) * c6_s
            )
            c4_s = solve_scalar_2d(3, src_4, np.zeros((ny, nr)), c4_in)
            if use_wall and sv_wall is not None:
                r_c_wall_s = p_wall * (
                    2.0 * kin["k_s2"] * c2_s
                    + 2.0 * kin["k_s5"] * c5_s
                    + 6.0 * kin["k_s3"] * c3_s
                    + 16.0 * kin["k_s6"] * c6_s
                )
            if use_ext and sv_ext is not None:
                r_ext_flux_s = (kin["i_h2o"] * theta_w) * (
                    2.0 * kin["k_s2"] * c2_s
                    + 2.0 * kin["k_s5"] * c5_s
                    + 6.0 * kin["k_s3"] * c3_s
                    + 16.0 * kin["k_s6"] * c6_s
                )
                r_c_ext_s = sv_ext * r_ext_flux_s
        elif not use_wall and not use_ext:
            if config.gas == "propane":
                # The CRECK active-site correction is methane-specific. Propane keeps
                # the former effective gas-phase reversible-inhibition closure.
                k1_eff = (void * kin["k_g1"] + grid.porous_frac * kin["k_g1_surface"]) / (1.0 + 2.2 * c4_lag)
            else:
                feed_ratio = x_h2_in / max(x_prec_in, 1.0e-12)
                i_h2_feed_homogeneous = _gri_methane_feed_h2_inhibition(T_K, config.pressure, feed_ratio)
                k1_eff = void * kin["k_g1"] * i_h2_feed_homogeneous + grid.porous_frac * kin["k_g1_surface"] * i_h2_surface_activation
            sink_1 = k1_eff + terms["surf1"] * kin["k_s1"]
            c1_s = solve_scalar_2d(0, np.zeros((ny, nr)), sink_1, c1_in)

            src_2 = kin["nu_c2_from_1"] * k1_eff * c1_s
            sink_2 = void * kin["k_g2"] + terms["surf2"] * kin["k_s2"]
            c2_s = solve_scalar_2d(1, src_2, sink_2, 0.0)

            if config.gas == "methane":
                k_g3 = _norinaga_c2h2_aromatic_rate(T_K, config.pressure, c5_lag)
                src_5 = void * kin["y_c2h2"] * kin["k_g2"] * c2_s
                sink_5 = void * k_g3 + terms["surf5"] * kin["k_s5"]
                c5_s = solve_scalar_2d(4, src_5, sink_5, 0.0)
                src_3 = void * (1.0 / 3.0) * k_g3 * c5_s
            else:
                # Propane retains the previous lumped light-intermediate pathway until
                # a propane-specific detailed mechanism is integrated.
                c5_s = c5_lag
                src_3 = void * (1.0 / 3.0) * kin["k_g2"] * c2_s
            sink_3 = terms["surf3"] * kin["k_s3"]
            c3_s = solve_scalar_2d(2, src_3, sink_3, 0.0)

            src_4 = (
                kin["nu_h2_from_1"] * k1_eff * c1_s
                + void * (kin["y_c2h2"] * kin["k_g2"] * c2_s if config.gas == "methane" else 0.0)
                + terms["surf1"] * kin["nu_h2_surf1"] * kin["k_s1"] * c1_s
                + terms["surf2"] * kin["nu_h2_surf_c2"] * kin["k_s2"] * c2_s
                + terms["surf5"] * kin["k_s5"] * c5_s
                + terms["surf3"] * 3.0 * kin["k_s3"] * c3_s
            )
            c4_s = solve_scalar_2d(3, src_4, np.zeros((ny, nr)), c4_in)
        else:
            if use_wall and sv_wall is not None:
                pw1, pw2, pw5, pw3 = _wall_surface_factors(config, sv_wall, c1_lag, c2_lag, c3_lag, c4_lag, c5_lag, kin)
                s1_tot = terms["surf1"] + pw1
                s2_tot = terms["surf2"] + pw2
                s5_tot = terms["surf5"] + pw5
                s3_tot = terms["surf3"] + pw3
            else:
                s1_tot, s2_tot, s5_tot, s3_tot = terms["surf1"], terms["surf2"], terms["surf5"], terms["surf3"]
            if use_ext and sv_ext is not None:
                assert ones_arr_2d is not None
                u1, u2, u5, u3 = _wall_surface_factors(config, ones_arr_2d, c1_lag, c2_lag, c3_lag, c4_lag, c5_lag, kin)
                s1_tot = s1_tot + sv_ext * u1
                s2_tot = s2_tot + sv_ext * u2
                s5_tot = s5_tot + sv_ext * u5
                s3_tot = s3_tot + sv_ext * u3
            if config.gas == "propane":
                k1_eff = (void * kin["k_g1"] + grid.porous_frac * kin["k_g1_surface"]) / (1.0 + 2.2 * c4_lag)
            else:
                feed_ratio = x_h2_in / max(x_prec_in, 1.0e-12)
                i_h2_feed_homogeneous = _gri_methane_feed_h2_inhibition(T_K, config.pressure, feed_ratio)
                k1_surf_tot = grid.porous_frac * kin["k_g1_surface"] + (k_g1_wall if k_g1_wall is not None else 0.0)
                k1_eff = void * kin["k_g1"] * i_h2_feed_homogeneous + k1_surf_tot * i_h2_surface_activation
            sink_1 = k1_eff + s1_tot * kin["k_s1"]
            c1_s = solve_scalar_2d(0, np.zeros((ny, nr)), sink_1, c1_in)

            src_2 = kin["nu_c2_from_1"] * k1_eff * c1_s
            sink_2 = void * kin["k_g2"] + s2_tot * kin["k_s2"]
            c2_s = solve_scalar_2d(1, src_2, sink_2, 0.0)

            if config.gas == "methane":
                k_g3 = _norinaga_c2h2_aromatic_rate(T_K, config.pressure, c5_lag)
                src_5 = void * kin["y_c2h2"] * kin["k_g2"] * c2_s
                sink_5 = void * k_g3 + s5_tot * kin["k_s5"]
                c5_s = solve_scalar_2d(4, src_5, sink_5, 0.0)
                src_3 = void * (1.0 / 3.0) * k_g3 * c5_s
            else:
                c5_s = c5_lag
                src_3 = void * (1.0 / 3.0) * kin["k_g2"] * c2_s
            sink_3 = s3_tot * kin["k_s3"]
            c3_s = solve_scalar_2d(2, src_3, sink_3, 0.0)

            src_4 = (
                kin["nu_h2_from_1"] * k1_eff * c1_s
                + void * (kin["y_c2h2"] * kin["k_g2"] * c2_s if config.gas == "methane" else 0.0)
                + s1_tot * kin["nu_h2_surf1"] * kin["k_s1"] * c1_s
                + s2_tot * kin["nu_h2_surf_c2"] * kin["k_s2"] * c2_s
                + s5_tot * kin["k_s5"] * c5_s
                + s3_tot * 3.0 * kin["k_s3"] * c3_s
            )
            c4_s = solve_scalar_2d(3, src_4, np.zeros((ny, nr)), c4_in)
            if use_wall and sv_wall is not None:
                r_c_wall_s = (
                    pw1 * n_c1 * kin["k_s1"] * c1_s
                    + pw2 * 2.0 * kin["k_s2"] * c2_s
                    + pw5 * 2.0 * kin["k_s5"] * c5_s
                    + pw3 * 6.0 * kin["k_s3"] * c3_s
                )
            if use_ext and sv_ext is not None:
                r_ext_flux_s = (
                    u1 * n_c1 * kin["k_s1"] * c1_s
                    + u2 * 2.0 * kin["k_s2"] * c2_s
                    + u5 * 2.0 * kin["k_s5"] * c5_s
                    + u3 * 6.0 * kin["k_s3"] * c3_s
                )
                r_c_ext_s = sv_ext * r_ext_flux_s

        # Keep the exact surface linearization used in the species balance.
        r_c_s = _deposition_rate(terms, kin, n_c1, c1_s, c2_s, c3_s, c5_s, c6=c6_s)
        if has_heavy_pah and (c6_s is None or not np.all(np.isfinite(c6_s))):
            r_c_s = np.full_like(r_c_s, np.nan)
        if is_m8_propane_pah and (cm_s is None or not np.all(np.isfinite(cm_s))):
            r_c_s = np.full_like(r_c_s, np.nan)
        if use_soot and (
            cs_s is None or ns_s is None or not (np.all(np.isfinite(cs_s)) and np.all(np.isfinite(ns_s)))
        ):
            r_c_s = np.full_like(r_c_s, np.nan)
        r_c_unrelaxed = None
        if (
            omega < 1.0
            and all(np.all(np.isfinite(arr)) for arr in (c1_s, c2_s, c3_s, c4_s, c5_s))
            and (not has_heavy_pah or (c6_s is not None and np.all(np.isfinite(c6_s))))
            and (not is_m8_propane_pah or (cm_s is not None and np.all(np.isfinite(cm_s))))
        ):
            terms_eval = _surface_terms(
                config, micro, p_porous, subgrid_mask, half_thick,
                c1_s, c2_s, c3_s, c4_s, c5_s, kin,
                d_eff6_r=d_eff6_r, d_in_tow_6=d_in_tow_6,
            )
            r_c_unrelaxed = _deposition_rate(terms_eval, kin, n_c1, c1_s, c2_s, c3_s, c5_s, c6=c6_s)
            if use_ext and sv_ext is not None:
                if is_m8_propane_pah or is_m6_methane or is_m7_pah:
                    theta_e = m3_lh_site_fraction("m3-lh-pathway", c2_s, c4_s, c5_s, hydrogen_inhibition_scale=h_scale_m6)
                    r_ext_e = sv_ext * kin["i_h2o"] * theta_e * (
                        2.0 * kin["k_s2"] * c2_s
                        + 2.0 * kin["k_s5"] * c5_s
                        + 6.0 * kin["k_s3"] * c3_s
                        + (16.0 * kin["k_s6"] * c6_s if (has_heavy_pah and c6_s is not None and "k_s6" in kin) else 0.0)
                    )
                else:
                    pe1_e, pe2_e, pe5_e, pe3_e = _wall_surface_factors(config, sv_ext, c1_s, c2_s, c3_s, c4_s, c5_s, kin)
                    r_ext_e = (
                        pe1_e * n_c1 * kin["k_s1"] * c1_s
                        + pe2_e * 2.0 * kin["k_s2"] * c2_s
                        + pe5_e * 2.0 * kin["k_s5"] * c5_s
                        + pe3_e * 6.0 * kin["k_s3"] * c3_s
                    )
                r_c_unrelaxed = r_c_unrelaxed + r_ext_e

        lagged_map = {"precursor": c1_lag, "ethylene": c2_lag, "pah": c3_lag, "hydrogen": c4_lag, "acetylene": c5_lag}
        solved_map = {"precursor": c1_s, "ethylene": c2_s, "pah": c3_s, "hydrogen": c4_s, "acetylene": c5_s}
        if has_heavy_pah and c6_lag is not None and c6_s is not None:
            lagged_map["heavyPah"] = c6_lag
            solved_map["heavyPah"] = c6_s
        if is_m8_propane_pah and cm_lag is not None and cm_s is not None:
            lagged_map["methane"] = cm_lag
            solved_map["methane"] = cm_s
        decision = tracker.observe(
            lagged_species=lagged_map,
            solved_species=solved_map,
            deposition_rate=(r_c_s + r_c_ext_s) if (use_ext and r_c_ext_s is not None) else r_c_s,
            linear_residuals=residuals[-1],
            unrelaxed_deposition_rate=r_c_unrelaxed,
        )
        if decision.stop_reason == "non_finite":
            if residuals and not residuals[-1]:
                residuals.pop()
            break
        last_finite = (c1_s, cm_s, c2_s, c3_s, c4_s, c5_s, c6_s, r_c_s, terms, cs_s, ns_s, a_soot_s, r_c_wall_s, r_c_ext_s, r_ext_flux_s, r_soot_c_s)
        if decision.should_stop:
            break
        if omega == 1.0:
            c1_lag, c2_lag, c3_lag, c4_lag, c5_lag = c1_s, c2_s, c3_s, c4_s, c5_s
            if has_heavy_pah and c6_s is not None:
                c6_lag = c6_s
            if is_m8_propane_pah and cm_s is not None:
                cm_lag = cm_s
            if use_soot and cs_s is not None and ns_s is not None:
                cs_lag, ns_lag = cs_s, ns_s
        else:
            one_minus_omega = 1.0 - omega
            c1_lag = omega * c1_s + one_minus_omega * c1_lag
            c2_lag = omega * c2_s + one_minus_omega * c2_lag
            c3_lag = omega * c3_s + one_minus_omega * c3_lag
            c4_lag = omega * c4_s + one_minus_omega * c4_lag
            c5_lag = omega * c5_s + one_minus_omega * c5_lag
            if has_heavy_pah and c6_s is not None and c6_lag is not None:
                c6_lag = omega * c6_s + one_minus_omega * c6_lag
            if is_m8_propane_pah and cm_s is not None and cm_lag is not None:
                cm_lag = omega * cm_s + one_minus_omega * cm_lag
            if use_soot and cs_s is not None and ns_s is not None and cs_lag is not None and ns_lag is not None:
                cs_lag = omega * cs_s + one_minus_omega * cs_lag
                ns_lag = omega * ns_s + one_minus_omega * ns_lag

    # Keep the exact surface linearization used in the final species balance.
    # Recomputing inhibition here would make deposition inconsistent with the carbon
    # removed from the gas phase when the nonlinear H2/precursor ratio is still evolving.
    non_finite_exit = decision is not None and decision.stop_reason == "non_finite"
    if last_finite is not None:
        c1, c_ch4, c2, c3, c4, c5, c6, r_c, terms, c_soot, n_soot, a_soot, r_c_wall, r_c_ext, r_ext_flux, r_soot_c = last_finite
    else:
        zeros = np.zeros((ny, nr), dtype=np.float64)
        c1, c2, c3, c4, c5, r_c = zeros, zeros, zeros, np.where(opaque, 0.0, c4_in), zeros, zeros
        c6 = zeros if has_heavy_pah else None
        c_ch4 = zeros if is_m8_propane_pah else None
        terms = _surface_terms(
            config, micro, p_porous, subgrid_mask, half_thick, c1, c2, c3, c4, c5, kin,
            d_eff6_r=d_eff6_r, d_in_tow_6=d_in_tow_6,
        )
        c_soot = zeros if use_soot else None
        n_soot = zeros if use_soot else None
        a_soot = zeros if use_soot else None
        r_c_wall = zeros if use_wall else None
        r_c_ext = zeros if use_ext else None
        r_ext_flux = zeros if use_ext else None
        r_soot_c = zeros if use_soot else None
    effectiveness = terms["eta2"]
    if micro.microstructure_model == "m7-dual-scale-tow" and "surf2_micro" in terms:
        r_c_micro, r_c_macro, eta_tow = _dual_scale_deposition_split(
            terms, kin, n_c1, c1, c2, c3, c5, r_c, c6=c6,
        )
    else:
        r_c_micro, r_c_macro, eta_tow = None, None, None

    # Thiele modulus & Weisz-Prater inside porous region
    r_c_intrinsic = (
        terms["base1"] * n_c1 * kin["k_s1"] * c1
        + terms["base2"] * 2.0 * kin["k_s2"] * c2
        + terms["base5"] * 2.0 * kin["k_s5"] * c5
        + terms["base3"] * 6.0 * kin["k_s3"] * c3
    )
    if has_heavy_pah and c6 is not None and "base6" in terms and "k_s6" in kin:
        r_c_intrinsic = r_c_intrinsic + terms["base6"] * 16.0 * kin["k_s6"] * c6
    if is_m8_propane_pah and c6 is not None and c_ch4 is not None:
        c_ref_wp = np.maximum(n_c1 * c1 + c_ch4 + 2.0 * (c2 + c5) + 6.0 * c3 + 16.0 * c6, 1.0e-9)
    elif is_m6_propane:
        c_ref_wp = np.maximum(n_c1 * c1 + 2.0 * (c2 + c5) + 6.0 * c3, 1.0e-9)
    elif is_m7_pah and c6 is not None:
        c_ref_wp = np.maximum(c1 + 2.0 * (c2 + c5) + 6.0 * c3 + 16.0 * c6, 1.0e-9)
    else:
        c_ref_wp = np.maximum(c1 + 2.0 * (c2 + c5) + 6.0 * c3, 1.0e-9)
    k_app = np.where(porous_mask, r_c / c_ref_wp, 0.0)
    k_app_intrinsic = np.where(porous_mask, r_c_intrinsic / c_ref_wp, 0.0)
    thiele = np.where(porous_mask, half_thick * np.sqrt(k_app / np.maximum(micro.d_eff[1], 1.0e-10)), 0.0)
    thiele_allocation = np.where(porous_mask, half_thick * np.sqrt(k_app_intrinsic / np.maximum(micro.d_eff[1], 1.0e-10)), 0.0)
    weisz_prater = np.where(
        porous_mask,
        (half_thick ** 2) * r_c / np.maximum(micro.d_eff[1] * c_ref_wp, 1.0e-12),
        0.0,
    )

    total_c_rate = float(np.sum(r_c * grid.vol))
    overcoat_c_rate = float(np.sum(r_c_ext * grid.vol)) if (use_ext and r_c_ext is not None and not non_finite_exit) else 0.0
    overcoat_deposition_pct = (100.0 * overcoat_c_rate / inlet_c_flux) if (use_ext and inlet_c_flux > 0.0) else 0.0
    wall_c_rate = float(np.sum(r_c_wall * grid.vol)) if (use_wall and r_c_wall is not None and not non_finite_exit) else 0.0
    wall_deposition_pct = (100.0 * wall_c_rate / inlet_c_flux) if (use_wall and inlet_c_flux > 0.0) else 0.0
    if use_soot and not non_finite_exit and c_soot is not None and r_soot_c is not None:
        soot_c_rate = float(np.sum(r_soot_c * grid.vol))
        soot_c_flux = float(np.sum((q_out_cells * c_soot)[grid.outlet_mask]))
        outlet_prec_c_flux = n_c1 * float(np.sum((q_out_cells * c1)[grid.outlet_mask]))
        converted_c_flux = max(inlet_c_flux - outlet_prec_c_flux, 0.0)
        converted_c = max(converted_c_flux, 1.0e-18)
        soot_carbon_loss_pct = (100.0 * soot_c_flux / inlet_c_flux) if inlet_c_flux > 0.0 else 0.0
        soot_yield_pct = (100.0 * soot_c_flux / converted_c) if converted_c_flux > 1.0e-12 else 0.0
        peak_soot_area_m_inv = float(np.max(a_soot)) if (a_soot is not None and a_soot.size) else 0.0
    else:
        soot_c_rate = 0.0
        soot_c_flux = 0.0
        converted_c_flux = 0.0
        soot_carbon_loss_pct = 0.0
        soot_yield_pct = 0.0
        peak_soot_area_m_inv = 0.0

    if non_finite_exit:
        byproduct_rate, byproduct_flux = 0.0, 0.0
    else:
        byproduct_rate, byproduct_flux = _byproduct_carbon(
            config, mechanism, kin, void, c2, solve_with_mechanism, grid.vol, np.where(grid.outlet_mask, q_out_cells, 0.0),
        )
        if not (math.isfinite(byproduct_rate) and math.isfinite(byproduct_flux)):
            byproduct_rate, byproduct_flux = 0.0, 0.0
            non_finite_exit = True
            tracker.stop_reason = "non_finite"
            tracker.converged = False
    ch4_c_flux = 0.0
    outlet_ch4_mol_pct = 0.0
    if is_m8_propane_pah and not non_finite_exit and c6 is not None and c_ch4 is not None:
        ch4_c_flux = float(np.sum((q_out_cells * c_ch4)[grid.outlet_mask]))
        pah_flux_mol_s = float(np.sum((q_out_cells * c6)[grid.outlet_mask]))
        pah_c_flux = 16.0 * pah_flux_mol_s
        h_in_2d = float(np.sum(q_in_cell[grid.inlet_mask]) * (8.0 * c1_in + 2.0 * c4_in))
        h_out_2d = float(
            np.sum(
                (q_out_cells * (8.0 * c1 + 4.0 * c_ch4 + 4.0 * c2 + 2.0 * c5 + 6.0 * c3 + 10.0 * c6 + 2.0 * c4))[grid.outlet_mask]
            )
        )
        h_imbalance_pct = finite_or_none(100.0 * abs(h_in_2d - h_out_2d) / max(h_in_2d, 1.0e-18)) if h_in_2d > 0.0 else None
        if np.any(grid.outlet_mask):
            q_o = q_out_cells[grid.outlet_mask]
            w_o = q_o if float(np.sum(q_o)) > 1.0e-18 else np.ones_like(q_o)
            x_inert_in = max(0.0, 1.0 - x_prec_in - x_h2_in)
            c_inert_o = x_inert_in * (p_pa / (R_GAS * np.maximum(T_K[grid.outlet_mask], 250.0))) if x_inert_in > 1.0e-9 else 0.0
            c_tot_o = (c1 + c_ch4 + c2 + c3 + c4 + c5 + c6)[grid.outlet_mask] + c_inert_o
            denom_o = max(float(np.sum(w_o * c_tot_o)), 1.0e-18)
            outlet_pah_ppm = float(np.sum(w_o * c6[grid.outlet_mask]) / denom_o) * 1.0e6
            outlet_ch4_mol_pct = float(np.sum(w_o * c_ch4[grid.outlet_mask]) / denom_o) * 100.0
        else:
            outlet_pah_ppm = 0.0
            outlet_ch4_mol_pct = 0.0
        peak_pah_mol_m3 = float(np.max(c6)) if c6.size else 0.0
    elif is_m7_pah and not non_finite_exit and c6 is not None:
        pah_flux_mol_s = float(np.sum((q_out_cells * c6)[grid.outlet_mask]))
        pah_c_flux = 16.0 * pah_flux_mol_s
        h_in_2d = float(np.sum(q_in_cell[grid.inlet_mask]) * (4.0 * c1_in + 2.0 * c4_in))
        h_out_2d = float(
            np.sum((q_out_cells * (4.0 * c1 + 4.0 * c2 + 2.0 * c5 + 6.0 * c3 + 10.0 * c6 + 2.0 * c4))[grid.outlet_mask])
        )
        h_imbalance_pct = finite_or_none(100.0 * abs(h_in_2d - h_out_2d) / max(h_in_2d, 1.0e-18)) if h_in_2d > 0.0 else None
        if np.any(grid.outlet_mask):
            q_o = q_out_cells[grid.outlet_mask]
            w_o = q_o if float(np.sum(q_o)) > 1.0e-18 else np.ones_like(q_o)
            x_inert_in = max(0.0, 1.0 - x_prec_in - x_h2_in)
            c_inert_o = x_inert_in * (p_pa / (R_GAS * np.maximum(T_K[grid.outlet_mask], 250.0))) if x_inert_in > 1.0e-9 else 0.0
            c_tot_o = (c1 + c2 + c3 + c4 + c5 + c6)[grid.outlet_mask] + c_inert_o
            outlet_pah_ppm = float(np.sum(w_o * c6[grid.outlet_mask]) / max(float(np.sum(w_o * c_tot_o)), 1.0e-18)) * 1.0e6
        else:
            outlet_pah_ppm = 0.0
        peak_pah_mol_m3 = float(np.max(c6)) if c6.size else 0.0
    else:
        pah_flux_mol_s = 0.0
        pah_c_flux = 0.0
        outlet_pah_ppm = 0.0
        peak_pah_mol_m3 = 0.0
        h_imbalance_pct = None

    outlet_c_flux = byproduct_flux + pah_c_flux + float(np.sum((q_out_cells * (n_c1 * c1 + 2.0 * c2 + 6.0 * c3 + 2.0 * c5))[grid.outlet_mask]))
    if is_m8_propane_pah:
        outlet_c_flux = outlet_c_flux + ch4_c_flux
    efficiency = (total_c_rate / max(inlet_c_flux, 1.0e-15)) if inlet_c_flux > 0 else 0.0
    inst_imbalance_pct = (
        None if non_finite_exit or inlet_c_flux <= 0.0
        else finite_or_none(
            100.0 * abs(
                (inlet_c_flux - outlet_c_flux - total_c_rate - overcoat_c_rate - wall_c_rate - soot_c_flux)
                if use_ext
                else (inlet_c_flux - outlet_c_flux - total_c_rate - wall_c_rate - soot_c_flux)
            ) / inlet_c_flux
        )
    )
    convergence = tracker.to_step_dict(instantaneous_carbon_imbalance_pct=inst_imbalance_pct)

    return SpeciesResult(
        c1=c1,
        c2=c2,
        c3=c3,
        c4=c4,
        r_c=r_c,
        thiele=thiele,
        weisz_prater=weisz_prater,
        inlet_c_flux=inlet_c_flux,
        total_c_rate=total_c_rate,
        carbon_efficiency=efficiency,
        effectiveness=effectiveness,
        c5=c5,
        thiele_allocation=thiele_allocation,
        byproduct_c_rate=byproduct_rate, byproduct_c_flux=byproduct_flux,
        outlet_c_flux=outlet_c_flux,
        residuals=residuals,
        convergence=convergence,
        instantaneous_carbon_imbalance_pct=inst_imbalance_pct,
        inlet_vol_flow_m3_s=q_in_total,
        discrete_inlet_c_flux=discrete_inlet_c_flux,
        effective_flow_slm=flow_slm,
        c_soot=c_soot,
        n_soot=n_soot,
        r_c_wall=r_c_wall,
        wall_c_rate=wall_c_rate,
        soot_c_rate=soot_c_rate,
        soot_c_flux=soot_c_flux,
        converted_c_flux=converted_c_flux,
        soot_carbon_loss_pct=soot_carbon_loss_pct,
        soot_yield_pct=soot_yield_pct,
        wall_deposition_pct=wall_deposition_pct,
        peak_soot_area_m_inv=peak_soot_area_m_inv,
        r_c_micro=r_c_micro,
        r_c_macro=r_c_macro,
        eta_tow=eta_tow,
        c6=c6,
        pah_c_flux=pah_c_flux,
        pah_flux_mol_s=pah_flux_mol_s,
        outlet_pah_ppm=outlet_pah_ppm,
        peak_pah_mol_m3=peak_pah_mol_m3,
        h_imbalance_pct=h_imbalance_pct,
        c_ch4=c_ch4,
        ch4_c_flux=ch4_c_flux,
        outlet_ch4_mol_pct=outlet_ch4_mol_pct,
        r_wall_flux_m2=r_ext_flux if use_ext else None,
        r_c_overcoat=r_c_ext,
        overcoat_c_rate=overcoat_c_rate,
        overcoat_deposition_pct=overcoat_deposition_pct,
    )


def solve_species_3d(
    config: Config,
    grid: CartesianGrid3D,
    gas: GasMixtureFields,
    micro: FeltMicrostructure,
    T_K: np.ndarray,
    ux: np.ndarray,
    uy: np.ndarray,
    uz: np.ndarray,
    j_mag: np.ndarray,
    picard_iters: int = 4,
    mechanism: GasMechanism | None = None,
    cancel_event: threading.Event | None = None,
    effective_flow_slm: float | None = None,
    sv_ext: np.ndarray | None = None,
    choke_scales: dict[str, np.ndarray] | None = None,
) -> SpeciesResult:
    _check_cancel(cancel_event)
    if config.speciesConvergenceMode == "adaptive" and mechanism is not None:
        raise ValueError("自适应组分收敛暂不支持自定义 Cantera 机理，请使用固定迭代模式")
    if mechanism is None:
        if config.gas == "methane" and is_m9_methane_kinetics(config.kineticsModel):
            return _solve_m9_methane_species(
                True,
                config,
                grid,
                gas,
                micro,
                T_K,
                (ux, uy, uz),
                j_mag,
                picard_iters=picard_iters,
                cancel_event=cancel_event,
                effective_flow_slm=effective_flow_slm,
                sv_ext=sv_ext,
                choke_scales=choke_scales,
            )
        if config.gas == "propane" and is_m9_propane_2tier_kinetics(config.kineticsModel):
            return _solve_m9_propane_species(
                True,
                config,
                grid,
                gas,
                micro,
                T_K,
                (ux, uy, uz),
                j_mag,
                picard_iters=picard_iters,
                cancel_event=cancel_event,
                effective_flow_slm=effective_flow_slm,
                sv_ext=sv_ext,
                choke_scales=choke_scales,
            )

    nz, ny, nx = grid.nz, grid.ny, grid.nx
    n_tot = nz * ny * nx
    idx = np.arange(n_tot, dtype=np.int32).reshape(nz, ny, nx)

    p_pa = config.pressure * 1000.0
    if np.any(grid.inlet_mask):
        t_in_vals = T_K[grid.inlet_mask]
        if float(np.max(t_in_vals) - np.min(t_in_vals)) == 0.0:
            t_in_k = float(np.mean(t_in_vals))
        else:
            t_in_k = float(t_in_vals.size / np.sum(1.0 / np.maximum(t_in_vals, 1.0)))
    else:
        t_in_k = 300.0
    c_tot_in = p_pa / (R_GAS * t_in_k)
    x_prec_in = 0.0 if config.gas == "argon" else config.fraction / 100.0
    x_h2_in = (1.0 - x_prec_in) if config.carrier == "hydrogen" else 0.0

    c1_in = c_tot_in * x_prec_in
    c4_in = c_tot_in * x_h2_in

    flow_slm = float(effective_flow_slm) if effective_flow_slm is not None else resolve_inlet_flow_slm(config, grid, t_in_k)[0]
    n_c1 = 3.0 if config.gas == "propane" else 1.0
    inlet_c_flux = slm_to_carbon_molar_flow(flow_slm, config.gas, config.fraction)
    q_in_total = slm_to_actual_volumetric_flow(flow_slm, p_pa, t_in_k)
    q_in_cell = np.zeros((nz, ny, nx), dtype=np.float64)
    n_inlet = int(np.sum(grid.inlet_mask))
    if n_inlet > 0:
        q_in_cell[grid.inlet_mask] = q_in_total / n_inlet
    discrete_inlet_c_flux = float(np.sum(q_in_cell[grid.inlet_mask]) * c1_in * n_c1)

    if config.gas == "argon" or config.fraction <= 0.0:
        zeros = np.zeros((nz, ny, nx), dtype=np.float64)
        c4_only = np.where(grid.region == OUTSIDE, 0.0, c4_in)
        return SpeciesResult(
            zeros, zeros, zeros, c4_only, zeros, zeros, zeros, 0.0, 0.0, 0.0,
            convergence=make_no_reaction_record(config.speciesConvergenceMode),
            instantaneous_carbon_imbalance_pct=None,
            inlet_vol_flow_m3_s=q_in_total,
            discrete_inlet_c_flux=0.0,
            effective_flow_slm=flow_slm,
        )

    opaque = (
        (grid.region == SOLID_GRAPHITE)
        | (grid.region == HEATER)
        | (grid.region == SUSCEPTOR)
        | (grid.region == ELECTRODE_TOP)
        | (grid.region == ELECTRODE_BOT)
        | (grid.region == OUTSIDE)
    )
    void = _gas_void_fraction(grid.region, grid.porous_frac, micro.eps, grid.solid_frac)
    kin = _reaction_rates(config, T_K, micro, j_mag, grid.region == POROUS)

    ax, ay, az = grid.dy * grid.dz, grid.dx * grid.dz, grid.dx * grid.dy
    fx_o = opaque[:, :, :-1] | opaque[:, :, 1:]
    fy_o = opaque[:, :-1, :] | opaque[:, 1:, :]
    fz_o = opaque[:-1, :, :] | opaque[1:, :, :]

    # Use the same incompressible velocity basis as the inlet concentration so
    # the imposed carbon molar feed is not artificially diluted or amplified.
    q_x = np.where(fx_o, 0.0, ux * ax)
    q_y = np.where(fy_o, 0.0, uy * ay)
    q_z = np.where(fz_o, 0.0, uz * az)

    # Same here: prescribed inlet flux belongs to the RHS, not to the
    # concentration-dependent divergence correction.
    div_q = np.zeros((nz, ny, nx), dtype=np.float64)
    div_q[:, :, :-1] += q_x
    div_q[:, :, 1:] -= q_x
    div_q[:, :-1, :] += q_y
    div_q[:, 1:, :] -= q_y
    div_q[:-1, :, :] += q_z
    div_q[1:, :, :] -= q_z

    use_m10_3d_outlet = config.buoyancyMode in ("boussinesq", "variable-density")
    if use_m10_3d_outlet:
        # Exact discrete continuity outflow on outlet cells preserves M-matrix
        # diagonal dominance (div_q + q_out_field >= 0) under strong buoyancy swirl.
        q_out_field = np.where(grid.outlet_mask, np.maximum(-div_q, 0.0), 0.0)
    else:
        out_face_area = ay if config.route in ("bottom", "top") else ax
        q_out_field = np.zeros((nz, ny, nx), dtype=np.float64)
        for iz, iy, ix in np.argwhere(grid.outlet_mask):
            if config.route == "bottom" and iy > 0:
                q_out_field[iz, iy, ix] = max(float(uy[iz, iy - 1, ix]), 0.0) * out_face_area
            elif config.route == "top" and iy < ny - 1:
                q_out_field[iz, iy, ix] = max(-float(uy[iz, iy, ix]), 0.0) * out_face_area
            elif config.route == "side" and ix > 0:
                q_out_field[iz, iy, ix] = max(float(ux[iz, iy, ix - 1]), 0.0) * out_face_area

    row_cat = np.concatenate([
        idx.ravel(),
        idx[:, :, :-1].ravel(), idx[:, :, 1:].ravel(),
        idx[:, :-1, :].ravel(), idx[:, 1:, :].ravel(),
        idx[:-1, :, :].ravel(), idx[1:, :, :].ravel(),
    ])
    col_cat = np.concatenate([
        idx.ravel(),
        idx[:, :, 1:].ravel(), idx[:, :, :-1].ravel(),
        idx[:, 1:, :].ravel(), idx[:, :-1, :].ravel(),
        idx[1:, :, :].ravel(), idx[:-1, :, :].ravel(),
    ])

    porous_mask = grid.region == POROUS
    is_m6_propane = config.gas == "propane" and is_m6_propane_kinetics(config.kineticsModel)
    is_m8_propane_pah = config.gas == "propane" and is_m8_propane_pah_kinetics(config.kineticsModel) and mechanism is None
    is_m6_methane = config.gas == "methane" and is_m6_methane_kinetics(config.kineticsModel)
    is_m7_pah = config.gas == "methane" and is_m7_pah_kinetics(config.kineticsModel) and mechanism is None
    has_heavy_pah = is_m7_pah or is_m8_propane_pah
    use_soot = (is_m6_methane and mechanism is None) or has_heavy_pah
    if is_m8_propane_pah:
        sp_keys = (*SPECIES_KEYS, "heavyPah", "methane")
    elif is_m7_pah:
        sp_keys = (*SPECIES_KEYS, "heavyPah")
    else:
        sp_keys = SPECIES_KEYS
    use_wall = config.wallReactionMode == "graphite-wall" and mechanism is None
    use_ext = sv_ext is not None and mechanism is None
    ones_arr_3d = np.ones((nz, ny, nx), dtype=np.float64) if use_ext else None
    sv_wall = (m6_wall_sv_3d(grid) * void) if use_wall else None
    if use_wall and sv_wall is not None and config.gas == "methane":
        act_scale_wall = float(np.clip(getattr(config, "methaneActivationScale", 1.0), 0.0, 10.0))
        k_g1_wall = m6_methane_activation_velocity(T_K, activation_scale=act_scale_wall, kinetics_model=config.kineticsModel) * sv_wall
    else:
        k_g1_wall = None
    if use_wall and sv_wall is not None and is_m8_propane_pah:
        act_scale_wall = float(np.clip(getattr(config, "methaneActivationScale", 1.0), 0.0, 10.0))
        k_ch4_wall = m6_methane_activation_velocity(T_K, activation_scale=act_scale_wall, kinetics_model=config.kineticsModel) * sv_wall
    else:
        k_ch4_wall = None

    diffusion_x, diffusion_y, diffusion_z = _directional_diffusion_3d(config, grid, gas, micro)
    d_eff6_r: np.ndarray | None = None
    d_in_tow_6: np.ndarray | None = None
    if is_m8_propane_pah:
        d_mol6, d_eff6_r, d_eff6_a, d_eff6_th = m7_pyrene_diffusivity_3d(config, micro, T_K)
        if d_eff6_th is d_eff6_r:
            dx6 = _species_effective_diff(grid.region, grid.porous_frac, d_mol6, config.diffusivityRadial * d_eff6_r)
            dz6 = dx6
        else:
            cos2, sin2 = _cylindrical_projection_weights_3d(grid)
            dr6_proj = config.diffusivityRadial * d_eff6_r
            dt6_proj = config.diffusivityRadial * d_eff6_th
            dx6 = _species_effective_diff(grid.region, grid.porous_frac, d_mol6, dr6_proj * cos2 + dt6_proj * sin2)
            dz6 = _species_effective_diff(grid.region, grid.porous_frac, d_mol6, dr6_proj * sin2 + dt6_proj * cos2)
        dy6 = _species_effective_diff(grid.region, grid.porous_frac, d_mol6, config.diffusivityAxial * d_eff6_a)

        d_mol_m, d_eff_mr, d_eff_ma, d_eff_mth = m8_ch4_diffusivity_3d(config, micro, T_K)
        if d_eff_mth is d_eff_mr:
            dxm = _species_effective_diff(grid.region, grid.porous_frac, d_mol_m, config.diffusivityRadial * d_eff_mr)
            dzm = dxm
        else:
            cos2, sin2 = _cylindrical_projection_weights_3d(grid)
            drm_proj = config.diffusivityRadial * d_eff_mr
            dtm_proj = config.diffusivityRadial * d_eff_mth
            dxm = _species_effective_diff(grid.region, grid.porous_frac, d_mol_m, drm_proj * cos2 + dtm_proj * sin2)
            dzm = _species_effective_diff(grid.region, grid.porous_frac, d_mol_m, drm_proj * sin2 + dtm_proj * cos2)
        dym = _species_effective_diff(grid.region, grid.porous_frac, d_mol_m, config.diffusivityAxial * d_eff_ma)

        d_soot = np.where(opaque, 1.0e-12, np.where(porous_mask, 1.0e-8, 1.0e-5))
        diffusion_x = [*diffusion_x, dx6, dxm, d_soot]
        diffusion_y = [*diffusion_y, dy6, dym, d_soot]
        diffusion_z = [*diffusion_z, dz6, dzm, d_soot]
        if micro.microstructure_model == "m7-dual-scale-tow":
            d_in_tow_6 = m7_pyrene_in_tow_diffusivity(micro, d_mol6, T_K)
    elif is_m7_pah:
        d_mol6, d_eff6_r, d_eff6_a, d_eff6_th = m7_pyrene_diffusivity_3d(config, micro, T_K)
        if d_eff6_th is d_eff6_r:
            dx6 = _species_effective_diff(grid.region, grid.porous_frac, d_mol6, config.diffusivityRadial * d_eff6_r)
            dz6 = dx6
        else:
            cos2, sin2 = _cylindrical_projection_weights_3d(grid)
            dr6_proj = config.diffusivityRadial * d_eff6_r
            dt6_proj = config.diffusivityRadial * d_eff6_th
            dx6 = _species_effective_diff(grid.region, grid.porous_frac, d_mol6, dr6_proj * cos2 + dt6_proj * sin2)
            dz6 = _species_effective_diff(grid.region, grid.porous_frac, d_mol6, dr6_proj * sin2 + dt6_proj * cos2)
        dy6 = _species_effective_diff(grid.region, grid.porous_frac, d_mol6, config.diffusivityAxial * d_eff6_a)
        d_soot = np.where(opaque, 1.0e-12, np.where(porous_mask, 1.0e-8, 1.0e-5))
        diffusion_x = [*diffusion_x, dx6, d_soot]
        diffusion_y = [*diffusion_y, dy6, d_soot]
        diffusion_z = [*diffusion_z, dz6, d_soot]
        if micro.microstructure_model == "m7-dual-scale-tow":
            d_in_tow_6 = m7_pyrene_in_tow_diffusivity(micro, d_mol6, T_K)
    elif use_soot:
        d_soot = np.where(opaque, 1.0e-12, np.where(porous_mask, 1.0e-8, 1.0e-5))
        diffusion_x = [*diffusion_x, d_soot]
        diffusion_y = [*diffusion_y, d_soot]
        diffusion_z = [*diffusion_z, d_soot]

    fixed = opaque

    residuals: list[dict[str, float]] = []
    mode = config.speciesConvergenceMode
    linear_rtol = min(1.0e-7, 0.01 * config.speciesRtol) if mode == "adaptive" else 1.0e-5
    linear_maxiter = 400 if mode == "adaptive" else 220

    def solve_scalar_3d(sp_idx: int, source: np.ndarray, sink_coeff: np.ndarray, c_in_val: float, x0: np.ndarray) -> np.ndarray:
        if not (
            np.all(np.isfinite(source))
            and np.all(np.isfinite(sink_coeff))
            and np.all(np.isfinite(x0))
            and math.isfinite(c_in_val)
        ):
            return np.full((nz, ny, nx), np.nan, dtype=np.float64)
        dx_field, dy_field, dz_field = diffusion_x[sp_idx], diffusion_y[sp_idx], diffusion_z[sp_idx]
        dx_f = _face_diffusion(dx_field[:, :, :-1], dx_field[:, :, 1:])
        dy_f = _face_diffusion(dy_field[:, :-1, :], dy_field[:, 1:, :])
        dz_f = _face_diffusion(dz_field[:-1, :, :], dz_field[1:, :, :])

        diff_x = np.where(fx_o, 0.0, dx_f * ax / grid.dx)
        diff_y = np.where(fy_o, 0.0, dy_f * ay / grid.dy)
        diff_z = np.where(fz_o, 0.0, dz_f * az / grid.dz)
        if choke_scales is not None:
            diff_x = diff_x * choke_scales["x"]
            diff_y = diff_y * choke_scales["y"]
            diff_z = diff_z * choke_scales["z"]

        ae = diff_x + np.maximum(-q_x, 0.0)
        aw = diff_x + np.maximum(q_x, 0.0)
        an = diff_y + np.maximum(-q_y, 0.0)
        as_ = diff_y + np.maximum(q_y, 0.0)
        af = diff_z + np.maximum(-q_z, 0.0)
        ab = diff_z + np.maximum(q_z, 0.0)

        ap = np.zeros((nz, ny, nx), dtype=np.float64)
        ap[:, :, :-1] += ae
        ap[:, :, 1:] += aw
        ap[:, :-1, :] += an
        ap[:, 1:, :] += as_
        ap[:-1, :, :] += af
        ap[1:, :, :] += ab
        ap += div_q + np.maximum(sink_coeff, 0.0) * grid.cell_vol + q_out_field
        ap = np.maximum(ap, 1.0e-18)

        rhs = source * grid.cell_vol
        # Same imposed-feed boundary flux in 3D; inlet cells remain unknowns.
        rhs[grid.inlet_mask] += q_in_cell[grid.inlet_mask] * c_in_val
        ae_m = np.where(fixed[:, :, :-1], 0.0, ae)
        aw_m = np.where(fixed[:, :, 1:], 0.0, aw)
        an_m = np.where(fixed[:, :-1, :], 0.0, an)
        as_m = np.where(fixed[:, 1:, :], 0.0, as_)
        af_m = np.where(fixed[:-1, :, :], 0.0, af)
        ab_m = np.where(fixed[1:, :, :], 0.0, ab)
        ap_m = np.where(fixed, 1.0, ap)
        rhs = np.where(opaque, 0.0, rhs)

        rhs_vec = rhs.ravel()
        b_norm = float(np.linalg.norm(rhs_vec))
        if b_norm <= 1.0e-250:
            if sp_idx < len(sp_keys):
                residuals[-1][sp_keys[sp_idx]] = 0.0
            return np.zeros((nz, ny, nx), dtype=np.float64)
        vals = np.concatenate([ap_m.ravel(), -ae_m.ravel(), -aw_m.ravel(), -an_m.ravel(), -as_m.ravel(), -af_m.ravel(), -ab_m.ravel()])
        mat = sp.coo_matrix((vals, (row_cat, col_cat)), shape=(n_tot, n_tot)).tocsr()
        inv_d = 1.0 / np.maximum(ap_m.ravel(), 1.0e-18)
        m_pre = spla.LinearOperator((n_tot, n_tot), matvec=lambda v: inv_d * v)
        if has_heavy_pah:
            if b_norm < 1.0e-12:
                with np.errstate(over="ignore", invalid="ignore"):
                    x0_scaled = x0.ravel() / b_norm
                if not np.all(np.isfinite(x0_scaled)):
                    x0_scaled = np.zeros(n_tot, dtype=np.float64)
                raw_scaled, info = spla.bicgstab(
                    mat, rhs_vec / b_norm, x0=x0_scaled, M=m_pre, rtol=linear_rtol, atol=0.0, maxiter=linear_maxiter
                )
                raw_sol = raw_scaled * b_norm
            else:
                raw_sol, info = spla.bicgstab(
                    mat, rhs_vec, x0=x0.ravel(), M=m_pre, rtol=linear_rtol, atol=0.0, maxiter=linear_maxiter
                )
            if info != 0 or not np.all(np.isfinite(raw_sol)):
                raw_sol = spla.spsolve(mat.tocsc(), rhs_vec)
        else:
            if b_norm < 1.0e-12:
                # SciPy BiCGSTAB aborts (info=-10) when ||r||^2 < eps^2 (~4.9e-32, i.e. ||b|| < 2.2e-16).
                # Unit-normalizing the RHS solves near-zero-reaction 3D flows cleanly while leaving
                # all heated runs (||b|| >= 1e-12) bit-identical.
                with np.errstate(over="ignore", invalid="ignore"):
                    x0_scaled = x0.ravel() / b_norm
                if not np.all(np.isfinite(x0_scaled)):
                    x0_scaled = np.zeros(n_tot, dtype=np.float64)
                raw_scaled, info = spla.bicgstab(
                    mat, rhs_vec / b_norm, x0=x0_scaled, M=m_pre, rtol=linear_rtol, maxiter=linear_maxiter
                )
                raw_sol = raw_scaled * b_norm
            else:
                raw_sol, info = spla.bicgstab(mat, rhs_vec, x0=x0.ravel(), M=m_pre, rtol=linear_rtol, maxiter=linear_maxiter)
            if (use_m10_3d_outlet or use_ext or choke_scales is not None) and (
                info != 0 or not np.all(np.isfinite(raw_sol))
            ):
                raw_sol = spla.spsolve(mat.tocsc(), rhs_vec)
        if not np.all(np.isfinite(raw_sol)):
            return raw_sol.reshape(nz, ny, nx)
        sol_pos = np.maximum(raw_sol, 0.0)
        if sp_idx < len(sp_keys):
            res_val = relative_residual(mat @ sol_pos, rhs_vec)
            if math.isfinite(res_val):
                residuals[-1][sp_keys[sp_idx]] = res_val
        return sol_pos.reshape(nz, ny, nx)

    c1 = np.where(opaque, 0.0, c1_in)
    c2 = np.zeros((nz, ny, nx), dtype=np.float64)
    c3 = np.zeros((nz, ny, nx), dtype=np.float64)
    c4 = np.where(opaque, 0.0, c4_in)
    c5 = np.zeros((nz, ny, nx), dtype=np.float64)
    c6_lag = np.zeros((nz, ny, nx), dtype=np.float64) if has_heavy_pah else None
    cm_lag = np.zeros((nz, ny, nx), dtype=np.float64) if is_m8_propane_pah else None
    cs_lag = np.zeros((nz, ny, nx), dtype=np.float64) if use_soot else None
    ns_lag = np.zeros((nz, ny, nx), dtype=np.float64) if use_soot else None
    soot_gas_void = np.where(porous_mask | opaque, 0.0, void) if use_soot else None
    i_h2_feed_m6 = (
        m6_gri_h2_inhibition(T_K, config.pressure, x_h2_in / max(x_prec_in, 1.0e-12))
        if (is_m6_methane or has_heavy_pah)
        else None
    )
    h_scale_m6 = float(np.clip(config.hydrogenInhibitionScale, 0.1, 10.0))
    if has_heavy_pah:
        t_clip_m7 = np.clip(T_K, 280.0, 2600.0)
        k_c6_base_t = m7_creck_c6_base_rate(t_clip_m7, config.pressure)
        k_haca_bi_t = m7_creck_haca_rate(t_clip_m7)
        k_dim_t = m7_pyrene_dimerization_rate(t_clip_m7)
        if is_m8_propane_pah:
            cold_gate_m8 = np.where(t_clip_m7 > M8_COLD_CUTOFF_K, 1.0, 0.0)
            k_c6_base_t = k_c6_base_t * cold_gate_m8
            k_haca_bi_t = k_haca_bi_t * cold_gate_m8
            k_dim_t = k_dim_t * cold_gate_m8
        else:
            cold_gate_m8 = None
        c_tot_ideal_m7 = p_pa / (R_GAS * t_clip_m7)
    else:
        t_clip_m7 = k_c6_base_t = k_haca_bi_t = k_dim_t = c_tot_ideal_m7 = cold_gate_m8 = None

    p_porous = np.where(porous_mask, grid.porous_frac * micro.s_v * kin["i_h2o"] * kin["f_ecvi"], 0.0)
    subgrid_mask = _tube_subgrid_mask(config, grid)
    half_thick = max(grid.layer_thickness_m * 0.5, 0.002)
    effectiveness = np.ones_like(grid.region, dtype=np.float64)

    omega = float(config.speciesRelaxation)
    max_iters = int(config.speciesMaxIterations) if mode == "adaptive" else _species_iterations(config, mechanism, picard_iters)
    active_species = active_species_keys(config.gas, has_mechanism=mechanism is not None, kinetics_model=config.kineticsModel)
    tracker = SpeciesConvergenceTracker(
        mode=mode,
        rtol=config.speciesRtol,
        max_iterations=max_iters,
        relaxation=omega,
        active_species=active_species,
        active_mask=~opaque,
        deposition_mask=((porous_mask | (sv_ext > 0.0)) & (~opaque)) if (use_ext and sv_ext is not None) else (porous_mask & (~opaque)),
        cell_volumes=grid.cell_vol,
    )

    c1_lag, c2_lag, c3_lag, c4_lag, c5_lag = c1, c2, c3, c4, c5
    last_finite: tuple[Any, ...] | None = None
    decision: SpeciesConvergenceDecision | None = None

    for _ in range(max_iters):
        _check_cancel(cancel_event)
        residuals.append({})
        i_h2_surface_activation = _creck_methane_activation_h2_inhibition(T_K, c4_lag, c1_lag)
        terms = _surface_terms(
            config, micro, p_porous, subgrid_mask, half_thick,
            c1_lag, c2_lag, c3_lag, c4_lag, c5_lag, kin,
            d_eff6_r=d_eff6_r, d_in_tow_6=d_in_tow_6,
        )
        effectiveness = terms["eta2"]
        c6_s: np.ndarray | None = None
        cm_s: np.ndarray | None = None
        cs_s: np.ndarray | None = None
        ns_s: np.ndarray | None = None
        a_soot_s: np.ndarray | None = None
        r_c_wall_s: np.ndarray | None = None
        r_c_ext_s: np.ndarray | None = None
        r_ext_flux_s: np.ndarray | None = None
        r_soot_c_s: np.ndarray | None = None

        if mechanism is not None:
            c_tot_local = p_pa / (R_GAS * np.maximum(T_K, 250.0))
            c1_s, c2_s, c3_s, c4_s, c5_s = _mechanism_iteration(
                mechanism, solve_scalar_3d, T_K, p_pa, c_tot_local, void, grid.porous_frac,
                terms, kin, (c1_lag, c2_lag, c3_lag, c4_lag, c5_lag), (c1_in, c4_in),
            )
        elif is_m8_propane_pah:
            assert (
                c6_lag is not None
                and cm_lag is not None
                and cs_lag is not None
                and ns_lag is not None
                and soot_gas_void is not None
                and i_h2_feed_m6 is not None
                and t_clip_m7 is not None
                and k_c6_base_t is not None
                and k_haca_bi_t is not None
                and k_dim_t is not None
                and c_tot_ideal_m7 is not None
                and cold_gate_m8 is not None
            )
            theta_w = m3_lh_site_fraction("m3-lh-pathway", c2_lag, c4_lag, c5_lag, hydrogen_inhibition_scale=h_scale_m6)
            p_wall = (sv_wall * kin["i_h2o"] * theta_w) if (use_wall and sv_wall is not None) else 0.0
            p_ext = (sv_ext * kin["i_h2o"] * theta_w) if (use_ext and sv_ext is not None) else 0.0
            p_surf_extra = (p_wall + p_ext) if use_ext else p_wall
            _, k_c5_grw, k_c3_soot, k_coag_lin, a_soot_s, _ = m6_soot_terms(
                T_K, cs_lag, ns_lag, soot_gas_void, theta_w, kin["k_s3"],
            )
            k1_eff = void * kin["k_g1"]
            c1_s = solve_scalar_3d(0, np.zeros((nz, ny, nx)), k1_eff, c1_in, c1_lag)

            f_ch4 = m8_propane_f_ch4(
                kin["f_ch4_pure"], T_K, config.pressure, c1_lag, cm_lag, c2_lag, c5_lag, c3_lag, c6_lag, x_h2_in,
            )
            i_h2_ch4_act = _creck_methane_activation_h2_inhibition(T_K, c4_lag, cm_lag)
            k_ch4_surf_tot = grid.porous_frac * kin["k_ch4_surface"] + (k_ch4_wall if k_ch4_wall is not None else 0.0)
            k_ch4_eff = void * kin["k_ch4"] * i_h2_feed_m6 + k_ch4_surf_tot * i_h2_ch4_act
            cm_s = solve_scalar_3d(7, f_ch4 * k1_eff * c1_s, k_ch4_eff, 0.0, cm_lag)

            k_g2a = kin["k_g2a"]
            k_g2b = m8_propane_k2b_rate(
                kin["k_g2b_pure"], T_K, config.pressure, c1_lag, cm_lag, c2_lag, c5_lag, c3_lag, c6_lag,
            )
            src_2 = (1.5 - 0.5 * f_ch4) * k1_eff * c1_s + 0.5 * k_ch4_eff * cm_s
            sink_2 = void * (k_g2a + k_g2b) + (terms["surf2"] + p_surf_extra) * kin["k_s2"]
            c2_s = solve_scalar_3d(1, src_2, sink_2, 0.0, c2_lag)

            x_h2_loc = np.clip(c4_lag / np.maximum(c_tot_ideal_m7, 1.0e-12), 0.0, 0.95)
            f_h2_c6 = m7_creck_c6_h2_inhibition(t_clip_m7, config.pressure, x_h2_loc)
            k_g4_self = k_c6_base_t * f_h2_c6
            k_bi_eff = k_haca_bi_t * np.minimum(f_h2_c6, 1.0)
            k_g4a = k_g4_self + k_bi_eff * np.maximum(c5_lag, 0.0)
            k_g4b = 5.0 * k_bi_eff * np.maximum(c3_lag, 0.0)
            k_c6_dim = soot_gas_void * k_dim_t * np.maximum(c6_lag, 0.0)
            k_c6_cond = soot_gas_void * theta_w * kin["k_s6"] * a_soot_s

            k_g3 = m6_norinaga_aromatization_rate(t_clip_m7, config.pressure, c5_lag) * cold_gate_m8
            src_5 = void * k_g2a * c2_s
            sink_5 = void * (k_g3 + k_g4b) + (terms["surf5"] + p_surf_extra) * kin["k_s5"] + k_c5_grw
            c5_s = solve_scalar_3d(4, src_5, sink_5, 0.0, c5_lag)

            src_3 = void * (1.0 / 3.0) * (k_g2b * c2_s + k_g3 * c5_s)
            sink_3 = void * k_g4a + (terms["surf3"] + p_surf_extra) * kin["k_s3"] + k_c3_soot
            c3_s = solve_scalar_3d(2, src_3, sink_3, 0.0, c3_lag)

            src_6 = void * ((3.0 / 8.0) * k_g4a * c3_s + (1.0 / 8.0) * k_g4b * c5_s)
            sink_6 = (terms["surf6"] + p_surf_extra) * kin["k_s6"] + k_c6_dim + k_c6_cond
            c6_s = solve_scalar_3d(6, src_6, sink_6, 0.0, c6_lag)

            r_soot_c_s = (
                2.0 * k_c5_grw * c5_s
                + 6.0 * k_c3_soot * c3_s
                + 16.0 * (k_c6_dim + k_c6_cond) * c6_s
            )
            if np.all(np.isfinite(r_soot_c_s)) and np.any(r_soot_c_s > 0.0):
                cs_s = solve_scalar_3d(8, r_soot_c_s, np.zeros((nz, ny, nx)), 0.0, cs_lag)
                ns_s = solve_scalar_3d(8, 0.5 * k_c6_dim * c6_s, k_coag_lin, 0.0, ns_lag)
            else:
                cs_s = np.zeros((nz, ny, nx), dtype=np.float64)
                ns_s = np.zeros((nz, ny, nx), dtype=np.float64)

            src_4 = (
                (1.0 - f_ch4) * k1_eff * c1_s
                + 1.0 * k_ch4_eff * cm_s
                + void * (k_g2a + k_g2b) * c2_s
                + void * ((9.0 / 8.0) * k_g4a * c3_s + (3.0 / 8.0) * k_g4b * c5_s)
                + (terms["surf2"] + p_surf_extra) * 2.0 * kin["k_s2"] * c2_s
                + (terms["surf5"] + p_surf_extra) * 1.0 * kin["k_s5"] * c5_s
                + (terms["surf3"] + p_surf_extra) * 3.0 * kin["k_s3"] * c3_s
                + (terms["surf6"] + p_surf_extra) * 5.0 * kin["k_s6"] * c6_s
                + 1.0 * k_c5_grw * c5_s
                + 3.0 * k_c3_soot * c3_s
                + 5.0 * (k_c6_dim + k_c6_cond) * c6_s
            )
            c4_s = solve_scalar_3d(3, src_4, np.zeros((nz, ny, nx)), c4_in, c4_lag)
            if use_wall and sv_wall is not None:
                r_c_wall_s = p_wall * (
                    2.0 * kin["k_s2"] * c2_s
                    + 2.0 * kin["k_s5"] * c5_s
                    + 6.0 * kin["k_s3"] * c3_s
                    + 16.0 * kin["k_s6"] * c6_s
                )
            if use_ext and sv_ext is not None:
                r_ext_flux_s = (kin["i_h2o"] * theta_w) * (
                    2.0 * kin["k_s2"] * c2_s
                    + 2.0 * kin["k_s5"] * c5_s
                    + 6.0 * kin["k_s3"] * c3_s
                    + 16.0 * kin["k_s6"] * c6_s
                )
                r_c_ext_s = sv_ext * r_ext_flux_s
        elif is_m6_propane:
            if use_wall and sv_wall is not None:
                pw1, pw2, pw5, pw3 = _wall_surface_factors(config, sv_wall, c1_lag, c2_lag, c3_lag, c4_lag, c5_lag, kin)
                s1_tot = terms["surf1"] + pw1
                s2_tot = terms["surf2"] + pw2
                s5_tot = terms["surf5"] + pw5
                s3_tot = terms["surf3"] + pw3
            else:
                s1_tot, s2_tot, s5_tot, s3_tot = terms["surf1"], terms["surf2"], terms["surf5"], terms["surf3"]
            if use_ext and sv_ext is not None:
                assert ones_arr_3d is not None
                u1, u2, u5, u3 = _wall_surface_factors(config, ones_arr_3d, c1_lag, c2_lag, c3_lag, c4_lag, c5_lag, kin)
                s1_tot = s1_tot + sv_ext * u1
                s2_tot = s2_tot + sv_ext * u2
                s5_tot = s5_tot + sv_ext * u5
                s3_tot = s3_tot + sv_ext * u3

            k1_eff = void * kin["k_g1"]
            sink_1 = k1_eff + s1_tot * kin["k_s1"]
            c1_s = solve_scalar_3d(0, np.zeros((nz, ny, nx)), sink_1, c1_in, c1_lag)

            k_g2a = kin["k_g2a"]
            k_g2b = m6_propane_k2b_rate(kin["k_g2b_pure"], T_K, config.pressure, c1_lag, c2_lag, c3_lag, c5_lag)
            src_2 = 1.5 * k1_eff * c1_s
            sink_2 = void * (k_g2a + k_g2b) + s2_tot * kin["k_s2"]
            c2_s = solve_scalar_3d(1, src_2, sink_2, 0.0, c2_lag)

            k_g3 = m6_propane_norinaga_k3_rate(T_K, config.pressure, c5_lag)
            src_5 = void * k_g2a * c2_s
            sink_5 = void * k_g3 + s5_tot * kin["k_s5"]
            c5_s = solve_scalar_3d(4, src_5, sink_5, 0.0, c5_lag)

            src_3 = void * (1.0 / 3.0) * (k_g2b * c2_s + k_g3 * c5_s)
            sink_3 = s3_tot * kin["k_s3"]
            c3_s = solve_scalar_3d(2, src_3, sink_3, 0.0, c3_lag)

            src_4 = (
                1.0 * k1_eff * c1_s
                + void * (k_g2a + k_g2b) * c2_s
                + s1_tot * 4.0 * kin["k_s1"] * c1_s
                + s2_tot * 2.0 * kin["k_s2"] * c2_s
                + s5_tot * 1.0 * kin["k_s5"] * c5_s
                + s3_tot * 3.0 * kin["k_s3"] * c3_s
            )
            c4_s = solve_scalar_3d(3, src_4, np.zeros((nz, ny, nx)), c4_in, c4_lag)
            if use_wall and sv_wall is not None:
                r_c_wall_s = (
                    pw1 * n_c1 * kin["k_s1"] * c1_s
                    + pw2 * 2.0 * kin["k_s2"] * c2_s
                    + pw5 * 2.0 * kin["k_s5"] * c5_s
                    + pw3 * 6.0 * kin["k_s3"] * c3_s
                )
            if use_ext and sv_ext is not None:
                r_ext_flux_s = (
                    u1 * n_c1 * kin["k_s1"] * c1_s
                    + u2 * 2.0 * kin["k_s2"] * c2_s
                    + u5 * 2.0 * kin["k_s5"] * c5_s
                    + u3 * 6.0 * kin["k_s3"] * c3_s
                )
                r_c_ext_s = sv_ext * r_ext_flux_s
        elif is_m6_methane:
            assert cs_lag is not None and ns_lag is not None and soot_gas_void is not None and i_h2_feed_m6 is not None
            theta_w = m3_lh_site_fraction("m3-lh-pathway", c2_lag, c4_lag, c5_lag, hydrogen_inhibition_scale=h_scale_m6)
            p_wall = (sv_wall * kin["i_h2o"] * theta_w) if (use_wall and sv_wall is not None) else 0.0
            p_ext = (sv_ext * kin["i_h2o"] * theta_w) if (use_ext and sv_ext is not None) else 0.0
            p_surf_extra = (p_wall + p_ext) if use_ext else p_wall
            k_c5_nuc, k_c5_grw, k_c3_soot, k_coag_lin, a_soot_s, _ = m6_soot_terms(
                T_K, cs_lag, ns_lag, soot_gas_void, theta_w, kin["k_s3"],
            )
            k1_surf_tot = grid.porous_frac * kin["k_g1_surface"] + (k_g1_wall if k_g1_wall is not None else 0.0)
            k1_eff = void * kin["k_g1"] * i_h2_feed_m6 + k1_surf_tot * i_h2_surface_activation
            c1_s = solve_scalar_3d(0, np.zeros((nz, ny, nx)), k1_eff, c1_in, c1_lag)
            c2_s = solve_scalar_3d(
                1, 0.5 * k1_eff * c1_s, void * kin["k_g2"] + (terms["surf2"] + p_surf_extra) * kin["k_s2"], 0.0, c2_lag,
            )
            k_g3 = m6_norinaga_aromatization_rate(T_K, config.pressure, c5_lag)
            c5_s = solve_scalar_3d(
                4,
                void * kin["k_g2"] * c2_s,
                void * k_g3 + (terms["surf5"] + p_surf_extra) * kin["k_s5"] + k_c5_nuc + k_c5_grw,
                0.0,
                c5_lag,
            )
            c3_s = solve_scalar_3d(
                2,
                void * (1.0 / 3.0) * k_g3 * c5_s,
                (terms["surf3"] + p_surf_extra) * kin["k_s3"] + k_c3_soot,
                0.0,
                c3_lag,
            )
            r_soot_c_s = 2.0 * (k_c5_nuc + k_c5_grw) * c5_s + 6.0 * k_c3_soot * c3_s
            if np.all(np.isfinite(r_soot_c_s)) and np.any(r_soot_c_s > 0.0):
                cs_s = solve_scalar_3d(6, r_soot_c_s, np.zeros((nz, ny, nx)), 0.0, cs_lag)
                ns_s = solve_scalar_3d(6, (2.0 * k_c5_nuc * c5_s) / LLJ_CMIN, k_coag_lin, 0.0, ns_lag)
            else:
                cs_s = np.zeros((nz, ny, nx), dtype=np.float64)
                ns_s = np.zeros((nz, ny, nx), dtype=np.float64)
            src_4 = (
                k1_eff * c1_s
                + void * kin["k_g2"] * c2_s
                + (terms["surf2"] + p_surf_extra) * 2.0 * kin["k_s2"] * c2_s
                + (terms["surf5"] + p_surf_extra) * kin["k_s5"] * c5_s
                + (terms["surf3"] + p_surf_extra) * 3.0 * kin["k_s3"] * c3_s
                + (k_c5_nuc + k_c5_grw) * c5_s
                + 3.0 * k_c3_soot * c3_s
            )
            c4_s = solve_scalar_3d(3, src_4, np.zeros((nz, ny, nx)), c4_in, c4_lag)
            if use_wall and sv_wall is not None:
                r_c_wall_s = p_wall * (2.0 * kin["k_s2"] * c2_s + 2.0 * kin["k_s5"] * c5_s + 6.0 * kin["k_s3"] * c3_s)
            if use_ext and sv_ext is not None:
                r_ext_flux_s = (kin["i_h2o"] * theta_w) * (2.0 * kin["k_s2"] * c2_s + 2.0 * kin["k_s5"] * c5_s + 6.0 * kin["k_s3"] * c3_s)
                r_c_ext_s = sv_ext * r_ext_flux_s
        elif is_m7_pah:
            assert (
                c6_lag is not None
                and cs_lag is not None
                and ns_lag is not None
                and soot_gas_void is not None
                and i_h2_feed_m6 is not None
                and t_clip_m7 is not None
                and k_c6_base_t is not None
                and k_haca_bi_t is not None
                and k_dim_t is not None
                and c_tot_ideal_m7 is not None
            )
            theta_w = m3_lh_site_fraction("m3-lh-pathway", c2_lag, c4_lag, c5_lag, hydrogen_inhibition_scale=h_scale_m6)
            p_wall = (sv_wall * kin["i_h2o"] * theta_w) if (use_wall and sv_wall is not None) else 0.0
            p_ext = (sv_ext * kin["i_h2o"] * theta_w) if (use_ext and sv_ext is not None) else 0.0
            p_surf_extra = (p_wall + p_ext) if use_ext else p_wall
            _, k_c5_grw, k_c3_soot, k_coag_lin, a_soot_s, _ = m6_soot_terms(
                T_K, cs_lag, ns_lag, soot_gas_void, theta_w, kin["k_s3"],
            )
            x_h2_loc = np.clip(c4_lag / np.maximum(c_tot_ideal_m7, 1.0e-12), 0.0, 0.95)
            f_h2_c6 = m7_creck_c6_h2_inhibition(t_clip_m7, config.pressure, x_h2_loc)
            k_g4_self = k_c6_base_t * f_h2_c6
            k_bi_eff = k_haca_bi_t * np.minimum(f_h2_c6, 1.0)
            k_g4a = k_g4_self + k_bi_eff * np.maximum(c5_lag, 0.0)
            k_g4b = 5.0 * k_bi_eff * np.maximum(c3_lag, 0.0)
            k_c6_dim = soot_gas_void * k_dim_t * np.maximum(c6_lag, 0.0)
            k_c6_cond = soot_gas_void * theta_w * kin["k_s6"] * a_soot_s

            k1_surf_tot = grid.porous_frac * kin["k_g1_surface"] + (k_g1_wall if k_g1_wall is not None else 0.0)
            k1_eff = void * kin["k_g1"] * i_h2_feed_m6 + k1_surf_tot * i_h2_surface_activation
            c1_s = solve_scalar_3d(0, np.zeros((nz, ny, nx)), k1_eff, c1_in, c1_lag)
            c2_s = solve_scalar_3d(
                1, 0.5 * k1_eff * c1_s, void * kin["k_g2"] + (terms["surf2"] + p_surf_extra) * kin["k_s2"], 0.0, c2_lag,
            )
            k_g3 = m6_norinaga_aromatization_rate(T_K, config.pressure, c5_lag)
            c5_s = solve_scalar_3d(
                4,
                void * kin["k_g2"] * c2_s,
                void * (k_g3 + k_g4b) + (terms["surf5"] + p_surf_extra) * kin["k_s5"] + k_c5_grw,
                0.0,
                c5_lag,
            )
            c3_s = solve_scalar_3d(
                2,
                void * (1.0 / 3.0) * k_g3 * c5_s,
                void * k_g4a + (terms["surf3"] + p_surf_extra) * kin["k_s3"] + k_c3_soot,
                0.0,
                c3_lag,
            )
            src_6 = void * ((3.0 / 8.0) * k_g4a * c3_s + (1.0 / 8.0) * k_g4b * c5_s)
            sink_6 = (terms["surf6"] + p_surf_extra) * kin["k_s6"] + k_c6_dim + k_c6_cond
            c6_s = solve_scalar_3d(6, src_6, sink_6, 0.0, c6_lag)

            r_soot_c_s = (
                2.0 * k_c5_grw * c5_s
                + 6.0 * k_c3_soot * c3_s
                + 16.0 * (k_c6_dim + k_c6_cond) * c6_s
            )
            if np.all(np.isfinite(r_soot_c_s)) and np.any(r_soot_c_s > 0.0):
                cs_s = solve_scalar_3d(7, r_soot_c_s, np.zeros((nz, ny, nx)), 0.0, cs_lag)
                ns_s = solve_scalar_3d(7, 0.5 * k_c6_dim * c6_s, k_coag_lin, 0.0, ns_lag)
            else:
                cs_s = np.zeros((nz, ny, nx), dtype=np.float64)
                ns_s = np.zeros((nz, ny, nx), dtype=np.float64)

            src_4 = (
                k1_eff * c1_s
                + void * kin["k_g2"] * c2_s
                + void * ((9.0 / 8.0) * k_g4a * c3_s + (3.0 / 8.0) * k_g4b * c5_s)
                + (terms["surf2"] + p_surf_extra) * 2.0 * kin["k_s2"] * c2_s
                + (terms["surf5"] + p_surf_extra) * 1.0 * kin["k_s5"] * c5_s
                + (terms["surf3"] + p_surf_extra) * 3.0 * kin["k_s3"] * c3_s
                + (terms["surf6"] + p_surf_extra) * 5.0 * kin["k_s6"] * c6_s
                + k_c5_grw * c5_s
                + 3.0 * k_c3_soot * c3_s
                + 5.0 * (k_c6_dim + k_c6_cond) * c6_s
            )
            c4_s = solve_scalar_3d(3, src_4, np.zeros((nz, ny, nx)), c4_in, c4_lag)
            if use_wall and sv_wall is not None:
                r_c_wall_s = p_wall * (
                    2.0 * kin["k_s2"] * c2_s
                    + 2.0 * kin["k_s5"] * c5_s
                    + 6.0 * kin["k_s3"] * c3_s
                    + 16.0 * kin["k_s6"] * c6_s
                )
            if use_ext and sv_ext is not None:
                r_ext_flux_s = (kin["i_h2o"] * theta_w) * (
                    2.0 * kin["k_s2"] * c2_s
                    + 2.0 * kin["k_s5"] * c5_s
                    + 6.0 * kin["k_s3"] * c3_s
                    + 16.0 * kin["k_s6"] * c6_s
                )
                r_c_ext_s = sv_ext * r_ext_flux_s
        elif not use_wall and not use_ext:
            if config.gas == "propane":
                # The CRECK active-site correction is methane-specific. Propane keeps
                # the former effective gas-phase reversible-inhibition closure.
                k1_eff = (void * kin["k_g1"] + grid.porous_frac * kin["k_g1_surface"]) / (1.0 + 2.2 * c4_lag)
            else:
                feed_ratio = x_h2_in / max(x_prec_in, 1.0e-12)
                i_h2_feed_homogeneous = _gri_methane_feed_h2_inhibition(T_K, config.pressure, feed_ratio)
                k1_eff = void * kin["k_g1"] * i_h2_feed_homogeneous + grid.porous_frac * kin["k_g1_surface"] * i_h2_surface_activation
            sink_1 = k1_eff + terms["surf1"] * kin["k_s1"]
            c1_s = solve_scalar_3d(0, np.zeros((nz, ny, nx)), sink_1, c1_in, c1_lag)

            src_2 = kin["nu_c2_from_1"] * k1_eff * c1_s
            sink_2 = void * kin["k_g2"] + terms["surf2"] * kin["k_s2"]
            c2_s = solve_scalar_3d(1, src_2, sink_2, 0.0, c2_lag)

            if config.gas == "methane":
                k_g3 = _norinaga_c2h2_aromatic_rate(T_K, config.pressure, c5_lag)
                src_5 = void * kin["y_c2h2"] * kin["k_g2"] * c2_s
                sink_5 = void * k_g3 + terms["surf5"] * kin["k_s5"]
                c5_s = solve_scalar_3d(4, src_5, sink_5, 0.0, c5_lag)
                src_3 = void * (1.0 / 3.0) * k_g3 * c5_s
            else:
                # Propane retains the previous lumped light-intermediate pathway until
                # a propane-specific detailed mechanism is integrated.
                c5_s = c5_lag
                src_3 = void * (1.0 / 3.0) * kin["k_g2"] * c2_s
            sink_3 = terms["surf3"] * kin["k_s3"]
            c3_s = solve_scalar_3d(2, src_3, sink_3, 0.0, c3_lag)

            src_4 = (
                kin["nu_h2_from_1"] * k1_eff * c1_s
                + void * (kin["y_c2h2"] * kin["k_g2"] * c2_s if config.gas == "methane" else 0.0)
                + terms["surf1"] * kin["nu_h2_surf1"] * kin["k_s1"] * c1_s
                + terms["surf2"] * kin["nu_h2_surf_c2"] * kin["k_s2"] * c2_s
                + terms["surf5"] * kin["k_s5"] * c5_s
                + terms["surf3"] * 3.0 * kin["k_s3"] * c3_s
            )
            c4_s = solve_scalar_3d(3, src_4, np.zeros((nz, ny, nx)), c4_in, c4_lag)
        else:
            if use_wall and sv_wall is not None:
                pw1, pw2, pw5, pw3 = _wall_surface_factors(config, sv_wall, c1_lag, c2_lag, c3_lag, c4_lag, c5_lag, kin)
                s1_tot = terms["surf1"] + pw1
                s2_tot = terms["surf2"] + pw2
                s5_tot = terms["surf5"] + pw5
                s3_tot = terms["surf3"] + pw3
            else:
                s1_tot, s2_tot, s5_tot, s3_tot = terms["surf1"], terms["surf2"], terms["surf5"], terms["surf3"]
            if use_ext and sv_ext is not None:
                assert ones_arr_3d is not None
                u1, u2, u5, u3 = _wall_surface_factors(config, ones_arr_3d, c1_lag, c2_lag, c3_lag, c4_lag, c5_lag, kin)
                s1_tot = s1_tot + sv_ext * u1
                s2_tot = s2_tot + sv_ext * u2
                s5_tot = s5_tot + sv_ext * u5
                s3_tot = s3_tot + sv_ext * u3
            if config.gas == "propane":
                k1_eff = (void * kin["k_g1"] + grid.porous_frac * kin["k_g1_surface"]) / (1.0 + 2.2 * c4_lag)
            else:
                feed_ratio = x_h2_in / max(x_prec_in, 1.0e-12)
                i_h2_feed_homogeneous = _gri_methane_feed_h2_inhibition(T_K, config.pressure, feed_ratio)
                k1_surf_tot = grid.porous_frac * kin["k_g1_surface"] + (k_g1_wall if k_g1_wall is not None else 0.0)
                k1_eff = void * kin["k_g1"] * i_h2_feed_homogeneous + k1_surf_tot * i_h2_surface_activation
            sink_1 = k1_eff + s1_tot * kin["k_s1"]
            c1_s = solve_scalar_3d(0, np.zeros((nz, ny, nx)), sink_1, c1_in, c1_lag)

            src_2 = kin["nu_c2_from_1"] * k1_eff * c1_s
            sink_2 = void * kin["k_g2"] + s2_tot * kin["k_s2"]
            c2_s = solve_scalar_3d(1, src_2, sink_2, 0.0, c2_lag)

            if config.gas == "methane":
                k_g3 = _norinaga_c2h2_aromatic_rate(T_K, config.pressure, c5_lag)
                src_5 = void * kin["y_c2h2"] * kin["k_g2"] * c2_s
                sink_5 = void * k_g3 + s5_tot * kin["k_s5"]
                c5_s = solve_scalar_3d(4, src_5, sink_5, 0.0, c5_lag)
                src_3 = void * (1.0 / 3.0) * k_g3 * c5_s
            else:
                c5_s = c5_lag
                src_3 = void * (1.0 / 3.0) * kin["k_g2"] * c2_s
            sink_3 = s3_tot * kin["k_s3"]
            c3_s = solve_scalar_3d(2, src_3, sink_3, 0.0, c3_lag)

            src_4 = (
                kin["nu_h2_from_1"] * k1_eff * c1_s
                + void * (kin["y_c2h2"] * kin["k_g2"] * c2_s if config.gas == "methane" else 0.0)
                + s1_tot * kin["nu_h2_surf1"] * kin["k_s1"] * c1_s
                + s2_tot * kin["nu_h2_surf_c2"] * kin["k_s2"] * c2_s
                + s5_tot * kin["k_s5"] * c5_s
                + s3_tot * 3.0 * kin["k_s3"] * c3_s
            )
            c4_s = solve_scalar_3d(3, src_4, np.zeros((nz, ny, nx)), c4_in, c4_lag)
            if use_wall and sv_wall is not None:
                r_c_wall_s = (
                    pw1 * n_c1 * kin["k_s1"] * c1_s
                    + pw2 * 2.0 * kin["k_s2"] * c2_s
                    + pw5 * 2.0 * kin["k_s5"] * c5_s
                    + pw3 * 6.0 * kin["k_s3"] * c3_s
                )
            if use_ext and sv_ext is not None:
                r_ext_flux_s = (
                    u1 * n_c1 * kin["k_s1"] * c1_s
                    + u2 * 2.0 * kin["k_s2"] * c2_s
                    + u5 * 2.0 * kin["k_s5"] * c5_s
                    + u3 * 6.0 * kin["k_s3"] * c3_s
                )
                r_c_ext_s = sv_ext * r_ext_flux_s

        r_c_s = _deposition_rate(terms, kin, n_c1, c1_s, c2_s, c3_s, c5_s, c6=c6_s)
        if has_heavy_pah and (c6_s is None or not np.all(np.isfinite(c6_s))):
            r_c_s = np.full_like(r_c_s, np.nan)
        if is_m8_propane_pah and (cm_s is None or not np.all(np.isfinite(cm_s))):
            r_c_s = np.full_like(r_c_s, np.nan)
        if use_soot and (
            cs_s is None or ns_s is None or not (np.all(np.isfinite(cs_s)) and np.all(np.isfinite(ns_s)))
        ):
            r_c_s = np.full_like(r_c_s, np.nan)
        r_c_unrelaxed = None
        if (
            omega < 1.0
            and all(np.all(np.isfinite(arr)) for arr in (c1_s, c2_s, c3_s, c4_s, c5_s))
            and (not has_heavy_pah or (c6_s is not None and np.all(np.isfinite(c6_s))))
            and (not is_m8_propane_pah or (cm_s is not None and np.all(np.isfinite(cm_s))))
        ):
            terms_eval = _surface_terms(
                config, micro, p_porous, subgrid_mask, half_thick,
                c1_s, c2_s, c3_s, c4_s, c5_s, kin,
                d_eff6_r=d_eff6_r, d_in_tow_6=d_in_tow_6,
            )
            r_c_unrelaxed = _deposition_rate(terms_eval, kin, n_c1, c1_s, c2_s, c3_s, c5_s, c6=c6_s)
            if use_ext and sv_ext is not None:
                if is_m8_propane_pah or is_m6_methane or is_m7_pah:
                    theta_e = m3_lh_site_fraction("m3-lh-pathway", c2_s, c4_s, c5_s, hydrogen_inhibition_scale=h_scale_m6)
                    r_ext_e = sv_ext * kin["i_h2o"] * theta_e * (
                        2.0 * kin["k_s2"] * c2_s
                        + 2.0 * kin["k_s5"] * c5_s
                        + 6.0 * kin["k_s3"] * c3_s
                        + (16.0 * kin["k_s6"] * c6_s if (has_heavy_pah and c6_s is not None and "k_s6" in kin) else 0.0)
                    )
                else:
                    pe1_e, pe2_e, pe5_e, pe3_e = _wall_surface_factors(config, sv_ext, c1_s, c2_s, c3_s, c4_s, c5_s, kin)
                    r_ext_e = (
                        pe1_e * n_c1 * kin["k_s1"] * c1_s
                        + pe2_e * 2.0 * kin["k_s2"] * c2_s
                        + pe5_e * 2.0 * kin["k_s5"] * c5_s
                        + pe3_e * 6.0 * kin["k_s3"] * c3_s
                    )
                r_c_unrelaxed = r_c_unrelaxed + r_ext_e

        lagged_map = {"precursor": c1_lag, "ethylene": c2_lag, "pah": c3_lag, "hydrogen": c4_lag, "acetylene": c5_lag}
        solved_map = {"precursor": c1_s, "ethylene": c2_s, "pah": c3_s, "hydrogen": c4_s, "acetylene": c5_s}
        if has_heavy_pah and c6_lag is not None and c6_s is not None:
            lagged_map["heavyPah"] = c6_lag
            solved_map["heavyPah"] = c6_s
        if is_m8_propane_pah and cm_lag is not None and cm_s is not None:
            lagged_map["methane"] = cm_lag
            solved_map["methane"] = cm_s
        decision = tracker.observe(
            lagged_species=lagged_map,
            solved_species=solved_map,
            deposition_rate=(r_c_s + r_c_ext_s) if (use_ext and r_c_ext_s is not None) else r_c_s,
            linear_residuals=residuals[-1],
            unrelaxed_deposition_rate=r_c_unrelaxed,
        )
        if decision.stop_reason == "non_finite":
            if residuals and not residuals[-1]:
                residuals.pop()
            break
        last_finite = (c1_s, cm_s, c2_s, c3_s, c4_s, c5_s, c6_s, r_c_s, terms, cs_s, ns_s, a_soot_s, r_c_wall_s, r_c_ext_s, r_ext_flux_s, r_soot_c_s)
        if decision.should_stop:
            break
        if omega == 1.0:
            c1_lag, c2_lag, c3_lag, c4_lag, c5_lag = c1_s, c2_s, c3_s, c4_s, c5_s
            if has_heavy_pah and c6_s is not None:
                c6_lag = c6_s
            if is_m8_propane_pah and cm_s is not None:
                cm_lag = cm_s
            if use_soot and cs_s is not None and ns_s is not None:
                cs_lag, ns_lag = cs_s, ns_s
        else:
            one_minus_omega = 1.0 - omega
            c1_lag = omega * c1_s + one_minus_omega * c1_lag
            c2_lag = omega * c2_s + one_minus_omega * c2_lag
            c3_lag = omega * c3_s + one_minus_omega * c3_lag
            c4_lag = omega * c4_s + one_minus_omega * c4_lag
            c5_lag = omega * c5_s + one_minus_omega * c5_lag
            if has_heavy_pah and c6_s is not None and c6_lag is not None:
                c6_lag = omega * c6_s + one_minus_omega * c6_lag
            if is_m8_propane_pah and cm_s is not None and cm_lag is not None:
                cm_lag = omega * cm_s + one_minus_omega * cm_lag
            if use_soot and cs_s is not None and ns_s is not None and cs_lag is not None and ns_lag is not None:
                cs_lag = omega * cs_s + one_minus_omega * cs_lag
                ns_lag = omega * ns_s + one_minus_omega * ns_lag

    # Keep the exact surface linearization used in the final species balance.
    # Recomputing inhibition here would make deposition inconsistent with the carbon
    # removed from the gas phase when the nonlinear H2/precursor ratio is still evolving.
    non_finite_exit = decision is not None and decision.stop_reason == "non_finite"
    if last_finite is not None:
        c1, c_ch4, c2, c3, c4, c5, c6, r_c, terms, c_soot, n_soot, a_soot, r_c_wall, r_c_ext, r_ext_flux, r_soot_c = last_finite
    else:
        zeros = np.zeros((nz, ny, nx), dtype=np.float64)
        c1, c2, c3, c4, c5, r_c = zeros, zeros, zeros, np.where(opaque, 0.0, c4_in), zeros, zeros
        c6 = zeros if has_heavy_pah else None
        c_ch4 = zeros if is_m8_propane_pah else None
        terms = _surface_terms(
            config, micro, p_porous, subgrid_mask, half_thick, c1, c2, c3, c4, c5, kin,
            d_eff6_r=d_eff6_r, d_in_tow_6=d_in_tow_6,
        )
        c_soot = zeros if use_soot else None
        n_soot = zeros if use_soot else None
        a_soot = zeros if use_soot else None
        r_c_wall = zeros if use_wall else None
        r_c_ext = zeros if use_ext else None
        r_ext_flux = zeros if use_ext else None
        r_soot_c = zeros if use_soot else None
    effectiveness = terms["eta2"]
    if micro.microstructure_model == "m7-dual-scale-tow" and "surf2_micro" in terms:
        r_c_micro, r_c_macro, eta_tow = _dual_scale_deposition_split(
            terms, kin, n_c1, c1, c2, c3, c5, r_c, c6=c6,
        )
    else:
        r_c_micro, r_c_macro, eta_tow = None, None, None

    r_c_intrinsic = (
        terms["base1"] * n_c1 * kin["k_s1"] * c1
        + terms["base2"] * 2.0 * kin["k_s2"] * c2
        + terms["base5"] * 2.0 * kin["k_s5"] * c5
        + terms["base3"] * 6.0 * kin["k_s3"] * c3
    )
    if has_heavy_pah and c6 is not None and "base6" in terms and "k_s6" in kin:
        r_c_intrinsic = r_c_intrinsic + terms["base6"] * 16.0 * kin["k_s6"] * c6
    if is_m8_propane_pah and c6 is not None and c_ch4 is not None:
        c_ref_wp = np.maximum(n_c1 * c1 + c_ch4 + 2.0 * (c2 + c5) + 6.0 * c3 + 16.0 * c6, 1.0e-9)
    elif is_m6_propane:
        c_ref_wp = np.maximum(n_c1 * c1 + 2.0 * (c2 + c5) + 6.0 * c3, 1.0e-9)
    elif is_m7_pah and c6 is not None:
        c_ref_wp = np.maximum(c1 + 2.0 * (c2 + c5) + 6.0 * c3 + 16.0 * c6, 1.0e-9)
    else:
        c_ref_wp = np.maximum(c1 + 2.0 * (c2 + c5) + 6.0 * c3, 1.0e-9)
    k_app = np.where(porous_mask, r_c / c_ref_wp, 0.0)
    k_app_intrinsic = np.where(porous_mask, r_c_intrinsic / c_ref_wp, 0.0)
    thiele = np.where(porous_mask, half_thick * np.sqrt(k_app / np.maximum(micro.d_eff[1], 1.0e-10)), 0.0)
    thiele_allocation = np.where(porous_mask, half_thick * np.sqrt(k_app_intrinsic / np.maximum(micro.d_eff[1], 1.0e-10)), 0.0)
    weisz_prater = np.where(
        porous_mask,
        (half_thick ** 2) * r_c / np.maximum(micro.d_eff[1] * c_ref_wp, 1.0e-12),
        0.0,
    )

    total_c_rate = float(np.sum(r_c) * grid.cell_vol)
    overcoat_c_rate = float(np.sum(r_c_ext) * grid.cell_vol) if (use_ext and r_c_ext is not None and not non_finite_exit) else 0.0
    overcoat_deposition_pct = (100.0 * overcoat_c_rate / inlet_c_flux) if (use_ext and inlet_c_flux > 0.0) else 0.0
    wall_c_rate = float(np.sum(r_c_wall) * grid.cell_vol) if (use_wall and r_c_wall is not None and not non_finite_exit) else 0.0
    wall_deposition_pct = (100.0 * wall_c_rate / inlet_c_flux) if (use_wall and inlet_c_flux > 0.0) else 0.0
    if use_soot and not non_finite_exit and c_soot is not None and r_soot_c is not None:
        soot_c_rate = float(np.sum(r_soot_c) * grid.cell_vol)
        soot_c_flux = float(np.sum(q_out_field * c_soot))
        outlet_prec_c_flux = n_c1 * float(np.sum(q_out_field * c1))
        converted_c_flux = max(inlet_c_flux - outlet_prec_c_flux, 0.0)
        converted_c = max(converted_c_flux, 1.0e-18)
        soot_carbon_loss_pct = (100.0 * soot_c_flux / inlet_c_flux) if inlet_c_flux > 0.0 else 0.0
        soot_yield_pct = (100.0 * soot_c_flux / converted_c) if converted_c_flux > 1.0e-12 else 0.0
        peak_soot_area_m_inv = float(np.max(a_soot)) if (a_soot is not None and a_soot.size) else 0.0
    else:
        soot_c_rate = 0.0
        soot_c_flux = 0.0
        converted_c_flux = 0.0
        soot_carbon_loss_pct = 0.0
        soot_yield_pct = 0.0
        peak_soot_area_m_inv = 0.0

    if non_finite_exit:
        byproduct_rate, byproduct_flux = 0.0, 0.0
    else:
        byproduct_rate, byproduct_flux = _byproduct_carbon(
            config, mechanism, kin, void, c2, solve_scalar_3d, grid.cell_vol, q_out_field,
        )
        if not (math.isfinite(byproduct_rate) and math.isfinite(byproduct_flux)):
            byproduct_rate, byproduct_flux = 0.0, 0.0
            non_finite_exit = True
            tracker.stop_reason = "non_finite"
            tracker.converged = False
    ch4_c_flux = 0.0
    outlet_ch4_mol_pct = 0.0
    if is_m8_propane_pah and not non_finite_exit and c6 is not None and c_ch4 is not None:
        ch4_c_flux = float(np.sum(q_out_field * c_ch4))
        pah_flux_mol_s = float(np.sum(q_out_field * c6))
        pah_c_flux = 16.0 * pah_flux_mol_s
        h_in_3d = float(np.sum(q_in_cell[grid.inlet_mask]) * (8.0 * c1_in + 2.0 * c4_in))
        h_out_3d = float(np.sum(q_out_field * (8.0 * c1 + 4.0 * c_ch4 + 4.0 * c2 + 2.0 * c5 + 6.0 * c3 + 10.0 * c6 + 2.0 * c4)))
        h_imbalance_pct = finite_or_none(100.0 * abs(h_in_3d - h_out_3d) / max(h_in_3d, 1.0e-18)) if h_in_3d > 0.0 else None
        if np.any(grid.outlet_mask):
            q_o = q_out_field[grid.outlet_mask]
            w_o = q_o if float(np.sum(q_o)) > 1.0e-18 else np.ones_like(q_o)
            x_inert_in = max(0.0, 1.0 - x_prec_in - x_h2_in)
            c_inert_o = x_inert_in * (p_pa / (R_GAS * np.maximum(T_K[grid.outlet_mask], 250.0))) if x_inert_in > 1.0e-9 else 0.0
            c_tot_o = (c1 + c_ch4 + c2 + c3 + c4 + c5 + c6)[grid.outlet_mask] + c_inert_o
            denom_o = max(float(np.sum(w_o * c_tot_o)), 1.0e-18)
            outlet_pah_ppm = float(np.sum(w_o * c6[grid.outlet_mask]) / denom_o) * 1.0e6
            outlet_ch4_mol_pct = float(np.sum(w_o * c_ch4[grid.outlet_mask]) / denom_o) * 100.0
        else:
            outlet_pah_ppm = 0.0
            outlet_ch4_mol_pct = 0.0
        peak_pah_mol_m3 = float(np.max(c6)) if c6.size else 0.0
    elif is_m7_pah and not non_finite_exit and c6 is not None:
        pah_flux_mol_s = float(np.sum(q_out_field * c6))
        pah_c_flux = 16.0 * pah_flux_mol_s
        h_in_3d = float(np.sum(q_in_cell[grid.inlet_mask]) * (4.0 * c1_in + 2.0 * c4_in))
        h_out_3d = float(np.sum(q_out_field * (4.0 * c1 + 4.0 * c2 + 2.0 * c5 + 6.0 * c3 + 10.0 * c6 + 2.0 * c4)))
        h_imbalance_pct = finite_or_none(100.0 * abs(h_in_3d - h_out_3d) / max(h_in_3d, 1.0e-18)) if h_in_3d > 0.0 else None
        if np.any(grid.outlet_mask):
            q_o = q_out_field[grid.outlet_mask]
            w_o = q_o if float(np.sum(q_o)) > 1.0e-18 else np.ones_like(q_o)
            x_inert_in = max(0.0, 1.0 - x_prec_in - x_h2_in)
            c_inert_o = x_inert_in * (p_pa / (R_GAS * np.maximum(T_K[grid.outlet_mask], 250.0))) if x_inert_in > 1.0e-9 else 0.0
            c_tot_o = (c1 + c2 + c3 + c4 + c5 + c6)[grid.outlet_mask] + c_inert_o
            outlet_pah_ppm = float(np.sum(w_o * c6[grid.outlet_mask]) / max(float(np.sum(w_o * c_tot_o)), 1.0e-18)) * 1.0e6
        else:
            outlet_pah_ppm = 0.0
        peak_pah_mol_m3 = float(np.max(c6)) if c6.size else 0.0
    else:
        pah_flux_mol_s = 0.0
        pah_c_flux = 0.0
        outlet_pah_ppm = 0.0
        peak_pah_mol_m3 = 0.0
        h_imbalance_pct = None

    outlet_c_flux = byproduct_flux + pah_c_flux + float(np.sum(q_out_field * (n_c1 * c1 + 2.0 * c2 + 6.0 * c3 + 2.0 * c5)))
    if is_m8_propane_pah:
        outlet_c_flux = outlet_c_flux + ch4_c_flux
    efficiency = (total_c_rate / max(inlet_c_flux, 1.0e-15)) if inlet_c_flux > 0 else 0.0
    inst_imbalance_pct = (
        None if non_finite_exit or inlet_c_flux <= 0.0
        else finite_or_none(
            100.0 * abs(
                (inlet_c_flux - outlet_c_flux - total_c_rate - overcoat_c_rate - wall_c_rate - soot_c_flux)
                if use_ext
                else (inlet_c_flux - outlet_c_flux - total_c_rate - wall_c_rate - soot_c_flux)
            ) / inlet_c_flux
        )
    )
    convergence = tracker.to_step_dict(instantaneous_carbon_imbalance_pct=inst_imbalance_pct)

    return SpeciesResult(
        c1=c1,
        c2=c2,
        c3=c3,
        c4=c4,
        r_c=r_c,
        thiele=thiele,
        weisz_prater=weisz_prater,
        inlet_c_flux=inlet_c_flux,
        total_c_rate=total_c_rate,
        carbon_efficiency=efficiency,
        effectiveness=effectiveness,
        c5=c5,
        thiele_allocation=thiele_allocation,
        byproduct_c_rate=byproduct_rate, byproduct_c_flux=byproduct_flux,
        outlet_c_flux=outlet_c_flux,
        residuals=residuals,
        convergence=convergence,
        instantaneous_carbon_imbalance_pct=inst_imbalance_pct,
        inlet_vol_flow_m3_s=q_in_total,
        discrete_inlet_c_flux=discrete_inlet_c_flux,
        effective_flow_slm=flow_slm,
        c_soot=c_soot,
        n_soot=n_soot,
        r_c_wall=r_c_wall,
        wall_c_rate=wall_c_rate,
        soot_c_rate=soot_c_rate,
        soot_c_flux=soot_c_flux,
        converted_c_flux=converted_c_flux,
        soot_carbon_loss_pct=soot_carbon_loss_pct,
        soot_yield_pct=soot_yield_pct,
        wall_deposition_pct=wall_deposition_pct,
        peak_soot_area_m_inv=peak_soot_area_m_inv,
        r_c_micro=r_c_micro,
        r_c_macro=r_c_macro,
        eta_tow=eta_tow,
        c6=c6,
        pah_c_flux=pah_c_flux,
        pah_flux_mol_s=pah_flux_mol_s,
        outlet_pah_ppm=outlet_pah_ppm,
        peak_pah_mol_m3=peak_pah_mol_m3,
        h_imbalance_pct=h_imbalance_pct,
        c_ch4=c_ch4,
        ch4_c_flux=ch4_c_flux,
        outlet_ch4_mol_pct=outlet_ch4_mol_pct,
        r_wall_flux_m2=r_ext_flux if use_ext else None,
        r_c_overcoat=r_c_ext,
        overcoat_c_rate=overcoat_c_rate,
        overcoat_deposition_pct=overcoat_deposition_pct,
    )


def compute_net_molar_source(
    config: Config,
    grid: CylindricalGrid | CartesianGrid3D,
    micro: FeltMicrostructure,
    T_K: np.ndarray,
    j_mag: np.ndarray,
    spec_res: SpeciesResult,
    sv_ext: np.ndarray | None = None,
) -> np.ndarray:
    """Compute exact net gas molar generation rate n_dot_net [mol/(m^3*s)] for M4-P1 Stefan flow.

    Matches solver_species stoichiometries term-for-term (methane & propane gas + surface steps)
    and applies the mandatory Darcy-percolation gate inside porous regions so closed/impermeable
    crust cells never suffer pressure blowups.
    """
    if config.gas == "argon":
        return np.zeros_like(T_K, dtype=np.float64)
    if config.gas == "methane" and is_m9_methane_kinetics(config.kineticsModel):
        return _compute_m9_methane_net_molar_source(config, grid, micro, T_K, j_mag, spec_res, sv_ext=sv_ext)
    if config.gas == "propane" and is_m9_propane_2tier_kinetics(config.kineticsModel):
        return _compute_m9_propane_net_molar_source(config, grid, micro, T_K, j_mag, spec_res, sv_ext=sv_ext)

    opaque = (
        (grid.region == SOLID_GRAPHITE)
        | (grid.region == HEATER)
        | (grid.region == SUSCEPTOR)
        | (grid.region == ELECTRODE_TOP)
        | (grid.region == ELECTRODE_BOT)
        | (grid.region == OUTSIDE)
    )
    porous = grid.region == POROUS
    void = _gas_void_fraction(grid.region, grid.porous_frac, micro.eps, grid.solid_frac)
    kin = _reaction_rates(config, T_K, micro, j_mag, porous)
    p_porous = np.where(porous, grid.porous_frac * micro.s_v * kin["i_h2o"] * kin["f_ecvi"], 0.0)
    subgrid_mask = _tube_subgrid_mask(config, grid)
    half_thick = max(grid.layer_thickness_m * 0.5, 0.002)

    c1 = spec_res.c1
    c_ch4 = spec_res.c_ch4 if spec_res.c_ch4 is not None else np.zeros_like(c1)
    c2 = spec_res.c2
    c3 = spec_res.c3
    c4 = spec_res.c4
    c5 = spec_res.c5 if spec_res.c5 is not None else np.zeros_like(c1)
    c6 = spec_res.c6 if spec_res.c6 is not None else np.zeros_like(c1)

    is_m6_propane = config.gas == "propane" and is_m6_propane_kinetics(config.kineticsModel)
    is_m8_propane_pah = config.gas == "propane" and is_m8_propane_pah_kinetics(config.kineticsModel)
    is_m6_methane = config.gas == "methane" and is_m6_methane_kinetics(config.kineticsModel)
    is_m7_pah = config.gas == "methane" and is_m7_pah_kinetics(config.kineticsModel)

    d_eff6_r: np.ndarray | None = None
    d_in_tow_6: np.ndarray | None = None
    if is_m7_pah or is_m8_propane_pah:
        d_mol6, d_eff6_r, _ = m7_pyrene_diffusivity(config, micro, T_K)
        if micro.microstructure_model == "m7-dual-scale-tow":
            d_in_tow_6 = m7_pyrene_in_tow_diffusivity(micro, d_mol6, T_K)

    x_prec_in = config.fraction / 100.0
    x_h2_in = (1.0 - x_prec_in) if config.carrier == "hydrogen" else 0.0
    terms = _surface_terms(
        config, micro, p_porous, subgrid_mask, half_thick, c1, c2, c3, c4, c5, kin,
        d_eff6_r=d_eff6_r, d_in_tow_6=d_in_tow_6,
    )

    use_wall = config.wallReactionMode == "graphite-wall"
    sv_wall = (
        (m6_wall_sv_3d(grid) if isinstance(grid, CartesianGrid3D) else m6_wall_sv_2d(grid)) * void
        if use_wall
        else None
    )
    if use_wall and sv_wall is not None:
        pw1, pw2, pw5, pw3 = _wall_surface_factors(config, sv_wall, c1, c2, c3, c4, c5, kin)
        s1_tot = terms["surf1"] + pw1
        s2_tot = terms["surf2"] + pw2
        s3_tot = terms["surf3"] + pw3
        s6_tot = (terms["surf6"] + pw3) if ("surf6" in terms) else None
    else:
        s1_tot, s2_tot, s3_tot = terms["surf1"], terms["surf2"], terms["surf3"]
        s6_tot = terms["surf6"] if ("surf6" in terms) else None

    dn_soot: np.ndarray | float = 0.0
    dn_g4: np.ndarray | float = 0.0
    dn_s6: np.ndarray | float = 0.0
    if is_m8_propane_pah:
        t_clip = np.clip(T_K, 280.0, 2600.0)
        cold_gate = np.where(t_clip > M8_COLD_CUTOFF_K, 1.0, 0.0)
        k1_eff = void * kin["k_g1"]
        f_ch4 = m8_propane_f_ch4(kin["f_ch4_pure"], T_K, config.pressure, c1, c_ch4, c2, c5, c3, c6, x_h2_in)
        feed_ratio = x_h2_in / max(x_prec_in, 1.0e-12)
        i_h2_feed_hom = m6_gri_h2_inhibition(T_K, config.pressure, feed_ratio)
        i_h2_ch4_act = _creck_methane_activation_h2_inhibition(T_K, c4, c_ch4)
        if use_wall and sv_wall is not None:
            act_scale_wall = float(np.clip(getattr(config, "methaneActivationScale", 1.0), 0.0, 10.0))
            k_ch4_wall = m6_methane_activation_velocity(T_K, activation_scale=act_scale_wall, kinetics_model=config.kineticsModel) * sv_wall
        else:
            k_ch4_wall = 0.0
        k_ch4_eff = void * kin["k_ch4"] * i_h2_feed_hom + (grid.porous_frac * kin["k_ch4_surface"] + k_ch4_wall) * i_h2_ch4_act
        k_g2a = kin["k_g2a"]
        k_g2b = m8_propane_k2b_rate(kin["k_g2b_pure"], T_K, config.pressure, c1, c_ch4, c2, c5, c3, c6)
        k_g3 = m6_norinaga_aromatization_rate(t_clip, config.pressure, c5) * cold_gate
        dn_g1 = (1.5 - 0.5 * f_ch4) * k1_eff * c1 + 0.5 * k_ch4_eff * c_ch4
        dn_g2 = void * (k_g2a + (1.0 / 3.0) * k_g2b) * c2
        dn_g3 = -(2.0 / 3.0) * void * k_g3 * c5
        c_tot_id = (config.pressure * 1000.0) / (R_GAS * t_clip)
        x_h2_loc = np.clip(c4 / np.maximum(c_tot_id, 1.0e-12), 0.0, 0.95)
        f_h2_c6 = m7_creck_c6_h2_inhibition(t_clip, config.pressure, x_h2_loc)
        k_g4_self = m7_creck_c6_base_rate(t_clip, config.pressure) * f_h2_c6 * cold_gate
        k_bi_eff = m7_creck_haca_rate(t_clip) * np.minimum(f_h2_c6, 1.0) * cold_gate
        k_g4a = k_g4_self + k_bi_eff * np.maximum(c5, 0.0)
        k_g4b = 5.0 * k_bi_eff * np.maximum(c3, 0.0)
        dn_g4 = void * (0.5 * k_g4a * c3 - 0.5 * k_g4b * c5)
        if s6_tot is not None and "k_s6" in kin:
            dn_s6 = s6_tot * 4.0 * kin["k_s6"] * c6
        if spec_res.c_soot is not None and spec_res.n_soot is not None:
            soot_gas_void = np.where(porous | opaque, 0.0, void)
            h_scale = float(np.clip(config.hydrogenInhibitionScale, 0.1, 10.0))
            theta_s = m3_lh_site_fraction("m3-lh-pathway", c2, c4, c5, hydrogen_inhibition_scale=h_scale)
            _, _, k_c3_soot, _, a_soot, _ = m6_soot_terms(T_K, spec_res.c_soot, spec_res.n_soot, soot_gas_void, theta_s, kin["k_s3"])
            k_c6_dim = soot_gas_void * m7_pyrene_dimerization_rate(t_clip) * cold_gate * np.maximum(c6, 0.0)
            k_c6_cond = soot_gas_void * theta_s * kin["k_s6"] * a_soot
            dn_soot = 2.0 * k_c3_soot * c3 + 4.0 * (k_c6_dim + k_c6_cond) * c6
    elif is_m6_propane:
        k1_eff = void * kin["k_g1"]
        k_g2a = kin["k_g2a"]
        k_g2b = m6_propane_k2b_rate(kin["k_g2b_pure"], T_K, config.pressure, c1, c2, c3, c5)
        k_g3 = m6_propane_norinaga_k3_rate(T_K, config.pressure, c5)
        dn_g1 = 1.5 * k1_eff * c1
        dn_g2 = 1.0 * void * k_g2a * c2 + (1.0 / 3.0) * void * k_g2b * c2
        dn_g3 = -(2.0 / 3.0) * void * k_g3 * c5
    elif is_m6_methane:
        feed_ratio = x_h2_in / max(x_prec_in, 1.0e-12)
        i_h2_feed_hom = m6_gri_h2_inhibition(T_K, config.pressure, feed_ratio)
        i_h2_surf_act = _creck_methane_activation_h2_inhibition(T_K, c4, c1)
        if use_wall and sv_wall is not None:
            act_scale_wall = float(np.clip(getattr(config, "methaneActivationScale", 1.0), 0.0, 10.0))
            k_g1_wall = m6_methane_activation_velocity(T_K, activation_scale=act_scale_wall, kinetics_model=config.kineticsModel) * sv_wall
        else:
            k_g1_wall = 0.0
        k1_eff = void * kin["k_g1"] * i_h2_feed_hom + (grid.porous_frac * kin["k_g1_surface"] + k_g1_wall) * i_h2_surf_act
        dn_g1 = (kin["nu_c2_from_1"] + kin["nu_h2_from_1"] - 1.0) * k1_eff * c1
        dn_g2 = void * kin["y_c2h2"] * kin["k_g2"] * c2
        k_g3 = m6_norinaga_aromatization_rate(T_K, config.pressure, c5)
        dn_g3 = -(2.0 / 3.0) * void * k_g3 * c5
        if spec_res.c_soot is not None and spec_res.n_soot is not None:
            soot_gas_void = np.where(porous | opaque, 0.0, void)
            h_scale = float(np.clip(config.hydrogenInhibitionScale, 0.1, 10.0))
            theta_s = m3_lh_site_fraction("m3-lh-pathway", c2, c4, c5, hydrogen_inhibition_scale=h_scale)
            _, _, k_c3_soot, _, _, _ = m6_soot_terms(T_K, spec_res.c_soot, spec_res.n_soot, soot_gas_void, theta_s, kin["k_s3"])
            dn_soot = 2.0 * k_c3_soot * c3
    elif is_m7_pah:
        feed_ratio = x_h2_in / max(x_prec_in, 1.0e-12)
        i_h2_feed_hom = m6_gri_h2_inhibition(T_K, config.pressure, feed_ratio)
        i_h2_surf_act = _creck_methane_activation_h2_inhibition(T_K, c4, c1)
        if use_wall and sv_wall is not None:
            act_scale_wall = float(np.clip(getattr(config, "methaneActivationScale", 1.0), 0.0, 10.0))
            k_g1_wall = m6_methane_activation_velocity(T_K, activation_scale=act_scale_wall, kinetics_model=config.kineticsModel) * sv_wall
        else:
            k_g1_wall = 0.0
        k1_eff = void * kin["k_g1"] * i_h2_feed_hom + (grid.porous_frac * kin["k_g1_surface"] + k_g1_wall) * i_h2_surf_act
        dn_g1 = (kin["nu_c2_from_1"] + kin["nu_h2_from_1"] - 1.0) * k1_eff * c1
        dn_g2 = void * kin["y_c2h2"] * kin["k_g2"] * c2
        k_g3 = m6_norinaga_aromatization_rate(T_K, config.pressure, c5)
        dn_g3 = -(2.0 / 3.0) * void * k_g3 * c5
        t_clip = np.clip(T_K, 280.0, 2600.0)
        c_tot_id = (config.pressure * 1000.0) / (R_GAS * t_clip)
        x_h2_loc = np.clip(c4 / np.maximum(c_tot_id, 1.0e-12), 0.0, 0.95)
        f_h2_c6 = m7_creck_c6_h2_inhibition(t_clip, config.pressure, x_h2_loc)
        k_g4_self = m7_creck_c6_base_rate(t_clip, config.pressure) * f_h2_c6
        k_bi_eff = m7_creck_haca_rate(t_clip) * np.minimum(f_h2_c6, 1.0)
        k_g4a = k_g4_self + k_bi_eff * np.maximum(c5, 0.0)
        k_g4b = 5.0 * k_bi_eff * np.maximum(c3, 0.0)
        dn_g4 = void * (0.5 * k_g4a * c3 - 0.5 * k_g4b * c5)
        if s6_tot is not None and "k_s6" in kin:
            dn_s6 = s6_tot * 4.0 * kin["k_s6"] * c6
        if spec_res.c_soot is not None and spec_res.n_soot is not None:
            soot_gas_void = np.where(porous | opaque, 0.0, void)
            h_scale = float(np.clip(config.hydrogenInhibitionScale, 0.1, 10.0))
            theta_s = m3_lh_site_fraction("m3-lh-pathway", c2, c4, c5, hydrogen_inhibition_scale=h_scale)
            _, _, k_c3_soot, _, a_soot, _ = m6_soot_terms(T_K, spec_res.c_soot, spec_res.n_soot, soot_gas_void, theta_s, kin["k_s3"])
            k_c6_dim = soot_gas_void * m7_pyrene_dimerization_rate(t_clip) * np.maximum(c6, 0.0)
            k_c6_cond = soot_gas_void * theta_s * kin["k_s6"] * a_soot
            dn_soot = 2.0 * k_c3_soot * c3 + 4.0 * (k_c6_dim + k_c6_cond) * c6
    elif config.gas == "propane":
        k1_eff = (void * kin["k_g1"] + grid.porous_frac * kin["k_g1_surface"]) / (1.0 + 2.2 * c4)
        dn_g1 = (kin["nu_c2_from_1"] + kin["nu_h2_from_1"] - 1.0) * k1_eff * c1
        dn_g2 = -(2.0 / 3.0) * void * kin["k_g2"] * c2
        dn_g3 = 0.0
    else:
        feed_ratio = x_h2_in / max(x_prec_in, 1.0e-12)
        i_h2_feed_hom = _gri_methane_feed_h2_inhibition(T_K, config.pressure, feed_ratio)
        i_h2_surf_act = _creck_methane_activation_h2_inhibition(T_K, c4, c1)
        if use_wall and sv_wall is not None:
            act_scale_wall = float(np.clip(getattr(config, "methaneActivationScale", 1.0), 0.0, 10.0))
            k_g1_wall = m6_methane_activation_velocity(T_K, activation_scale=act_scale_wall, kinetics_model=config.kineticsModel) * sv_wall
            k1_eff = void * kin["k_g1"] * i_h2_feed_hom + (grid.porous_frac * kin["k_g1_surface"] + k_g1_wall) * i_h2_surf_act
        else:
            k1_eff = void * kin["k_g1"] * i_h2_feed_hom + grid.porous_frac * kin["k_g1_surface"] * i_h2_surf_act
        dn_g1 = (kin["nu_c2_from_1"] + kin["nu_h2_from_1"] - 1.0) * k1_eff * c1
        dn_g2 = void * kin["y_c2h2"] * kin["k_g2"] * c2
        k_g3 = _norinaga_c2h2_aromatic_rate(T_K, config.pressure, c5)
        dn_g3 = -(2.0 / 3.0) * void * k_g3 * c5

    dn_s1 = s1_tot * (kin["nu_h2_surf1"] - 1.0) * kin["k_s1"] * c1
    dn_s2 = s2_tot * (kin["nu_h2_surf_c2"] - 1.0) * kin["k_s2"] * c2
    dn_s5 = 0.0
    dn_s3 = s3_tot * 2.0 * kin["k_s3"] * c3

    n_dot = dn_g1 + dn_g2 + dn_g3 + dn_g4 + dn_s1 + dn_s2 + dn_s5 + dn_s3 + dn_s6 + dn_soot

    # Mandatory Darcy-percolation gate: g = (k_eff / (k_eff + 1e-10)) * smoothstep(eps, eps_close + 0.01, 0.04)
    k_eff_dir = micro.kappa
    if micro.kappa_radial is not None and micro.kappa_axial is not None:
        k_eff_dir = np.maximum(micro.kappa_radial, micro.kappa_axial)
    if micro.kappa_theta is not None:
        k_eff_dir = np.maximum(k_eff_dir, micro.kappa_theta)
    eps_close = stefan_percolation_porosity(config.microstructureModel, config.fiberOrientation)
    darcy_gate = k_eff_dir / (k_eff_dir + 1.0e-10)
    if (
        micro.microstructure_model == "m7-dual-scale-tow"
        and micro.eps_macro is not None
        and micro.dual_part is not None
    ):
        perc_gate = smoothstep_closure_gate(micro.eps_macro, micro.dual_part.eps_macro_closed + 0.01, 0.04)
    else:
        perc_gate = smoothstep_closure_gate(micro.eps, eps_close + 0.01, 0.04)
    porous_gate = np.where(porous, darcy_gate * perc_gate, 1.0)
    if sv_ext is not None:
        if is_m8_propane_pah:
            h_scale_ext = float(np.clip(config.hydrogenInhibitionScale, 0.1, 10.0))
            theta_e = m3_lh_site_fraction("m3-lh-pathway", c2, c4, c5, hydrogen_inhibition_scale=h_scale_ext)
            pe = sv_ext * kin["i_h2o"] * theta_e
            dn_ext = pe * (
                (kin["nu_h2_surf_c2"] - 1.0) * kin["k_s2"] * c2
                + 2.0 * kin["k_s3"] * c3
                + (4.0 * kin["k_s6"] * c6 if "k_s6" in kin else 0.0)
            )
        else:
            pe1, pe2, _pe5, pe3 = _wall_surface_factors(config, sv_ext, c1, c2, c3, c4, c5, kin)
            dn_ext = (
                pe1 * (kin["nu_h2_surf1"] - 1.0) * kin["k_s1"] * c1
                + pe2 * (kin["nu_h2_surf_c2"] - 1.0) * kin["k_s2"] * c2
                + pe3 * 2.0 * kin["k_s3"] * c3
            )
            if is_m7_pah and "k_s6" in kin:
                dn_ext = dn_ext + pe3 * 4.0 * kin["k_s6"] * c6
        return np.where(opaque | grid.outlet_mask, 0.0, n_dot * porous_gate + dn_ext)
    return np.where(opaque | grid.outlet_mask, 0.0, n_dot * porous_gate)


def compute_c_sum_over_c_ideal(
    config: Config,
    grid: CylindricalGrid | CartesianGrid3D,
    micro: FeltMicrostructure,
    T_K: np.ndarray,
    spec_res: SpeciesResult,
) -> dict[str, float | None]:
    """Compute thermodynamic molar density consistency diagnostic c_sum / c_ideal."""
    p_pa = config.pressure * 1000.0
    c_ideal = p_pa / (R_GAS * np.maximum(T_K, 250.0))
    c5 = spec_res.c5 if spec_res.c5 is not None else np.zeros_like(spec_res.c1)
    c_sum = spec_res.c1 + spec_res.c2 + spec_res.c3 + spec_res.c4 + c5
    if spec_res.c_a2 is not None:
        c_sum = c_sum + spec_res.c_a2
    if spec_res.c6 is not None:
        c_sum = c_sum + spec_res.c6
    if spec_res.c_ch4 is not None:
        c_sum = c_sum + spec_res.c_ch4
    x_prec_in = 0.0 if config.gas == "argon" else config.fraction / 100.0
    x_h2_in = (1.0 - x_prec_in) if config.carrier == "hydrogen" else 0.0
    x_inert = max(0.0, 1.0 - x_prec_in - x_h2_in)
    if x_inert < 1.0e-6:
        ratio = c_sum / np.maximum(c_ideal, 1.0e-12)
    else:
        ratio = (c_sum + x_inert * c_ideal) / np.maximum(c_ideal, 1.0e-12)

    opaque = (
        (grid.region == SOLID_GRAPHITE)
        | (grid.region == HEATER)
        | (grid.region == SUSCEPTOR)
        | (grid.region == ELECTRODE_TOP)
        | (grid.region == ELECTRODE_BOT)
        | (grid.region == OUTSIDE)
    )
    eps_close = stefan_percolation_porosity(config.microstructureModel, config.fiberOrientation)
    open_felt = (grid.region == POROUS) & (micro.eps > eps_close + 0.005) & (~opaque)
    active = ~opaque
    return {
        "openFeltMean": finite_or_none(float(np.mean(ratio[open_felt]))) if np.any(open_felt) else None,
        "activeMean": finite_or_none(float(np.mean(ratio[active]))) if np.any(active) else None,
    }


# =============================================================================
# PHASE M9 SHARED 2-TIER PAH + LINEAR GRAPHITIC SOOT SOLVERS (M9-A & M9-B)
# =============================================================================

def _m9_pyrolytic_soot_terms(
    T_K: np.ndarray,
    cs_lag: np.ndarray,
    ns_lag: np.ndarray,
    soot_gas_void: np.ndarray,
    theta: np.ndarray,
    k_s5: np.ndarray,
    k_s3: np.ndarray,
    k_s_a2: np.ndarray,
    k_s6: np.ndarray,
    *,
    cs_thresh: float = 1.0e-18,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Linear graphitic area-proportional soot growth (ZERO LLJ sqrt(A_s)) + LLJ Brownian coagulation."""
    T = np.clip(np.asarray(T_K, dtype=np.float64), 280.0, 2600.0)
    cs_pos = np.maximum(cs_lag, 0.0)
    ns_pos = np.maximum(ns_lag, 0.0)
    has_soot = (cs_pos > cs_thresh) & (ns_pos > 1.0e-24) & (soot_gas_void > 0.0)
    as_pref = ((math.pi * N_AVOGADRO) ** (1.0 / 3.0)) * ((6.0 * M_CARBON_KG_MOL / LLJ_RHO_SOOT) ** (2.0 / 3.0))
    a_soot = np.where(
        has_soot,
        as_pref * np.power(np.maximum(cs_pos, 1.0e-30), 2.0 / 3.0) * np.power(np.maximum(ns_pos, 1.0e-30), 1.0 / 3.0),
        0.0,
    )
    k_c5_grw = soot_gas_void * theta * k_s5 * a_soot
    k_c3_soot = soot_gas_void * theta * k_s3 * a_soot
    k_ca2_soot = soot_gas_void * theta * k_s_a2 * a_soot
    k_c6_cond = soot_gas_void * theta * k_s6 * a_soot
    coag_pref = (
        2.0 * LLJ_CA_COAG
        * ((6.0 * M_CARBON_KG_MOL / (math.pi * LLJ_RHO_SOOT)) ** (1.0 / 6.0))
        * np.sqrt(6.0 * K_BOLTZMANN * T / LLJ_RHO_SOOT)
        * (N_AVOGADRO ** (5.0 / 6.0))
    )
    k_coag_lin = np.where(
        has_soot,
        soot_gas_void * coag_pref * np.power(np.maximum(cs_pos, 1.0e-30), 1.0 / 6.0) * np.power(np.maximum(ns_pos, 1.0e-30), 5.0 / 6.0),
        0.0,
    )
    return k_c5_grw, k_c3_soot, k_ca2_soot, k_c6_cond, k_coag_lin, a_soot


def _m9_methane_surface_terms(
    config: Config,
    micro: FeltMicrostructure,
    p_porous: np.ndarray,
    subgrid_mask: np.ndarray,
    half_thick: float,
    c2: np.ndarray,
    c4: np.ndarray,
    c5: np.ndarray,
    ks_c1: np.ndarray,
    ks2: np.ndarray,
    ks5: np.ndarray,
    ks3: np.ndarray,
    ks_a2: np.ndarray,
    ks6: np.ndarray,
    i_h2o: float,
    f_ecvi: np.ndarray,
    d_c1_r: np.ndarray,
    d_a2_r: np.ndarray,
    d_6_r: np.ndarray,
    d_tow_c1: np.ndarray | None,
    d_tow_a2: np.ndarray | None,
    d_tow_6: np.ndarray | None,
) -> dict[str, np.ndarray]:
    """Compute exact 6-species surface factors (CH4, C2H4, C2H2, C6H6, C10H8, C16H10) for M9-A."""
    h_scale = float(np.clip(config.hydrogenInhibitionScale, 0.1, 10.0))
    theta = m3_lh_site_fraction("m3-lh-pathway", c2, c4, c5, hydrogen_inhibition_scale=h_scale)
    ones = np.ones_like(theta)
    d_sub = micro.d_eff_radial if micro.d_eff_radial is not None else micro.d_eff

    if (
        micro.microstructure_model == "m7-dual-scale-tow"
        and micro.dual_geom is not None
        and micro.dual_part is not None
        and micro.d_in_tow_trans is not None
    ):
        geom, part = micro.dual_geom, micro.dual_part
        d_tow = micro.d_in_tow_trans
        l_tow = part.l_tow_m
        scale_p = np.where(micro.s_v > 1.0e-12, p_porous / np.maximum(micro.s_v, 1.0e-18), 0.0)
        p_mic = scale_p * geom["sv_micro_open"]
        p_mac = scale_p * geom["sv_macro_open"]
        act = (part.v_tow > 1.0e-9) & (geom["sv_in_tow_open"] > 1.0e-12)

        def b_dual(ks: np.ndarray, inh: np.ndarray, ds: np.ndarray, dt: np.ndarray):
            if np.any(act):
                k_in = geom["sv_in_tow_open"] * inh * i_h2o * f_ecvi * ks
                phi = np.where(act, l_tow * np.sqrt(np.maximum(k_in, 0.0) / np.maximum(dt, 1.0e-12)), 0.0)
                et = np.clip(np.where(act & (phi > 1.0e-8), np.tanh(phi) / np.maximum(phi, 1.0e-12), 1.0), 0.0, 1.0)
            else:
                et = np.ones_like(ks)
            k_app = (geom["sv_micro_open"] * et + geom["sv_macro_open"]) * inh * i_h2o * f_ecvi * ks
            _, e_tube = _effectiveness_factor(k_app, ds * config.diffusivityRadial, half_thick, subgrid_mask)
            bm = p_mic * et * inh
            bM = p_mac * inh
            bt = bm + bM
            return bt * e_tube, e_tube, bt, bm * e_tube, bM * e_tube, et, p_mic * inh * e_tube

        s1, e1, b1, s1m, s1M, et1, s1u = b_dual(ks_c1, ones, d_c1_r, d_tow_c1 if d_tow_c1 is not None else d_tow[0])
        s2, e2, b2, s2m, s2M, et2, s2u = b_dual(ks2, theta, d_sub[1], d_tow[1])
        s5, e5, b5, s5m, s5M, et5, s5u = b_dual(ks5, theta, d_sub[4], d_tow[4])
        s3, e3, b3, s3m, s3M, et3, s3u = b_dual(ks3, theta, d_sub[2], d_tow[2])
        sa2, ea2, ba2, sa2m, sa2M, eta2, sa2u = b_dual(ks_a2, theta, d_a2_r, d_tow_a2 if d_tow_a2 is not None else d_tow[2])
        s6, e6, b6, s6m, s6M, et6, s6u = b_dual(ks6, theta, d_6_r, d_tow_6 if d_tow_6 is not None else d_tow[2])
        return {
            "theta": theta,
            "surf_c1": s1, "surf2": s2, "surf5": s5, "surf3": s3, "surf_a2": sa2, "surf6": s6,
            "base_c1": b1, "base2": b2, "base5": b5, "base3": b3, "base_a2": ba2, "base6": b6,
            "eta2": e2, "eta_tow_2": et2,
            "surf_c1_micro": s1m, "surf2_micro": s2m, "surf5_micro": s5m, "surf3_micro": s3m, "surf_a2_micro": sa2m, "surf6_micro": s6m,
            "surf_c1_macro": s1M, "surf2_macro": s2M, "surf5_macro": s5M, "surf3_macro": s3M, "surf_a2_macro": sa2M, "surf6_macro": s6M,
            "sc1_mic_unth": s1u, "s2_mic_unth": s2u, "s5_mic_unth": s5u, "s3_mic_unth": s3u, "sa2_mic_unth": sa2u, "s6_mic_unth": s6u,
        }

    def b_single(ks: np.ndarray, inh: np.ndarray, ds: np.ndarray):
        k_app = micro.s_v * inh * i_h2o * f_ecvi * ks
        _, eta = _effectiveness_factor(k_app, ds * config.diffusivityRadial, half_thick, subgrid_mask)
        base = p_porous * inh
        return base * eta, eta, base

    s1, _, b1 = b_single(ks_c1, ones, d_c1_r)
    s2, e2, b2 = b_single(ks2, theta, d_sub[1])
    s5, _, b5 = b_single(ks5, theta, d_sub[4])
    s3, _, b3 = b_single(ks3, theta, d_sub[2])
    sa2, _, ba2 = b_single(ks_a2, theta, d_a2_r)
    s6, _, b6 = b_single(ks6, theta, d_6_r)
    return {
        "theta": theta,
        "surf_c1": s1, "surf2": s2, "surf5": s5, "surf3": s3, "surf_a2": sa2, "surf6": s6,
        "base_c1": b1, "base2": b2, "base5": b5, "base3": b3, "base_a2": ba2, "base6": b6,
        "eta2": e2,
    }


def _solve_m9_methane_species(
    is_3d: bool,
    config: Config,
    grid: CylindricalGrid | CartesianGrid3D,
    gas: GasMixtureFields,
    micro: FeltMicrostructure,
    T_K: np.ndarray,
    vel_tuple: tuple[np.ndarray, ...],
    j_mag: np.ndarray,
    *,
    picard_iters: int = 5,
    cancel_event: threading.Event | None = None,
    effective_flow_slm: float | None = None,
    sv_ext: np.ndarray | None = None,
    choke_scales: dict[str, np.ndarray] | None = None,
) -> SpeciesResult:
    """2D-RZ & 3D FVM solver for canonical Phase M9-A (`m9-methane-creck-pah`)."""
    shape = grid.region.shape
    opaque = (
        (grid.region == SOLID_GRAPHITE)
        | (grid.region == HEATER)
        | (grid.region == SUSCEPTOR)
        | (grid.region == ELECTRODE_TOP)
        | (grid.region == ELECTRODE_BOT)
        | (grid.region == OUTSIDE)
    )
    porous_mask = grid.region == POROUS
    void = _gas_void_fraction(grid.region, grid.porous_frac, micro.eps, grid.solid_frac)

    p_pa = config.pressure * 1000.0
    if np.any(grid.inlet_mask):
        t_in_vals = T_K[grid.inlet_mask]
        if float(np.max(t_in_vals) - np.min(t_in_vals)) == 0.0:
            t_in_k = float(np.mean(t_in_vals))
        elif not is_3d:
            in_areas = inlet_face_areas(config, grid)
            t_in_k = float(np.sum(in_areas) / np.sum(in_areas / np.maximum(t_in_vals, 1.0)))
        else:
            t_in_k = float(t_in_vals.size / np.sum(1.0 / np.maximum(t_in_vals, 1.0)))
    else:
        t_in_k = 300.0
    x_prec_in = 0.0 if config.gas == "argon" else config.fraction / 100.0
    x_h2_in = (1.0 - x_prec_in) if config.carrier == "hydrogen" else 0.0
    c_tot_in = p_pa / (R_GAS * t_in_k)
    c1_in = x_prec_in * c_tot_in
    c4_in = x_h2_in * c_tot_in
    flow_slm = float(effective_flow_slm) if effective_flow_slm is not None else resolve_inlet_flow_slm(config, grid, t_in_k)[0]
    inlet_c_flux = slm_to_carbon_molar_flow(flow_slm, config.gas, config.fraction)
    q_in_total = slm_to_actual_volumetric_flow(flow_slm, p_pa, t_in_k)

    if config.gas == "argon" or config.fraction <= 0.0:
        z = np.zeros(shape, dtype=np.float64)
        return SpeciesResult(
            z, z, z, np.where(grid.region == OUTSIDE, 0.0, c4_in), z, z, z, 0.0, 0.0, 0.0,
            convergence=make_no_reaction_record(config.speciesConvergenceMode),
            instantaneous_carbon_imbalance_pct=None,
            inlet_vol_flow_m3_s=q_in_total,
            discrete_inlet_c_flux=0.0,
            effective_flow_slm=flow_slm,
            c_a2=z,
            outlet_light_pah_ppm=0.0,
            peak_light_pah_mol_m3=0.0,
            light_pah_carbon_flux=0.0,
            r_wall_flux_m2=z,
        )

    if is_3d:
        assert isinstance(grid, CartesianGrid3D)
        nz, ny, nx = shape
        ux, uy, uz = vel_tuple
        ax, ay, az = grid.dy * grid.dz, grid.dx * grid.dz, grid.dx * grid.dy
        fx_o = opaque[:, :, :-1] | opaque[:, :, 1:]
        fy_o = opaque[:, :-1, :] | opaque[:, 1:, :]
        fz_o = opaque[:-1, :, :] | opaque[1:, :, :]
        q_x = np.where(fx_o, 0.0, ux * ax)
        q_y = np.where(fy_o, 0.0, uy * ay)
        q_z = np.where(fz_o, 0.0, uz * az)
        div_q = np.zeros(shape, dtype=np.float64)
        div_q[:, :, :-1] += q_x
        div_q[:, :, 1:] -= q_x
        div_q[:, :-1, :] += q_y
        div_q[:, 1:, :] -= q_y
        div_q[:-1, :, :] += q_z
        div_q[1:, :, :] -= q_z
        if config.buoyancyMode in ("boussinesq", "variable-density"):
            q_out_field = np.where(grid.outlet_mask, np.maximum(-div_q, 0.0), 0.0)
        else:
            out_area = ay if config.route in ("bottom", "top") else ax
            q_out_field = np.zeros(shape, dtype=np.float64)
            for iz, iy, ix in np.argwhere(grid.outlet_mask):
                if config.route == "bottom" and iy > 0:
                    q_out_field[iz, iy, ix] = max(float(uy[iz, iy - 1, ix]), 0.0) * out_area
                elif config.route == "top" and iy < ny - 1:
                    q_out_field[iz, iy, ix] = max(-float(uy[iz, iy, ix]), 0.0) * out_area
                elif config.route == "side" and ix > 0:
                    q_out_field[iz, iy, ix] = max(float(ux[iz, iy, ix - 1]), 0.0) * out_area
        q_in_cell = np.zeros(shape, dtype=np.float64)
        n_in = int(np.sum(grid.inlet_mask))
        if n_in > 0:
            q_in_cell[grid.inlet_mask] = q_in_total / n_in
        discrete_inlet_c_flux = float(np.sum(q_in_cell[grid.inlet_mask]) * c1_in)
        cell_vol: np.ndarray | float = grid.cell_vol
        idx = np.arange(nz * ny * nx, dtype=np.int32).reshape(nz, ny, nx)
        row_cat = np.concatenate([
            idx.ravel(),
            idx[:, :, :-1].ravel(), idx[:, :, 1:].ravel(),
            idx[:, :-1, :].ravel(), idx[:, 1:, :].ravel(),
            idx[:-1, :, :].ravel(), idx[1:, :, :].ravel(),
        ])
        col_cat = np.concatenate([
            idx.ravel(),
            idx[:, :, 1:].ravel(), idx[:, :, :-1].ravel(),
            idx[:, 1:, :].ravel(), idx[:, :-1, :].ravel(),
            idx[1:, :, :].ravel(), idx[:-1, :, :].ravel(),
        ])
    else:
        assert isinstance(grid, CylindricalGrid)
        ny, nr = shape
        ur, uy = vel_tuple
        q_e = ur * grid.area_r[:, 1:-1]
        q_n = uy * grid.area_y[1:-1, :]
        fr_o = opaque[:, :-1] | opaque[:, 1:]
        fy_o = opaque[:-1, :] | opaque[1:, :]
        q_e = np.where(fr_o, 0.0, q_e)
        q_n = np.where(fy_o, 0.0, q_n)
        inlet_row = 0 if config.route == "bottom" else ny - 1
        b_area = np.zeros(shape, dtype=np.float64)
        b_area[inlet_row, :] = grid.area_y[0 if config.route == "bottom" else -1, :]
        in_a = b_area[grid.inlet_mask]
        q_in_cell = np.zeros(shape, dtype=np.float64)
        q_in_cell[grid.inlet_mask] = q_in_total * in_a / max(float(np.sum(in_a)), 1.0e-18)
        discrete_inlet_c_flux = float(np.sum(q_in_cell[grid.inlet_mask]) * c1_in)
        q_out_raw = np.zeros(shape, dtype=np.float64)
        if config.route == "bottom":
            q_out_raw[-1, :] = np.maximum(q_n[-1, :], 0.0)
        else:
            q_out_raw[0, :] = np.maximum(-q_n[0, :], 0.0)
        q_out_field = np.where(grid.outlet_mask, q_out_raw, 0.0)
        cell_vol = grid.vol
        idx = np.arange(ny * nr, dtype=np.int32).reshape(ny, nr)
        row_cat = np.concatenate([idx.ravel(), idx[:, :-1].ravel(), idx[:, 1:].ravel(), idx[:-1, :].ravel(), idx[1:, :].ravel()])
        col_cat = np.concatenate([idx.ravel(), idx[:, 1:].ravel(), idx[:, :-1].ravel(), idx[1:, :].ravel(), idx[:-1, :].ravel()])
        div_q = np.zeros(shape, dtype=np.float64)
        div_q[:, :-1] += q_e
        div_q[:, 1:] -= q_e
        div_q[:-1, :] += q_n
        div_q[1:, :] -= q_n

    n_tot = int(np.prod(shape))
    T_clip = np.clip(T_K, 280.0, 2600.0)
    rt = R_GAS * T_clip
    cold_gate = np.where(T_clip > M9_COLD_CUTOFF_K, 1.0, 0.0)

    kinetic_scale = float(np.clip(config.kineticScale, 0.02, 50.0))
    ea_scale = float(np.clip(config.surfaceActivationScale, 0.5, 1.5))
    k_s2_r = kinetic_scale * 7.24e1 * np.exp(-155000.0 * ea_scale / rt) * cold_gate
    k_s5_r = kinetic_scale * 1.35e1 * np.exp(-126000.0 * ea_scale / rt) * cold_gate
    k_s3_r = kinetic_scale * 4.71e5 * np.exp(-217000.0 * ea_scale / rt) * cold_gate
    k_s2, k_s5, k_s3 = m6_collision_capped_surface_velocities(T_clip, k_s2_r, k_s5_r, k_s3_r)
    za2 = gas_kinetic_collision_vel(T_clip, NAPHTHALENE_MOLAR_MASS)
    ka2_r = k_s3_r * CRECK_SURF_NAPH_OVER_BENZ_ADS
    k_s_a2 = ((ka2_r * za2) / np.maximum(ka2_r + za2, 1.0e-30)) * cold_gate
    z6 = gas_kinetic_collision_vel(T_clip, PYRENE_MOLAR_MASS)
    k6_r = k_s3_r * CRECK_SURF_PYR_OVER_BENZ_KIN
    k_s6 = ((k6_r * z6) / np.maximum(k6_r + z6, 1.0e-30)) * cold_gate
    k_dim_t = CRECK_PYRENE_DIMER_A_M3_MOL_S * np.sqrt(T_clip) * cold_gate

    i_h2o = 1.0 / (1.0 + config.humidityPpm / 600.0)
    f_ecvi = (
        1.0 + 0.85 * np.minimum(1.0, j_mag / 1.5e4)
        if (config.heatingMode == "ecvi" and config.electrodeCurrent > 0.0)
        else np.ones(shape, dtype=np.float64)
    )

    p_gate = np.ones(shape, dtype=np.float64)
    if config.microstructureModel in ("rikvold-stell-ts", "m8-laminate-crack"):
        eps_c = effective_closure_porosity(config.microstructureModel, config.fiberOrientation)
        p_gate = np.where(porous_mask, smoothstep_closure_gate(micro.eps, eps_c, M4_P2_CLOSURE_BAND), 1.0)
    elif micro.microstructure_model == "m7-dual-scale-tow" and micro.dual_geom is not None:
        p_gate = np.where(porous_mask, np.maximum(micro.dual_geom["gate_macro"], micro.dual_geom["gate_micro"]), 1.0)

    # Canonical feed-H2 CRECK table evaluation (independent of Picard iteration)
    tab = eval_m9_methane_tables(T_clip, config.pressure, x_h2_in)
    k1_h = tab["k_g1"] * p_gate
    k2_h = tab["k_g2"]
    k3b = tab["k_g3_bi"]
    k4b = tab["k_g4_bi"]
    k5b = tab["k_g5_bi"]
    k6b = tab["k_g6_bi"]
    ks_c1 = kinetic_scale * tab["k_s1"]
    vw_act_r = tab["v_w_act"]

    act_scale = float(np.clip(getattr(config, "methaneActivationScale", 1.0), 0.0, 10.0))
    use_wall = config.wallReactionMode == "graphite-wall"
    use_ext = sv_ext is not None
    sv_wall = ((m6_wall_sv_3d(grid) if is_3d else m6_wall_sv_2d(grid)) * void) if use_wall else None
    k_wall_creck = (sv_wall * vw_act_r * i_h2o * act_scale) if (use_wall and sv_wall is not None) else 0.0
    k1_eff = void * k1_h + k_wall_creck

    # Diffusivities: 0..5 SPECIES_KEYS, 6=lightPah(C10H8), 7=heavyPah(C16H10), 8=soot
    d_soot = np.where(opaque, 1.0e-12, np.where(porous_mask, 1.0e-8, 1.0e-5))
    if is_3d:
        assert isinstance(grid, CartesianGrid3D)
        dx_l, dy_l, dz_l = _directional_diffusion_3d(config, grid, gas, micro)
        d_mol_a2, d_a2_r, d_a2_a, d_a2_th = m9_naphthalene_diffusivity_3d(config, micro, T_clip)
        d_mol_6, d_6_r, d_6_a, d_6_th = m7_pyrene_diffusivity_3d(config, micro, T_clip)
        cos2, sin2 = _cylindrical_projection_weights_3d(grid)

        def _p3(dm: np.ndarray, dr: np.ndarray, da: np.ndarray, dth: np.ndarray):
            if dth is dr:
                dx = _species_effective_diff(grid.region, grid.porous_frac, dm, config.diffusivityRadial * dr)
                dz = dx
            else:
                dx = _species_effective_diff(grid.region, grid.porous_frac, dm, config.diffusivityRadial * (dr * cos2 + dth * sin2))
                dz = _species_effective_diff(grid.region, grid.porous_frac, dm, config.diffusivityRadial * (dr * sin2 + dth * cos2))
            dy = _species_effective_diff(grid.region, grid.porous_frac, dm, config.diffusivityAxial * da)
            return dx, dy, dz

        dxa2, dya2, dza2 = _p3(d_mol_a2, d_a2_r, d_a2_a, d_a2_th)
        dx6, dy6, dz6 = _p3(d_mol_6, d_6_r, d_6_a, d_6_th)
        diff_x = [*dx_l, dxa2, dx6, d_soot]
        diff_y = [*dy_l, dya2, dy6, d_soot]
        diff_z = [*dz_l, dza2, dz6, d_soot]
    else:
        dr_l, dy_l = _directional_diffusion(config, grid, gas, micro)
        d_mol_a2, d_a2_r, d_a2_a = m9_naphthalene_diffusivity(config, micro, T_clip)
        d_mol_6, d_6_r, d_6_a = m7_pyrene_diffusivity(config, micro, T_clip)
        dra2 = _species_effective_diff(grid.region, grid.porous_frac, d_mol_a2, config.diffusivityRadial * d_a2_r)
        dya2 = _species_effective_diff(grid.region, grid.porous_frac, d_mol_a2, config.diffusivityAxial * d_a2_a)
        dr6 = _species_effective_diff(grid.region, grid.porous_frac, d_mol_6, config.diffusivityRadial * d_6_r)
        dy6 = _species_effective_diff(grid.region, grid.porous_frac, d_mol_6, config.diffusivityAxial * d_6_a)
        diff_r = [*dr_l, dra2, dr6, d_soot]
        diff_y = [*dy_l, dya2, dy6, d_soot]

    d_tow_a2 = m9_naphthalene_in_tow_diffusivity(micro, d_mol_a2, T_clip) if micro.microstructure_model == "m7-dual-scale-tow" else None
    d_tow_6 = m7_pyrene_in_tow_diffusivity(micro, d_mol_6, T_clip) if micro.microstructure_model == "m7-dual-scale-tow" else None
    d_c1_r = micro.d_eff_radial[0] if micro.d_eff_radial is not None else micro.d_eff[0]
    d_tow_c1 = micro.d_in_tow_trans[0] if micro.d_in_tow_trans is not None else None

    sp_keys = (*SPECIES_KEYS, "lightPah", "heavyPah")
    residuals: list[dict[str, float]] = []
    mode = config.speciesConvergenceMode
    linear_rtol = min(1.0e-7, 0.01 * config.speciesRtol) if mode == "adaptive" else 1.0e-5
    linear_maxiter = 400 if mode == "adaptive" else 220

    def solve_scalar(sp_idx: int, source: np.ndarray, sink_coeff: np.ndarray, c_in_val: float, x0: np.ndarray) -> np.ndarray:
        if not (np.all(np.isfinite(source)) and np.all(np.isfinite(sink_coeff)) and math.isfinite(c_in_val)):
            return np.full(shape, np.nan, dtype=np.float64)
        if not is_3d:
            assert isinstance(grid, CylindricalGrid)
            r_d, y_d = diff_r[sp_idx], diff_y[sp_idx]
            de = np.where(fr_o, 0.0, _face_diffusion(r_d[:, :-1], r_d[:, 1:]) * grid.area_r[:, 1:-1] / grid.dr)
            dn = np.where(fy_o, 0.0, _face_diffusion(y_d[:-1, :], y_d[1:, :]) * grid.area_y[1:-1, :] / grid.dy)
            if choke_scales is not None:
                de = de * choke_scales["r"]
                dn = dn * choke_scales["y"]
            ae = de + np.maximum(-q_e, 0.0)
            aw = de + np.maximum(q_e, 0.0)
            an = dn + np.maximum(-q_n, 0.0)
            as_ = dn + np.maximum(q_n, 0.0)
            ap = np.zeros(shape, dtype=np.float64)
            ap[:, :-1] += ae
            ap[:, 1:] += aw
            ap[:-1, :] += an
            ap[1:, :] += as_
            ap += div_q + np.maximum(sink_coeff, 0.0) * cell_vol + q_out_field
            ap = np.maximum(ap, 1.0e-18)
            rhs = source * cell_vol
            rhs[grid.inlet_mask] += q_in_cell[grid.inlet_mask] * c_in_val
            ae_m = np.where(opaque[:, :-1], 0.0, ae)
            aw_m = np.where(opaque[:, 1:], 0.0, aw)
            an_m = np.where(opaque[:-1, :], 0.0, an)
            as_m = np.where(opaque[1:, :], 0.0, as_)
            ap_m = np.where(opaque, 1.0, ap)
            rhs = np.where(opaque, 0.0, rhs)
            rhs_vec = rhs.ravel()
            if float(np.linalg.norm(rhs_vec)) <= 1.0e-250:
                if sp_idx < len(sp_keys):
                    residuals[-1][sp_keys[sp_idx]] = 0.0
                return np.zeros(shape, dtype=np.float64)
            vals = np.concatenate([ap_m.ravel(), -ae_m.ravel(), -aw_m.ravel(), -an_m.ravel(), -as_m.ravel()])
            mat = sp.coo_matrix((vals, (row_cat, col_cat)), shape=(n_tot, n_tot)).tocsc()
            raw_sol = spla.spsolve(mat, rhs_vec)
            if not np.all(np.isfinite(raw_sol)):
                return raw_sol.reshape(shape)
            sol = np.maximum(raw_sol, 0.0)
            if sp_idx < len(sp_keys):
                rv = relative_residual(mat @ sol, rhs_vec)
                if math.isfinite(rv):
                    residuals[-1][sp_keys[sp_idx]] = rv
            return sol.reshape(shape)
        assert isinstance(grid, CartesianGrid3D)
        dxf, dyf, dzf = diff_x[sp_idx], diff_y[sp_idx], diff_z[sp_idx]
        dx_f = np.where(fx_o, 0.0, _face_diffusion(dxf[:, :, :-1], dxf[:, :, 1:]) * ax / grid.dx)
        dy_f = np.where(fy_o, 0.0, _face_diffusion(dyf[:, :-1, :], dyf[:, 1:, :]) * ay / grid.dy)
        dz_f = np.where(fz_o, 0.0, _face_diffusion(dzf[:-1, :, :], dzf[1:, :, :]) * az / grid.dz)
        if choke_scales is not None:
            dx_f = dx_f * choke_scales["x"]
            dy_f = dy_f * choke_scales["y"]
            dz_f = dz_f * choke_scales["z"]
        ae = dx_f + np.maximum(-q_x, 0.0)
        aw = dx_f + np.maximum(q_x, 0.0)
        an = dy_f + np.maximum(-q_y, 0.0)
        as_ = dy_f + np.maximum(q_y, 0.0)
        af = dz_f + np.maximum(-q_z, 0.0)
        ab = dz_f + np.maximum(q_z, 0.0)
        ap = np.zeros(shape, dtype=np.float64)
        ap[:, :, :-1] += ae
        ap[:, :, 1:] += aw
        ap[:, :-1, :] += an
        ap[:, 1:, :] += as_
        ap[:-1, :, :] += af
        ap[1:, :, :] += ab
        ap += div_q + np.maximum(sink_coeff, 0.0) * cell_vol + q_out_field
        ap = np.maximum(ap, 1.0e-18)
        rhs = source * cell_vol
        rhs[grid.inlet_mask] += q_in_cell[grid.inlet_mask] * c_in_val
        ae_m = np.where(opaque[:, :, :-1], 0.0, ae)
        aw_m = np.where(opaque[:, :, 1:], 0.0, aw)
        an_m = np.where(opaque[:, :-1, :], 0.0, an)
        as_m = np.where(opaque[:, 1:, :], 0.0, as_)
        af_m = np.where(opaque[:-1, :, :], 0.0, af)
        ab_m = np.where(opaque[1:, :, :], 0.0, ab)
        ap_m = np.where(opaque, 1.0, ap)
        rhs = np.where(opaque, 0.0, rhs)
        rhs_vec = rhs.ravel()
        b_norm = float(np.linalg.norm(rhs_vec))
        if b_norm <= 1.0e-250:
            if sp_idx < len(sp_keys):
                residuals[-1][sp_keys[sp_idx]] = 0.0
            return np.zeros(shape, dtype=np.float64)
        vals = np.concatenate([ap_m.ravel(), -ae_m.ravel(), -aw_m.ravel(), -an_m.ravel(), -as_m.ravel(), -af_m.ravel(), -ab_m.ravel()])
        mat = sp.coo_matrix((vals, (row_cat, col_cat)), shape=(n_tot, n_tot)).tocsr()
        inv_d = 1.0 / np.maximum(ap_m.ravel(), 1.0e-18)
        m_pre = spla.LinearOperator((n_tot, n_tot), matvec=lambda v: inv_d * v)
        if b_norm < 1.0e-12:
            with np.errstate(over="ignore", invalid="ignore"):
                x0_s = x0.ravel() / b_norm
            if not np.all(np.isfinite(x0_s)):
                x0_s = np.zeros(n_tot, dtype=np.float64)
            raw_s, info = spla.bicgstab(mat, rhs_vec / b_norm, x0=x0_s, M=m_pre, rtol=linear_rtol, atol=0.0, maxiter=linear_maxiter)
            raw_sol = raw_s * b_norm
        else:
            raw_sol, info = spla.bicgstab(mat, rhs_vec, x0=x0.ravel(), M=m_pre, rtol=linear_rtol, atol=0.0, maxiter=linear_maxiter)
        if info != 0 or not np.all(np.isfinite(raw_sol)):
            raw_sol = spla.spsolve(mat.tocsc(), rhs_vec)
        if not np.all(np.isfinite(raw_sol)):
            return raw_sol.reshape(shape)
        sol = np.maximum(raw_sol, 0.0)
        if sp_idx < len(sp_keys):
            rv = relative_residual(mat @ sol, rhs_vec)
            if math.isfinite(rv):
                residuals[-1][sp_keys[sp_idx]] = rv
        return sol.reshape(shape)

    c1_lag = np.where(opaque, 0.0, c1_in)
    c2_lag = np.zeros(shape, dtype=np.float64)
    c3_lag = np.zeros(shape, dtype=np.float64)
    c4_lag = np.where(opaque, 0.0, c4_in)
    c5_lag = np.zeros(shape, dtype=np.float64)
    ca2_lag = np.zeros(shape, dtype=np.float64)
    c6_lag = np.zeros(shape, dtype=np.float64)
    cs_lag = np.zeros(shape, dtype=np.float64)
    ns_lag = np.zeros(shape, dtype=np.float64)
    soot_gas_void = np.where(porous_mask | opaque, 0.0, void)
    p_porous = np.where(porous_mask, grid.porous_frac * micro.s_v * i_h2o * f_ecvi, 0.0)
    subgrid_mask = _tube_subgrid_mask(config, grid)
    half_thick = max(grid.layer_thickness_m * 0.5, 0.002)

    omega = float(config.speciesRelaxation)
    max_iters = int(config.speciesMaxIterations) if mode == "adaptive" else max(picard_iters, 10)
    active_sp = active_species_keys(config.gas, has_mechanism=False, kinetics_model=config.kineticsModel)
    tracker = SpeciesConvergenceTracker(
        mode=mode,
        rtol=config.speciesRtol,
        max_iterations=max_iters,
        relaxation=omega,
        active_species=active_sp,
        active_mask=~opaque,
        deposition_mask=((porous_mask | (sv_ext > 0.0)) & (~opaque)) if (use_ext and sv_ext is not None) else (porous_mask & (~opaque)),
        cell_volumes=cell_vol,
    )

    last_finite: tuple[Any, ...] | None = None
    decision: SpeciesConvergenceDecision | None = None
    zeros_arr = np.zeros(shape, dtype=np.float64)

    for _ in range(max_iters):
        _check_cancel(cancel_event)
        residuals.append({})
        terms = _m9_methane_surface_terms(
            config, micro, p_porous, subgrid_mask, half_thick, c2_lag, c4_lag, c5_lag,
            ks_c1, k_s2, k_s5, k_s3, k_s_a2, k_s6, i_h2o, f_ecvi,
            d_c1_r, d_a2_r, d_6_r, d_tow_c1, d_tow_a2, d_tow_6,
        )
        theta_w = terms["theta"]
        pw_c1 = (sv_wall * i_h2o) if (use_wall and sv_wall is not None) else 0.0
        p_wall = (sv_wall * i_h2o * theta_w) if (use_wall and sv_wall is not None) else 0.0
        pe_c1 = (sv_ext * i_h2o) if (use_ext and sv_ext is not None) else 0.0
        p_ext = (sv_ext * i_h2o * theta_w) if (use_ext and sv_ext is not None) else 0.0
        p_c1_extra = (pw_c1 + pe_c1) if use_ext else pw_c1
        p_surf_extra = (p_wall + p_ext) if use_ext else p_wall

        k_c5_grw, k_c3_soot, k_ca2_cond, k_c6_cond, k_coag_lin, a_soot_s = _m9_pyrolytic_soot_terms(
            T_clip, cs_lag, ns_lag, soot_gas_void, theta_w, k_s5, k_s3, k_s_a2, k_s6, cs_thresh=1.0e-18,
        )

        # Acyclic M-matrix DAG: CH4 -> C2H4 -> C2H2 -> C6H6 -> C10H8 -> C16H10 -> (C_soot, N_soot) -> H2
        c1_s = solve_scalar(0, zeros_arr, k1_eff + (terms["surf_c1"] + p_c1_extra) * ks_c1, c1_in, c1_lag)
        c2_s = solve_scalar(1, 0.5 * k1_eff * c1_s, void * k2_h + (terms["surf2"] + p_surf_extra) * k_s2, 0.0, c2_lag)

        k_g3 = k3b * np.maximum(c5_lag, 0.0)
        k_g4a = k4b * np.maximum(c5_lag, 0.0)
        k_g4b = 2.0 * k4b * np.maximum(c3_lag, 0.0)
        k_g5a = k5b * np.maximum(c5_lag, 0.0)
        k_g5b = 3.0 * k5b * np.maximum(ca2_lag, 0.0)
        k_c6_nuc = soot_gas_void * k6b * np.maximum(c5_lag, 0.0)
        k_c5_nuc = soot_gas_void * 2.0 * k6b * np.maximum(c6_lag, 0.0)
        k_c6_dim = soot_gas_void * k_dim_t * np.maximum(c6_lag, 0.0)

        c5_s = solve_scalar(
            4,
            void * k2_h * c2_s,
            void * (k_g3 + k_g4b + k_g5b) + k_c5_nuc + (terms["surf5"] + p_surf_extra) * k_s5 + k_c5_grw,
            0.0,
            c5_lag,
        )
        c3_s = solve_scalar(
            2,
            void * (1.0 / 3.0) * k_g3 * c5_s,
            void * k_g4a + (terms["surf3"] + p_surf_extra) * k_s3 + k_c3_soot,
            0.0,
            c3_lag,
        )
        ca2_s = solve_scalar(
            6,
            void * ((3.0 / 5.0) * k_g4a * c3_s + (1.0 / 5.0) * k_g4b * c5_s),
            void * k_g5a + (terms["surf_a2"] + p_surf_extra) * k_s_a2 + k_ca2_cond,
            0.0,
            ca2_lag,
        )
        c6_s = solve_scalar(
            7,
            void * ((5.0 / 8.0) * k_g5a * ca2_s + (1.0 / 8.0) * k_g5b * c5_s),
            (terms["surf6"] + p_surf_extra) * k_s6 + k_c6_nuc + k_c6_dim + k_c6_cond,
            0.0,
            c6_lag,
        )

        r_soot_c_s = (
            2.0 * (k_c5_nuc + k_c5_grw) * c5_s
            + 6.0 * k_c3_soot * c3_s
            + 10.0 * k_ca2_cond * ca2_s
            + 16.0 * (k_c6_nuc + k_c6_dim + k_c6_cond) * c6_s
        )
        if np.all(np.isfinite(r_soot_c_s)) and np.any(r_soot_c_s > 0.0):
            cs_s = solve_scalar(8, r_soot_c_s, zeros_arr, 0.0, cs_lag)
            ns_s = solve_scalar(8, (k_c6_nuc + 0.5 * k_c6_dim) * c6_s, k_coag_lin, 0.0, ns_lag)
        else:
            cs_s = np.zeros(shape, dtype=np.float64)
            ns_s = np.zeros(shape, dtype=np.float64)

        src_4 = (
            1.0 * k1_eff * c1_s
            + void * k2_h * c2_s
            + void * ((3.0 / 5.0) * k_g4a * c3_s + (1.0 / 5.0) * k_g4b * c5_s)
            + void * ((7.0 / 8.0) * k_g5a * ca2_s + (3.0 / 8.0) * k_g5b * c5_s)
            + (terms["surf_c1"] + p_c1_extra) * 2.0 * ks_c1 * c1_s
            + (terms["surf2"] + p_surf_extra) * 2.0 * k_s2 * c2_s
            + (terms["surf5"] + p_surf_extra) * 1.0 * k_s5 * c5_s
            + (terms["surf3"] + p_surf_extra) * 3.0 * k_s3 * c3_s
            + (terms["surf_a2"] + p_surf_extra) * 4.0 * k_s_a2 * ca2_s
            + (terms["surf6"] + p_surf_extra) * 5.0 * k_s6 * c6_s
            + 1.0 * (k_c5_nuc + k_c5_grw) * c5_s
            + 3.0 * k_c3_soot * c3_s
            + 4.0 * k_ca2_cond * ca2_s
            + 5.0 * (k_c6_nuc + k_c6_dim + k_c6_cond) * c6_s
        )
        c4_s = solve_scalar(3, src_4, zeros_arr, c4_in, c4_lag)

        r_c_wall_s = (
            pw_c1 * 1.0 * ks_c1 * c1_s
            + p_wall * (2.0 * k_s2 * c2_s + 2.0 * k_s5 * c5_s + 6.0 * k_s3 * c3_s + 10.0 * k_s_a2 * ca2_s + 16.0 * k_s6 * c6_s)
        ) if (use_wall and sv_wall is not None) else None
        r_c_ext_s = (
            pe_c1 * 1.0 * ks_c1 * c1_s
            + p_ext * (2.0 * k_s2 * c2_s + 2.0 * k_s5 * c5_s + 6.0 * k_s3 * c3_s + 10.0 * k_s_a2 * ca2_s + 16.0 * k_s6 * c6_s)
        ) if (use_ext and sv_ext is not None) else None

        r_c_s = (
            terms["surf_c1"] * 1.0 * ks_c1 * c1_s
            + terms["surf2"] * 2.0 * k_s2 * c2_s
            + terms["surf5"] * 2.0 * k_s5 * c5_s
            + terms["surf3"] * 6.0 * k_s3 * c3_s
            + terms["surf_a2"] * 10.0 * k_s_a2 * ca2_s
            + terms["surf6"] * 16.0 * k_s6 * c6_s
        )
        all_fin = all(np.all(np.isfinite(a)) for a in (c1_s, c2_s, c3_s, c4_s, c5_s, ca2_s, c6_s, cs_s, ns_s))
        if not all_fin:
            r_c_s = np.full(shape, np.nan, dtype=np.float64)
        r_c_unrelaxed = None
        if omega < 1.0 and all_fin:
            t_ev = _m9_methane_surface_terms(
                config, micro, p_porous, subgrid_mask, half_thick, c2_s, c4_s, c5_s,
                ks_c1, k_s2, k_s5, k_s3, k_s_a2, k_s6, i_h2o, f_ecvi,
                d_c1_r, d_a2_r, d_6_r, d_tow_c1, d_tow_a2, d_tow_6,
            )
            r_c_unrelaxed = (
                t_ev["surf_c1"] * 1.0 * ks_c1 * c1_s
                + t_ev["surf2"] * 2.0 * k_s2 * c2_s
                + t_ev["surf5"] * 2.0 * k_s5 * c5_s
                + t_ev["surf3"] * 6.0 * k_s3 * c3_s
                + t_ev["surf_a2"] * 10.0 * k_s_a2 * ca2_s
                + t_ev["surf6"] * 16.0 * k_s6 * c6_s
            )
            if use_ext and sv_ext is not None:
                r_c_unrelaxed = r_c_unrelaxed + sv_ext * i_h2o * (
                    1.0 * ks_c1 * c1_s
                    + t_ev["theta"] * (2.0 * k_s2 * c2_s + 2.0 * k_s5 * c5_s + 6.0 * k_s3 * c3_s + 10.0 * k_s_a2 * ca2_s + 16.0 * k_s6 * c6_s)
                )

        decision = tracker.observe(
            lagged_species={
                "precursor": c1_lag, "ethylene": c2_lag, "pah": c3_lag, "hydrogen": c4_lag,
                "acetylene": c5_lag, "lightPah": ca2_lag, "heavyPah": c6_lag,
            },
            solved_species={
                "precursor": c1_s, "ethylene": c2_s, "pah": c3_s, "hydrogen": c4_s,
                "acetylene": c5_s, "lightPah": ca2_s, "heavyPah": c6_s,
            },
            deposition_rate=(r_c_s + r_c_ext_s) if (use_ext and r_c_ext_s is not None) else r_c_s,
            linear_residuals=residuals[-1],
            unrelaxed_deposition_rate=r_c_unrelaxed,
        )
        if decision.stop_reason == "non_finite":
            if residuals and not residuals[-1]:
                residuals.pop()
            break
        last_finite = (c1_s, c2_s, c3_s, c4_s, c5_s, ca2_s, c6_s, r_c_s, terms, cs_s, ns_s, a_soot_s, r_c_wall_s, r_c_ext_s, r_soot_c_s)
        if decision.should_stop:
            break

        # Heron damping om_bi <= 0.55 prevents quadratic bimolecular 2-cycles at 100 kPa
        # while preserving the exact converged fixed point!
        om_bi = min(omega, 0.55)
        if omega == 1.0:
            c1_lag, c2_lag, c4_lag = c1_s, c2_s, c4_s
        else:
            om = 1.0 - omega
            c1_lag = omega * c1_s + om * c1_lag
            c2_lag = omega * c2_s + om * c2_lag
            c4_lag = omega * c4_s + om * c4_lag
        c5_lag = om_bi * c5_s + (1.0 - om_bi) * c5_lag
        c3_lag = om_bi * c3_s + (1.0 - om_bi) * c3_lag
        ca2_lag = om_bi * ca2_s + (1.0 - om_bi) * ca2_lag
        c6_lag = om_bi * c6_s + (1.0 - om_bi) * c6_lag
        cs_lag = om_bi * cs_s + (1.0 - om_bi) * cs_lag
        ns_lag = om_bi * ns_s + (1.0 - om_bi) * ns_lag

    non_finite_exit = decision is not None and decision.stop_reason == "non_finite"
    if last_finite is None:
        c1 = np.where(opaque, 0.0, c1_in)
        c2 = zeros_arr.copy()
        c3 = zeros_arr.copy()
        c4 = np.where(opaque, 0.0, c4_in)
        c5 = zeros_arr.copy()
        ca2 = zeros_arr.copy()
        c6 = zeros_arr.copy()
        r_c = zeros_arr.copy()
        terms = _m9_methane_surface_terms(
            config, micro, p_porous, subgrid_mask, half_thick, c2, c4, c5,
            ks_c1, k_s2, k_s5, k_s3, k_s_a2, k_s6, i_h2o, f_ecvi,
            d_c1_r, d_a2_r, d_6_r, d_tow_c1, d_tow_a2, d_tow_6,
        )
        c_soot = zeros_arr.copy()
        n_soot = zeros_arr.copy()
        a_soot = zeros_arr.copy()
        r_c_wall = None
        r_c_ext = zeros_arr.copy() if use_ext else None
        r_soot_c = zeros_arr.copy()
        non_finite_exit = True
    else:
        c1, c2, c3, c4, c5, ca2, c6, r_c, terms, c_soot, n_soot, a_soot, r_c_wall, r_c_ext, r_soot_c = last_finite

    if micro.microstructure_model == "m7-dual-scale-tow" and "surf2_micro" in terms:
        r_mic = (
            terms["surf_c1_micro"] * ks_c1 * c1 + terms["surf2_micro"] * 2.0 * k_s2 * c2 + terms["surf5_micro"] * 2.0 * k_s5 * c5
            + terms["surf3_micro"] * 6.0 * k_s3 * c3 + terms["surf_a2_micro"] * 10.0 * k_s_a2 * ca2 + terms["surf6_micro"] * 16.0 * k_s6 * c6
        )
        r_mac = (
            terms["surf_c1_macro"] * ks_c1 * c1 + terms["surf2_macro"] * 2.0 * k_s2 * c2 + terms["surf5_macro"] * 2.0 * k_s5 * c5
            + terms["surf3_macro"] * 6.0 * k_s3 * c3 + terms["surf_a2_macro"] * 10.0 * k_s_a2 * ca2 + terms["surf6_macro"] * 16.0 * k_s6 * c6
        )
        r_mic_u = (
            terms["sc1_mic_unth"] * ks_c1 * c1 + terms["s2_mic_unth"] * 2.0 * k_s2 * c2 + terms["s5_mic_unth"] * 2.0 * k_s5 * c5
            + terms["s3_mic_unth"] * 6.0 * k_s3 * c3 + terms["sa2_mic_unth"] * 10.0 * k_s_a2 * ca2 + terms["s6_mic_unth"] * 16.0 * k_s6 * c6
        )
        eta_tow = np.where(r_mic_u > 1.0e-18, np.clip(r_mic / np.maximum(r_mic_u, 1.0e-30), 0.0, 1.0), terms["eta_tow_2"])
    else:
        r_mic = r_mac = eta_tow = None

    r_c_intr = (
        terms["base_c1"] * ks_c1 * c1 + terms["base2"] * 2.0 * k_s2 * c2 + terms["base5"] * 2.0 * k_s5 * c5
        + terms["base3"] * 6.0 * k_s3 * c3 + terms["base_a2"] * 10.0 * k_s_a2 * ca2 + terms["base6"] * 16.0 * k_s6 * c6
    )
    c_ref_wp = np.maximum(c1 + 2.0 * (c2 + c5) + 6.0 * c3 + 10.0 * ca2 + 16.0 * c6, 1.0e-9)
    thiele = np.where(porous_mask, half_thick * np.sqrt(np.where(porous_mask, r_c / c_ref_wp, 0.0) / np.maximum(micro.d_eff[1], 1.0e-10)), 0.0)
    thiele_alloc = np.where(porous_mask, half_thick * np.sqrt(np.where(porous_mask, r_c_intr / c_ref_wp, 0.0) / np.maximum(micro.d_eff[1], 1.0e-10)), 0.0)
    weisz = np.where(porous_mask, (half_thick ** 2) * r_c / np.maximum(micro.d_eff[1] * c_ref_wp, 1.0e-12), 0.0)

    total_c_rate = float(np.sum(r_c * cell_vol))
    overcoat_c_rate = float(np.sum(r_c_ext * cell_vol)) if (use_ext and r_c_ext is not None and not non_finite_exit) else 0.0
    overcoat_dep_pct = (100.0 * overcoat_c_rate / inlet_c_flux) if (use_ext and inlet_c_flux > 0.0) else 0.0
    wall_c_rate = float(np.sum(r_c_wall * cell_vol)) if (use_wall and r_c_wall is not None and not non_finite_exit) else 0.0
    wall_dep_pct = (100.0 * wall_c_rate / inlet_c_flux) if (use_wall and inlet_c_flux > 0.0) else 0.0
    soot_c_rate = float(np.sum(r_soot_c * cell_vol)) if not non_finite_exit else 0.0
    soot_c_flux = float(np.sum(q_out_field * c_soot)) if not non_finite_exit else 0.0
    outlet_prec_c = float(np.sum(q_out_field * c1))
    conv_c_flux = max(inlet_c_flux - outlet_prec_c, 0.0)
    soot_loss_pct = (100.0 * soot_c_flux / inlet_c_flux) if inlet_c_flux > 0.0 else 0.0
    soot_yield_pct = (100.0 * soot_c_flux / max(conv_c_flux, 1.0e-18)) if conv_c_flux > 1.0e-12 else 0.0

    # Harmonized 2-tier PAH telemetry: light PAH tracks C10H8 (10 C), heavy PAH tracks C16H10 (16 C)
    if not non_finite_exit:
        light_pah_flux_mol_s = float(np.sum(q_out_field * ca2))
        light_pah_c_flux = 10.0 * light_pah_flux_mol_s
        pah_flux_mol_s = float(np.sum(q_out_field * c6))
        pah_c_flux = 16.0 * pah_flux_mol_s
        outlet_c_flux = light_pah_c_flux + pah_c_flux + float(np.sum(q_out_field * (c1 + 2.0 * c2 + 2.0 * c5 + 6.0 * c3)))
        h_in = float(np.sum(q_in_cell[grid.inlet_mask]) * (4.0 * c1_in + 2.0 * c4_in))
        h_out = float(np.sum(q_out_field * (4.0 * c1 + 4.0 * c2 + 2.0 * c5 + 6.0 * c3 + 8.0 * ca2 + 10.0 * c6 + 2.0 * c4)))
        h_imb = finite_or_none(100.0 * abs(h_in - h_out) / max(h_in, 1.0e-18)) if h_in > 0.0 else None
        if np.any(grid.outlet_mask):
            q_o = q_out_field[grid.outlet_mask]
            w_o = q_o if float(np.sum(q_o)) > 1.0e-18 else np.ones_like(q_o)
            x_inrt = max(0.0, 1.0 - x_prec_in - x_h2_in)
            c_inrt = x_inrt * (p_pa / (R_GAS * np.maximum(T_K[grid.outlet_mask], 250.0))) if x_inrt > 1.0e-9 else 0.0
            c_tot_o = (c1 + c2 + c3 + c4 + c5 + ca2 + c6)[grid.outlet_mask] + c_inrt
            denom_o = max(float(np.sum(w_o * c_tot_o)), 1.0e-18)
            out_light_pah_ppm = float(np.sum(w_o * ca2[grid.outlet_mask]) / denom_o) * 1.0e6
            out_pah_ppm = float(np.sum(w_o * c6[grid.outlet_mask]) / denom_o) * 1.0e6
        else:
            out_light_pah_ppm = 0.0
            out_pah_ppm = 0.0
        peak_light_pah = float(np.max(ca2)) if ca2.size else 0.0
        peak_pah = float(np.max(c6)) if c6.size else 0.0
    else:
        light_pah_c_flux = 0.0
        pah_flux_mol_s = 0.0
        pah_c_flux = 0.0
        outlet_c_flux = 0.0
        h_imb = None
        out_light_pah_ppm = 0.0
        out_pah_ppm = 0.0
        peak_light_pah = 0.0
        peak_pah = 0.0

    inst_imb = None if non_finite_exit or inlet_c_flux <= 0.0 else finite_or_none(
        100.0 * abs(
            (inlet_c_flux - outlet_c_flux - total_c_rate - overcoat_c_rate - wall_c_rate - soot_c_flux)
            if use_ext
            else (inlet_c_flux - outlet_c_flux - total_c_rate - wall_c_rate - soot_c_flux)
        ) / inlet_c_flux
    )
    conv_dict = tracker.to_step_dict(instantaneous_carbon_imbalance_pct=inst_imb)

    th_f = terms["theta"]
    r_wall_flux_m2 = i_h2o * (
        1.0 * ks_c1 * c1
        + th_f * (2.0 * k_s2 * c2 + 2.0 * k_s5 * c5 + 6.0 * k_s3 * c3 + 10.0 * k_s_a2 * ca2 + 16.0 * k_s6 * c6)
    )

    return SpeciesResult(
        c1=c1, c2=c2, c3=c3, c4=c4, r_c=r_c, thiele=thiele, weisz_prater=weisz,
        inlet_c_flux=inlet_c_flux, total_c_rate=total_c_rate,
        carbon_efficiency=total_c_rate / max(inlet_c_flux, 1.0e-15) if inlet_c_flux > 0.0 else 0.0,
        effectiveness=terms["eta2"], c5=c5, thiele_allocation=thiele_alloc,
        byproduct_c_rate=0.0, byproduct_c_flux=0.0, outlet_c_flux=outlet_c_flux,
        residuals=residuals, convergence=conv_dict, instantaneous_carbon_imbalance_pct=inst_imb,
        inlet_vol_flow_m3_s=q_in_total, discrete_inlet_c_flux=discrete_inlet_c_flux,
        effective_flow_slm=flow_slm, c_soot=c_soot, n_soot=n_soot, r_c_wall=r_c_wall,
        wall_c_rate=wall_c_rate, soot_c_rate=soot_c_rate, soot_c_flux=soot_c_flux,
        converted_c_flux=conv_c_flux, soot_carbon_loss_pct=soot_loss_pct,
        soot_yield_pct=soot_yield_pct, wall_deposition_pct=wall_dep_pct,
        peak_soot_area_m_inv=float(np.max(a_soot)) if a_soot.size else 0.0,
        r_c_micro=r_mic, r_c_macro=r_mac, eta_tow=eta_tow, c6=c6,
        pah_c_flux=pah_c_flux, pah_flux_mol_s=pah_flux_mol_s, outlet_pah_ppm=out_pah_ppm,
        peak_pah_mol_m3=peak_pah, h_imbalance_pct=h_imb,
        c_a2=ca2, outlet_light_pah_ppm=out_light_pah_ppm, peak_light_pah_mol_m3=peak_light_pah,
        light_pah_carbon_flux=light_pah_c_flux, r_wall_flux_m2=r_wall_flux_m2,
        r_c_overcoat=r_c_ext, overcoat_c_rate=overcoat_c_rate, overcoat_deposition_pct=overcoat_dep_pct,
    )


def _compute_m9_methane_net_molar_source(
    config: Config,
    grid: CylindricalGrid | CartesianGrid3D,
    micro: FeltMicrostructure,
    T_K: np.ndarray,
    j_mag: np.ndarray,
    spec_res: SpeciesResult,
    sv_ext: np.ndarray | None = None,
) -> np.ndarray:
    """Exact net gas molar source n_dot_net [mol/(m^3*s)] for M9-A (`m9-methane-creck-pah`) Stefan closure."""
    opaque = (
        (grid.region == SOLID_GRAPHITE)
        | (grid.region == HEATER)
        | (grid.region == SUSCEPTOR)
        | (grid.region == ELECTRODE_TOP)
        | (grid.region == ELECTRODE_BOT)
        | (grid.region == OUTSIDE)
    )
    porous = grid.region == POROUS
    void = _gas_void_fraction(grid.region, grid.porous_frac, micro.eps, grid.solid_frac)
    T_clip = np.clip(T_K, 280.0, 2600.0)
    rt = R_GAS * T_clip
    cold_gate = np.where(T_clip > M9_COLD_CUTOFF_K, 1.0, 0.0)

    c1, c2, c3, c4 = spec_res.c1, spec_res.c2, spec_res.c3, spec_res.c4
    c5 = spec_res.c5 if spec_res.c5 is not None else np.zeros_like(c1)
    ca2 = spec_res.c_a2 if spec_res.c_a2 is not None else np.zeros_like(c1)
    c6 = spec_res.c6 if spec_res.c6 is not None else np.zeros_like(c1)

    x_prec_in = config.fraction / 100.0
    x_h2_in = (1.0 - x_prec_in) if config.carrier == "hydrogen" else 0.0
    tab = eval_m9_methane_tables(T_clip, config.pressure, x_h2_in)

    p_gate = np.ones_like(T_clip, dtype=np.float64)
    if config.microstructureModel in ("rikvold-stell-ts", "m8-laminate-crack"):
        eps_c = effective_closure_porosity(config.microstructureModel, config.fiberOrientation)
        p_gate = np.where(porous, smoothstep_closure_gate(micro.eps, eps_c, M4_P2_CLOSURE_BAND), 1.0)
    elif micro.microstructure_model == "m7-dual-scale-tow" and micro.dual_geom is not None:
        p_gate = np.where(porous, np.maximum(micro.dual_geom["gate_macro"], micro.dual_geom["gate_micro"]), 1.0)

    k1_h = tab["k_g1"] * p_gate
    k2_h = tab["k_g2"]
    k3b = tab["k_g3_bi"]
    k4b = tab["k_g4_bi"]
    k5b = tab["k_g5_bi"]
    k6b = tab["k_g6_bi"]
    vw_act_r = tab["v_w_act"]

    ks = float(np.clip(config.kineticScale, 0.02, 50.0))
    ea = float(np.clip(config.surfaceActivationScale, 0.5, 1.5))
    ks_c1 = ks * tab["k_s1"]
    k_s2_r = ks * 7.24e1 * np.exp(-155000.0 * ea / rt) * cold_gate
    k_s5_r = ks * 1.35e1 * np.exp(-126000.0 * ea / rt) * cold_gate
    k_s3_r = ks * 4.71e5 * np.exp(-217000.0 * ea / rt) * cold_gate
    k_s2, k_s5, k_s3 = m6_collision_capped_surface_velocities(T_clip, k_s2_r, k_s5_r, k_s3_r)
    za2 = gas_kinetic_collision_vel(T_clip, NAPHTHALENE_MOLAR_MASS)
    ka2_r = k_s3_r * CRECK_SURF_NAPH_OVER_BENZ_ADS
    k_s_a2 = ((ka2_r * za2) / np.maximum(ka2_r + za2, 1.0e-30)) * cold_gate
    z6 = gas_kinetic_collision_vel(T_clip, PYRENE_MOLAR_MASS)
    k6_r = k_s3_r * CRECK_SURF_PYR_OVER_BENZ_KIN
    k_s6 = ((k6_r * z6) / np.maximum(k6_r + z6, 1.0e-30)) * cold_gate
    k_dim_t = CRECK_PYRENE_DIMER_A_M3_MOL_S * np.sqrt(T_clip) * cold_gate

    i_h2o = 1.0 / (1.0 + config.humidityPpm / 600.0)
    f_ecvi = (
        1.0 + 0.85 * np.minimum(1.0, j_mag / 1.5e4)
        if (config.heatingMode == "ecvi" and config.electrodeCurrent > 0.0)
        else np.ones_like(T_clip)
    )
    p_porous = np.where(porous, grid.porous_frac * micro.s_v * i_h2o * f_ecvi, 0.0)
    subgrid_mask = _tube_subgrid_mask(config, grid)
    half_thick = max(grid.layer_thickness_m * 0.5, 0.002)
    is_3d = isinstance(grid, CartesianGrid3D)
    d_m_a2, d_a2_r, _ = m9_naphthalene_diffusivity(config, micro, T_clip)
    d_tow_a2 = m9_naphthalene_in_tow_diffusivity(micro, d_m_a2, T_clip) if micro.microstructure_model == "m7-dual-scale-tow" else None
    d_m6, d_6_r, _ = m7_pyrene_diffusivity(config, micro, T_clip)
    d_tow_6 = m7_pyrene_in_tow_diffusivity(micro, d_m6, T_clip) if micro.microstructure_model == "m7-dual-scale-tow" else None
    d_c1_r = micro.d_eff_radial[0] if micro.d_eff_radial is not None else micro.d_eff[0]
    d_tow_c1 = micro.d_in_tow_trans[0] if micro.d_in_tow_trans is not None else None

    terms = _m9_methane_surface_terms(
        config, micro, p_porous, subgrid_mask, half_thick, c2, c4, c5,
        ks_c1, k_s2, k_s5, k_s3, k_s_a2, k_s6, i_h2o, f_ecvi,
        d_c1_r, d_a2_r, d_6_r, d_tow_c1, d_tow_a2, d_tow_6,
    )
    use_wall = config.wallReactionMode == "graphite-wall"
    sv_wall = ((m6_wall_sv_3d(grid) if is_3d else m6_wall_sv_2d(grid)) * void) if use_wall else None
    th_w = terms["theta"]
    pw_c1 = (sv_wall * i_h2o) if (use_wall and sv_wall is not None) else 0.0
    p_wall = (sv_wall * i_h2o * th_w) if (use_wall and sv_wall is not None) else 0.0

    soot_void = np.where(porous | opaque, 0.0, void)
    k_c6_nuc = soot_void * k6b * np.maximum(c5, 0.0)
    k_c6_dim = soot_void * k_dim_t * np.maximum(c6, 0.0)
    if spec_res.c_soot is not None and spec_res.n_soot is not None:
        _, kc3s, kca2s, kc6s, _, _ = _m9_pyrolytic_soot_terms(
            T_clip, spec_res.c_soot, spec_res.n_soot, soot_void, th_w, k_s5, k_s3, k_s_a2, k_s6, cs_thresh=1.0e-18,
        )
    else:
        kc3s = kca2s = kc6s = 0.0

    k_g3 = k3b * np.maximum(c5, 0.0)
    k_g4a = k4b * np.maximum(c5, 0.0)
    k_g4b = 2.0 * k4b * np.maximum(c3, 0.0)
    k_g5a = k5b * np.maximum(c5, 0.0)
    k_g5b = 3.0 * k5b * np.maximum(ca2, 0.0)
    act_scale = float(np.clip(getattr(config, "methaneActivationScale", 1.0), 0.0, 10.0))
    k_wall_creck = (sv_wall * vw_act_r * i_h2o * act_scale) if (use_wall and sv_wall is not None) else 0.0

    n_dot = (
        0.5 * (void * k1_h + k_wall_creck) * c1
        + void * k2_h * c2
        - (2.0 / 3.0) * void * k_g3 * c5
        + void * (0.2 * k_g4a * c3 - 0.6 * k_g4b * c5)
        + void * (0.5 * k_g5a * ca2 - 0.5 * k_g5b * c5)
        + 1.0 * (terms["surf_c1"] + pw_c1) * ks_c1 * c1
        + (terms["surf2"] + p_wall) * k_s2 * c2
        + (terms["surf3"] + p_wall) * 2.0 * k_s3 * c3
        + (terms["surf_a2"] + p_wall) * 3.0 * k_s_a2 * ca2
        + (terms["surf6"] + p_wall) * 4.0 * k_s6 * c6
        + 2.0 * kc3s * c3
        + 3.0 * kca2s * ca2
        + 4.0 * (k_c6_nuc + k_c6_dim + kc6s) * c6
    )

    k_eff = micro.kappa
    if micro.kappa_radial is not None and micro.kappa_axial is not None:
        k_eff = np.maximum(micro.kappa_radial, micro.kappa_axial)
    if micro.kappa_theta is not None:
        k_eff = np.maximum(k_eff, micro.kappa_theta)
    eps_close = stefan_percolation_porosity(config.microstructureModel, config.fiberOrientation)
    darcy_g = k_eff / (k_eff + 1.0e-10)
    if micro.microstructure_model == "m7-dual-scale-tow" and micro.eps_macro is not None and micro.dual_part is not None:
        perc_g = smoothstep_closure_gate(micro.eps_macro, micro.dual_part.eps_macro_closed + 0.01, 0.04)
    else:
        perc_g = smoothstep_closure_gate(micro.eps, eps_close + 0.01, 0.04)
    if sv_ext is not None:
        dn_ext = sv_ext * i_h2o * (
            1.0 * ks_c1 * c1
            + th_w * (1.0 * k_s2 * c2 + 2.0 * k_s3 * c3 + 3.0 * k_s_a2 * ca2 + 4.0 * k_s6 * c6)
        )
        return np.where(opaque | grid.outlet_mask, 0.0, n_dot * np.where(porous, darcy_g * perc_g, 1.0) + dn_ext)
    return np.where(opaque | grid.outlet_mask, 0.0, n_dot * np.where(porous, darcy_g * perc_g, 1.0))


def _m9_propane_reaction_rates(
    config: Config,
    T_K: np.ndarray,
    micro: FeltMicrostructure,
    j_mag: np.ndarray,
    porous_mask: np.ndarray,
) -> dict[str, Any]:
    T = np.clip(T_K, 280.0, 2600.0)
    rt = R_GAS * T
    cold_gate = np.where(T > M9_PROPANE_COLD_CUTOFF_K, 1.0, 0.0)
    hom = m9_homogeneous_base_rates(T, config.pressure)
    act_scale = float(np.clip(getattr(config, "methaneActivationScale", 1.0), 0.0, 10.0))
    k_ch4_surface = m6_methane_felt_activation_rate(T, micro.s_v, porous_mask, activation_scale=act_scale) * cold_gate

    if config.microstructureModel in ("rikvold-stell-ts", "m8-laminate-crack"):
        eps_close = effective_closure_porosity(config.microstructureModel, config.fiberOrientation)
        p2_gate = smoothstep_closure_gate(micro.eps, eps_close, M4_P2_CLOSURE_BAND)
        hom["k_g1"] = np.where(porous_mask, hom["k_g1"] * p2_gate, hom["k_g1"])
        hom["k_ch4_bath_pure"] = np.where(porous_mask, hom["k_ch4_bath_pure"] * p2_gate, hom["k_ch4_bath_pure"])
        hom["k_ch4_gri"] = np.where(porous_mask, hom["k_ch4_gri"] * p2_gate, hom["k_ch4_gri"])
        k_ch4_surface = np.where(porous_mask, k_ch4_surface * p2_gate, k_ch4_surface)
    elif micro.microstructure_model == "m7-dual-scale-tow" and micro.dual_geom is not None:
        open_gate = np.maximum(micro.dual_geom["gate_macro"], micro.dual_geom["gate_micro"])
        hom["k_g1"] = np.where(porous_mask, hom["k_g1"] * open_gate, hom["k_g1"])
        hom["k_ch4_bath_pure"] = np.where(porous_mask, hom["k_ch4_bath_pure"] * open_gate, hom["k_ch4_bath_pure"])
        hom["k_ch4_gri"] = np.where(porous_mask, hom["k_ch4_gri"] * open_gate, hom["k_ch4_gri"])
        k_ch4_surface = np.where(porous_mask, k_ch4_surface * open_gate, k_ch4_surface)

    kinetic_scale = float(np.clip(config.kineticScale, 0.02, 50.0))
    ea_scale = float(np.clip(config.surfaceActivationScale, 0.5, 1.5))
    k_s2_raw = kinetic_scale * 7.24e1 * np.exp(-155000.0 * ea_scale / rt) * cold_gate
    k_s5_raw = kinetic_scale * 1.35e1 * np.exp(-126000.0 * ea_scale / rt) * cold_gate
    k_s3_raw = kinetic_scale * 4.71e5 * np.exp(-217000.0 * ea_scale / rt) * cold_gate
    k_s2, k_s5, k_s3 = m6_collision_capped_surface_velocities(T, k_s2_raw, k_s5_raw, k_s3_raw)
    k_s_a2 = m9_naphthalene_surface_velocity(T, k_s3_raw, mode="creck-chem") * cold_gate
    k_s6 = m7_pyrene_surface_velocity(T, k_s3_raw) * cold_gate

    i_h2o = 1.0 / (1.0 + config.humidityPpm / 600.0)
    f_ecvi = (
        1.0 + 0.85 * np.minimum(1.0, j_mag / 1.5e4)
        if (config.heatingMode == "ecvi" and config.electrodeCurrent > 0.0)
        else np.ones_like(T)
    )
    return {
        **hom,
        "k_ch4_surface": k_ch4_surface,
        "k_s2": k_s2,
        "k_s5": k_s5,
        "k_s3": k_s3,
        "k_s_a2": k_s_a2,
        "k_s6": k_s6,
        "i_h2o": i_h2o,
        "f_ecvi": f_ecvi,
    }


def _m9_propane_surface_terms(
    config: Config,
    micro: FeltMicrostructure,
    p_porous: np.ndarray,
    subgrid_mask: np.ndarray,
    half_thick: float,
    c2: np.ndarray,
    c3: np.ndarray,
    c4: np.ndarray,
    c5: np.ndarray,
    ca2: np.ndarray,
    c6: np.ndarray,
    kin: dict[str, Any],
    d_eff_a2_r: np.ndarray,
    d_in_tow_a2: np.ndarray | None,
    d_eff6_r: np.ndarray,
    d_in_tow_6: np.ndarray | None,
) -> dict[str, np.ndarray]:
    """Compute exact 5-species surface factors (C2H4, C2H2, C6H6, C10H8, C16H10) for M9-B under canonical li-ratio-pi."""
    h_scale = float(np.clip(config.hydrogenInhibitionScale, 0.1, 10.0))
    i2, i5, i3, ia2, i6 = m9_surface_h2_inhibition(c2, c5, c3, ca2, c6, c4, h_scale=h_scale)
    d_eff_sub = micro.d_eff_radial if micro.d_eff_radial is not None else micro.d_eff
    out: dict[str, np.ndarray] = {"i2": i2, "i5": i5, "i3": i3, "ia2": ia2, "i6": i6}

    if (
        micro.microstructure_model == "m7-dual-scale-tow"
        and micro.dual_geom is not None
        and micro.dual_part is not None
        and micro.d_in_tow_trans is not None
    ):
        geom, part = micro.dual_geom, micro.dual_part
        l_tow = part.l_tow_m
        sv_tot = np.maximum(micro.s_v, 1.0e-18)
        scale_porous = np.where(micro.s_v > 1.0e-12, p_porous / sv_tot, 0.0)
        p_mic_raw = scale_porous * geom["sv_micro_open"]
        p_mac_raw = scale_porous * geom["sv_macro_open"]
        active_tow = (part.v_tow > 1.0e-9) & (geom["sv_in_tow_open"] > 1.0e-12)

        specs = [
            ("2", kin["k_s2"], i2, d_eff_sub[1], micro.d_in_tow_trans[1]),
            ("5", kin["k_s5"], i5, d_eff_sub[4], micro.d_in_tow_trans[4]),
            ("3", kin["k_s3"], i3, d_eff_sub[2], micro.d_in_tow_trans[2]),
            ("_a2", kin["k_s_a2"], ia2, d_eff_a2_r, d_in_tow_a2 if d_in_tow_a2 is not None else micro.d_in_tow_trans[2]),
            ("6", kin["k_s6"], i6, d_eff6_r, d_in_tow_6 if d_in_tow_6 is not None else micro.d_in_tow_trans[2]),
        ]
        for sfx, k_s, inhib, d_sub_i, d_tow_i in specs:
            if np.any(active_tow):
                k_in = geom["sv_in_tow_open"] * inhib * kin["i_h2o"] * kin["f_ecvi"] * k_s
                phi = np.where(active_tow, l_tow * np.sqrt(np.maximum(k_in, 0.0) / np.maximum(d_tow_i, 1.0e-12)), 0.0)
                eta_tow = np.clip(np.where(active_tow & (phi > 1.0e-8), np.tanh(phi) / np.maximum(phi, 1.0e-12), 1.0), 0.0, 1.0)
            else:
                eta_tow = np.ones_like(k_s, dtype=np.float64)
            sv_eff = geom["sv_micro_open"] * eta_tow + geom["sv_macro_open"]
            k_app = sv_eff * inhib * kin["i_h2o"] * kin["f_ecvi"] * k_s
            _, eta_tube = _effectiveness_factor(k_app, d_sub_i * config.diffusivityRadial, half_thick, subgrid_mask)
            base_mic = p_mic_raw * eta_tow * inhib
            base_mac = p_mac_raw * inhib
            base_tot = base_mic + base_mac
            out[f"surf{sfx}"] = base_tot * eta_tube
            out[f"base{sfx}"] = base_tot
            out[f"eta{sfx}"] = eta_tube
            out[f"surf{sfx}_micro"] = base_mic * eta_tube
            out[f"surf{sfx}_macro"] = base_mac * eta_tube
            out[f"eta_tow{sfx}"] = eta_tow
            out[f"s{sfx}_mic_unth"] = p_mic_raw * inhib * eta_tube
        return out

    specs_single = [
        ("2", kin["k_s2"], i2, d_eff_sub[1]),
        ("5", kin["k_s5"], i5, d_eff_sub[4]),
        ("3", kin["k_s3"], i3, d_eff_sub[2]),
        ("_a2", kin["k_s_a2"], ia2, d_eff_a2_r),
        ("6", kin["k_s6"], i6, d_eff6_r),
    ]
    for sfx, k_s, inhib, d_sub_i in specs_single:
        k_app = micro.s_v * inhib * kin["i_h2o"] * kin["f_ecvi"] * k_s
        _, eta_i = _effectiveness_factor(k_app, d_sub_i * config.diffusivityRadial, half_thick, subgrid_mask)
        base_i = p_porous * inhib
        out[f"surf{sfx}"] = base_i * eta_i
        out[f"base{sfx}"] = base_i
        out[f"eta{sfx}"] = eta_i
    return out


def _m9_propane_local_gas_rates(
    kin: dict[str, Any],
    t_clip: np.ndarray,
    pressure_kpa: float,
    cold_gate: np.ndarray,
    c1: np.ndarray,
    cm: np.ndarray,
    c2: np.ndarray,
    c5: np.ndarray,
    c3: np.ndarray,
    ca2: np.ndarray,
    c6: np.ndarray,
    c4: np.ndarray,
    x_h2_in: float,
    i_h2_feed_ch4: np.ndarray,
    k_c6_base_t: np.ndarray,
    k_haca_t: np.ndarray,
):
    c_tot = max(float(pressure_kpa) * 1000.0, 100.0) / (R_GAS * np.maximum(t_clip, 300.0))
    c_hc = (
        np.maximum(c1, 0.0) + np.maximum(cm, 0.0) + np.maximum(c2, 0.0) + np.maximum(c5, 0.0)
        + np.maximum(c3, 0.0) + np.maximum(ca2, 0.0) + np.maximum(c6, 0.0)
    )
    c4_rxn = np.maximum(np.maximum(c4, 0.0) - float(np.clip(x_h2_in, 0.0, 0.95)) * c_tot, 0.0)
    x_hc = np.clip(c_hc / np.maximum(np.maximum(c_tot - c4_rxn, c_hc), 1.0e-9), 1.0e-4, 1.0)
    x_h2_loc = np.clip(np.maximum(c4, 0.0) / np.maximum(c_tot, 1.0e-12), 0.0, 0.95)
    f_h2_c6 = m7_creck_c6_h2_inhibition(t_clip, pressure_kpa, x_h2_loc)
    f_h2_haca = np.minimum(f_h2_c6, 1.0)

    f_ch4 = np.clip(
        kin["f_ch4_pure"] * np.power(x_hc, M9_F_CH4_XHC_EXP) * (1.0 + M9_F_CH4_H2_ALPHA * float(np.clip(x_h2_in, 0.0, 0.95))),
        0.05,
        0.95,
    )
    k_ch4_gas = (
        kin["k_ch4_gri"] * i_h2_feed_ch4
        + np.maximum(kin["k_ch4_bath_pure"] - kin["k_ch4_gri"], 0.0) * np.power(x_hc, M9_KCH4_XHC_EXP) * np.minimum(i_h2_feed_ch4, 1.0)
    )
    k_g2a = kin["k_g2a_pure"] * np.power(x_hc, M9_K2A_XHC_EXP)
    k_g2b = kin["k_g2b_pure"] * np.power(x_hc, M9_K2B_XHC_EXP)
    k_g2c = kin["k_g2c_pure"] * np.power(x_hc, M9_K2C_XHC_EXP) * f_h2_haca
    k_g3 = m6_norinaga_aromatization_rate(t_clip, pressure_kpa, c5) * cold_gate

    k_haca_a2 = HACA_FRAC_A2 * k_haca_t * f_h2_haca
    k_haca_a4 = HACA_FRAC_A4 * k_haca_t * f_h2_haca
    k_a1_a2_self = (
        k_c6_base_t + np.maximum(kin["k_a1_a2_pure"] - k_c6_base_t, 0.0) * np.power(x_hc, M9_KA12_XHC_EXP)
    ) * f_h2_c6
    k_a2_a4_self = kin["k_a2_a4_pure"] * np.power(x_hc, M9_KA24_XHC_EXP) * f_h2_c6

    k_4a_a2 = k_a1_a2_self + k_haca_a2 * np.maximum(c5, 0.0)
    k_4b_a2 = 2.0 * k_haca_a2 * np.maximum(c3, 0.0)
    k_5a_a4 = k_a2_a4_self + k_haca_a4 * np.maximum(c5, 0.0)
    k_5b_a4 = 3.0 * k_haca_a4 * np.maximum(ca2, 0.0)
    return f_ch4, k_ch4_gas, k_g2a, k_g2b, k_g2c, k_g3, k_4a_a2, k_4b_a2, k_5a_a4, k_5b_a4


def _m9_propane_dep_rate(terms: dict[str, np.ndarray], kin: dict[str, Any], c2, c5, c3, c_a2, c6) -> np.ndarray:
    return (
        terms["surf2"] * 2.0 * kin["k_s2"] * c2
        + terms["surf5"] * 2.0 * kin["k_s5"] * c5
        + terms["surf3"] * 6.0 * kin["k_s3"] * c3
        + terms["surf_a2"] * 10.0 * kin["k_s_a2"] * c_a2
        + terms["surf6"] * 16.0 * kin["k_s6"] * c6
    )


def _solve_m9_propane_species(
    is_3d: bool,
    config: Config,
    grid: CylindricalGrid | CartesianGrid3D,
    gas: GasMixtureFields,
    micro: FeltMicrostructure,
    T_K: np.ndarray,
    vel_tuple: tuple[np.ndarray, ...],
    j_mag: np.ndarray,
    *,
    picard_iters: int = 5,
    cancel_event: threading.Event | None = None,
    effective_flow_slm: float | None = None,
    sv_ext: np.ndarray | None = None,
    choke_scales: dict[str, np.ndarray] | None = None,
) -> SpeciesResult:
    """2D-RZ & 3D FVM solver for canonical Phase M9-B (`m9-propane-2tier-pah`)."""
    shape = grid.region.shape
    opaque = (
        (grid.region == SOLID_GRAPHITE)
        | (grid.region == HEATER)
        | (grid.region == SUSCEPTOR)
        | (grid.region == ELECTRODE_TOP)
        | (grid.region == ELECTRODE_BOT)
        | (grid.region == OUTSIDE)
    )
    porous_mask = grid.region == POROUS
    void = _gas_void_fraction(grid.region, grid.porous_frac, micro.eps, grid.solid_frac)

    p_pa = config.pressure * 1000.0
    if np.any(grid.inlet_mask):
        t_in_vals = T_K[grid.inlet_mask]
        if float(np.max(t_in_vals) - np.min(t_in_vals)) == 0.0:
            t_in_k = float(np.mean(t_in_vals))
        elif not is_3d:
            in_areas = inlet_face_areas(config, grid)
            t_in_k = float(np.sum(in_areas) / np.sum(in_areas / np.maximum(t_in_vals, 1.0)))
        else:
            t_in_k = float(t_in_vals.size / np.sum(1.0 / np.maximum(t_in_vals, 1.0)))
    else:
        t_in_k = 300.0
    c_tot_in = p_pa / (R_GAS * t_in_k)
    x_prec_in = 0.0 if config.gas == "argon" else config.fraction / 100.0
    x_h2_in = (1.0 - x_prec_in) if config.carrier == "hydrogen" else 0.0
    c1_in = c_tot_in * x_prec_in
    c4_in = c_tot_in * x_h2_in
    flow_slm = float(effective_flow_slm) if effective_flow_slm is not None else resolve_inlet_flow_slm(config, grid, t_in_k)[0]
    inlet_c_flux = slm_to_carbon_molar_flow(flow_slm, config.gas, config.fraction)
    q_in_total = slm_to_actual_volumetric_flow(flow_slm, p_pa, t_in_k)

    if config.gas == "argon" or config.fraction <= 0.0:
        z = np.zeros(shape, dtype=np.float64)
        return SpeciesResult(
            z, z, z, np.where(grid.region == OUTSIDE, 0.0, c4_in), z, z, z, 0.0, 0.0, 0.0,
            convergence=make_no_reaction_record(config.speciesConvergenceMode),
            instantaneous_carbon_imbalance_pct=None,
            inlet_vol_flow_m3_s=q_in_total,
            discrete_inlet_c_flux=0.0,
            effective_flow_slm=flow_slm,
            c_ch4=z,
            c_a2=z,
            outlet_light_pah_ppm=0.0,
            peak_light_pah_mol_m3=0.0,
            light_pah_carbon_flux=0.0,
            r_wall_flux_m2=z,
        )

    kin = _m9_propane_reaction_rates(config, T_K, micro, j_mag, porous_mask)

    if is_3d:
        assert isinstance(grid, CartesianGrid3D)
        nz, ny, nx = shape
        ux, uy, uz = vel_tuple
        ax, ay, az = grid.dy * grid.dz, grid.dx * grid.dz, grid.dx * grid.dy
        fx_o = opaque[:, :, :-1] | opaque[:, :, 1:]
        fy_o = opaque[:, :-1, :] | opaque[:, 1:, :]
        fz_o = opaque[:-1, :, :] | opaque[1:, :, :]
        q_x = np.where(fx_o, 0.0, ux * ax)
        q_y = np.where(fy_o, 0.0, uy * ay)
        q_z = np.where(fz_o, 0.0, uz * az)
        div_q = np.zeros(shape, dtype=np.float64)
        div_q[:, :, :-1] += q_x
        div_q[:, :, 1:] -= q_x
        div_q[:, :-1, :] += q_y
        div_q[:, 1:, :] -= q_y
        div_q[:-1, :, :] += q_z
        div_q[1:, :, :] -= q_z
        if config.buoyancyMode in ("boussinesq", "variable-density"):
            q_out_field = np.where(grid.outlet_mask, np.maximum(-div_q, 0.0), 0.0)
        else:
            out_area = ay if config.route in ("bottom", "top") else ax
            q_out_field = np.zeros(shape, dtype=np.float64)
            for iz, iy, ix in np.argwhere(grid.outlet_mask):
                if config.route == "bottom" and iy > 0:
                    q_out_field[iz, iy, ix] = max(float(uy[iz, iy - 1, ix]), 0.0) * out_area
                elif config.route == "top" and iy < ny - 1:
                    q_out_field[iz, iy, ix] = max(-float(uy[iz, iy, ix]), 0.0) * out_area
                elif config.route == "side" and ix > 0:
                    q_out_field[iz, iy, ix] = max(float(ux[iz, iy, ix - 1]), 0.0) * out_area
        q_in_cell = np.zeros(shape, dtype=np.float64)
        n_in = int(np.sum(grid.inlet_mask))
        if n_in > 0:
            q_in_cell[grid.inlet_mask] = q_in_total / n_in
        discrete_inlet_c_flux = float(np.sum(q_in_cell[grid.inlet_mask]) * c1_in * 3.0)
        cell_vol: np.ndarray | float = grid.cell_vol
        idx = np.arange(nz * ny * nx, dtype=np.int32).reshape(nz, ny, nx)
        row_cat = np.concatenate([
            idx.ravel(),
            idx[:, :, :-1].ravel(), idx[:, :, 1:].ravel(),
            idx[:, :-1, :].ravel(), idx[:, 1:, :].ravel(),
            idx[:-1, :, :].ravel(), idx[1:, :, :].ravel(),
        ])
        col_cat = np.concatenate([
            idx.ravel(),
            idx[:, :, 1:].ravel(), idx[:, :, :-1].ravel(),
            idx[:, 1:, :].ravel(), idx[:, :-1, :].ravel(),
            idx[1:, :, :].ravel(), idx[:-1, :, :].ravel(),
        ])
    else:
        assert isinstance(grid, CylindricalGrid)
        ny, nr = shape
        ur, uy = vel_tuple
        q_e = ur * grid.area_r[:, 1:-1]
        q_n = uy * grid.area_y[1:-1, :]
        fr_o = opaque[:, :-1] | opaque[:, 1:]
        fy_o = opaque[:-1, :] | opaque[1:, :]
        q_e = np.where(fr_o, 0.0, q_e)
        q_n = np.where(fy_o, 0.0, q_n)
        inlet_row = 0 if config.route == "bottom" else ny - 1
        b_area = np.zeros(shape, dtype=np.float64)
        b_area[inlet_row, :] = grid.area_y[0 if config.route == "bottom" else -1, :]
        in_fa = b_area[grid.inlet_mask]
        q_in_cell = np.zeros(shape, dtype=np.float64)
        q_in_cell[grid.inlet_mask] = q_in_total * in_fa / max(float(np.sum(in_fa)), 1.0e-18)
        discrete_inlet_c_flux = float(np.sum(q_in_cell[grid.inlet_mask]) * c1_in * 3.0)
        q_out_raw = np.zeros(shape, dtype=np.float64)
        if config.route == "bottom":
            q_out_raw[-1, :] = np.maximum(q_n[-1, :], 0.0)
        else:
            q_out_raw[0, :] = np.maximum(-q_n[0, :], 0.0)
        q_out_field = np.where(grid.outlet_mask, q_out_raw, 0.0)
        cell_vol = grid.vol
        idx = np.arange(ny * nr, dtype=np.int32).reshape(ny, nr)
        row_cat = np.concatenate([idx.ravel(), idx[:, :-1].ravel(), idx[:, 1:].ravel(), idx[:-1, :].ravel(), idx[1:, :].ravel()])
        col_cat = np.concatenate([idx.ravel(), idx[:, 1:].ravel(), idx[:, :-1].ravel(), idx[1:, :].ravel(), idx[:-1, :].ravel()])
        div_q = np.zeros(shape, dtype=np.float64)
        div_q[:, :-1] += q_e
        div_q[:, 1:] -= q_e
        div_q[:-1, :] += q_n
        div_q[1:, :] -= q_n

    n_tot = int(np.prod(shape))
    t_clip = np.clip(T_K, 280.0, 2600.0)
    cold_gate = np.where(t_clip > M9_PROPANE_COLD_CUTOFF_K, 1.0, 0.0)

    use_wall = config.wallReactionMode == "graphite-wall"
    use_ext = sv_ext is not None
    sv_wall = ((m6_wall_sv_3d(grid) if is_3d else m6_wall_sv_2d(grid)) * void) if use_wall else None
    act_scale_wall = float(np.clip(getattr(config, "methaneActivationScale", 1.0), 0.0, 10.0))
    k_ch4_wall = (
        m6_methane_activation_velocity(T_K, activation_scale=act_scale_wall, kinetics_model=config.kineticsModel) * sv_wall * cold_gate
        if (use_wall and sv_wall is not None)
        else None
    )

    # Diffusivities: 0..5 SPECIES_KEYS, 6=lightPah(C10H8), 7=heavyPah(C16H10), 8=methane(CH4), 9=soot
    d_soot = np.where(opaque, 1.0e-12, np.where(porous_mask, 1.0e-8, 1.0e-5))
    if is_3d:
        assert isinstance(grid, CartesianGrid3D)
        dx_l, dy_l, dz_l = _directional_diffusion_3d(config, grid, gas, micro)
        cos2, sin2 = _cylindrical_projection_weights_3d(grid)

        def _proj3d(d_mol: np.ndarray, d_r: np.ndarray, d_a: np.ndarray, d_th: np.ndarray):
            if d_th is d_r:
                dx = _species_effective_diff(grid.region, grid.porous_frac, d_mol, config.diffusivityRadial * d_r)
                dz = dx
            else:
                dx = _species_effective_diff(grid.region, grid.porous_frac, d_mol, config.diffusivityRadial * (d_r * cos2 + d_th * sin2))
                dz = _species_effective_diff(grid.region, grid.porous_frac, d_mol, config.diffusivityRadial * (d_r * sin2 + d_th * cos2))
            dy = _species_effective_diff(grid.region, grid.porous_frac, d_mol, config.diffusivityAxial * d_a)
            return dx, dy, dz

        d_mol_a2, d_eff_a2_r, d_eff_a2_a, d_eff_a2_th = m9_naphthalene_diffusivity_3d(config, micro, T_K)
        dxa2, dya2, dza2 = _proj3d(d_mol_a2, d_eff_a2_r, d_eff_a2_a, d_eff_a2_th)
        d_mol6, d_eff6_r, d_eff6_a, d_eff6_th = m7_pyrene_diffusivity_3d(config, micro, T_K)
        dx6, dy6, dz6 = _proj3d(d_mol6, d_eff6_r, d_eff6_a, d_eff6_th)
        d_mol_m, d_eff_mr, d_eff_ma, d_eff_mth = m8_ch4_diffusivity_3d(config, micro, T_K)
        dxm, dym, dzm = _proj3d(d_mol_m, d_eff_mr, d_eff_ma, d_eff_mth)
        diff_x = [*dx_l, dxa2, dx6, dxm, d_soot]
        diff_y = [*dy_l, dya2, dy6, dym, d_soot]
        diff_z = [*dz_l, dza2, dz6, dzm, d_soot]
    else:
        dr_l, dy_l = _directional_diffusion(config, grid, gas, micro)
        d_mol_a2, d_eff_a2_r, d_eff_a2_a = m9_naphthalene_diffusivity(config, micro, T_K)
        dra2 = _species_effective_diff(grid.region, grid.porous_frac, d_mol_a2, config.diffusivityRadial * d_eff_a2_r)
        dya2 = _species_effective_diff(grid.region, grid.porous_frac, d_mol_a2, config.diffusivityAxial * d_eff_a2_a)
        d_mol6, d_eff6_r, d_eff6_a = m7_pyrene_diffusivity(config, micro, T_K)
        dr6 = _species_effective_diff(grid.region, grid.porous_frac, d_mol6, config.diffusivityRadial * d_eff6_r)
        dy6 = _species_effective_diff(grid.region, grid.porous_frac, d_mol6, config.diffusivityAxial * d_eff6_a)
        d_mol_m, d_eff_mr, d_eff_ma = m8_ch4_diffusivity(config, micro, T_K)
        drm = _species_effective_diff(grid.region, grid.porous_frac, d_mol_m, config.diffusivityRadial * d_eff_mr)
        dym = _species_effective_diff(grid.region, grid.porous_frac, d_mol_m, config.diffusivityAxial * d_eff_ma)
        diff_r = [*dr_l, dra2, dr6, drm, d_soot]
        diff_y = [*dy_l, dya2, dy6, dym, d_soot]

    d_in_tow_a2 = m9_naphthalene_in_tow_diffusivity(micro, d_mol_a2, T_K) if micro.microstructure_model == "m7-dual-scale-tow" else None
    d_in_tow_6 = m7_pyrene_in_tow_diffusivity(micro, d_mol6, T_K) if micro.microstructure_model == "m7-dual-scale-tow" else None

    sp_keys = (*SPECIES_KEYS, "lightPah", "heavyPah", "methane")
    residuals: list[dict[str, float]] = []
    mode = config.speciesConvergenceMode
    linear_rtol = min(1.0e-7, 0.01 * config.speciesRtol) if mode == "adaptive" else 1.0e-5
    linear_maxiter = 400 if mode == "adaptive" else 220

    def solve_scalar(sp_idx: int, source: np.ndarray, sink_coeff: np.ndarray, c_in_val: float, x0: np.ndarray) -> np.ndarray:
        if not (np.all(np.isfinite(source)) and np.all(np.isfinite(sink_coeff)) and math.isfinite(c_in_val)):
            return np.full(shape, np.nan, dtype=np.float64)
        if not is_3d:
            assert isinstance(grid, CylindricalGrid)
            r_d, y_d = diff_r[sp_idx], diff_y[sp_idx]
            de = np.where(fr_o, 0.0, _face_diffusion(r_d[:, :-1], r_d[:, 1:]) * grid.area_r[:, 1:-1] / grid.dr)
            dn = np.where(fy_o, 0.0, _face_diffusion(y_d[:-1, :], y_d[1:, :]) * grid.area_y[1:-1, :] / grid.dy)
            if choke_scales is not None:
                de = de * choke_scales["r"]
                dn = dn * choke_scales["y"]
            ae = de + np.maximum(-q_e, 0.0)
            aw = de + np.maximum(q_e, 0.0)
            an = dn + np.maximum(-q_n, 0.0)
            as_ = dn + np.maximum(q_n, 0.0)
            ap = np.zeros(shape, dtype=np.float64)
            ap[:, :-1] += ae
            ap[:, 1:] += aw
            ap[:-1, :] += an
            ap[1:, :] += as_
            ap += div_q + np.maximum(sink_coeff, 0.0) * cell_vol + q_out_field
            ap = np.maximum(ap, 1.0e-18)
            rhs = source * cell_vol
            rhs[grid.inlet_mask] += q_in_cell[grid.inlet_mask] * c_in_val
            ae_m = np.where(opaque[:, :-1], 0.0, ae)
            aw_m = np.where(opaque[:, 1:], 0.0, aw)
            an_m = np.where(opaque[:-1, :], 0.0, an)
            as_m = np.where(opaque[1:, :], 0.0, as_)
            ap_m = np.where(opaque, 1.0, ap)
            rhs = np.where(opaque, 0.0, rhs)
            rhs_vec = rhs.ravel()
            if float(np.linalg.norm(rhs_vec)) <= 1.0e-250:
                if sp_idx < len(sp_keys):
                    residuals[-1][sp_keys[sp_idx]] = 0.0
                return np.zeros(shape, dtype=np.float64)
            vals = np.concatenate([ap_m.ravel(), -ae_m.ravel(), -aw_m.ravel(), -an_m.ravel(), -as_m.ravel()])
            mat = sp.coo_matrix((vals, (row_cat, col_cat)), shape=(n_tot, n_tot)).tocsc()
            raw_sol = spla.spsolve(mat, rhs_vec)
            if not np.all(np.isfinite(raw_sol)):
                return raw_sol.reshape(shape)
            sol = np.maximum(raw_sol, 0.0)
            if sp_idx < len(sp_keys):
                rv = relative_residual(mat @ sol, rhs_vec)
                if math.isfinite(rv):
                    residuals[-1][sp_keys[sp_idx]] = rv
            return sol.reshape(shape)
        assert isinstance(grid, CartesianGrid3D)
        dxf, dyf, dzf = diff_x[sp_idx], diff_y[sp_idx], diff_z[sp_idx]
        dx_f = np.where(fx_o, 0.0, _face_diffusion(dxf[:, :, :-1], dxf[:, :, 1:]) * ax / grid.dx)
        dy_f = np.where(fy_o, 0.0, _face_diffusion(dyf[:, :-1, :], dyf[:, 1:, :]) * ay / grid.dy)
        dz_f = np.where(fz_o, 0.0, _face_diffusion(dzf[:-1, :, :], dzf[1:, :, :]) * az / grid.dz)
        if choke_scales is not None:
            dx_f = dx_f * choke_scales["x"]
            dy_f = dy_f * choke_scales["y"]
            dz_f = dz_f * choke_scales["z"]
        ae = dx_f + np.maximum(-q_x, 0.0)
        aw = dx_f + np.maximum(q_x, 0.0)
        an = dy_f + np.maximum(-q_y, 0.0)
        as_ = dy_f + np.maximum(q_y, 0.0)
        af = dz_f + np.maximum(-q_z, 0.0)
        ab = dz_f + np.maximum(q_z, 0.0)
        ap = np.zeros(shape, dtype=np.float64)
        ap[:, :, :-1] += ae
        ap[:, :, 1:] += aw
        ap[:, :-1, :] += an
        ap[:, 1:, :] += as_
        ap[:-1, :, :] += af
        ap[1:, :, :] += ab
        ap += div_q + np.maximum(sink_coeff, 0.0) * cell_vol + q_out_field
        ap = np.maximum(ap, 1.0e-18)
        rhs = source * cell_vol
        rhs[grid.inlet_mask] += q_in_cell[grid.inlet_mask] * c_in_val
        ae_m = np.where(opaque[:, :, :-1], 0.0, ae)
        aw_m = np.where(opaque[:, :, 1:], 0.0, aw)
        an_m = np.where(opaque[:, :-1, :], 0.0, an)
        as_m = np.where(opaque[:, 1:, :], 0.0, as_)
        af_m = np.where(opaque[:-1, :, :], 0.0, af)
        ab_m = np.where(opaque[1:, :, :], 0.0, ab)
        ap_m = np.where(opaque, 1.0, ap)
        rhs = np.where(opaque, 0.0, rhs)
        rhs_vec = rhs.ravel()
        b_norm = float(np.linalg.norm(rhs_vec))
        if b_norm <= 1.0e-250:
            if sp_idx < len(sp_keys):
                residuals[-1][sp_keys[sp_idx]] = 0.0
            return np.zeros(shape, dtype=np.float64)
        vals = np.concatenate([ap_m.ravel(), -ae_m.ravel(), -aw_m.ravel(), -an_m.ravel(), -as_m.ravel(), -af_m.ravel(), -ab_m.ravel()])
        mat = sp.coo_matrix((vals, (row_cat, col_cat)), shape=(n_tot, n_tot)).tocsr()
        inv_d = 1.0 / np.maximum(ap_m.ravel(), 1.0e-18)
        m_pre = spla.LinearOperator((n_tot, n_tot), matvec=lambda v: inv_d * v)
        if b_norm < 1.0e-12:
            with np.errstate(over="ignore", invalid="ignore"):
                x0_s = x0.ravel() / b_norm
            if not np.all(np.isfinite(x0_s)):
                x0_s = np.zeros(n_tot, dtype=np.float64)
            raw_s, info = spla.bicgstab(mat, rhs_vec / b_norm, x0=x0_s, M=m_pre, rtol=linear_rtol, atol=0.0, maxiter=linear_maxiter)
            raw_sol = raw_s * b_norm
        else:
            raw_sol, info = spla.bicgstab(mat, rhs_vec, x0=x0.ravel(), M=m_pre, rtol=linear_rtol, atol=0.0, maxiter=linear_maxiter)
        if info != 0 or not np.all(np.isfinite(raw_sol)):
            raw_sol = spla.spsolve(mat.tocsc(), rhs_vec)
        if not np.all(np.isfinite(raw_sol)):
            return raw_sol.reshape(shape)
        sol = np.maximum(raw_sol, 0.0)
        if sp_idx < len(sp_keys):
            rv = relative_residual(mat @ sol, rhs_vec)
            if math.isfinite(rv):
                residuals[-1][sp_keys[sp_idx]] = rv
        return sol.reshape(shape)

    c1_l = np.where(opaque, 0.0, c1_in)
    cm_l = np.zeros(shape, dtype=np.float64)
    c2_l = np.zeros(shape, dtype=np.float64)
    c3_l = np.zeros(shape, dtype=np.float64)
    c4_l = np.where(opaque, 0.0, c4_in)
    c5_l = np.zeros(shape, dtype=np.float64)
    ca2_l = np.zeros(shape, dtype=np.float64)
    c6_l = np.zeros(shape, dtype=np.float64)
    cs_l = np.zeros(shape, dtype=np.float64)
    ns_l = np.zeros(shape, dtype=np.float64)
    soot_gas_void = np.where(porous_mask | opaque, 0.0, void)

    h_scale = float(np.clip(config.hydrogenInhibitionScale, 0.1, 10.0))
    i_h2_feed_ch4 = m6_gri_h2_inhibition(t_clip, config.pressure, x_h2_in / max(x_prec_in, 1.0e-12))
    k_c6_base_t = m7_creck_c6_base_rate(t_clip, config.pressure) * cold_gate
    k_haca_t = m7_creck_haca_rate(t_clip) * cold_gate
    k_dim_t = m7_pyrene_dimerization_rate(t_clip) * cold_gate

    p_porous = np.where(porous_mask, grid.porous_frac * micro.s_v * kin["i_h2o"] * kin["f_ecvi"], 0.0)
    subgrid_mask = _tube_subgrid_mask(config, grid)
    half_thick = max(grid.layer_thickness_m * 0.5, 0.002)

    omega = float(config.speciesRelaxation)
    max_iters = int(config.speciesMaxIterations) if mode == "adaptive" else max(picard_iters, 8)
    active_sp = active_species_keys(config.gas, has_mechanism=False, kinetics_model=config.kineticsModel)
    tracker = SpeciesConvergenceTracker(
        mode=mode,
        rtol=config.speciesRtol,
        max_iterations=max_iters,
        relaxation=omega,
        active_species=active_sp,
        active_mask=~opaque,
        deposition_mask=((porous_mask | (sv_ext > 0.0)) & (~opaque)) if (use_ext and sv_ext is not None) else (porous_mask & (~opaque)),
        cell_volumes=cell_vol,
    )

    last_finite: tuple[Any, ...] | None = None
    decision: SpeciesConvergenceDecision | None = None
    zeros_arr = np.zeros(shape, dtype=np.float64)

    for _ in range(max_iters):
        _check_cancel(cancel_event)
        residuals.append({})
        terms = _m9_propane_surface_terms(
            config, micro, p_porous, subgrid_mask, half_thick,
            c2_l, c3_l, c4_l, c5_l, ca2_l, c6_l, kin,
            d_eff_a2_r, d_in_tow_a2, d_eff6_r, d_in_tow_6,
        )
        i2_w, i5_w, i3_w, ia2_w, i6_w = terms["i2"], terms["i5"], terms["i3"], terms["ia2"], terms["i6"]
        p_w_base = (sv_wall * kin["i_h2o"]) if (use_wall and sv_wall is not None) else 0.0
        pw2 = p_w_base * i2_w
        pw5 = p_w_base * i5_w
        pw3 = p_w_base * i3_w
        pwa2 = p_w_base * ia2_w
        pw6 = p_w_base * i6_w
        p_e_base = (sv_ext * kin["i_h2o"]) if (use_ext and sv_ext is not None) else 0.0
        pe2 = p_e_base * i2_w
        pe5 = p_e_base * i5_w
        pe3 = p_e_base * i3_w
        pea2 = p_e_base * ia2_w
        pe6 = p_e_base * i6_w
        pw2_tot = (pw2 + pe2) if use_ext else pw2
        pw5_tot = (pw5 + pe5) if use_ext else pw5
        pw3_tot = (pw3 + pe3) if use_ext else pw3
        pwa2_tot = (pwa2 + pea2) if use_ext else pwa2
        pw6_tot = (pw6 + pe6) if use_ext else pw6

        theta_soot = m3_lh_site_fraction("m3-lh-pathway", c2_l, c4_l, c5_l, hydrogen_inhibition_scale=h_scale)
        k_c5_grw, k_c3_soot, k_ca2_soot, k_c6_cond, k_coag_lin, a_soot_s = _m9_pyrolytic_soot_terms(
            T_K, cs_l, ns_l, soot_gas_void, theta_soot, kin["k_s5"], kin["k_s3"], kin["k_s_a2"], kin["k_s6"], cs_thresh=1.0e-24,
        )
        f_ch4, k_ch4_gas, k_g2a, k_g2b, k_g2c, k_g3, k_4a_a2, k_4b_a2, k_5a_a4, k_5b_a4 = _m9_propane_local_gas_rates(
            kin, t_clip, config.pressure, cold_gate,
            c1_l, cm_l, c2_l, c5_l, c3_l, ca2_l, c6_l, c4_l,
            x_h2_in, i_h2_feed_ch4, k_c6_base_t, k_haca_t,
        )

        # Acyclic M-matrix DAG: C3H8 -> CH4 -> C2H4 -> C2H2 -> C6H6 -> C10H8 -> C16H10 -> (C_soot, N_soot) -> H2
        k1_eff = void * kin["k_g1"]
        c1_s = solve_scalar(0, zeros_arr, k1_eff, c1_in, c1_l)
        i_h2_ch4_act = _creck_methane_activation_h2_inhibition(T_K, c4_l, cm_l)
        k_ch4_surf_tot = grid.porous_frac * kin["k_ch4_surface"] + (k_ch4_wall if k_ch4_wall is not None else 0.0)
        k_ch4_eff = void * k_ch4_gas + k_ch4_surf_tot * i_h2_ch4_act
        cm_s = solve_scalar(8, f_ch4 * k1_eff * c1_s, k_ch4_eff, 0.0, cm_l)
        src_2 = (1.5 - 0.5 * f_ch4) * k1_eff * c1_s + 0.5 * k_ch4_eff * cm_s
        sink_2 = void * (k_g2a + k_g2b + k_g2c) + (terms["surf2"] + pw2_tot) * kin["k_s2"]
        c2_s = solve_scalar(1, src_2, sink_2, 0.0, c2_l)
        src_5 = void * k_g2a * c2_s
        sink_5 = void * (k_g3 + k_4b_a2 + k_5b_a4) + (terms["surf5"] + pw5_tot) * kin["k_s5"] + k_c5_grw
        c5_s = solve_scalar(4, src_5, sink_5, 0.0, c5_l)
        src_3 = void * (1.0 / 3.0) * (k_g2b * c2_s + k_g3 * c5_s)
        sink_3 = void * k_4a_a2 + (terms["surf3"] + pw3_tot) * kin["k_s3"] + k_c3_soot
        c3_s = solve_scalar(2, src_3, sink_3, 0.0, c3_l)
        src_a2 = void * ((1.0 / 5.0) * k_g2c * c2_s + (3.0 / 5.0) * k_4a_a2 * c3_s + (1.0 / 5.0) * k_4b_a2 * c5_s)
        sink_a2 = void * k_5a_a4 + (terms["surf_a2"] + pwa2_tot) * kin["k_s_a2"] + k_ca2_soot
        ca2_s = solve_scalar(6, src_a2, sink_a2, 0.0, ca2_l)
        k_c6_dim = soot_gas_void * 2.0 * k_dim_t * np.maximum(c6_l, 0.0)
        src_6 = void * ((5.0 / 8.0) * k_5a_a4 * ca2_s + (1.0 / 8.0) * k_5b_a4 * c5_s)
        sink_6 = (terms["surf6"] + pw6_tot) * kin["k_s6"] + k_c6_dim + k_c6_cond
        c6_s = solve_scalar(7, src_6, sink_6, 0.0, c6_l)
        r_soot_c_s = (
            2.0 * k_c5_grw * c5_s
            + 6.0 * k_c3_soot * c3_s
            + 10.0 * k_ca2_soot * ca2_s
            + 16.0 * (k_c6_dim + k_c6_cond) * c6_s
        )
        if np.all(np.isfinite(r_soot_c_s)) and np.any(r_soot_c_s > 0.0):
            cs_s = solve_scalar(9, r_soot_c_s, zeros_arr, 0.0, cs_l)
            ns_s = solve_scalar(9, 0.5 * k_c6_dim * c6_s, k_coag_lin, 0.0, ns_l)
        else:
            cs_s = np.zeros(shape, dtype=np.float64)
            ns_s = np.zeros(shape, dtype=np.float64)
        src_4 = (
            (1.0 - f_ch4) * k1_eff * c1_s
            + 1.0 * k_ch4_eff * cm_s
            + void * (k_g2a + k_g2b + (6.0 / 5.0) * k_g2c) * c2_s
            + void * ((3.0 / 5.0) * k_4a_a2 * c3_s + (1.0 / 5.0) * k_4b_a2 * c5_s)
            + void * ((7.0 / 8.0) * k_5a_a4 * ca2_s + (3.0 / 8.0) * k_5b_a4 * c5_s)
            + (terms["surf2"] + pw2_tot) * 2.0 * kin["k_s2"] * c2_s
            + (terms["surf5"] + pw5_tot) * 1.0 * kin["k_s5"] * c5_s
            + (terms["surf3"] + pw3_tot) * 3.0 * kin["k_s3"] * c3_s
            + (terms["surf_a2"] + pwa2_tot) * 4.0 * kin["k_s_a2"] * ca2_s
            + (terms["surf6"] + pw6_tot) * 5.0 * kin["k_s6"] * c6_s
            + 1.0 * k_c5_grw * c5_s
            + 3.0 * k_c3_soot * c3_s
            + 4.0 * k_ca2_soot * ca2_s
            + 5.0 * (k_c6_dim + k_c6_cond) * c6_s
        )
        c4_s = solve_scalar(3, src_4, zeros_arr, c4_in, c4_l)

        r_c_s = _m9_propane_dep_rate(terms, kin, c2_s, c5_s, c3_s, ca2_s, c6_s)
        r_c_wall_s = (
            pw2 * 2.0 * kin["k_s2"] * c2_s
            + pw5 * 2.0 * kin["k_s5"] * c5_s
            + pw3 * 6.0 * kin["k_s3"] * c3_s
            + pwa2 * 10.0 * kin["k_s_a2"] * ca2_s
            + pw6 * 16.0 * kin["k_s6"] * c6_s
        ) if (use_wall and sv_wall is not None) else None
        r_c_ext_s = (
            pe2 * 2.0 * kin["k_s2"] * c2_s
            + pe5 * 2.0 * kin["k_s5"] * c5_s
            + pe3 * 6.0 * kin["k_s3"] * c3_s
            + pea2 * 10.0 * kin["k_s_a2"] * ca2_s
            + pe6 * 16.0 * kin["k_s6"] * c6_s
        ) if (use_ext and sv_ext is not None) else None
        all_fin = all(np.all(np.isfinite(a)) for a in (c1_s, cm_s, c2_s, c3_s, c4_s, c5_s, ca2_s, c6_s, cs_s, ns_s))
        if not all_fin:
            r_c_s = np.full(shape, np.nan, dtype=np.float64)

        r_c_unrel = None
        if omega < 1.0 and all_fin:
            t_ev = _m9_propane_surface_terms(
                config, micro, p_porous, subgrid_mask, half_thick,
                c2_s, c3_s, c4_s, c5_s, ca2_s, c6_s, kin,
                d_eff_a2_r, d_in_tow_a2, d_eff6_r, d_in_tow_6,
            )
            r_c_unrel = _m9_propane_dep_rate(t_ev, kin, c2_s, c5_s, c3_s, ca2_s, c6_s)
            if use_ext and sv_ext is not None:
                r_c_unrel = r_c_unrel + sv_ext * kin["i_h2o"] * (
                    t_ev["i2"] * 2.0 * kin["k_s2"] * c2_s
                    + t_ev["i5"] * 2.0 * kin["k_s5"] * c5_s
                    + t_ev["i3"] * 6.0 * kin["k_s3"] * c3_s
                    + t_ev["ia2"] * 10.0 * kin["k_s_a2"] * ca2_s
                    + t_ev["i6"] * 16.0 * kin["k_s6"] * c6_s
                )

        decision = tracker.observe(
            lagged_species={
                "precursor": c1_l, "methane": cm_l, "ethylene": c2_l, "pah": c3_l,
                "hydrogen": c4_l, "acetylene": c5_l, "lightPah": ca2_l, "heavyPah": c6_l,
            },
            solved_species={
                "precursor": c1_s, "methane": cm_s, "ethylene": c2_s, "pah": c3_s,
                "hydrogen": c4_s, "acetylene": c5_s, "lightPah": ca2_s, "heavyPah": c6_s,
            },
            deposition_rate=(r_c_s + r_c_ext_s) if (use_ext and r_c_ext_s is not None) else r_c_s,
            linear_residuals=residuals[-1],
            unrelaxed_deposition_rate=r_c_unrel,
        )
        if decision.stop_reason == "non_finite":
            if residuals and not residuals[-1]:
                residuals.pop()
            break
        last_finite = (c1_s, cm_s, c2_s, c3_s, c4_s, c5_s, ca2_s, c6_s, r_c_s, terms, cs_s, ns_s, a_soot_s, r_c_wall_s, r_c_ext_s, r_soot_c_s)
        if decision.should_stop:
            break
        om = omega
        c1_l = om * c1_s + (1.0 - om) * c1_l
        cm_l = om * cm_s + (1.0 - om) * cm_l
        c2_l = om * c2_s + (1.0 - om) * c2_l
        c3_l = om * c3_s + (1.0 - om) * c3_l
        c4_l = om * c4_s + (1.0 - om) * c4_l
        c5_l = om * c5_s + (1.0 - om) * c5_l
        ca2_l = om * ca2_s + (1.0 - om) * ca2_l
        c6_l = om * c6_s + (1.0 - om) * c6_l
        cs_l = om * cs_s + (1.0 - om) * cs_l
        ns_l = om * ns_s + (1.0 - om) * ns_l

    non_finite_exit = decision is not None and decision.stop_reason == "non_finite"
    if last_finite is None:
        c1 = np.where(opaque, 0.0, c1_in)
        c_ch4 = zeros_arr.copy()
        c2 = zeros_arr.copy()
        c3 = zeros_arr.copy()
        c4 = np.where(opaque, 0.0, c4_in)
        c5 = zeros_arr.copy()
        c_a2 = zeros_arr.copy()
        c6 = zeros_arr.copy()
        r_c = zeros_arr.copy()
        terms = _m9_propane_surface_terms(
            config, micro, p_porous, subgrid_mask, half_thick,
            c2, c3, c4, c5, c_a2, c6, kin,
            d_eff_a2_r, d_in_tow_a2, d_eff6_r, d_in_tow_6,
        )
        c_soot = zeros_arr.copy()
        n_soot = zeros_arr.copy()
        a_soot = zeros_arr.copy()
        r_c_wall = None
        r_c_ext = zeros_arr.copy() if use_ext else None
        r_soot_c = zeros_arr.copy()
        non_finite_exit = True
    else:
        c1, c_ch4, c2, c3, c4, c5, c_a2, c6, r_c, terms, c_soot, n_soot, a_soot, r_c_wall, r_c_ext, r_soot_c = last_finite

    if micro.microstructure_model == "m7-dual-scale-tow" and "surf2_micro" in terms:
        r_c_micro = (
            terms["surf2_micro"] * 2.0 * kin["k_s2"] * c2
            + terms["surf5_micro"] * 2.0 * kin["k_s5"] * c5
            + terms["surf3_micro"] * 6.0 * kin["k_s3"] * c3
            + terms["surf_a2_micro"] * 10.0 * kin["k_s_a2"] * c_a2
            + terms["surf6_micro"] * 16.0 * kin["k_s6"] * c6
        )
        r_c_macro = (
            terms["surf2_macro"] * 2.0 * kin["k_s2"] * c2
            + terms["surf5_macro"] * 2.0 * kin["k_s5"] * c5
            + terms["surf3_macro"] * 6.0 * kin["k_s3"] * c3
            + terms["surf_a2_macro"] * 10.0 * kin["k_s_a2"] * c_a2
            + terms["surf6_macro"] * 16.0 * kin["k_s6"] * c6
        )
        r_mic_unth = (
            terms["s2_mic_unth"] * 2.0 * kin["k_s2"] * c2
            + terms["s5_mic_unth"] * 2.0 * kin["k_s5"] * c5
            + terms["s3_mic_unth"] * 6.0 * kin["k_s3"] * c3
            + terms["s_a2_mic_unth"] * 10.0 * kin["k_s_a2"] * c_a2
            + terms["s6_mic_unth"] * 16.0 * kin["k_s6"] * c6
        )
        eta_tow = np.where(r_mic_unth > 1.0e-18, np.clip(r_c_micro / np.maximum(r_mic_unth, 1.0e-18), 0.0, 1.0), 1.0)
    else:
        r_c_micro = r_c_macro = eta_tow = None

    r_c_int = (
        terms["base2"] * 2.0 * kin["k_s2"] * c2
        + terms["base5"] * 2.0 * kin["k_s5"] * c5
        + terms["base3"] * 6.0 * kin["k_s3"] * c3
        + terms["base_a2"] * 10.0 * kin["k_s_a2"] * c_a2
        + terms["base6"] * 16.0 * kin["k_s6"] * c6
    )
    c_ref_wp = np.maximum(3.0 * c1 + c_ch4 + 2.0 * (c2 + c5) + 6.0 * c3 + 10.0 * c_a2 + 16.0 * c6, 1.0e-9)
    k_app = np.where(porous_mask, r_c / c_ref_wp, 0.0)
    k_app_int = np.where(porous_mask, r_c_int / c_ref_wp, 0.0)
    thiele = np.where(porous_mask, half_thick * np.sqrt(k_app / np.maximum(micro.d_eff[1], 1.0e-10)), 0.0)
    thiele_alloc = np.where(porous_mask, half_thick * np.sqrt(k_app_int / np.maximum(micro.d_eff[1], 1.0e-10)), 0.0)
    wp = np.where(porous_mask, (half_thick ** 2) * r_c / np.maximum(micro.d_eff[1] * c_ref_wp, 1.0e-12), 0.0)

    total_c_rate = float(np.sum(r_c * cell_vol))
    overcoat_c_rate = float(np.sum(r_c_ext * cell_vol)) if (use_ext and r_c_ext is not None and not non_finite_exit) else 0.0
    overcoat_dep_pct = (100.0 * overcoat_c_rate / inlet_c_flux) if (use_ext and inlet_c_flux > 0.0) else 0.0
    wall_c_rate = float(np.sum(r_c_wall * cell_vol)) if (use_wall and r_c_wall is not None and not non_finite_exit) else 0.0
    wall_dep_pct = (100.0 * wall_c_rate / inlet_c_flux) if (use_wall and inlet_c_flux > 0.0) else 0.0
    soot_c_rate = float(np.sum(r_soot_c * cell_vol)) if not non_finite_exit else 0.0
    soot_c_flux = float(np.sum(q_out_field * c_soot)) if not non_finite_exit else 0.0
    outlet_c3_c_flux = 3.0 * float(np.sum(q_out_field * c1))
    converted_c_flux = max(inlet_c_flux - outlet_c3_c_flux, 0.0)
    soot_loss_pct = (100.0 * soot_c_flux / inlet_c_flux) if inlet_c_flux > 0.0 else 0.0
    soot_yield_pct = (100.0 * soot_c_flux / max(converted_c_flux, 1.0e-18)) if converted_c_flux > 1.0e-12 else 0.0

    # Harmonized 2-tier PAH telemetry: light PAH tracks C10H8 (10 C), heavy PAH tracks C16H10 (16 C)
    if not non_finite_exit:
        ch4_c_flux = float(np.sum(q_out_field * c_ch4))
        light_pah_flux_mol_s = float(np.sum(q_out_field * c_a2))
        light_pah_c_flux = 10.0 * light_pah_flux_mol_s
        pah_flux_mol_s = float(np.sum(q_out_field * c6))
        pah_c_flux = 16.0 * pah_flux_mol_s
        outlet_c_flux = ch4_c_flux + light_pah_c_flux + pah_c_flux + float(
            np.sum(q_out_field * (3.0 * c1 + 2.0 * c2 + 6.0 * c3 + 2.0 * c5))
        )
        h_in = float(np.sum(q_in_cell[grid.inlet_mask]) * (8.0 * c1_in + 2.0 * c4_in))
        h_out = float(
            np.sum(q_out_field * (8.0 * c1 + 4.0 * c_ch4 + 4.0 * c2 + 2.0 * c5 + 6.0 * c3 + 8.0 * c_a2 + 10.0 * c6 + 2.0 * c4))
        )
        h_imb = finite_or_none(100.0 * abs(h_in - h_out) / max(h_in, 1.0e-18)) if h_in > 0.0 else None
        if np.any(grid.outlet_mask):
            q_o = q_out_field[grid.outlet_mask]
            w_o = q_o if float(np.sum(q_o)) > 1.0e-18 else np.ones_like(q_o)
            x_inert_in = max(0.0, 1.0 - x_prec_in - x_h2_in)
            c_inert_o = x_inert_in * (p_pa / (R_GAS * np.maximum(T_K[grid.outlet_mask], 250.0))) if x_inert_in > 1.0e-9 else 0.0
            c_tot_o = (c1 + c_ch4 + c2 + c3 + c4 + c5 + c_a2 + c6)[grid.outlet_mask] + c_inert_o
            denom_o = max(float(np.sum(w_o * c_tot_o)), 1.0e-18)
            outlet_light_pah_ppm = float(np.sum(w_o * c_a2[grid.outlet_mask]) / denom_o) * 1.0e6
            outlet_pah_ppm = float(np.sum(w_o * c6[grid.outlet_mask]) / denom_o) * 1.0e6
            outlet_ch4_pct = float(np.sum(w_o * c_ch4[grid.outlet_mask]) / denom_o) * 100.0
        else:
            outlet_light_pah_ppm = 0.0
            outlet_pah_ppm = 0.0
            outlet_ch4_pct = 0.0
        peak_light_pah = float(np.max(c_a2)) if c_a2.size else 0.0
        peak_pah = float(np.max(c6)) if c6.size else 0.0
    else:
        ch4_c_flux = 0.0
        light_pah_c_flux = 0.0
        pah_flux_mol_s = 0.0
        pah_c_flux = 0.0
        outlet_c_flux = 0.0
        h_imb = None
        outlet_light_pah_ppm = 0.0
        outlet_pah_ppm = 0.0
        outlet_ch4_pct = 0.0
        peak_light_pah = 0.0
        peak_pah = 0.0

    inst_imb = None if non_finite_exit or inlet_c_flux <= 0.0 else finite_or_none(
        100.0 * abs(
            (inlet_c_flux - outlet_c_flux - total_c_rate - overcoat_c_rate - wall_c_rate - soot_c_flux)
            if use_ext
            else (inlet_c_flux - outlet_c_flux - total_c_rate - wall_c_rate - soot_c_flux)
        ) / inlet_c_flux
    )
    r_wall_flux_m2 = kin["i_h2o"] * (
        terms["i2"] * 2.0 * kin["k_s2"] * c2
        + terms["i5"] * 2.0 * kin["k_s5"] * c5
        + terms["i3"] * 6.0 * kin["k_s3"] * c3
        + terms["ia2"] * 10.0 * kin["k_s_a2"] * c_a2
        + terms["i6"] * 16.0 * kin["k_s6"] * c6
    )

    return SpeciesResult(
        c1=c1, c2=c2, c3=c3, c4=c4, r_c=r_c, thiele=thiele, weisz_prater=wp,
        inlet_c_flux=inlet_c_flux, total_c_rate=total_c_rate,
        carbon_efficiency=total_c_rate / max(inlet_c_flux, 1.0e-15) if inlet_c_flux > 0.0 else 0.0,
        effectiveness=terms["eta2"], c5=c5, thiele_allocation=thiele_alloc,
        byproduct_c_rate=0.0, byproduct_c_flux=0.0, outlet_c_flux=outlet_c_flux,
        residuals=residuals, convergence=tracker.to_step_dict(instantaneous_carbon_imbalance_pct=inst_imb),
        instantaneous_carbon_imbalance_pct=inst_imb, inlet_vol_flow_m3_s=q_in_total,
        discrete_inlet_c_flux=discrete_inlet_c_flux, effective_flow_slm=flow_slm,
        c_soot=c_soot, n_soot=n_soot, r_c_wall=r_c_wall, wall_c_rate=wall_c_rate,
        soot_c_rate=soot_c_rate, soot_c_flux=soot_c_flux, converted_c_flux=converted_c_flux,
        soot_carbon_loss_pct=soot_loss_pct, soot_yield_pct=soot_yield_pct, wall_deposition_pct=wall_dep_pct,
        peak_soot_area_m_inv=float(np.max(a_soot)) if a_soot.size else 0.0,
        r_c_micro=r_c_micro, r_c_macro=r_c_macro, eta_tow=eta_tow,
        c6=c6, pah_c_flux=pah_c_flux, pah_flux_mol_s=pah_flux_mol_s, outlet_pah_ppm=outlet_pah_ppm,
        peak_pah_mol_m3=peak_pah, h_imbalance_pct=h_imb,
        c_ch4=c_ch4, ch4_c_flux=ch4_c_flux, outlet_ch4_mol_pct=outlet_ch4_pct,
        c_a2=c_a2, outlet_light_pah_ppm=outlet_light_pah_ppm, peak_light_pah_mol_m3=peak_light_pah,
        light_pah_carbon_flux=light_pah_c_flux, r_wall_flux_m2=r_wall_flux_m2,
        r_c_overcoat=r_c_ext, overcoat_c_rate=overcoat_c_rate, overcoat_deposition_pct=overcoat_dep_pct,
    )


def _compute_m9_propane_net_molar_source(
    config: Config,
    grid: CylindricalGrid | CartesianGrid3D,
    micro: FeltMicrostructure,
    T_K: np.ndarray,
    j_mag: np.ndarray,
    spec_res: SpeciesResult,
    sv_ext: np.ndarray | None = None,
) -> np.ndarray:
    """Exact net gas molar source n_dot_net [mol/(m^3*s)] for M9-B (`m9-propane-2tier-pah`) Stefan closure."""
    opaque = (
        (grid.region == SOLID_GRAPHITE)
        | (grid.region == HEATER)
        | (grid.region == SUSCEPTOR)
        | (grid.region == ELECTRODE_TOP)
        | (grid.region == ELECTRODE_BOT)
        | (grid.region == OUTSIDE)
    )
    porous = grid.region == POROUS
    void = _gas_void_fraction(grid.region, grid.porous_frac, micro.eps, grid.solid_frac)
    kin = _m9_propane_reaction_rates(config, T_K, micro, j_mag, porous)
    p_porous = np.where(porous, grid.porous_frac * micro.s_v * kin["i_h2o"] * kin["f_ecvi"], 0.0)
    subgrid_mask = _tube_subgrid_mask(config, grid)
    half_thick = max(grid.layer_thickness_m * 0.5, 0.002)

    c1 = spec_res.c1
    c_ch4 = spec_res.c_ch4 if spec_res.c_ch4 is not None else np.zeros_like(c1)
    c2, c3, c4 = spec_res.c2, spec_res.c3, spec_res.c4
    c5 = spec_res.c5 if spec_res.c5 is not None else np.zeros_like(c1)
    c_a2 = spec_res.c_a2 if spec_res.c_a2 is not None else np.zeros_like(c1)
    c6 = spec_res.c6 if spec_res.c6 is not None else np.zeros_like(c1)

    d_mol_a2, d_eff_a2_r, _ = m9_naphthalene_diffusivity(config, micro, T_K)
    d_in_tow_a2 = m9_naphthalene_in_tow_diffusivity(micro, d_mol_a2, T_K) if micro.microstructure_model == "m7-dual-scale-tow" else None
    d_mol6, d_eff6_r, _ = m7_pyrene_diffusivity(config, micro, T_K)
    d_in_tow_6 = m7_pyrene_in_tow_diffusivity(micro, d_mol6, T_K) if micro.microstructure_model == "m7-dual-scale-tow" else None
    terms = _m9_propane_surface_terms(
        config, micro, p_porous, subgrid_mask, half_thick,
        c2, c3, c4, c5, c_a2, c6, kin, d_eff_a2_r, d_in_tow_a2, d_eff6_r, d_in_tow_6,
    )

    x_prec_in = config.fraction / 100.0
    x_h2_in = (1.0 - x_prec_in) if config.carrier == "hydrogen" else 0.0
    h_scale = float(np.clip(config.hydrogenInhibitionScale, 0.1, 10.0))
    theta_soot = m3_lh_site_fraction("m3-lh-pathway", c2, c4, c5, hydrogen_inhibition_scale=h_scale)
    t_clip = np.clip(T_K, 280.0, 2600.0)
    cold_gate = np.where(t_clip > M9_PROPANE_COLD_CUTOFF_K, 1.0, 0.0)

    use_wall = config.wallReactionMode == "graphite-wall"
    sv_wall = ((m6_wall_sv_3d(grid) if isinstance(grid, CartesianGrid3D) else m6_wall_sv_2d(grid)) * void) if use_wall else None
    p_w_base = (sv_wall * kin["i_h2o"]) if (use_wall and sv_wall is not None) else 0.0
    pw2 = p_w_base * terms["i2"]
    pw3 = p_w_base * terms["i3"]
    pwa2 = p_w_base * terms["ia2"]
    pw6 = p_w_base * terms["i6"]
    act_scale_wall = float(np.clip(getattr(config, "methaneActivationScale", 1.0), 0.0, 10.0))
    k_ch4_wall = (
        m6_methane_activation_velocity(T_K, activation_scale=act_scale_wall, kinetics_model=config.kineticsModel) * sv_wall * cold_gate
        if (use_wall and sv_wall is not None)
        else 0.0
    )

    i_h2_feed_ch4 = m6_gri_h2_inhibition(t_clip, config.pressure, x_h2_in / max(x_prec_in, 1.0e-12))
    k_c6_base_t = m7_creck_c6_base_rate(t_clip, config.pressure) * cold_gate
    k_haca_t = m7_creck_haca_rate(t_clip) * cold_gate
    f_ch4, k_ch4_gas, k_g2a, k_g2b, k_g2c, k_g3, k_4a_a2, k_4b_a2, k_5a_a4, k_5b_a4 = _m9_propane_local_gas_rates(
        kin, t_clip, config.pressure, cold_gate, c1, c_ch4, c2, c5, c3, c_a2, c6, c4, x_h2_in, i_h2_feed_ch4, k_c6_base_t, k_haca_t,
    )
    k1_eff = void * kin["k_g1"]
    i_h2_ch4_act = _creck_methane_activation_h2_inhibition(T_K, c4, c_ch4)
    k_ch4_eff = void * k_ch4_gas + (grid.porous_frac * kin["k_ch4_surface"] + k_ch4_wall) * i_h2_ch4_act

    dn_g1 = (1.5 - 0.5 * f_ch4) * k1_eff * c1
    dn_ch4 = 0.5 * k_ch4_eff * c_ch4
    dn_g2 = void * (1.0 * k_g2a + (1.0 / 3.0) * k_g2b + (2.0 / 5.0) * k_g2c) * c2
    dn_g3 = -(2.0 / 3.0) * void * k_g3 * c5
    dn_r4 = void * (0.2 * k_4a_a2 * c3 - 0.6 * k_4b_a2 * c5)
    dn_r5 = void * (0.5 * k_5a_a4 * c_a2 - 0.5 * k_5b_a4 * c5)
    dn_surf = (
        (terms["surf2"] + pw2) * 1.0 * kin["k_s2"] * c2
        + (terms["surf3"] + pw3) * 2.0 * kin["k_s3"] * c3
        + (terms["surf_a2"] + pwa2) * 3.0 * kin["k_s_a2"] * c_a2
        + (terms["surf6"] + pw6) * 4.0 * kin["k_s6"] * c6
    )
    soot_gas_void = np.where(porous | opaque, 0.0, void)
    if spec_res.c_soot is not None and spec_res.n_soot is not None:
        _, k_c3_soot, k_ca2_soot, k_c6_cond, _, _ = _m9_pyrolytic_soot_terms(
            T_K, spec_res.c_soot, spec_res.n_soot, soot_gas_void, theta_soot,
            kin["k_s5"], kin["k_s3"], kin["k_s_a2"], kin["k_s6"], cs_thresh=1.0e-24,
        )
        k_c6_dim = soot_gas_void * 2.0 * m7_pyrene_dimerization_rate(t_clip) * cold_gate * np.maximum(c6, 0.0)
        dn_soot = 2.0 * k_c3_soot * c3 + 3.0 * k_ca2_soot * c_a2 + 4.0 * (k_c6_dim + k_c6_cond) * c6
    else:
        dn_soot = 0.0
    n_dot = dn_g1 + dn_ch4 + dn_g2 + dn_g3 + dn_r4 + dn_r5 + dn_surf + dn_soot

    k_eff_dir = micro.kappa
    if micro.kappa_radial is not None and micro.kappa_axial is not None:
        k_eff_dir = np.maximum(micro.kappa_radial, micro.kappa_axial)
    if micro.kappa_theta is not None:
        k_eff_dir = np.maximum(k_eff_dir, micro.kappa_theta)
    eps_close = stefan_percolation_porosity(config.microstructureModel, config.fiberOrientation)
    darcy_gate = k_eff_dir / (k_eff_dir + 1.0e-10)
    if micro.microstructure_model == "m7-dual-scale-tow" and micro.eps_macro is not None and micro.dual_part is not None:
        perc_gate = smoothstep_closure_gate(micro.eps_macro, micro.dual_part.eps_macro_closed + 0.01, 0.04)
    else:
        perc_gate = smoothstep_closure_gate(micro.eps, eps_close + 0.01, 0.04)
    porous_gate = np.where(porous, darcy_gate * perc_gate, 1.0)
    if sv_ext is not None:
        dn_ext = sv_ext * kin["i_h2o"] * (
            terms["i2"] * 1.0 * kin["k_s2"] * c2
            + terms["i3"] * 2.0 * kin["k_s3"] * c3
            + terms["ia2"] * 3.0 * kin["k_s_a2"] * c_a2
            + terms["i6"] * 4.0 * kin["k_s6"] * c6
        )
        return np.where(opaque | grid.outlet_mask, 0.0, n_dot * porous_gate + dn_ext)
    return np.where(opaque | grid.outlet_mask, 0.0, n_dot * porous_gate)
