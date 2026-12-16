"""Unified STP reference (273.15 K / 101.325 kPa), inlet flow/velocity conversion, and boundary audit."""

from __future__ import annotations

import math
from typing import Any, Optional

import numpy as np

from .config import Config
from .geometry import (
    CONDUCTIVE_SPACER,
    DISTRIBUTOR,
    ELECTRODE_BOT,
    ELECTRODE_TOP,
    GAS,
    GRATE,
    HEATER,
    OUTSIDE,
    POROUS,
    SOLID_GRAPHITE,
    SUSCEPTOR,
    CartesianGrid3D,
    CylindricalGrid,
)
from .materials import (
    P_STD_KPA,
    P_STD_PA,
    R_GAS,
    SLM_TO_STD_M3_S,
    STP_MOLAR_VOLUME_M3_PER_MOL,
    T_STD_K,
    GasMixtureFields,
)
from .species_convergence import finite_or_none

__all__ = [
    "R_GAS",
    "T_STD_K",
    "P_STD_PA",
    "P_STD_KPA",
    "SLM_TO_STD_M3_S",
    "STP_MOLAR_VOLUME_M3_PER_MOL",
    "slm_standard_metadata",
    "slm_to_molar_flow",
    "slm_to_carbon_molar_flow",
    "slm_to_mass_flow",
    "slm_to_actual_volumetric_flow",
    "velocity_to_slm",
    "nominal_aperture_info",
    "inlet_face_areas",
    "outlet_face_areas",
    "inlet_temperature_stats",
    "resolve_inlet_flow_slm",
    "compute_outlet_volumetric_fluxes",
    "B6A_VOL_DIFF_WARN_PCT",
    "format_b6a_warning",
    "build_boundary_audit",
]

B6A_VOL_DIFF_WARN_PCT = 0.05


def format_b6a_warning(flow_vs_spec_vol_diff_pct: float, *, step_index: Optional[int] = None) -> str:
    """Format the B6a flow-vs-species inlet volumetric relaxation warning."""
    prefix = f"第 {step_index} 步" if step_index is not None else ""
    return f"{prefix}流动与组分入口体积通量存在 {flow_vs_spec_vol_diff_pct:+.3f}% 温态松弛偏差（B6a 审计）"

_REGION_NAMES: dict[int, str] = {
    OUTSIDE: "OUTSIDE",
    GAS: "GAS",
    POROUS: "POROUS",
    SOLID_GRAPHITE: "SOLID_GRAPHITE",
    HEATER: "HEATER",
    SUSCEPTOR: "SUSCEPTOR",
    ELECTRODE_TOP: "ELECTRODE_TOP",
    ELECTRODE_BOT: "ELECTRODE_BOT",
    DISTRIBUTOR: "DISTRIBUTOR",
    CONDUCTIVE_SPACER: "CONDUCTIVE_SPACER",
    GRATE: "GRATE",
}


def slm_standard_metadata() -> dict[str, float]:
    """Return canonical STP metadata for SLM (273.15 K / 101.325 kPa)."""
    return {
        "temperatureK": T_STD_K,
        "pressureKpa": P_STD_KPA,
        "gasConstantJMolK": R_GAS,
        "molarVolumeLPerMol": round(STP_MOLAR_VOLUME_M3_PER_MOL * 1000.0, 5),
    }


def slm_to_molar_flow(flow_slm: float) -> float:
    """Convert standard volumetric flow [SLM at 273.15 K, 101.325 kPa] to total molar flow [mol/s]."""
    return (float(flow_slm) / 60000.0) * (P_STD_PA / (R_GAS * T_STD_K))


def slm_to_carbon_molar_flow(flow_slm: float, gas: str, fraction_pct: float) -> float:
    """Convert standard volumetric flow [SLM] to precursor carbon molar flow [mol C/s]."""
    x_prec = 0.0 if gas == "argon" else float(fraction_pct) / 100.0
    n_c1 = 3.0 if gas == "propane" else 1.0
    return slm_to_molar_flow(flow_slm) * x_prec * n_c1


def slm_to_mass_flow(flow_slm: float, molar_mass_kg_mol: float) -> float:
    """Convert standard volumetric flow [SLM] and mixture molar mass [kg/mol] to mass flow [kg/s]."""
    q_std = float(flow_slm) / 60000.0
    rho_std = P_STD_PA * float(molar_mass_kg_mol) / (R_GAS * T_STD_K)
    return q_std * rho_std


def slm_to_actual_volumetric_flow(flow_slm: float, pressure_pa: float, temperature_k: float) -> float:
    """Convert standard volumetric flow [SLM] to actual volumetric flow [m^3/s] at (P, T)."""
    p_safe = max(float(pressure_pa), 1.0e-12)
    return (float(flow_slm) / 60000.0) * (P_STD_PA / p_safe) * (float(temperature_k) / T_STD_K)


def velocity_to_slm(velocity_ms: float, area_m2: float, pressure_pa: float, temperature_k: float) -> float:
    """Convert superficial velocity [m/s] over area [m^2] at (P, T) to standard flow [SLM]."""
    t_safe = max(float(temperature_k), 1.0e-12)
    q_actual = float(velocity_ms) * float(area_m2)
    return q_actual * 60000.0 * (float(pressure_pa) / P_STD_PA) * (T_STD_K / t_safe)


def nominal_aperture_info(
    config: Config,
    grid: CylindricalGrid | CartesianGrid3D,
) -> tuple[str, float]:
    """Return (basis_description, nominal_area_m2) for the configured inlet port."""
    r_f = float(grid.r_furnace)
    if isinstance(grid, CylindricalGrid):
        if config.inletOpeningMm > 0.0:
            r_open = min(config.inletOpeningMm / 1000.0, r_f)
            return f"circular-opening r<={config.inletOpeningMm:g}mm", math.pi * (r_open ** 2)
        if config.inletRadiusMm > 0.0:
            r_c = min(config.inletRadiusMm / 1000.0, r_f)
            half_w = max(grid.dr * 1.05, 0.001)
            r_lo = max(0.0, r_c - half_w)
            r_hi = min(r_f, r_c + half_w)
            return (
                f"annular-band r={r_c * 1000.0:.1f}±{half_w * 1000.0:.1f}mm",
                math.pi * max(0.0, r_hi ** 2 - r_lo ** 2),
            )
        r_noz = min(r_f, max(2.0 * grid.dr, 0.24 * r_f))
        return f"default-central-nozzle r<={r_noz * 1000.0:.1f}mm", math.pi * (r_noz ** 2)

    # 3D Cartesian grid
    if config.route in ("bottom", "top"):
        if config.inletOpeningMm > 0.0:
            r_open = min(config.inletOpeningMm / 1000.0, r_f)
            return f"circular-opening r<={config.inletOpeningMm:g}mm", math.pi * (r_open ** 2)
        if config.inletRadiusMm > 0.0:
            r_c = min(config.inletRadiusMm / 1000.0, r_f)
            half_w = max(grid.dx * 1.05, 0.001)
            r_lo = max(0.0, r_c - half_w)
            r_hi = min(r_f, r_c + half_w)
            return (
                f"annular-band r={r_c * 1000.0:.1f}±{half_w * 1000.0:.1f}mm",
                math.pi * max(0.0, r_hi ** 2 - r_lo ** 2),
            )
        r_noz = min(r_f, 0.24 * r_f)
        return f"default-central-nozzle r<={r_noz * 1000.0:.1f}mm", math.pi * (r_noz ** 2)

    # Side inlet (-x wall)
    half_z = min(config.inletOpeningMm / 1000.0, r_f) if config.inletOpeningMm > 0.0 else 0.26 * r_f
    half_y = min(config.inletOpeningMm / 1000.0, grid.height / 2.0) if config.inletOpeningMm > 0.0 else 0.30 * grid.height
    area_m2 = (2.0 * half_z) * (2.0 * half_y)
    return f"side-port {2.0 * half_z * 1000.0:.1f}x{2.0 * half_y * 1000.0:.1f}mm", area_m2


def inlet_face_areas(config: Config, grid: CylindricalGrid | CartesianGrid3D) -> np.ndarray:
    """Return 1D array of boundary face areas [m^2] aligned with grid.inlet_mask."""
    if isinstance(grid, CylindricalGrid):
        inlet_row = 0 if config.route == "bottom" else grid.ny - 1
        area_2d = np.zeros((grid.ny, grid.nr), dtype=np.float64)
        area_2d[inlet_row, :] = grid.area_y[0 if config.route == "bottom" else -1, :]
        return area_2d[grid.inlet_mask]
    face_area = (grid.dx * grid.dz) if config.route in ("bottom", "top") else (grid.dy * grid.dz)
    return np.full(int(np.count_nonzero(grid.inlet_mask)), face_area, dtype=np.float64)


def outlet_face_areas(config: Config, grid: CylindricalGrid | CartesianGrid3D) -> np.ndarray:
    """Return 1D array of boundary face areas [m^2] aligned with grid.outlet_mask."""
    if isinstance(grid, CylindricalGrid):
        outlet_row = grid.ny - 1 if config.route == "bottom" else 0
        area_2d = np.zeros((grid.ny, grid.nr), dtype=np.float64)
        area_2d[outlet_row, :] = grid.area_y[-1 if config.route == "bottom" else 0, :]
        return area_2d[grid.outlet_mask]
    face_area = (grid.dx * grid.dz) if config.route in ("bottom", "top") else (grid.dy * grid.dz)
    return np.full(int(np.count_nonzero(grid.outlet_mask)), face_area, dtype=np.float64)


def inlet_temperature_stats(
    config: Config,
    grid: CylindricalGrid | CartesianGrid3D,
    T_K: np.ndarray,
) -> dict[str, Any]:
    """Compute area-weighted arithmetic/harmonic inlet temperature and outlet temperature statistics."""
    t_set_k = float(config.temperature) + 273.15
    in_vals = np.asarray(T_K[grid.inlet_mask], dtype=np.float64)
    in_areas = inlet_face_areas(config, grid)
    if in_vals.size > 0 and float(np.sum(in_areas)) > 0.0:
        t_min = float(np.min(in_vals))
        t_max = float(np.max(in_vals))
        if t_max == t_min:
            t_mean = float(np.mean(in_vals))
            t_harm = t_mean
        else:
            area_sum = float(np.sum(in_areas))
            t_mean = float(np.sum(in_vals * in_areas) / area_sum)
            t_harm = float(area_sum / np.sum(in_areas / np.maximum(in_vals, 1.0)))
        uniform = bool((t_max - t_min) <= 0.5)
    else:
        t_mean = t_min = t_max = t_harm = None
        uniform = True

    out_vals = np.asarray(T_K[grid.outlet_mask], dtype=np.float64)
    out_areas = outlet_face_areas(config, grid)
    if out_vals.size > 0 and float(np.sum(out_areas)) > 0.0:
        if float(np.max(out_vals)) == float(np.min(out_vals)):
            t_out_mean: float | None = float(np.mean(out_vals))
        else:
            t_out_mean = float(np.sum(out_vals * out_areas) / float(np.sum(out_areas)))
    else:
        t_out_mean = None

    return {
        "setpointTempK": finite_or_none(t_set_k),
        "inletTempMeanK": finite_or_none(t_mean),
        "inletTempMinK": finite_or_none(t_min),
        "inletTempMaxK": finite_or_none(t_max),
        "inletTempHarmonicK": finite_or_none(t_harm),
        "outletTempMeanK": finite_or_none(t_out_mean),
        "inletTempUniform": uniform,
    }


def resolve_inlet_flow_slm(
    config: Config,
    grid: CylindricalGrid | CartesianGrid3D,
    t_in_k: float,
) -> tuple[float, dict[str, Any]]:
    """Resolve effective standard volumetric flow [SLM] for either flow- or velocity-controlled mode."""
    p_pa = float(config.pressure) * 1000.0
    t_set_k = float(config.temperature) + 273.15
    nominal_basis, nominal_area_m2 = nominal_aperture_info(config, grid)
    open_area_m2 = float(grid.inlet_area)

    if config.inletControlMode == "flow":
        if config.flow is None:
            raise ValueError("流量控制模式 (flow) 必须提供 0.1–100 SLM 的标准流量")
        flow_slm = float(config.flow)
        return flow_slm, {
            "controlMode": "flow",
            "effectiveFlowSlm": flow_slm,
            "areaBasis": config.inletAreaBasis,
            "temperatureBasis": config.inletVelocityTemperatureBasis,
            "controlAreaM2": open_area_m2,
            "controlTempK": float(t_in_k),
            "nominalApertureBasis": nominal_basis,
            "nominalApertureAreaM2": nominal_area_m2,
        }

    if config.inletVelocityMs is None:
        raise ValueError("速度控制模式 (velocity) 必须提供 (0, 50] m/s 范围内的入口速度 inletVelocityMs")
    a_ctrl = open_area_m2 if config.inletAreaBasis == "open-grid" else nominal_area_m2
    if a_ctrl <= 0.0:
        raise ValueError("进气口完全无可通流网格单元，无法按给定入口速度换算流量")
    t_ctrl = t_set_k if config.inletVelocityTemperatureBasis == "hot-setpoint" else max(float(t_in_k), 250.0)
    flow_slm = velocity_to_slm(float(config.inletVelocityMs), a_ctrl, p_pa, t_ctrl)
    if not math.isfinite(flow_slm) or flow_slm <= 0.0:
        raise ValueError("给定入口速度换算得到的等效标准流量无效")
    return flow_slm, {
        "controlMode": "velocity",
        "effectiveFlowSlm": flow_slm,
        "areaBasis": config.inletAreaBasis,
        "temperatureBasis": config.inletVelocityTemperatureBasis,
        "controlAreaM2": a_ctrl,
        "controlTempK": t_ctrl,
        "nominalApertureBasis": nominal_basis,
        "nominalApertureAreaM2": nominal_area_m2,
    }


def _opaque_mask(region: np.ndarray) -> np.ndarray:
    return (
        (region == SOLID_GRAPHITE)
        | (region == HEATER)
        | (region == SUSCEPTOR)
        | (region == ELECTRODE_TOP)
        | (region == ELECTRODE_BOT)
        | (region == OUTSIDE)
    )


def compute_outlet_volumetric_fluxes(
    config: Config,
    grid: CylindricalGrid | CartesianGrid3D,
    flow_res: Any,
) -> tuple[float, float, float | None]:
    """Compute normal-face outlet outflow, net divergence outflow, and tangential fraction [%]."""
    opaque = _opaque_mask(grid.region)
    if isinstance(grid, CylindricalGrid):
        ny, nr = grid.ny, grid.nr
        q_e = flow_res.ur_face * grid.area_r[:, 1:-1]
        q_n = flow_res.uy_face * grid.area_y[1:-1, :]
        q_e = np.where(opaque[:, :-1] | opaque[:, 1:], 0.0, q_e)
        q_n = np.where(opaque[:-1, :] | opaque[1:, :], 0.0, q_n)

        if config.route == "bottom":
            q_out_normal = float(np.sum(np.maximum(q_n[-1, :], 0.0)[grid.outlet_mask[-1, :]]))
        else:
            q_out_normal = float(np.sum(np.maximum(-q_n[0, :], 0.0)[grid.outlet_mask[0, :]]))

        div_q = np.zeros((ny, nr), dtype=np.float64)
        div_q[:, :-1] += q_e
        div_q[:, 1:] -= q_e
        div_q[:-1, :] += q_n
        div_q[1:, :] -= q_n
        q_out_net = float(np.sum(-div_q[grid.outlet_mask]))
    else:
        nz, ny, nx = grid.nz, grid.ny, grid.nx
        ax, ay, az = grid.dy * grid.dz, grid.dx * grid.dz, grid.dx * grid.dy
        fx_o = opaque[:, :, :-1] | opaque[:, :, 1:]
        fy_o = opaque[:, :-1, :] | opaque[:, 1:, :]
        fz_o = opaque[:-1, :, :] | opaque[1:, :, :]
        q_x = np.where(fx_o, 0.0, flow_res.ux_face * ax)
        q_y = np.where(fy_o, 0.0, flow_res.uy_face * ay)
        q_z = np.where(fz_o, 0.0, flow_res.uz_face * az)

        out_face_area = ay if config.route in ("bottom", "top") else ax
        q_out_normal = 0.0
        for iz, iy, ix in np.argwhere(grid.outlet_mask):
            if config.route == "bottom" and iy > 0:
                q_out_normal += max(float(flow_res.uy_face[iz, iy - 1, ix]), 0.0) * out_face_area
            elif config.route == "top" and iy < ny - 1:
                q_out_normal += max(-float(flow_res.uy_face[iz, iy, ix]), 0.0) * out_face_area
            elif config.route == "side" and ix > 0:
                q_out_normal += max(float(flow_res.ux_face[iz, iy, ix - 1]), 0.0) * out_face_area

        div_q = np.zeros((nz, ny, nx), dtype=np.float64)
        div_q[:, :, :-1] += q_x
        div_q[:, :, 1:] -= q_x
        div_q[:, :-1, :] += q_y
        div_q[:, 1:, :] -= q_y
        div_q[:-1, :, :] += q_z
        div_q[1:, :, :] -= q_z
        q_out_net = float(np.sum(-div_q[grid.outlet_mask]))

    tang_pct = (
        100.0 * (q_out_net - q_out_normal) / q_out_net
        if abs(q_out_net) > 1.0e-18
        else None
    )
    return q_out_normal, q_out_net, finite_or_none(tang_pct)


def build_boundary_audit(
    config: Config,
    grid: CylindricalGrid | CartesianGrid3D,
    gas: GasMixtureFields,
    T_K: np.ndarray,
    flow_res: Any,
    spec_res: Any,
    *,
    effective_flow_slm: float,
    solver_mode_used: str,
    isothermal: bool,
    step_index: Optional[int] = None,
    include_b6a_warning: bool = True,
    extra_warnings: Optional[list[str]] = None,
) -> dict[str, Any]:
    """Assemble strictly JSON-finite diagnostics.boundaryAudit payload matching M2 spec §5.2."""
    p_pa = float(config.pressure) * 1000.0
    t_set_k = float(config.temperature) + 273.15

    nominal_basis, nominal_area_m2 = nominal_aperture_info(config, grid)
    open_area_m2 = float(grid.inlet_area)
    unoccluded_area_m2 = float(getattr(grid, "unoccluded_inlet_area", open_area_m2))
    if unoccluded_area_m2 <= 0.0 and open_area_m2 > 0.0:
        unoccluded_area_m2 = open_area_m2
    outlet_open_area_m2 = float(getattr(grid, "outlet_area", 0.0))
    if outlet_open_area_m2 <= 0.0 and np.any(grid.outlet_mask):
        outlet_open_area_m2 = float(np.sum(outlet_face_areas(config, grid)))

    inlet_cells = int(np.count_nonzero(grid.inlet_mask))
    outlet_cells = int(np.count_nonzero(grid.outlet_mask))
    region_counts: dict[str, int] = {}
    if inlet_cells > 0:
        vals, counts = np.unique(grid.region[grid.inlet_mask], return_counts=True)
        for code, count in zip(vals.tolist(), counts.tolist()):
            region_counts[_REGION_NAMES.get(int(code), f"REGION_{int(code)}")] = int(count)

    open_vs_nominal_pct = (
        100.0 * (open_area_m2 - nominal_area_m2) / nominal_area_m2
        if nominal_area_m2 > 0.0
        else None
    )
    if unoccluded_area_m2 > 0.0:
        occluded_frac = max(0.0, min(1.0, (unoccluded_area_m2 - open_area_m2) / unoccluded_area_m2))
    else:
        occluded_frac = 1.0 if open_area_m2 <= 0.0 else 0.0

    if inlet_cells == 0 or open_area_m2 <= 0.0:
        blockage_status = "blocked"
    elif occluded_frac > 1.0e-9:
        blockage_status = "partially-occluded"
    else:
        blockage_status = "open"
    fallback_relocated = bool(getattr(grid, "inlet_fallback_relocated", False))

    thermal_state = inlet_temperature_stats(config, grid, T_K)
    t_in_harm = thermal_state["inletTempHarmonicK"]

    # Flow & velocity summary
    q_hot_m3_s = slm_to_actual_volumetric_flow(effective_flow_slm, p_pa, t_set_k)
    u_hot_open = q_hot_m3_s / open_area_m2 if open_area_m2 > 0.0 else None
    u_hot_nominal = q_hot_m3_s / nominal_area_m2 if nominal_area_m2 > 0.0 else None

    flow_u_in = getattr(flow_res, "inlet_velocity_ms", None)
    if flow_u_in is not None and math.isfinite(float(flow_u_in)) and float(flow_u_in) > 0.0:
        actual_u_in: float | None = float(flow_u_in)
    elif open_area_m2 > 0.0 and t_in_harm is not None:
        actual_u_in = slm_to_actual_volumetric_flow(effective_flow_slm, p_pa, t_in_harm) / open_area_m2
    else:
        actual_u_in = None

    hot_to_actual = (
        u_hot_open / actual_u_in
        if (u_hot_open is not None and actual_u_in is not None and actual_u_in > 0.0)
        else None
    )

    # Analytical vs discrete flux conservation
    anal_mol_s = slm_to_molar_flow(effective_flow_slm)
    anal_c_mol_s = slm_to_carbon_molar_flow(effective_flow_slm, config.gas, config.fraction)
    anal_mass_kg_s = slm_to_mass_flow(effective_flow_slm, gas.molar_mass)

    disc_flow_mass_kg_s = float(getattr(flow_res, "inlet_mass_flow_kg_s", anal_mass_kg_s))
    disc_flow_mass_rel_err_pct = (
        100.0 * (disc_flow_mass_kg_s - anal_mass_kg_s) / anal_mass_kg_s
        if anal_mass_kg_s > 0.0
        else None
    )

    disc_flow_vol_m3_s = float(
        getattr(flow_res, "inlet_vol_flow_m3_s", (actual_u_in or 0.0) * open_area_m2)
    )
    fallback_spec_vol = slm_to_actual_volumetric_flow(
        effective_flow_slm, p_pa, t_in_harm if t_in_harm is not None else 300.0
    )
    disc_spec_vol_m3_s = float(getattr(spec_res, "inlet_vol_flow_m3_s", fallback_spec_vol))
    flow_vs_spec_vol_diff_pct = (
        100.0 * (disc_flow_vol_m3_s - disc_spec_vol_m3_s) / disc_spec_vol_m3_s
        if disc_spec_vol_m3_s > 0.0
        else None
    )

    disc_spec_c_mol_s = float(getattr(spec_res, "discrete_inlet_c_flux", spec_res.inlet_c_flux))
    if anal_c_mol_s > 0.0:
        disc_spec_c_rel_err_pct: float | None = 100.0 * (disc_spec_c_mol_s - anal_c_mol_s) / anal_c_mol_s
    elif disc_spec_c_mol_s == 0.0:
        disc_spec_c_rel_err_pct = 0.0
    else:
        disc_spec_c_rel_err_pct = None

    q_out_normal, q_out_net, outlet_tang_pct = compute_outlet_volumetric_fluxes(config, grid, flow_res)

    # Diagnostic warnings (paired 1-to-1 with structured warningCodes / warningEntries)
    warnings: list[str] = []
    warning_codes: list[str] = []
    warning_entries: list[dict[str, Any]] = []

    def _add_warn(code: str, msg: str, params: dict[str, Any] | None = None) -> None:
        if msg not in warnings:
            warnings.append(msg)
            warning_codes.append(code)
            warning_entries.append({"code": code, "params": params or {}})

    if blockage_status == "blocked":
        _add_warn("BOUNDARY_INLET_BLOCKED", "进气口完全被遮挡或无可通流网格单元")
    elif occluded_frac > 1.0e-6:
        occ_pct = occluded_frac * 100.0
        open_mm2 = open_area_m2 * 1e6
        _add_warn(
            "BOUNDARY_INLET_OCCLUDED",
            f"进气口存在固体遮挡（遮挡比例 {occ_pct:.1f}%），有效通流面积 {open_mm2:.2f} mm²，入口实际速度相应抬升",
            {"occludedPct": round(occ_pct, 1), "openAreaMm2": round(open_mm2, 2)},
        )
    if open_vs_nominal_pct is not None and abs(open_vs_nominal_pct) > 15.0:
        open_mm2 = open_area_m2 * 1e6
        nom_mm2 = nominal_area_m2 * 1e6
        _add_warn(
            "BOUNDARY_AREA_MISMATCH",
            f"离散网格通流面积 ({open_mm2:.2f} mm²) 与名义开口面积 ({nom_mm2:.2f} mm²) 偏差达 {open_vs_nominal_pct:+.1f}%，建议加密网格或核对开口尺寸",
            {
                "openAreaMm2": round(open_mm2, 2),
                "nominalAreaMm2": round(nom_mm2, 2),
                "diffPct": round(float(open_vs_nominal_pct), 1),
            },
        )
    if outlet_tang_pct is not None and outlet_tang_pct > 10.0:
        _add_warn(
            "BOUNDARY_OUTLET_TANGENTIAL",
            f"出口边界存在显著切向汇流（占净出口体积流量的 {outlet_tang_pct:.1f}%），当前默认组分出口采用法向面通量口径（B5 仅审计不改默认解）",
            {"tangentialPct": round(float(outlet_tang_pct), 1)},
        )
    if (
        include_b6a_warning
        and flow_vs_spec_vol_diff_pct is not None
        and abs(flow_vs_spec_vol_diff_pct) > B6A_VOL_DIFF_WARN_PCT
    ):
        b6a_params: dict[str, Any] = {"diffPct": round(float(flow_vs_spec_vol_diff_pct), 3)}
        if step_index is not None:
            b6a_params["stepIndex"] = int(step_index)
        _add_warn(
            "BOUNDARY_B6A_VOL_RELAX",
            format_b6a_warning(flow_vs_spec_vol_diff_pct, step_index=step_index),
            b6a_params,
        )
    if not thermal_state["inletTempUniform"]:
        min_k = float(thermal_state["inletTempMinK"])
        max_k = float(thermal_state["inletTempMaxK"])
        _add_warn(
            "BOUNDARY_INLET_TEMP_NONUNIFORM",
            f"进气口网格温度不均匀（{min_k:.1f}–{max_k:.1f} K），请核查入口区域材质与热边界",
            {"minK": round(min_k, 1), "maxK": round(max_k, 1)},
        )
    if disc_flow_mass_rel_err_pct is not None and abs(disc_flow_mass_rel_err_pct) > 0.1:
        _add_warn(
            "BOUNDARY_FLOW_MASS_FLUX_ERR",
            f"离散流动入口质量通量与解析 SLM 基准偏差 {disc_flow_mass_rel_err_pct:+.3f}%",
            {"errPct": round(float(disc_flow_mass_rel_err_pct), 3)},
        )
    if disc_spec_c_rel_err_pct is not None and abs(disc_spec_c_rel_err_pct) > 0.1:
        _add_warn(
            "BOUNDARY_SPECIES_CARBON_FLUX_ERR",
            f"离散组分入口碳摩尔通量与解析 SLM 基准偏差 {disc_spec_c_rel_err_pct:+.3f}%",
            {"errPct": round(float(disc_spec_c_rel_err_pct), 3)},
        )
    if fallback_relocated:
        _add_warn("BOUNDARY_INLET_FALLBACK_RELOCATED", "进气口网格位置发生重定位回退")
    if extra_warnings:
        for msg in extra_warnings:
            if msg not in warnings:
                warnings.append(msg)
                warning_codes.append("BOUNDARY_EXTRA")
                warning_entries.append({"code": "BOUNDARY_EXTRA", "params": {"message": msg}})

    return {
        "slmStandard": slm_standard_metadata(),
        "controlMode": config.inletControlMode,
        "inletVelocityTemperatureBasis": config.inletVelocityTemperatureBasis,
        "inletAreaBasis": config.inletAreaBasis,
        "route": config.route,
        "solverModeUsed": solver_mode_used,
        "isothermal": bool(isothermal),
        "geometry": {
            "nominalApertureBasis": nominal_basis,
            "nominalApertureAreaMm2": finite_or_none(nominal_area_m2 * 1.0e6),
            "unoccludedGridAreaMm2": finite_or_none(unoccluded_area_m2 * 1.0e6),
            "openGridAreaMm2": finite_or_none(open_area_m2 * 1.0e6),
            "outletOpenGridAreaMm2": finite_or_none(outlet_open_area_m2 * 1.0e6),
            "inletCellCount": inlet_cells,
            "outletCellCount": outlet_cells,
            "inletRegionCounts": region_counts,
            "openVsNominalAreaPct": finite_or_none(open_vs_nominal_pct),
            "occludedAreaFraction": finite_or_none(occluded_frac),
            "blockageStatus": blockage_status,
            "inletFallbackRelocated": fallback_relocated,
        },
        "thermalState": thermal_state,
        "flowAndVelocity": {
            "specifiedFlowSlm": finite_or_none(config.flow),
            "specifiedVelocityMs": finite_or_none(config.inletVelocityMs),
            "effectiveFlowSlm": finite_or_none(effective_flow_slm),
            "actualInletVelocityMs": finite_or_none(actual_u_in),
            "hotEquivalentVelocityOpenGridMs": finite_or_none(u_hot_open),
            "hotEquivalentVelocityNominalMs": finite_or_none(u_hot_nominal),
            "hotToActualVelocityRatio": finite_or_none(hot_to_actual),
        },
        "fluxConservation": {
            "analyticalMolarFlowMolS": finite_or_none(anal_mol_s),
            "analyticalCarbonMolarFlowMolS": finite_or_none(anal_c_mol_s),
            "analyticalMassFlowKgS": finite_or_none(anal_mass_kg_s),
            "discreteFlowMassInflowKgS": finite_or_none(disc_flow_mass_kg_s),
            "discreteFlowMassRelErrPct": finite_or_none(disc_flow_mass_rel_err_pct),
            "discreteFlowVolumetricInflowM3S": finite_or_none(disc_flow_vol_m3_s),
            "discreteSpeciesVolumetricInflowM3S": finite_or_none(disc_spec_vol_m3_s),
            "flowVsSpeciesInletVolRelDiffPct": finite_or_none(flow_vs_spec_vol_diff_pct),
            "discreteSpeciesCarbonInflowMolS": finite_or_none(disc_spec_c_mol_s),
            "discreteSpeciesCarbonRelErrPct": finite_or_none(disc_spec_c_rel_err_pct),
            "outletNormalVolumetricOutflowM3S": finite_or_none(q_out_normal),
            "outletNetDivergenceOutflowM3S": finite_or_none(q_out_net),
            "outletTangentialFlowFractionPct": finite_or_none(outlet_tang_pct),
        },
        "warnings": warnings,
        "warningCodes": warning_codes,
        "warningEntries": warning_entries,
    }
