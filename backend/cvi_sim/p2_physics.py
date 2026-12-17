"""P2 production CVI physics: Pulse P-CVI, true geometric surface de-crusting, and soot risk."""

from __future__ import annotations

import math
from typing import Any
import numpy as np


def pulse_cvi_effective_factors(
    *,
    mode: str,
    pulse_cycles: int,
    high_pressure_kpa: float,
    low_pressure_kpa: float,
    hold_seconds: float,
    thiele_field: np.ndarray,
) -> dict[str, Any]:
    """Compute effective pore-flushing & Thiele-reduction factors for Pulse CVI (P-CVI).

    In P-CVI, repeated evacuation to P_low followed by rapid backfill to P_high convectively
    flushes trapped H2 out of dead-end pores and refreshes precursor deep inside the preform,
    lowering the effective diffusion resistance (Thiele modulus).
    """
    thiele = np.asarray(thiele_field, dtype=np.float64)
    if mode != "pulse" or pulse_cycles <= 0:
        return {
            "active": False,
            "pressureRatio": 1.0,
            "flushFraction": 0.0,
            "thieleMultiplier": 1.0,
            "h2ReliefFactor": 1.0,
            "dutyFactor": 1.0,
            "effectiveThiele": thiele,
        }

    p_high = max(1.0, float(high_pressure_kpa))
    p_low = max(0.05, min(p_high * 0.95, float(low_pressure_kpa)))
    pressure_ratio = p_high / p_low
    flush_fraction = max(0.0, min(0.99, 1.0 - 1.0 / pressure_ratio))
    cycle_maturity = min(1.0, float(pulse_cycles) / 60.0)

    # Convective flushing lowers effective Thiele modulus by up to 55% at high pressure ratios
    thiele_mult = max(0.35, 1.0 - 0.55 * flush_fraction * cycle_maturity)
    # H2 inhibition relief inside pores due to cyclic evacuation
    h2_relief = max(0.35, 1.0 - 0.50 * flush_fraction * cycle_maturity)
    # Active infiltration duty fraction (evacuation + backfill ~ 8 s overhead per cycle)
    hold_s = max(1.0, float(hold_seconds))
    duty_factor = hold_s / (hold_s + 8.0)

    return {
        "active": True,
        "pressureRatio": round(pressure_ratio, 3),
        "flushFraction": round(flush_fraction, 4),
        "thieleMultiplier": round(thiele_mult, 4),
        "h2ReliefFactor": round(h2_relief, 4),
        "dutyFactor": round(duty_factor, 4),
        "effectiveThiele": thiele * thiele_mult,
    }


def _chamfer_distance_to_exterior(porous_mask: np.ndarray, spacing_m: tuple[float, ...]) -> np.ndarray:
    """Pure-NumPy multi-pass chamfer distance [m] from every porous cell to nearest non-porous cell."""
    mask = np.asarray(porous_mask, dtype=bool)
    dist = np.where(mask, np.inf, 0.0)
    ndim = mask.ndim
    # Forward and backward sweeps along each axis (2 iterations converge accurately for convex/annular shapes)
    for _ in range(3):
        for axis in range(ndim):
            step = float(spacing_m[axis])
            n = mask.shape[axis]
            for i in range(1, n):
                sl_cur = [slice(None)] * ndim
                sl_prv = [slice(None)] * ndim
                sl_cur[axis] = i
                sl_prv[axis] = i - 1
                dist[tuple(sl_cur)] = np.minimum(dist[tuple(sl_cur)], dist[tuple(sl_prv)] + step)
            for i in range(n - 2, -1, -1):
                sl_cur = [slice(None)] * ndim
                sl_nxt = [slice(None)] * ndim
                sl_cur[axis] = i
                sl_nxt[axis] = i + 1
                dist[tuple(sl_cur)] = np.minimum(dist[tuple(sl_cur)], dist[tuple(sl_nxt)] + step)
    return dist


def apply_geometric_strip(
    porous_mask: np.ndarray,
    porous_frac: np.ndarray,
    density_kg_m3: np.ndarray,
    owner_layer: np.ndarray,
    cell_volume_m3: np.ndarray,
    spacing_m: tuple[float, ...],
    strip_depth_mm: float,
    initial_density_kg_m3: float,
    *,
    regeometry: bool = True,
) -> dict[str, Any]:
    """Strip surface crust up to strip_depth_mm from exposed porous boundaries.

    - regeometry=True: physically machines away the outer shell (converts stripped cells to gas,
      sets porous_mask=False, porous_frac=0, owner_layer=-1), returning updated geometry and mass removed.
    - regeometry=False: preserves fiber skeleton and only strips deposited carbon back to initial_density.
    """
    mask = np.asarray(porous_mask, dtype=bool).copy()
    pfrac = np.asarray(porous_frac, dtype=np.float64).copy()
    rho = np.asarray(density_kg_m3, dtype=np.float64).copy()
    owner = np.asarray(owner_layer, dtype=np.int32).copy()
    vol = np.asarray(cell_volume_m3, dtype=np.float64)

    depth_m = max(0.0, float(strip_depth_mm)) / 1000.0
    if depth_m <= 0.0 or not np.any(mask):
        return {
            "porousMask": mask,
            "porousFrac": pfrac,
            "densityKgM3": rho,
            "ownerLayer": owner,
            "removedCarbonG": 0.0,
            "removedTotalMassG": 0.0,
            "strippedCellCount": 0,
        }

    dist = _chamfer_distance_to_exterior(mask, spacing_m)
    # Cells whose distance to exterior is <= depth_m (strictly inside porous mask)
    strip_cells = mask & (dist <= depth_m + 1e-12)
    # Guard: never erase 100% of a preform if strip_depth_mm >= half thickness
    if np.all(strip_cells[mask]):
        min_d = float(np.min(dist[mask]))
        strip_cells = mask & (dist <= min_d + 1e-12) & (dist < float(np.max(dist[mask])))

    eff_vol = vol * np.maximum(pfrac, 0.0)
    removed_carbon_kg = float(np.sum(np.maximum(0.0, rho[strip_cells] - initial_density_kg_m3) * eff_vol[strip_cells]))

    if regeometry:
        removed_total_kg = float(np.sum(rho[strip_cells] * eff_vol[strip_cells]))
        mask[strip_cells] = False
        pfrac[strip_cells] = 0.0
        owner[strip_cells] = -1
        rho[strip_cells] = 0.0
    else:
        removed_total_kg = removed_carbon_kg
        rho[strip_cells] = initial_density_kg_m3

    return {
        "porousMask": mask,
        "porousFrac": pfrac,
        "densityKgM3": rho,
        "ownerLayer": owner,
        "removedCarbonG": round(removed_carbon_kg * 1000.0, 3),
        "removedTotalMassG": round(removed_total_kg * 1000.0, 3),
        "strippedCellCount": int(np.sum(strip_cells)),
    }


def compute_soot_risk(
    temperature_k: np.ndarray,
    pressure_pa: float,
    c_pah_mol_m3: np.ndarray,
    speed_m_s: np.ndarray,
    height_m: float,
    diameter_m: float,
    gas_mask: np.ndarray,
    *,
    soot_carbon_loss_pct: float | None = None,
    soot_yield_pct: float | None = None,
    soot_flux_mol_s: float | None = None,
    peak_soot_area_m_inv: float | None = None,
    c_heavy_pah: np.ndarray | None = None,
    outlet_pah_ppm: float | None = None,
    peak_pah_mol_m3: float | None = None,
    outlet_light_pah_ppm: float | None = None,
    peak_light_pah_mol_m3: float | None = None,
) -> dict[str, Any]:
    """Estimate gas-phase soot / tar nucleation risk (0..1) from T, P, PAH concentration, and residence time."""
    t_k = np.asarray(temperature_k, dtype=np.float64)
    c_pah = np.maximum(0.0, np.asarray(c_pah_mol_m3, dtype=np.float64))
    if c_heavy_pah is not None:
        c_pah = c_pah + np.maximum(0.0, np.asarray(c_heavy_pah, dtype=np.float64))
    spd = np.maximum(1e-4, np.asarray(speed_m_s, dtype=np.float64))
    mask = np.asarray(gas_mask, dtype=bool)

    if not np.any(mask):
        out: dict[str, Any] = {
            "riskIndex": 0.0,
            "level": "low",
            "peakLocationMm": [0.0, 0.0, 0.0],
            "recommendation": "当前工况气相炭黑风险极低。",
        }
        if soot_carbon_loss_pct is not None:
            out["sootCarbonLossPct"] = round(float(soot_carbon_loss_pct), 4)
            out["sootYieldPct"] = round(float(soot_yield_pct or 0.0), 4)
            out["sootFluxMolS"] = float(soot_flux_mol_s or 0.0)
            out["peakSootAreaMInv"] = round(float(peak_soot_area_m_inv or 0.0), 4)
        if outlet_pah_ppm is not None:
            out["outletPahPpm"] = round(float(outlet_pah_ppm), 4)
            out["peakPahMolM3"] = float(peak_pah_mol_m3 or 0.0)
        if outlet_light_pah_ppm is not None:
            out["outletLightPahPpm"] = round(float(outlet_light_pah_ppm), 4)
            out["peakLightPahMolM3"] = float(peak_light_pah_mol_m3 or 0.0)
        return out

    # Thermal onset above ~1080 C (1353 K), pressure factor above 15 kPa, residence time > 5 s
    t_factor = np.clip((t_k - 1323.15) / 180.0, 0.0, 1.0)
    p_factor = min(1.0, max(0.0, (float(pressure_pa) / 1000.0 - 5.0) / 35.0))
    tau_s = np.clip(float(height_m) / spd, 0.0, 120.0)
    tau_factor = np.clip((tau_s - 2.0) / 25.0, 0.0, 1.0)
    pah_factor = np.clip(c_pah / 0.035, 0.0, 1.0)

    risk_field = np.where(
        mask,
        np.clip(0.35 * pah_factor + 0.30 * t_factor + 0.20 * tau_factor + 0.15 * p_factor, 0.0, 1.0),
        0.0,
    )
    peak_idx = int(np.argmax(risk_field))
    peak_val = float(risk_field.ravel()[peak_idx])
    coords = np.unravel_index(peak_idx, risk_field.shape)

    # Convert index to approximate mm
    if risk_field.ndim == 2:
        ny, nr = risk_field.shape
        iy, ir = coords
        peak_mm = [
            round((ir + 0.5) / nr * (diameter_m * 500.0), 1),
            round(((iy + 0.5) / ny - 0.5) * height_m * 1000.0, 1),
            0.0,
        ]
    else:
        nz, ny, nx = risk_field.shape
        iz, iy, ix = coords
        peak_mm = [
            round(((ix + 0.5) / nx - 0.5) * diameter_m * 1000.0, 1),
            round(((iy + 0.5) / ny - 0.5) * height_m * 1000.0, 1),
            round(((iz + 0.5) / nz - 0.5) * diameter_m * 1000.0, 1),
        ]

    if peak_val >= 0.65:
        level = "high"
    elif peak_val >= 0.35:
        level = "moderate"
    else:
        level = "low"

    if soot_carbon_loss_pct is not None:
        loss = float(soot_carbon_loss_pct)
        if loss >= 15.0:
            level = "high"
        elif loss >= 3.0 and level == "low":
            level = "moderate"

    if level == "high":
        rec = "气相炭黑/焦油成核风险偏高：建议降低炉温 20–40 °C、降低总压或增大载气/H₂ 稀释比例以缩短停留时间。"
    elif level == "moderate":
        rec = "存在中等气相芳烃富集：建议关注高温死区与出口管路积焦情况。"
    else:
        rec = "气相停留时间与温压窗口匹配良好，炭黑成核风险低。"

    out = {
        "riskIndex": round(peak_val, 3),
        "level": level,
        "peakLocationMm": peak_mm,
        "recommendation": rec,
    }
    if soot_carbon_loss_pct is not None:
        out["sootCarbonLossPct"] = round(float(soot_carbon_loss_pct), 4)
        out["sootYieldPct"] = round(float(soot_yield_pct or 0.0), 4)
        out["sootFluxMolS"] = float(soot_flux_mol_s or 0.0)
        out["peakSootAreaMInv"] = round(float(peak_soot_area_m_inv or 0.0), 4)
    if outlet_pah_ppm is not None:
        out["outletPahPpm"] = round(float(outlet_pah_ppm), 4)
        out["peakPahMolM3"] = float(peak_pah_mol_m3 or 0.0)
    if outlet_light_pah_ppm is not None:
        out["outletLightPahPpm"] = round(float(outlet_light_pah_ppm), 4)
        out["peakLightPahMolM3"] = float(peak_light_pah_mol_m3 or 0.0)
    return out
