"""Shared 2D/3D nonlinear outer-iteration observation and adaptive convergence for species FVM."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Literal, Mapping, Sequence

import numpy as np

SpeciesConvergenceMode = Literal["fixed", "adaptive"]
SpeciesStopReason = Literal[
    "converged",
    "fixed_completed",
    "max_iterations",
    "oscillating",
    "diverging",
    "non_finite",
    "no_reaction",
    "skipped",
    "cancelled",
]

FAILURE_STOP_REASONS: frozenset[str] = frozenset({
    "max_iterations",
    "oscillating",
    "diverging",
    "non_finite",
    "cancelled",
})

# Physical SI absolute tolerances:
# - Concentrations [mol/m^3]
# - Local volumetric carbon deposition rate [mol C/(m^3*s)]
# Calibrated to keep unmeasured density error <= ~1e-5 g/cm^3 over 120-500 h while
# staying well above floating-point / 3D iterative linear-solver noise in depleted zones.
SPECIES_ATOLS: dict[str, float] = {
    "precursor": 1.0e-6,
    "methane": 1.0e-6,
    "ethylene": 1.0e-7,
    "pah": 1.0e-8,
    "hydrogen": 1.0e-6,
    "acetylene": 1.0e-7,
    "lightPah": 1.0e-8,
    "heavyPah": 1.0e-9,
    "depositionRate": 1.0e-7,
}

DEPOSITION_INTEGRAL_ATOL_FLOOR: float = 1.0e-14  # mol C/s

_METHANE_ACTIVE_SPECIES: tuple[str, ...] = (
    "precursor",
    "ethylene",
    "pah",
    "hydrogen",
    "acetylene",
)
_METHANE_PAH_ACTIVE_SPECIES: tuple[str, ...] = (
    "precursor",
    "ethylene",
    "pah",
    "hydrogen",
    "acetylene",
    "heavyPah",
)
_METHANE_2TIER_PAH_ACTIVE_SPECIES: tuple[str, ...] = (
    "precursor",
    "ethylene",
    "pah",
    "hydrogen",
    "acetylene",
    "lightPah",
    "heavyPah",
)
_PROPANE_ACTIVE_SPECIES: tuple[str, ...] = (
    "precursor",
    "ethylene",
    "pah",
    "hydrogen",
)
_PROPANE_PAH_ACTIVE_SPECIES: tuple[str, ...] = (
    "precursor",
    "methane",
    "ethylene",
    "pah",
    "hydrogen",
    "acetylene",
    "heavyPah",
)
_PROPANE_2TIER_PAH_ACTIVE_SPECIES: tuple[str, ...] = (
    "precursor",
    "methane",
    "ethylene",
    "pah",
    "hydrogen",
    "acetylene",
    "lightPah",
    "heavyPah",
)


def active_species_keys(gas: str, has_mechanism: bool = False, kinetics_model: str = "legacy") -> tuple[str, ...]:
    """Return active tracked species keys (never includes passive byproductCarbon)."""
    if not has_mechanism and gas == "propane" and kinetics_model == "legacy":
        return _PROPANE_ACTIVE_SPECIES
    if not has_mechanism and gas == "propane" and kinetics_model == "m8-propane-pah":
        return _PROPANE_PAH_ACTIVE_SPECIES
    if not has_mechanism and gas == "propane" and kinetics_model == "m9-propane-2tier-pah":
        return _PROPANE_2TIER_PAH_ACTIVE_SPECIES
    if not has_mechanism and gas == "methane" and kinetics_model == "m7-high-t-pah-soot":
        return _METHANE_PAH_ACTIVE_SPECIES
    if not has_mechanism and gas == "methane" and kinetics_model == "m9-methane-creck-pah":
        return _METHANE_2TIER_PAH_ACTIVE_SPECIES
    return _METHANE_ACTIVE_SPECIES


def deposition_integral_atol(porous_volume_m3: float) -> float:
    """Volume-consistent absolute tolerance [mol C/s] for integrated deposition rate."""
    vol = max(float(porous_volume_m3), 0.0)
    if not math.isfinite(vol):
        return DEPOSITION_INTEGRAL_ATOL_FLOOR
    return max(DEPOSITION_INTEGRAL_ATOL_FLOOR, SPECIES_ATOLS["depositionRate"] * vol)


def finite_or_none(value: float | int | None) -> float | None:
    """Convert finite numbers to float and non-finite values to None for strict JSON."""
    if value is None:
        return None
    val = float(value)
    return val if math.isfinite(val) else None


def make_no_reaction_record(
    mode: SpeciesConvergenceMode,
    step_index: int = 0,
    time_hours: float = 0.0,
) -> dict[str, Any]:
    """Build a per-macro-step convergence record for inert or zero-feed steps."""
    return {
        "stepIndex": int(step_index),
        "timeHours": finite_or_none(time_hours),
        "mode": mode,
        "iterations": 0,
        "converged": None,
        "stopReason": "no_reaction",
        "worstSpecies": None,
        "worstMetric": None,
        "updateNorm": 0.0,
        "speciesUpdateNorm": 0.0,
        "depositionChange": 0.0,
        "depositionIntegralChange": 0.0,
        "linearResidualMax": None,
        "instantaneousCarbonImbalancePct": None,
    }


def make_skipped_record(
    mode: SpeciesConvergenceMode,
    step_index: int,
    time_hours: float,
) -> dict[str, Any]:
    """Build a per-macro-step record for two-scale frozen steps (never inherits step 0)."""
    return {
        "stepIndex": int(step_index),
        "timeHours": finite_or_none(time_hours),
        "mode": mode,
        "iterations": 0,
        "converged": None,
        "stopReason": "skipped",
        "worstSpecies": None,
        "worstMetric": None,
        "updateNorm": None,
        "speciesUpdateNorm": None,
        "depositionChange": None,
        "depositionIntegralChange": None,
        "linearResidualMax": None,
        "instantaneousCarbonImbalancePct": None,
    }


@dataclass(frozen=True)
class SpeciesConvergenceDecision:
    iteration: int
    should_stop: bool
    stop_reason: SpeciesStopReason | None
    converged: bool | None
    update_norm: float | None
    species_update_norm: float | None
    deposition_change: float | None
    deposition_integral_change: float | None
    worst_species: str | None
    worst_metric: str | None
    linear_residual_max: float | None
    direction_cosine: float | None


class SpeciesConvergenceTracker:
    """Dimension-agnostic outer-iteration observer and adaptive stopping gate.

    Shared identically by 2D-RZ (`solve_species_2d`) and 3D (`solve_species_3d`).
    """

    def __init__(
        self,
        *,
        mode: SpeciesConvergenceMode,
        rtol: float,
        max_iterations: int,
        relaxation: float,
        active_species: Sequence[str],
        active_mask: np.ndarray,
        deposition_mask: np.ndarray,
        cell_volumes: np.ndarray | float,
        atols: Mapping[str, float] | None = None,
    ) -> None:
        if mode not in ("fixed", "adaptive"):
            raise ValueError(f"Unsupported speciesConvergenceMode: {mode}")
        if not math.isfinite(rtol) or rtol <= 0.0:
            raise ValueError(f"rtol must be positive finite, got {rtol}")
        if max_iterations < 1:
            raise ValueError(f"max_iterations must be >= 1, got {max_iterations}")
        if not math.isfinite(relaxation) or not (0.0 < relaxation <= 1.0):
            raise ValueError(f"relaxation must be in (0, 1], got {relaxation}")

        self.mode: SpeciesConvergenceMode = mode
        self.rtol: float = float(rtol)
        self.max_iterations: int = int(max_iterations)
        self.relaxation: float = float(relaxation)
        self.active_species: tuple[str, ...] = tuple(active_species)
        self.atols: dict[str, float] = dict(SPECIES_ATOLS)
        if atols is not None:
            for key, val in atols.items():
                self.atols[key] = float(val)

        self.active_mask: np.ndarray = np.asarray(active_mask, dtype=bool)
        self.deposition_mask: np.ndarray = np.asarray(deposition_mask, dtype=bool) & self.active_mask
        self._has_active: bool = bool(np.any(self.active_mask))
        self._has_deposition: bool = bool(np.any(self.deposition_mask))

        if np.ndim(cell_volumes) == 0:
            vol_scalar = float(cell_volumes)
            self._dep_vol: np.ndarray | float = vol_scalar
            self._porous_volume: float = vol_scalar * int(np.count_nonzero(self.deposition_mask))
        else:
            vol_arr = np.asarray(cell_volumes, dtype=np.float64)
            if vol_arr.shape != self.active_mask.shape:
                raise ValueError(
                    f"cell_volumes shape {vol_arr.shape} does not match active_mask shape {self.active_mask.shape}"
                )
            self._dep_vol = vol_arr[self.deposition_mask]
            self._porous_volume = float(np.sum(self._dep_vol, dtype=np.float64)) if self._has_deposition else 0.0

        self.deposition_integral_atol: float = deposition_integral_atol(self._porous_volume)
        self.linear_residual_limit: float = min(1.0e-3, max(1.0e-6, 0.5 * self.rtol))

        self.iteration: int = 0
        self.consecutive_ok: int = 0
        self._prev_r_c_dep: np.ndarray | None = None
        self._prev_r_int: float = 0.0
        self._prev_delta_vec: np.ndarray | None = None

        self.update_norm_history: list[float] = []
        self.direction_cosine_history: list[float] = []

        self.stop_reason: SpeciesStopReason | None = None
        self.converged: bool | None = None
        self.last_update_norm: float | None = None
        self.last_species_update_norm: float | None = None
        self.last_deposition_change: float | None = None
        self.last_deposition_integral_change: float | None = None
        self.last_worst_species: str | None = None
        self.last_worst_metric: str | None = None
        self.last_linear_residual_max: float | None = None
        self.last_direction_cosine: float | None = None

    def _integrate_deposition(self, r_c_dep: np.ndarray) -> float:
        if not self._has_deposition:
            return 0.0
        return float(np.sum(r_c_dep * self._dep_vol, dtype=np.float64))

    def _is_diverging(self) -> bool:
        u = self.update_norm_history
        k = len(u)
        if k >= 2 and u[-1] > 1.0e12:
            return True
        if k >= 6:
            min_u = min(u)
            if (
                all(u[i] > 1.0 and u[i] > 1.05 * u[i - 1] for i in range(k - 5, k))
                and u[-1] > 2.0 * min_u
            ):
                return True
        return False

    def _is_oscillating_early(self) -> bool:
        u = self.update_norm_history
        rho = self.direction_cosine_history
        k = len(u)
        if k < 8 or len(rho) < 5:
            return False
        if not all(val > 1.0 for val in u[-6:]):
            return False
        if not all(val < -0.5 for val in rho[-5:]):
            return False
        return min(u[-4:]) >= 0.95 * u[-6]

    def _is_oscillating_at_cap(self) -> bool:
        u = self.update_norm_history
        rho = self.direction_cosine_history
        k = len(u)
        if k < 6 or len(rho) < 5:
            return False
        if max(u[-5:]) <= 1.0:
            return False
        neg_transitions = sum(1 for val in rho[-5:] if val < -0.5)
        return neg_transitions >= 4 and u[-1] >= 0.90 * u[-5]

    def _check_non_finite(
        self,
        lagged_species: Mapping[str, np.ndarray],
        solved_species: Mapping[str, np.ndarray],
        deposition_rate: np.ndarray,
        linear_residuals: Mapping[str, float],
        unrelaxed_deposition_rate: np.ndarray | None,
    ) -> tuple[bool, str | None, str | None, float | None]:
        bad_species: str | None = None
        bad_metric: str | None = None
        found_bad = False

        for key in self.active_species:
            solved_arr = solved_species[key]
            lagged_arr = lagged_species[key]
            if not (np.all(np.isfinite(solved_arr)) and np.all(np.isfinite(lagged_arr))):
                found_bad = True
                bad_species = key
                bad_metric = key
                break

        if not found_bad:
            if not np.all(np.isfinite(deposition_rate)):
                found_bad = True
                bad_metric = "depositionField"
            elif unrelaxed_deposition_rate is not None and not np.all(np.isfinite(unrelaxed_deposition_rate)):
                found_bad = True
                bad_metric = "depositionField"

        lin_values: list[float] = []
        lin_all_finite = True
        for key, raw_val in linear_residuals.items():
            val = float(raw_val)
            if not math.isfinite(val):
                lin_all_finite = False
                if not found_bad:
                    found_bad = True
                    if key in self.active_species:
                        bad_species = key
                        bad_metric = key
            elif key in self.active_species:
                lin_values.append(val)

        r_lin = max(lin_values, default=0.0) if lin_all_finite else None
        return found_bad, bad_species, bad_metric, r_lin

    def observe(
        self,
        *,
        lagged_species: Mapping[str, np.ndarray],
        solved_species: Mapping[str, np.ndarray],
        deposition_rate: np.ndarray,
        linear_residuals: Mapping[str, float],
        unrelaxed_deposition_rate: np.ndarray | None = None,
    ) -> SpeciesConvergenceDecision:
        """Observe one complete unrelaxed Picard iteration and decide whether to stop."""
        self.iteration += 1
        k = self.iteration

        # 1. Non-finite guard (first)
        has_non_finite, bad_species, bad_metric, r_lin = self._check_non_finite(
            lagged_species,
            solved_species,
            deposition_rate,
            linear_residuals,
            unrelaxed_deposition_rate,
        )
        if has_non_finite:
            self.consecutive_ok = 0
            self.stop_reason = "non_finite"
            self.converged = False
            self.last_update_norm = None
            self.last_species_update_norm = None
            self.last_deposition_change = None
            self.last_deposition_integral_change = None
            self.last_worst_species = bad_species
            self.last_worst_metric = bad_metric
            self.last_linear_residual_max = finite_or_none(r_lin)
            self.last_direction_cosine = None
            return SpeciesConvergenceDecision(
                iteration=k,
                should_stop=True,
                stop_reason="non_finite",
                converged=False,
                update_norm=None,
                species_update_norm=None,
                deposition_change=None,
                deposition_integral_change=None,
                worst_species=bad_species,
                worst_metric=bad_metric,
                linear_residual_max=finite_or_none(r_lin),
                direction_cosine=None,
            )

        if self.relaxation < 1.0 and unrelaxed_deposition_rate is None:
            raise ValueError("unrelaxed_deposition_rate is required when relaxation < 1.0")

        assert r_lin is not None

        # 2. Per-species signed and max scaled updates over active_mask
        e_species = 0.0
        worst_species: str | None = self.active_species[0] if self.active_species else None
        delta_parts: list[np.ndarray] = []

        for key in self.active_species:
            atol_s = self.atols[key]
            if self._has_active:
                c_new = np.asarray(solved_species[key], dtype=np.float64)[self.active_mask]
                c_old = np.asarray(lagged_species[key], dtype=np.float64)[self.active_mask]
                denom = atol_s + self.rtol * np.maximum(np.abs(c_new), np.abs(c_old))
                delta_s = (c_new - c_old) / denom
                e_s = float(np.max(np.abs(delta_s)))
                delta_parts.append(delta_s)
            else:
                e_s = 0.0
            if e_s > e_species:
                e_species = e_s
                worst_species = key

        delta_vec = np.concatenate(delta_parts) if delta_parts else np.empty(0, dtype=np.float64)

        # 3. Local deposition field change over deposition_mask
        atol_rc = self.atols["depositionRate"]
        if self._has_deposition:
            r_c_curr = np.asarray(deposition_rate, dtype=np.float64)[self.deposition_mask]
            r_c_prev = np.zeros_like(r_c_curr) if self._prev_r_c_dep is None else self._prev_r_c_dep
            rc_denom = atol_rc + self.rtol * np.maximum(np.abs(r_c_curr), np.abs(r_c_prev))
            e_rc_iter = float(np.max(np.abs(r_c_curr - r_c_prev) / rc_denom))

            r_int_curr = self._integrate_deposition(r_c_curr)
            r_int_prev = self._prev_r_int
            r_int_denom = self.deposition_integral_atol + self.rtol * max(abs(r_int_curr), abs(r_int_prev))
            e_r_iter = abs(r_int_curr - r_int_prev) / r_int_denom

            if self.relaxation < 1.0:
                assert unrelaxed_deposition_rate is not None
                r_c_hat = np.asarray(unrelaxed_deposition_rate, dtype=np.float64)[self.deposition_mask]
                fp_denom = atol_rc + self.rtol * np.maximum(np.abs(r_c_hat), np.abs(r_c_curr))
                e_rc_fp = float(np.max(np.abs(r_c_hat - r_c_curr) / fp_denom))
                e_rc = max(e_rc_iter, e_rc_fp)

                r_int_hat = self._integrate_deposition(r_c_hat)
                r_int_fp_denom = self.deposition_integral_atol + self.rtol * max(abs(r_int_hat), abs(r_int_curr))
                e_r_fp = abs(r_int_hat - r_int_curr) / r_int_fp_denom
                e_r = max(e_r_iter, e_r_fp)
            else:
                e_rc = e_rc_iter
                e_r = e_r_iter

            self._prev_r_c_dep = r_c_curr.copy()
            self._prev_r_int = r_int_curr
        else:
            e_rc = 0.0
            e_r = 0.0

        # 4. Combined dimensionless update norm & worst metric
        u_k = max(e_species, e_rc, e_r)
        if e_species >= e_rc and e_species >= e_r:
            worst_metric = worst_species
        elif e_rc >= e_r:
            worst_metric = "depositionField"
        else:
            worst_metric = "depositionIntegral"

        # 5. Direction cosine for k >= 2
        rho_k: float | None = None
        if self._prev_delta_vec is not None:
            norm_curr = float(np.linalg.norm(delta_vec))
            norm_prev = float(np.linalg.norm(self._prev_delta_vec))
            denom_cos = max(norm_curr * norm_prev, 1.0e-30)
            if math.isfinite(norm_curr) and math.isfinite(norm_prev) and math.isfinite(denom_cos):
                dot_val = float(np.dot(delta_vec, self._prev_delta_vec))
                rho_k = float(np.clip(dot_val / denom_cos, -1.0, 1.0)) if math.isfinite(dot_val) else 0.0
            else:
                rho_k = 0.0
            self.direction_cosine_history.append(rho_k)
        self._prev_delta_vec = delta_vec

        if not (math.isfinite(u_k) and math.isfinite(e_species) and math.isfinite(e_rc) and math.isfinite(e_r)):
            self.consecutive_ok = 0
            self.stop_reason = "non_finite"
            self.converged = False
            self.last_update_norm = None
            self.last_species_update_norm = None
            self.last_deposition_change = None
            self.last_deposition_integral_change = None
            self.last_worst_species = worst_species
            self.last_worst_metric = worst_metric
            self.last_linear_residual_max = finite_or_none(r_lin)
            self.last_direction_cosine = finite_or_none(rho_k)
            return SpeciesConvergenceDecision(
                iteration=k,
                should_stop=True,
                stop_reason="non_finite",
                converged=False,
                update_norm=None,
                species_update_norm=None,
                deposition_change=None,
                deposition_integral_change=None,
                worst_species=worst_species,
                worst_metric=worst_metric,
                linear_residual_max=finite_or_none(r_lin),
                direction_cosine=finite_or_none(rho_k),
            )

        self.update_norm_history.append(u_k)
        self.last_update_norm = u_k
        self.last_species_update_norm = e_species
        self.last_deposition_change = e_rc
        self.last_deposition_integral_change = e_r
        self.last_worst_species = worst_species
        self.last_worst_metric = worst_metric
        self.last_linear_residual_max = r_lin
        self.last_direction_cosine = rho_k

        # 6. Linear solver residual gate + consecutive >= 2 pass rule
        linear_ok = r_lin <= self.linear_residual_limit
        iter_ok = (u_k <= 1.0) and linear_ok
        self.consecutive_ok = self.consecutive_ok + 1 if iter_ok else 0

        should_stop = False
        stop_reason: SpeciesStopReason | None = None
        converged: bool | None = None

        if self.mode == "fixed":
            if k >= self.max_iterations:
                should_stop = True
                stop_reason = "fixed_completed"
                converged = None
        else:
            if self.consecutive_ok >= 2:
                should_stop = True
                stop_reason = "converged"
                converged = True
            elif self._is_diverging():
                should_stop = True
                stop_reason = "diverging"
                converged = False
            elif self._is_oscillating_early():
                should_stop = True
                stop_reason = "oscillating"
                converged = False
            elif k >= self.max_iterations:
                should_stop = True
                converged = False
                if self._is_oscillating_at_cap():
                    stop_reason = "oscillating"
                else:
                    stop_reason = "max_iterations"

        if should_stop:
            self.stop_reason = stop_reason
            self.converged = converged

        return SpeciesConvergenceDecision(
            iteration=k,
            should_stop=should_stop,
            stop_reason=stop_reason,
            converged=converged,
            update_norm=u_k,
            species_update_norm=e_species,
            deposition_change=e_rc,
            deposition_integral_change=e_r,
            worst_species=worst_species,
            worst_metric=worst_metric,
            linear_residual_max=r_lin,
            direction_cosine=rho_k,
        )

    def mark_cancelled(self) -> SpeciesConvergenceDecision:
        """Record an explicit user cancellation state (used in unit tests/diagnostics)."""
        self.stop_reason = "cancelled"
        self.converged = False
        return SpeciesConvergenceDecision(
            iteration=self.iteration,
            should_stop=True,
            stop_reason="cancelled",
            converged=False,
            update_norm=finite_or_none(self.last_update_norm),
            species_update_norm=finite_or_none(self.last_species_update_norm),
            deposition_change=finite_or_none(self.last_deposition_change),
            deposition_integral_change=finite_or_none(self.last_deposition_integral_change),
            worst_species=self.last_worst_species,
            worst_metric=self.last_worst_metric,
            linear_residual_max=finite_or_none(self.last_linear_residual_max),
            direction_cosine=finite_or_none(self.last_direction_cosine),
        )

    def to_step_dict(
        self,
        *,
        step_index: int = 0,
        time_hours: float = 0.0,
        instantaneous_carbon_imbalance_pct: float | None = None,
    ) -> dict[str, Any]:
        """Serialize the step-level convergence state into strict JSON-safe dict."""
        reason = self.stop_reason
        conv = self.converged
        if reason is None:
            if self.mode == "fixed":
                reason = "fixed_completed"
                conv = None
            else:
                reason = "max_iterations"
                conv = False

        return {
            "stepIndex": int(step_index),
            "timeHours": finite_or_none(time_hours),
            "mode": self.mode,
            "iterations": int(self.iteration),
            "converged": conv,
            "stopReason": reason,
            "worstSpecies": self.last_worst_species,
            "worstMetric": self.last_worst_metric,
            "updateNorm": finite_or_none(self.last_update_norm),
            "speciesUpdateNorm": finite_or_none(self.last_species_update_norm),
            "depositionChange": finite_or_none(self.last_deposition_change),
            "depositionIntegralChange": finite_or_none(self.last_deposition_integral_change),
            "linearResidualMax": finite_or_none(self.last_linear_residual_max),
            "instantaneousCarbonImbalancePct": finite_or_none(instantaneous_carbon_imbalance_pct),
        }


def summarize_species_convergence(
    steps: Sequence[Mapping[str, Any]],
    config: Any,
) -> dict[str, Any]:
    """Aggregate per-macro-step species convergence records into numericalAudit summary."""
    mode: SpeciesConvergenceMode = getattr(config, "speciesConvergenceMode", "fixed")
    rtol = float(getattr(config, "speciesRtol", 1.0e-3))
    max_iters_limit = int(getattr(config, "speciesMaxIterations", 40))
    relaxation = float(getattr(config, "speciesRelaxation", 1.0))

    evaluated = [
        step for step in steps
        if step.get("stopReason") not in ("no_reaction", "skipped")
    ]
    converged_steps = sum(1 for step in evaluated if step.get("stopReason") == "converged")
    failed = [
        step for step in evaluated
        if step.get("stopReason") in FAILURE_STOP_REASONS or step.get("converged") is False
    ]
    failed_steps = len(failed)
    no_reaction_steps = sum(1 for step in steps if step.get("stopReason") == "no_reaction")
    skipped_steps = sum(1 for step in steps if step.get("stopReason") == "skipped")

    first_failure = failed[0] if failed else None
    first_failure_time = finite_or_none(first_failure.get("timeHours")) if first_failure else None
    first_failure_reason = first_failure.get("stopReason") if first_failure else None

    if failed_steps > 0:
        species_converged: bool | None = False
    elif mode == "adaptive" and len(evaluated) > 0 and converged_steps == len(evaluated):
        species_converged = True
    else:
        species_converged = None

    eval_iters = [int(step.get("iterations", 0)) for step in evaluated]
    max_iterations = max(eval_iters, default=0)
    min_iterations = min(eval_iters, default=0)
    total_iterations = sum(int(step.get("iterations", 0)) for step in steps)

    update_norms = [
        val for step in evaluated
        if (val := finite_or_none(step.get("updateNorm"))) is not None
    ]
    dep_changes = [
        val for step in evaluated
        if (val := finite_or_none(step.get("depositionChange"))) is not None
    ]
    max_update_norm = max(update_norms) if update_norms else None
    max_dep_change = max(dep_changes) if dep_changes else None

    worst_species: str | None = None
    best_species_norm = -1.0
    for step in evaluated:
        sp = step.get("worstSpecies")
        if sp is None:
            continue
        sp_norm = finite_or_none(step.get("speciesUpdateNorm"))
        if sp_norm is None:
            sp_norm = finite_or_none(step.get("updateNorm"))
        if sp_norm is not None:
            if sp_norm > best_species_norm:
                best_species_norm = sp_norm
                worst_species = str(sp)
        elif worst_species is None:
            worst_species = str(sp)

    stop_reasons = list(dict.fromkeys(
        str(step["stopReason"]) for step in steps if step.get("stopReason") is not None
    ))

    return {
        "mode": mode,
        "rtol": finite_or_none(rtol),
        "maxIterationsLimit": max_iters_limit,
        "relaxation": finite_or_none(relaxation),
        "atols": dict(SPECIES_ATOLS),
        "speciesConverged": species_converged,
        "evaluatedSteps": len(evaluated),
        "convergedSteps": converged_steps,
        "failedSteps": failed_steps,
        "noReactionSteps": no_reaction_steps,
        "skippedSteps": skipped_steps,
        "firstFailureTimeHours": first_failure_time,
        "firstFailureReason": first_failure_reason,
        "maxIterations": max_iterations,
        "minIterations": min_iterations,
        "totalIterations": total_iterations,
        "maxUpdateNorm": finite_or_none(max_update_norm),
        "maxDepositionChange": finite_or_none(max_dep_change),
        "worstSpecies": worst_species,
        "stopReasons": stop_reasons,
    }
