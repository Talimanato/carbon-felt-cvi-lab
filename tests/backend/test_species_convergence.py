"""Comprehensive unit and real-FVM tests for M1 nonlinear species convergence."""

from __future__ import annotations

import json
import math
import threading

import numpy as np
import pytest

from backend.cvi_sim import solver_species
from backend.cvi_sim.benchmarks import (
    QUANTITATIVE_BENCHMARKS,
    BenchmarkRunRequest,
    run_li2008_transfer,
    run_quantitative_benchmarks,
)
from backend.cvi_sim.config import Config, SimulationRequest, generate_arrangement
from backend.cvi_sim.geometry import POROUS, build_axisymmetric_grid
from backend.cvi_sim.materials import felt_microstructure, mixture_gas_properties
from backend.cvi_sim.mechanism import HAS_CANTERA
from backend.cvi_sim.runtime import SimulationCancelledError, SimulationRuntime, make_cache_key
from backend.cvi_sim.solver_coupled import run_simulation
from backend.cvi_sim.solver_em import solve_em_2d
from backend.cvi_sim.solver_flow import solve_flow_2d
from backend.cvi_sim.solver_species import solve_species_2d, solve_species_3d
from backend.cvi_sim.solver_thermal import solve_thermal_2d
from backend.cvi_sim.species_convergence import (
    SPECIES_ATOLS,
    SpeciesConvergenceTracker,
    active_species_keys,
    deposition_integral_atol,
    make_no_reaction_record,
    make_skipped_record,
    summarize_species_convergence,
)
from backend.cvi_sim.studies import run_mesh_study, run_time_study
from examples.layout_audit import audit_layout


def _make_species_dict(shape: tuple[int, ...], vals: dict[str, float] | None = None) -> dict[str, np.ndarray]:
    defaults = {"precursor": 1.0, "ethylene": 0.1, "pah": 0.01, "hydrogen": 0.5, "acetylene": 0.05}
    if vals:
        defaults.update(vals)
    return {k: np.full(shape, v, dtype=np.float64) for k, v in defaults.items()}


def _zero_residuals(keys: tuple[str, ...], val: float = 1.0e-14) -> dict[str, float]:
    return {k: val for k in keys}


# ---------------------------------------------------------------------------
# 1. Shared SpeciesConvergenceTracker Unit Tests
# ---------------------------------------------------------------------------


def test_tracker_steady_convergence_requires_two_consecutive_passes():
    shape = (2, 2)
    keys = active_species_keys("methane")
    tracker = SpeciesConvergenceTracker(
        mode="adaptive",
        rtol=1.0e-3,
        max_iterations=10,
        relaxation=1.0,
        active_species=keys,
        active_mask=np.ones(shape, dtype=bool),
        deposition_mask=np.ones(shape, dtype=bool),
        cell_volumes=np.full(shape, 1.0e-5),
    )
    lag = _make_species_dict(shape, {"ethylene": 0.10})
    r_c = np.full(shape, 0.05)

    # Iter 1: large jump -> does not pass
    solved1 = _make_species_dict(shape, {"ethylene": 0.20})
    d1 = tracker.observe(lagged_species=lag, solved_species=solved1, deposition_rate=r_c, linear_residuals=_zero_residuals(keys))
    assert not d1.should_stop
    assert d1.update_norm is not None and d1.update_norm > 1.0
    assert tracker.consecutive_ok == 0

    # Iter 2: small change -> 1st pass only, must NOT stop
    solved2 = _make_species_dict(shape, {"ethylene": 0.20005})
    d2 = tracker.observe(lagged_species=solved1, solved_species=solved2, deposition_rate=r_c, linear_residuals=_zero_residuals(keys))
    assert not d2.should_stop
    assert d2.update_norm is not None and d2.update_norm <= 1.0
    assert tracker.consecutive_ok == 1

    # Iter 3: small change again -> 2nd consecutive pass, converges
    solved3 = _make_species_dict(shape, {"ethylene": 0.20006})
    d3 = tracker.observe(lagged_species=solved2, solved_species=solved3, deposition_rate=r_c, linear_residuals=_zero_residuals(keys))
    assert d3.should_stop
    assert d3.stop_reason == "converged"
    assert d3.converged is True
    assert d3.iteration == 3


def test_tracker_single_pass_then_jump_resets_counter():
    shape = (2, 2)
    keys = active_species_keys("methane")
    tracker = SpeciesConvergenceTracker(
        mode="adaptive",
        rtol=1.0e-3,
        max_iterations=10,
        relaxation=1.0,
        active_species=keys,
        active_mask=np.ones(shape, dtype=bool),
        deposition_mask=np.zeros(shape, dtype=bool),
        cell_volumes=1.0e-5,
    )
    base = _make_species_dict(shape)
    zeros = np.zeros(shape)

    # Iter 1: passes (consecutive_ok = 1)
    d1 = tracker.observe(lagged_species=base, solved_species=base, deposition_rate=zeros, linear_residuals=_zero_residuals(keys))
    assert not d1.should_stop and tracker.consecutive_ok == 1

    # Iter 2: jumps -> resets consecutive_ok to 0
    jumped = _make_species_dict(shape, {"precursor": 1.2})
    d2 = tracker.observe(lagged_species=base, solved_species=jumped, deposition_rate=zeros, linear_residuals=_zero_residuals(keys))
    assert not d2.should_stop and tracker.consecutive_ok == 0

    # Iter 3: passes once (consecutive_ok = 1) -> still must not stop
    d3 = tracker.observe(lagged_species=jumped, solved_species=jumped, deposition_rate=zeros, linear_residuals=_zero_residuals(keys))
    assert not d3.should_stop and tracker.consecutive_ok == 1

    # Iter 4: passes twice -> converges
    d4 = tracker.observe(lagged_species=jumped, solved_species=jumped, deposition_rate=zeros, linear_residuals=_zero_residuals(keys))
    assert d4.should_stop and d4.stop_reason == "converged" and d4.converged is True


def test_tracker_linear_residual_gate_blocks_stalled_solver():
    shape = (2, 2)
    keys = active_species_keys("methane")
    tracker = SpeciesConvergenceTracker(
        mode="adaptive",
        rtol=1.0e-3,
        max_iterations=4,
        relaxation=1.0,
        active_species=keys,
        active_mask=np.ones(shape, dtype=bool),
        deposition_mask=np.zeros(shape, dtype=bool),
        cell_volumes=1.0e-5,
    )
    base = _make_species_dict(shape)
    zeros = np.zeros(shape)
    bad_res = {k: 1.0e-2 for k in keys}  # > min(1e-3, max(1e-6, 0.5*1e-3)) = 5e-4

    decision = None
    for _ in range(4):
        decision = tracker.observe(lagged_species=base, solved_species=base, deposition_rate=zeros, linear_residuals=bad_res)
    assert decision is not None
    assert decision.should_stop
    assert decision.stop_reason == "max_iterations"
    assert decision.converged is False


def test_tracker_active_mask_excludes_opaque_cells():
    shape = (2, 2)
    keys = active_species_keys("methane")
    active_mask = np.array([[True, False], [True, False]])
    tracker = SpeciesConvergenceTracker(
        mode="adaptive",
        rtol=1.0e-3,
        max_iterations=5,
        relaxation=1.0,
        active_species=keys,
        active_mask=active_mask,
        deposition_mask=np.zeros(shape, dtype=bool),
        cell_volumes=1.0e-5,
    )
    lag = _make_species_dict(shape)
    solved = _make_species_dict(shape)
    # Huge noise strictly inside opaque cells must be ignored
    solved["ethylene"][~active_mask] = 1.0e8
    zeros = np.zeros(shape)

    d1 = tracker.observe(lagged_species=lag, solved_species=solved, deposition_rate=zeros, linear_residuals=_zero_residuals(keys))
    d2 = tracker.observe(lagged_species=solved, solved_species=lag, deposition_rate=zeros, linear_residuals=_zero_residuals(keys))
    assert d1.update_norm == 0.0
    assert d2.should_stop and d2.stop_reason == "converged" and d2.converged is True


def test_tracker_trace_pah_and_acetylene_sensitivity():
    shape = (2, 2)
    keys = active_species_keys("methane")
    assert SPECIES_ATOLS["pah"] == pytest.approx(1.0e-8)
    assert SPECIES_ATOLS["acetylene"] == pytest.approx(1.0e-7)

    tracker = SpeciesConvergenceTracker(
        mode="adaptive",
        rtol=1.0e-3,
        max_iterations=5,
        relaxation=1.0,
        active_species=keys,
        active_mask=np.ones(shape, dtype=bool),
        deposition_mask=np.zeros(shape, dtype=bool),
        cell_volumes=1.0e-5,
    )
    lag = _make_species_dict(shape, {"pah": 0.0, "acetylene": 0.0})
    zeros = np.zeros(shape)

    # Trace PAH change 1e-7 >> atol 1e-8 -> detected
    solved_pah = _make_species_dict(shape, {"pah": 1.0e-7, "acetylene": 0.0})
    d1 = tracker.observe(lagged_species=lag, solved_species=solved_pah, deposition_rate=zeros, linear_residuals=_zero_residuals(keys))
    assert d1.worst_species == "pah"
    assert d1.update_norm is not None and d1.update_norm > 5.0

    # Numerical dust 1e-10 << atol 1e-8 -> below tolerance
    solved_dust = _make_species_dict(shape, {"pah": 1.0e-10, "acetylene": 0.0})
    d2 = tracker.observe(lagged_species=lag, solved_species=solved_dust, deposition_rate=zeros, linear_residuals=_zero_residuals(keys))
    assert d2.update_norm is not None and d2.update_norm < 0.05

    # Trace acetylene change 1e-6 >> atol 1e-7 -> detected
    solved_c5 = _make_species_dict(shape, {"pah": 0.0, "acetylene": 1.0e-6})
    d3 = tracker.observe(lagged_species=lag, solved_species=solved_c5, deposition_rate=zeros, linear_residuals=_zero_residuals(keys))
    assert d3.worst_species == "acetylene"
    assert d3.update_norm is not None and d3.update_norm > 5.0


def test_tracker_local_deposition_cancelling_integral_must_not_converge():
    shape = (1, 2)
    keys = active_species_keys("methane")
    tracker = SpeciesConvergenceTracker(
        mode="adaptive",
        rtol=1.0e-3,
        max_iterations=4,
        relaxation=1.0,
        active_species=keys,
        active_mask=np.ones(shape, dtype=bool),
        deposition_mask=np.ones(shape, dtype=bool),
        cell_volumes=np.full(shape, 1.0e-5),
    )
    base = _make_species_dict(shape)
    r_prev = np.array([[1.0, 1.0]])
    r_curr = np.array([[1.2, 0.8]])  # Exact same volume integral = 2.0e-5!

    tracker.observe(lagged_species=base, solved_species=base, deposition_rate=r_prev, linear_residuals=_zero_residuals(keys))
    d2 = tracker.observe(lagged_species=base, solved_species=base, deposition_rate=r_curr, linear_residuals=_zero_residuals(keys))
    assert d2.deposition_integral_change == pytest.approx(0.0, abs=1.0e-12)
    assert d2.deposition_change is not None and d2.deposition_change > 100.0
    assert d2.worst_metric == "depositionField"
    assert d2.update_norm is not None and d2.update_norm > 100.0
    assert not d2.should_stop


def test_tracker_damped_oscillation_converges_without_false_abort():
    shape = (2, 2)
    keys = active_species_keys("methane")
    tracker = SpeciesConvergenceTracker(
        mode="adaptive",
        rtol=1.0e-3,
        max_iterations=30,
        relaxation=1.0,
        active_species=keys,
        active_mask=np.ones(shape, dtype=bool),
        deposition_mask=np.zeros(shape, dtype=bool),
        cell_volumes=1.0e-5,
    )
    zeros = np.zeros(shape)
    c_star = 1.0
    amp = 0.05  # initial u ~ 50
    prev = _make_species_dict(shape, {"precursor": c_star})
    decision = None
    for k in range(1, 31):
        amp *= 0.6
        sign = 1.0 if k % 2 else -1.0
        nxt = _make_species_dict(shape, {"precursor": c_star + sign * amp})
        decision = tracker.observe(lagged_species=prev, solved_species=nxt, deposition_rate=zeros, linear_residuals=_zero_residuals(keys))
        prev = nxt
        if decision.should_stop:
            break
    assert decision is not None
    assert decision.stop_reason == "converged"
    assert decision.converged is True


def test_tracker_limit_cycle_oscillation_early_and_cap_detection():
    shape = (2, 2)
    keys = active_species_keys("methane")
    zeros = np.zeros(shape)
    a = _make_species_dict(shape, {"ethylene": 0.10})
    b = _make_species_dict(shape, {"ethylene": 0.12})

    # Early abort at k = 8 when cap is 20
    tracker_early = SpeciesConvergenceTracker(
        mode="adaptive",
        rtol=1.0e-3,
        max_iterations=20,
        relaxation=1.0,
        active_species=keys,
        active_mask=np.ones(shape, dtype=bool),
        deposition_mask=np.zeros(shape, dtype=bool),
        cell_volumes=1.0e-5,
    )
    prev = a
    decision = None
    for k in range(1, 21):
        nxt = b if k % 2 else a
        decision = tracker_early.observe(lagged_species=prev, solved_species=nxt, deposition_rate=zeros, linear_residuals=_zero_residuals(keys))
        prev = nxt
        if decision.should_stop:
            break
    assert decision is not None
    assert decision.stop_reason == "oscillating"
    assert decision.converged is False
    assert decision.iteration == 8

    # Cap tail detection when max_iterations = 6
    tracker_cap = SpeciesConvergenceTracker(
        mode="adaptive",
        rtol=1.0e-3,
        max_iterations=6,
        relaxation=1.0,
        active_species=keys,
        active_mask=np.ones(shape, dtype=bool),
        deposition_mask=np.zeros(shape, dtype=bool),
        cell_volumes=1.0e-5,
    )
    prev = a
    decision = None
    for k in range(1, 7):
        nxt = b if k % 2 else a
        decision = tracker_cap.observe(lagged_species=prev, solved_species=nxt, deposition_rate=zeros, linear_residuals=_zero_residuals(keys))
        prev = nxt
    assert decision is not None
    assert decision.should_stop
    assert decision.stop_reason == "oscillating"
    assert decision.converged is False


def test_tracker_divergence_blowup_and_sustained_growth():
    shape = (2, 2)
    keys = active_species_keys("methane")
    zeros = np.zeros(shape)

    # Immediate blow-up (> 1e12) at k = 2
    t_blow = SpeciesConvergenceTracker(
        mode="adaptive",
        rtol=1.0e-6,
        max_iterations=20,
        relaxation=1.0,
        active_species=keys,
        active_mask=np.ones(shape, dtype=bool),
        deposition_mask=np.zeros(shape, dtype=bool),
        cell_volumes=1.0e-5,
    )
    s0 = _make_species_dict(shape, {"precursor": 0.0})
    s1 = _make_species_dict(shape, {"precursor": 1.0e-3})
    s2 = _make_species_dict(shape, {"precursor": 1.0e20})
    # Note: scaled change of 1e20 / (1e-6 + 1e-6 * 1e20) ~ 1e6; to exceed 1e12 use depositionRate or tiny rtol?
    # Better: check deposition_rate blow-up with rtol=1e-3? Wait: |x| / (atol + rtol * |x|) <= 1/rtol!
    # Verify sustained monotonic growth directly using increasing relative jumps:
    t_grow = SpeciesConvergenceTracker(
        mode="adaptive",
        rtol=1.0e-3,
        max_iterations=20,
        relaxation=1.0,
        active_species=keys,
        active_mask=np.ones(shape, dtype=bool),
        deposition_mask=np.zeros(shape, dtype=bool),
        cell_volumes=1.0e-5,
    )
    # Construct increasing scaled updates u_k = [2, 3, 5, 9, 18, 40]
    deltas = [0.002, 0.0031, 0.0052, 0.0095, 0.019, 0.045]
    decision = None
    for delta in deltas:
        lag = _make_species_dict(shape, {"precursor": 1.0})
        solved = _make_species_dict(shape, {"precursor": 1.0 + delta})
        decision = t_grow.observe(lagged_species=lag, solved_species=solved, deposition_rate=zeros, linear_residuals=_zero_residuals(keys))
        if decision.should_stop:
            break
    assert decision is not None
    assert decision.should_stop
    assert decision.stop_reason == "diverging"
    assert decision.converged is False
    assert decision.iteration == 6

    # Verify blow-up branch when r_int / tiny rtol or huge jump exceeds 1e12
    # With normal rtol >= 1e-6, |new - old|/(atol + rtol*max) <= 2/rtol, EXCEPT when new and old have opposite signs or huge scale with small rtol
    t_huge = SpeciesConvergenceTracker(
        mode="adaptive",
        rtol=1.0e-15,
        max_iterations=10,
        relaxation=1.0,
        active_species=keys,
        active_mask=np.ones(shape, dtype=bool),
        deposition_mask=np.zeros(shape, dtype=bool),
        cell_volumes=1.0e-5,
    )
    t_huge.observe(lagged_species=s0, solved_species=s1, deposition_rate=zeros, linear_residuals=_zero_residuals(keys))
    d_blow = t_huge.observe(lagged_species=s1, solved_species=s2, deposition_rate=zeros, linear_residuals=_zero_residuals(keys))
    assert d_blow.should_stop
    assert d_blow.stop_reason == "diverging"
    assert d_blow.converged is False
    assert d_blow.iteration == 2


def test_tracker_non_finite_injection_and_strict_json():
    shape = (2, 2)
    keys = active_species_keys("methane")
    base = _make_species_dict(shape)
    zeros = np.zeros(shape)

    # NaN in species
    t1 = SpeciesConvergenceTracker(
        mode="adaptive", rtol=1.0e-3, max_iterations=10, relaxation=1.0,
        active_species=keys, active_mask=np.ones(shape, dtype=bool),
        deposition_mask=np.ones(shape, dtype=bool), cell_volumes=1.0e-5,
    )
    bad_sp = _make_species_dict(shape)
    bad_sp["ethylene"][0, 0] = np.nan
    d1 = t1.observe(lagged_species=base, solved_species=bad_sp, deposition_rate=zeros, linear_residuals=_zero_residuals(keys))
    assert d1.should_stop and d1.stop_reason == "non_finite" and d1.converged is False
    assert d1.worst_species == "ethylene"
    json.dumps(t1.to_step_dict(), allow_nan=False)

    # +Inf in deposition rate
    t2 = SpeciesConvergenceTracker(
        mode="adaptive", rtol=1.0e-3, max_iterations=10, relaxation=1.0,
        active_species=keys, active_mask=np.ones(shape, dtype=bool),
        deposition_mask=np.ones(shape, dtype=bool), cell_volumes=1.0e-5,
    )
    bad_rc = np.array([[np.inf, 0.0], [0.0, 0.0]])
    d2 = t2.observe(lagged_species=base, solved_species=base, deposition_rate=bad_rc, linear_residuals=_zero_residuals(keys))
    assert d2.should_stop and d2.stop_reason == "non_finite" and d2.converged is False
    assert d2.worst_metric == "depositionField"
    json.dumps(t2.to_step_dict(), allow_nan=False)

    # NaN in linear residual
    t3 = SpeciesConvergenceTracker(
        mode="fixed", rtol=1.0e-3, max_iterations=5, relaxation=1.0,
        active_species=keys, active_mask=np.ones(shape, dtype=bool),
        deposition_mask=np.ones(shape, dtype=bool), cell_volumes=1.0e-5,
    )
    d3 = t3.observe(lagged_species=base, solved_species=base, deposition_rate=zeros, linear_residuals={"precursor": float("nan")})
    assert d3.should_stop and d3.stop_reason == "non_finite" and d3.converged is False
    json.dumps(t3.to_step_dict(), allow_nan=False)


def test_tracker_under_relaxation_checks_unrelaxed_deposition_fixed_point():
    shape = (2, 2)
    keys = active_species_keys("methane")
    tracker = SpeciesConvergenceTracker(
        mode="adaptive",
        rtol=1.0e-3,
        max_iterations=4,
        relaxation=0.2,
        active_species=keys,
        active_mask=np.ones(shape, dtype=bool),
        deposition_mask=np.ones(shape, dtype=bool),
        cell_volumes=1.0e-5,
    )
    base = _make_species_dict(shape)
    r_c = np.full(shape, 1.0)

    # Missing unrelaxed_deposition_rate when relaxation < 1.0 must fail explicitly
    with pytest.raises(ValueError, match="unrelaxed_deposition_rate"):
        tracker.observe(lagged_species=base, solved_species=base, deposition_rate=r_c, linear_residuals=_zero_residuals(keys))

    # Even if solved == lagged and r_c == r_c_prev, mismatched unrelaxed r_c_hat blocks convergence
    r_c_hat = np.full(shape, 1.2)
    tracker2 = SpeciesConvergenceTracker(
        mode="adaptive",
        rtol=1.0e-3,
        max_iterations=3,
        relaxation=0.2,
        active_species=keys,
        active_mask=np.ones(shape, dtype=bool),
        deposition_mask=np.ones(shape, dtype=bool),
        cell_volumes=1.0e-5,
    )
    decision = None
    for _ in range(3):
        decision = tracker2.observe(
            lagged_species=base,
            solved_species=base,
            deposition_rate=r_c,
            linear_residuals=_zero_residuals(keys),
            unrelaxed_deposition_rate=r_c_hat,
        )
    assert decision is not None
    assert decision.stop_reason == "max_iterations"
    assert decision.converged is False
    assert decision.deposition_change is not None and decision.deposition_change > 100.0


def test_tracker_cancelled_and_fixed_mode_never_early_stops():
    shape = (2, 2)
    keys = active_species_keys("methane")
    base = _make_species_dict(shape)
    zeros = np.zeros(shape)

    t_cancel = SpeciesConvergenceTracker(
        mode="adaptive", rtol=1.0e-3, max_iterations=10, relaxation=1.0,
        active_species=keys, active_mask=np.ones(shape, dtype=bool),
        deposition_mask=np.zeros(shape, dtype=bool), cell_volumes=1.0e-5,
    )
    t_cancel.observe(lagged_species=base, solved_species=base, deposition_rate=zeros, linear_residuals=_zero_residuals(keys))
    dc = t_cancel.mark_cancelled()
    assert dc.should_stop and dc.stop_reason == "cancelled" and dc.converged is False
    step_dict = t_cancel.to_step_dict(step_index=0, time_hours=0.0)
    assert step_dict["stopReason"] == "cancelled" and step_dict["converged"] is False

    t_fixed = SpeciesConvergenceTracker(
        mode="fixed", rtol=1.0e-3, max_iterations=5, relaxation=1.0,
        active_species=keys, active_mask=np.ones(shape, dtype=bool),
        deposition_mask=np.zeros(shape, dtype=bool), cell_volumes=1.0e-5,
    )
    for it in range(1, 6):
        df = t_fixed.observe(lagged_species=base, solved_species=base, deposition_rate=zeros, linear_residuals=_zero_residuals(keys))
        if it < 5:
            assert not df.should_stop
        else:
            assert df.should_stop and df.stop_reason == "fixed_completed" and df.converged is None


def test_tracker_exact_2d_3d_metric_parity():
    rng = np.random.default_rng(42)
    keys = active_species_keys("methane")
    n_cells = 12
    active_flat = np.array([True, True, True, False, True, True, False, True, True, True, True, False])
    dep_flat = np.array([False, True, True, False, False, True, False, False, True, True, False, False])
    cell_vol = 2.5e-6

    t2d = SpeciesConvergenceTracker(
        mode="adaptive", rtol=1.0e-3, max_iterations=10, relaxation=0.7,
        active_species=keys,
        active_mask=active_flat.reshape(3, 4),
        deposition_mask=dep_flat.reshape(3, 4),
        cell_volumes=np.full((3, 4), cell_vol),
    )
    t3d = SpeciesConvergenceTracker(
        mode="adaptive", rtol=1.0e-3, max_iterations=10, relaxation=0.7,
        active_species=keys,
        active_mask=active_flat.reshape(2, 2, 3),
        deposition_mask=dep_flat.reshape(2, 2, 3),
        cell_volumes=cell_vol,
    )
    assert t2d.deposition_integral_atol == pytest.approx(t3d.deposition_integral_atol, rel=0.0, abs=1e-24)

    for _ in range(4):
        lag_flat = {k: rng.uniform(0.0, 2.0, size=n_cells) for k in keys}
        sol_flat = {k: lag_flat[k] + rng.normal(0.0, 1.0e-3, size=n_cells) for k in keys}
        rc_flat = rng.uniform(0.0, 0.5, size=n_cells)
        rc_hat_flat = rc_flat + rng.normal(0.0, 1.0e-4, size=n_cells)
        res = {k: 1.0e-12 for k in keys}

        d2 = t2d.observe(
            lagged_species={k: v.reshape(3, 4) for k, v in lag_flat.items()},
            solved_species={k: v.reshape(3, 4) for k, v in sol_flat.items()},
            deposition_rate=rc_flat.reshape(3, 4),
            linear_residuals=res,
            unrelaxed_deposition_rate=rc_hat_flat.reshape(3, 4),
        )
        d3 = t3d.observe(
            lagged_species={k: v.reshape(2, 2, 3) for k, v in lag_flat.items()},
            solved_species={k: v.reshape(2, 2, 3) for k, v in sol_flat.items()},
            deposition_rate=rc_flat.reshape(2, 2, 3),
            linear_residuals=res,
            unrelaxed_deposition_rate=rc_hat_flat.reshape(2, 2, 3),
        )
        assert d2 == d3


# ---------------------------------------------------------------------------
# 2. Validation, Refusal, Cache Isolation, Scorecard & Conservation Tests
# ---------------------------------------------------------------------------


def test_config_validation_legacy_import_and_api_refusals():
    # Legacy dict without new M1 fields populates fixed defaults
    legacy = Config(**{"diameter": 600.0, "height": 900.0, "layout": "single", "hours": 10.0})
    assert legacy.speciesConvergenceMode == "fixed"
    assert legacy.speciesRtol == pytest.approx(1.0e-3)
    assert legacy.speciesMaxIterations == 40
    assert legacy.speciesRelaxation == pytest.approx(1.0)

    # Unsupported-mode explicit refusals (never silent fallback)
    with pytest.raises(ValueError, match="Python FVM"):
        Config(speciesConvergenceMode="adaptive", solverEngine="openfoam-cantera")
    with pytest.raises(ValueError, match="Cantera"):
        Config(speciesConvergenceMode="adaptive", mechanismYaml="phases: []")
    with pytest.raises(ValueError, match="欠松弛"):
        Config(speciesConvergenceMode="fixed", speciesRelaxation=0.8)
    with pytest.raises(ValueError, match="欠松弛"):
        BenchmarkRunRequest(speciesConvergenceMode="fixed", speciesRelaxation=0.8)

    # Bounds checks
    for bad in [
        dict(speciesConvergenceMode="adaptive", speciesRtol=1.0e-7),
        dict(speciesConvergenceMode="adaptive", speciesRtol=0.5),
        dict(speciesConvergenceMode="adaptive", speciesRtol=float("nan")),
        dict(speciesConvergenceMode="adaptive", speciesMaxIterations=1),
        dict(speciesConvergenceMode="adaptive", speciesMaxIterations=129),
        dict(speciesConvergenceMode="adaptive", speciesRelaxation=0.1),
        dict(speciesConvergenceMode="adaptive", speciesRelaxation=1.1),
    ]:
        with pytest.raises(ValueError):
            Config(**bad)

    # FastAPI HTTP 422 checks
    from fastapi.testclient import TestClient
    from backend.app import app

    client = TestClient(app)
    assert client.post(
        "/api/simulate",
        json={"config": {"speciesConvergenceMode": "adaptive", "solverEngine": "openfoam-cantera"}},
    ).status_code == 422
    assert client.post(
        "/api/simulate",
        json={"config": {"speciesConvergenceMode": "fixed", "speciesRelaxation": 0.7}},
    ).status_code == 422
    assert client.post(
        "/api/validation/run",
        json={"speciesConvergenceMode": "fixed", "speciesRelaxation": 0.7},
    ).status_code == 422


def test_cache_key_isolation_and_provenance():
    base = Config(layout="single", solverMode="axisymmetric", gridResolution="fast", macroSteps=2, hours=2.0)
    k_fixed = make_cache_key(base, None)
    k_adapt = make_cache_key(base.model_copy(update={"speciesConvergenceMode": "adaptive"}), None)
    k_rtol = make_cache_key(base.model_copy(update={"speciesConvergenceMode": "adaptive", "speciesRtol": 1.0e-4}), None)
    k_max = make_cache_key(base.model_copy(update={"speciesConvergenceMode": "adaptive", "speciesMaxIterations": 20}), None)
    k_rel = make_cache_key(base.model_copy(update={"speciesConvergenceMode": "adaptive", "speciesRelaxation": 0.7}), None)
    assert len({k_fixed, k_adapt, k_rtol, k_max, k_rel}) == 5

    runtime = SimulationRuntime()
    try:
        res_fixed, hit1 = runtime.run_cached_simulation(base, None)
        res_adapt, hit2 = runtime.run_cached_simulation(
            base.model_copy(update={"speciesConvergenceMode": "adaptive"}), None,
        )
        res_adapt2, hit3 = runtime.run_cached_simulation(
            base.model_copy(update={"speciesConvergenceMode": "adaptive"}), None,
        )
        assert not hit1 and not hit2 and hit3
        assert res_fixed["provenance"]["speciesConvergenceMode"] == "fixed"
        assert res_adapt["provenance"]["speciesConvergenceMode"] == "adaptive"
        assert res_fixed["provenance"]["solverVersion"] == "2.2.0"
        assert res_adapt["provenance"]["solverVersion"] == "2.2.0"
        assert res_fixed["diagnostics"]["numericalAudit"]["speciesConvergence"]["mode"] == "fixed"
        assert res_adapt["diagnostics"]["numericalAudit"]["speciesConvergence"]["mode"] == "adaptive"
        assert res_adapt2["diagnostics"]["cacheHit"] is True
    finally:
        runtime.shutdown()


def test_conservation_and_single_byproduct_solve_with_and_without_relaxation(monkeypatch):
    base_cfg = Config(
        layout="single",
        solverMode="axisymmetric",
        gridResolution="fast",
        macroSteps=2,
        hours=10.0,
        hydrogenSiteSaturation="local",
    )
    objects = generate_arrangement(base_cfg)
    grid = build_axisymmetric_grid(base_cfg, objects)
    eps0 = 1.0 - base_cfg.initialDensity / base_cfg.fiberDensity
    eps = np.where(grid.region == POROUS, eps0, 1.0)
    T_k = np.full((grid.ny, grid.nr), base_cfg.temperature + 273.15, dtype=np.float64)
    p_pa = base_cfg.pressure * 1000.0
    gas_props = mixture_gas_properties(T_k, p_pa, base_cfg.gas, base_cfg.carrier, base_cfg.fraction)
    micro = felt_microstructure(eps, eps0, T_k, gas_props, base_cfg.gas, base_cfg.fiberRadiusUm * 1e-6)
    em_res = solve_em_2d(base_cfg, grid, micro.sigma)
    flow_res = solve_flow_2d(base_cfg, grid, gas_props, micro.kappa, T_k, max_iters=4)
    therm_res = solve_thermal_2d(base_cfg, grid, gas_props, micro.k_eff, flow_res.ur, flow_res.uy, q_em=em_res.q_em, initial_T_k=T_k)
    T_k = therm_res.temperature_k
    gas_props = mixture_gas_properties(T_k, p_pa, base_cfg.gas, base_cfg.carrier, base_cfg.fraction)
    micro = felt_microstructure(eps, eps0, T_k, gas_props, base_cfg.gas, base_cfg.fiberRadiusUm * 1e-6)

    call_count = 0
    orig_byproduct = solver_species._byproduct_carbon

    def spy_byproduct(*args, **kwargs):
        nonlocal call_count
        call_count += 1
        return orig_byproduct(*args, **kwargs)

    monkeypatch.setattr(solver_species, "_byproduct_carbon", spy_byproduct)

    results = {}
    for label, overrides in [
        ("fixed", dict(speciesConvergenceMode="fixed", speciesRelaxation=1.0)),
        ("adapt_1.0", dict(speciesConvergenceMode="adaptive", speciesRtol=1.0e-3, speciesMaxIterations=40, speciesRelaxation=1.0)),
        ("adapt_0.6", dict(speciesConvergenceMode="adaptive", speciesRtol=1.0e-3, speciesMaxIterations=60, speciesRelaxation=0.6)),
    ]:
        call_count = 0
        cfg = base_cfg.model_copy(update=overrides)
        res = solve_species_2d(cfg, grid, gas_props, micro, T_k, flow_res.ur_face, flow_res.uy_face, em_res.j_mag, picard_iters=3)
        # Passive byproduct must be solved exactly ONCE post-loop
        assert call_count == 1
        # Exact discrete gas-solid carbon conservation regardless of omega
        assert res.instantaneous_carbon_imbalance_pct is not None
        assert res.instantaneous_carbon_imbalance_pct < 1.0e-5
        assert res.byproduct_c_flux == pytest.approx(res.byproduct_c_rate, rel=1.0e-5)
        results[label] = res

    assert results["fixed"].convergence["stopReason"] == "fixed_completed"
    assert results["fixed"].convergence["converged"] is None
    assert results["adapt_1.0"].convergence["stopReason"] == "converged"
    assert results["adapt_1.0"].convergence["converged"] is True
    assert results["adapt_0.6"].convergence["stopReason"] == "converged"
    assert results["adapt_0.6"].convergence["converged"] is True
    # Relaxed and unrelaxed adaptive solves must converge to the same physical rate
    assert results["adapt_0.6"].total_c_rate == pytest.approx(results["adapt_1.0"].total_c_rate, rel=2.0e-3)


def test_instantaneous_vs_cumulative_carbon_balance_separation():
    cfg = Config(
        layout="single",
        solverMode="axisymmetric",
        gridResolution="fast",
        macroSteps=2,
        hours=20.0,
        speciesConvergenceMode="adaptive",
        speciesRtol=1.0e-3,
        speciesMaxIterations=40,
    )
    sim = run_simulation(cfg)
    json.dumps(sim, allow_nan=False)
    diag = sim["diagnostics"]
    audit = diag["numericalAudit"]
    assert diag["converged"] is True
    assert audit["speciesConvergence"]["speciesConverged"] is True
    assert audit["maxInstantaneousCarbonImbalancePct"] is not None
    assert audit["maxInstantaneousCarbonImbalancePct"] < 1.0e-4
    assert audit["carbonImbalancePct"] is not None
    assert len(diag["carbonBalance"]) == len(diag["speciesConvergence"])
    for cb_row, sc_row in zip(diag["carbonBalance"], diag["speciesConvergence"]):
        assert cb_row["instantaneousImbalancePct"] == sc_row["instantaneousCarbonImbalancePct"]
        assert cb_row["instantaneousImbalancePct"] is not None


def test_cvi7_scorecard_always_none_for_adaptive(monkeypatch):
    # Real adaptive single-case run
    run = run_quantitative_benchmarks(BenchmarkRunRequest(
        caseIds=["benzinger1999-felt-i"],
        gridResolution="fast",
        macroSteps=2,
        includeFlowSensitivity=False,
        speciesConvergenceMode="adaptive",
        speciesRtol=1.0e-3,
        speciesMaxIterations=40,
    ))
    json.dumps(run, allow_nan=False)
    assert run["scorecard"] is None
    assert run["speciesConvergenceMode"] == "adaptive"
    case = run["quantitativeCases"][0]
    assert case["prediction"]["audit"]["speciesConvergence"]["mode"] == "adaptive"
    assert case["prediction"]["audit"]["speciesConvergence"]["speciesConverged"] is True
    assert len(case["prediction"]["speciesConvergenceSteps"]) == 3

    # Even on a complete 7-case standard/4-step nominal suite, adaptive MUST refuse CVI-7/1 scorecard
    fake_rows = [
        {
            **meta,
            "prediction": {
                "solverModeUsed": "axisymmetric",
                "audit": {"carbonImbalancePct": 0.1},
                "finalPorosityPct": 20.0,
                "finalDensityGcm3": 1.6,
                "massGainG": 10.0,
                "sampleVolumeCm3": 10.0,
                "transientDensityCurve": [],
                "radialDensityProfile": [],
            },
            "targetDerived": {"finalDensityGcm3": 1.6, "massGainG": 10.0},
            "error": {
                "porosityPointPct": 0.0,
                "densityGainRelativePct": 1.0,
                "objectiveDensityGainRelativePct": 1.0,
                "transientMeanAbsDensityGainRelativePct": None,
                "transientSignedMeanDensityGainRelativePct": 1.0,
                "radialMeanAbsDensityErrorGcm3": 0.02 if meta["target"].get("radialDensityGcm3") else None,
                "radialRmsDensityErrorGcm3": 0.02 if meta["target"].get("radialDensityGcm3") else None,
                "radialReferenceSimulationRmsDensityErrorGcm3": None,
            },
        }
        for meta in QUANTITATIVE_BENCHMARKS
    ]
    monkeypatch.setattr("backend.cvi_sim.benchmarks._evaluate_rows", lambda req, ks, fm=1.0: (fake_rows, 1.0))
    full_adapt = run_quantitative_benchmarks(BenchmarkRunRequest(
        gridResolution="standard",
        macroSteps=4,
        includeFlowSensitivity=False,
        speciesConvergenceMode="adaptive",
    ))
    assert full_adapt["scorecard"] is None
    assert full_adapt["developmentMetrics"] is not None
    assert "不计入固定 CVI-7/1" in full_adapt["interpretation"]


# ---------------------------------------------------------------------------
# 3. Real FVM Failures, Cancellation, Studies & Edge Cases
# ---------------------------------------------------------------------------


def test_real_fvm_forced_max_iter_failure_propagates_to_converged_and_studies():
    cfg = Config(
        layout="single",
        solverMode="axisymmetric",
        gridResolution="fast",
        macroSteps=2,
        hours=5.0,
        speciesConvergenceMode="adaptive",
        speciesRtol=1.0e-5,
        speciesMaxIterations=2,
    )
    sim = run_simulation(cfg)
    json.dumps(sim, allow_nan=False)
    diag = sim["diagnostics"]
    sc = diag["numericalAudit"]["speciesConvergence"]
    assert sc["speciesConverged"] is False
    assert sc["failedSteps"] >= 1
    assert sc["firstFailureTimeHours"] == 0.0
    assert sc["firstFailureReason"] == "max_iterations"
    assert diag["converged"] is False

    # Studies must refuse Richardson GCI on species convergence failure
    runtime = SimulationRuntime()
    cancel = threading.Event()
    try:
        mesh_res = run_mesh_study(SimulationRequest(config=cfg), runtime, cancel)
        assert all(m["status"] == "species-convergence-failed" for m in mesh_res["metrics"].values())

        time_res = run_time_study(SimulationRequest(config=cfg), runtime, cancel)
        assert all(m["status"] == "species-convergence-failed" for m in time_res["metrics"].values())
    finally:
        runtime.shutdown()


def test_real_fvm_non_finite_injection_recovers_and_serializes_strict_json(monkeypatch):
    orig_rate = solver_species._norinaga_c2h2_aromatic_rate
    calls = 0

    def flaky_rate(T_K, pressure_kpa, c_c2h2):
        nonlocal calls
        calls += 1
        out = orig_rate(T_K, pressure_kpa, c_c2h2)
        # Inject NaN on iteration 2 of step 0 strictly inside solve_species_2d
        if calls == 2:
            bad = np.array(out, dtype=np.float64, copy=True)
            bad[0, 0] = np.nan
            return bad
        return out

    monkeypatch.setattr(solver_species, "_norinaga_c2h2_aromatic_rate", flaky_rate)
    cfg = Config(
        layout="single",
        solverMode="axisymmetric",
        gridResolution="fast",
        macroSteps=2,
        hours=2.0,
        speciesConvergenceMode="adaptive",
        speciesMaxIterations=10,
    )
    sim = run_simulation(cfg)
    json.dumps(sim, allow_nan=False)
    diag = sim["diagnostics"]
    sc = diag["numericalAudit"]["speciesConvergence"]
    assert diag["speciesConvergence"][0]["stopReason"] == "non_finite"
    assert diag["speciesConvergence"][0]["converged"] is False
    assert sc["speciesConverged"] is False
    assert sc["firstFailureReason"] == "non_finite"
    assert diag["converged"] is False


def test_real_fvm_cancellation_mid_picard_not_cached(monkeypatch):
    cancel = threading.Event()
    orig_surface = solver_species._surface_terms
    calls = 0

    def cancel_on_second_iter(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            cancel.set()
        return orig_surface(*args, **kwargs)

    monkeypatch.setattr(solver_species, "_surface_terms", cancel_on_second_iter)
    cfg = Config(
        layout="single",
        solverMode="axisymmetric",
        gridResolution="fast",
        macroSteps=2,
        hours=2.0,
        speciesConvergenceMode="adaptive",
    )
    runtime = SimulationRuntime()
    try:
        with pytest.raises(SimulationCancelledError):
            runtime.run_cached_simulation(cfg, None, cancel_event=cancel)
        assert runtime.cache.stats()["size"] == 0
    finally:
        runtime.shutdown()


def test_real_fvm_inert_zero_feed_and_zero_time():
    # Pure argon
    sim_ar = run_simulation(Config(
        layout="single", solverMode="axisymmetric", gridResolution="fast", macroSteps=2,
        hours=5.0, gas="argon", speciesConvergenceMode="adaptive",
    ))
    json.dumps(sim_ar, allow_nan=False)
    sc_ar = sim_ar["diagnostics"]["numericalAudit"]["speciesConvergence"]
    assert sc_ar["noReactionSteps"] == 3
    assert sc_ar["evaluatedSteps"] == 0
    assert sc_ar["speciesConverged"] is None
    assert sc_ar["maxIterations"] == 0
    assert sim_ar["diagnostics"]["numericalAudit"]["maxInstantaneousCarbonImbalancePct"] is None
    assert all(s["stopReason"] == "no_reaction" and s["converged"] is None for s in sim_ar["diagnostics"]["speciesConvergence"])

    # Zero feed fraction (methane, fraction=0)
    sim_zero_f = run_simulation(Config(
        layout="single", solverMode="axisymmetric", gridResolution="fast", macroSteps=2,
        hours=5.0, gas="methane", fraction=0.0, speciesConvergenceMode="adaptive",
    ))
    json.dumps(sim_zero_f, allow_nan=False)
    assert sim_zero_f["diagnostics"]["numericalAudit"]["speciesConvergence"]["noReactionSteps"] == 3

    # Zero time (hours=0.0, reactive methane)
    sim_t0 = run_simulation(Config(
        layout="single", solverMode="axisymmetric", gridResolution="fast", macroSteps=2,
        hours=0.0, gas="methane", fraction=50.0, speciesConvergenceMode="adaptive",
    ))
    json.dumps(sim_t0, allow_nan=False)
    steps_t0 = sim_t0["diagnostics"]["speciesConvergence"]
    assert len(steps_t0) == 1
    assert steps_t0[0]["timeHours"] == 0.0
    assert steps_t0[0]["stopReason"] == "converged"
    assert steps_t0[0]["converged"] is True
    assert sim_t0["diagnostics"]["numericalAudit"]["carbonImbalancePct"] is None
    assert sim_t0["diagnostics"]["numericalAudit"]["maxInstantaneousCarbonImbalancePct"] is not None
    assert sim_t0["diagnostics"]["numericalAudit"]["maxInstantaneousCarbonImbalancePct"] < 1.0e-4


def test_real_fvm_added_h2_propane_and_custom_mechanism_defensive_refusal():
    # Added H2 with local saturation
    sim_h2 = run_simulation(Config(
        layout="single", solverMode="axisymmetric", gridResolution="fast", macroSteps=2, hours=5.0,
        gas="methane", carrier="hydrogen", fraction=70.0,
        hydrogenSiteSaturation="local",
        speciesConvergenceMode="adaptive", speciesRtol=1.0e-3, speciesMaxIterations=40,
    ))
    json.dumps(sim_h2, allow_nan=False)
    assert sim_h2["diagnostics"]["converged"] is True
    assert sim_h2["diagnostics"]["numericalAudit"]["speciesConvergence"]["speciesConverged"] is True

    # Built-in propane (4-species, excluding acetylene)
    sim_prop = run_simulation(Config(
        layout="single", solverMode="axisymmetric", gridResolution="fast", macroSteps=2, hours=5.0,
        gas="propane", carrier="nitrogen", fraction=30.0,
        speciesConvergenceMode="adaptive", speciesRtol=1.0e-3, speciesMaxIterations=40,
    ))
    json.dumps(sim_prop, allow_nan=False)
    sc_prop = sim_prop["diagnostics"]["numericalAudit"]["speciesConvergence"]
    assert sc_prop["speciesConverged"] is True
    assert sc_prop["worstSpecies"] != "acetylene"
    assert sim_prop["diagnostics"]["numericalAudit"]["byproductFormedG"] == 0.0
    assert sim_prop["diagnostics"]["numericalAudit"]["maxInstantaneousCarbonImbalancePct"] < 1.0e-4

    # Defensive refusal in solve_species_2d / 3d when adaptive + mechanism
    cfg = Config(layout="single", solverMode="axisymmetric", gridResolution="fast", speciesConvergenceMode="adaptive")
    grid = build_axisymmetric_grid(cfg, generate_arrangement(cfg))
    zeros = np.zeros((grid.ny, grid.nr))
    T_k = np.full((grid.ny, grid.nr), 1300.0)
    gas_props = mixture_gas_properties(T_k, cfg.pressure * 1000.0, cfg.gas, cfg.carrier, cfg.fraction)
    micro = felt_microstructure(np.full((grid.ny, grid.nr), 0.8), 0.8, T_k, gas_props, cfg.gas, 4.5e-6)
    with pytest.raises(ValueError, match="Cantera"):
        solve_species_2d(cfg, grid, gas_props, micro, T_k, zeros[:, :-1], zeros[:-1, :], zeros, mechanism=object())  # type: ignore[arg-type]


def test_real_fvm_custom_mechanism_fixed_mode_observation():
    if not HAS_CANTERA:
        pytest.skip("Cantera not installed")
    yaml_mech = """
units: {length: cm, quantity: mol, activation-energy: cal/mol}
phases:
  - name: cvi-gas
    thermo: ideal-gas
    kinetics: gas
    species: [CH4, C2H4, C2H2, C6H6, H2, N2]
    reactions: all
species:
  - name: CH4
    composition: {C: 1, H: 4}
    thermo: {model: constant-cp, T0: 1000 K, h0: -74.8 kJ/mol, s0: 186 J/mol/K, cp0: 55 J/mol/K}
  - name: C2H4
    composition: {C: 2, H: 4}
    thermo: {model: constant-cp, T0: 1000 K, h0: 52.4 kJ/mol, s0: 219 J/mol/K, cp0: 75 J/mol/K}
  - name: C2H2
    composition: {C: 2, H: 2}
    thermo: {model: constant-cp, T0: 1000 K, h0: 227.4 kJ/mol, s0: 201 J/mol/K, cp0: 60 J/mol/K}
  - name: C6H6
    composition: {C: 6, H: 6}
    thermo: {model: constant-cp, T0: 1000 K, h0: 82.9 kJ/mol, s0: 269 J/mol/K, cp0: 150 J/mol/K}
  - name: H2
    composition: {H: 2}
    thermo: {model: constant-cp, T0: 1000 K, h0: 0 kJ/mol, s0: 131 J/mol/K, cp0: 30 J/mol/K}
  - name: N2
    composition: {N: 2}
    thermo: {model: constant-cp, T0: 1000 K, h0: 0 kJ/mol, s0: 192 J/mol/K, cp0: 32 J/mol/K}
reactions:
  - equation: 2 CH4 => C2H4 + 2 H2
    rate-constant: {A: 1.0e8, b: 0.0, Ea: 50000.0}
"""
    sim = run_simulation(Config(
        layout="single", solverMode="axisymmetric", gridResolution="fast", macroSteps=2, hours=2.0,
        mechanismYaml=yaml_mech, speciesConvergenceMode="fixed",
    ))
    json.dumps(sim, allow_nan=False)
    sc = sim["diagnostics"]["numericalAudit"]["speciesConvergence"]
    assert sc["mode"] == "fixed"
    assert sc["minIterations"] == 8
    assert sc["stopReasons"] == ["fixed_completed"]
    assert sc["maxUpdateNorm"] is not None


def test_real_fvm_staged_gas_switch_and_two_scale_no_inheritance():
    # Multi-stage schedule with gas switch to inert (gasFraction=0) and back with H2 carrier
    cfg_staged = Config(
        layout="single",
        solverMode="axisymmetric",
        gridResolution="fast",
        macroSteps=4,
        speciesConvergenceMode="adaptive",
        speciesRtol=1.0e-3,
        speciesMaxIterations=40,
        schedule=[
            dict(hours=2.0, temperature=1070.0, pressure=20.0, flow=4.0, gasFraction=50.0, carrier="nitrogen"),
            dict(hours=2.0, temperature=1070.0, pressure=20.0, flow=4.0, gasFraction=0.0, carrier="nitrogen"),
            dict(hours=2.0, temperature=1070.0, pressure=20.0, flow=4.0, gasFraction=60.0, carrier="hydrogen"),
        ],
    )
    sim_staged = run_simulation(cfg_staged)
    json.dumps(sim_staged, allow_nan=False)
    steps = sim_staged["diagnostics"]["speciesConvergence"]
    reasons = [s["stopReason"] for s in steps]
    assert "no_reaction" in reasons
    assert "converged" in reasons
    sc = sim_staged["diagnostics"]["numericalAudit"]["speciesConvergence"]
    assert sc["noReactionSteps"] >= 1
    assert sc["evaluatedSteps"] >= 2
    assert sc["speciesConverged"] is True

    # Two-scale mode: step 0 evaluated, subsequent steps marked "skipped" with converged=None
    cfg_ts = Config(
        layout="single",
        solverMode="axisymmetric",
        gridResolution="fast",
        macroSteps=3,
        hours=6.0,
        couplingMode="two-scale",
        speciesConvergenceMode="adaptive",
        speciesRtol=1.0e-3,
        speciesMaxIterations=40,
    )
    sim_ts = run_simulation(cfg_ts)
    json.dumps(sim_ts, allow_nan=False)
    ts_steps = sim_ts["diagnostics"]["speciesConvergence"]
    assert len(ts_steps) == 4
    assert ts_steps[0]["stopReason"] == "converged" and ts_steps[0]["converged"] is True
    for s in ts_steps[1:]:
        assert s["stopReason"] == "skipped"
        assert s["converged"] is None
        assert s["iterations"] == 0
        assert s["instantaneousCarbonImbalancePct"] is None
    ts_summary = sim_ts["diagnostics"]["numericalAudit"]["speciesConvergence"]
    assert ts_summary["evaluatedSteps"] == 1
    assert ts_summary["skippedSteps"] == 3
    assert ts_summary["speciesConverged"] is True


def test_real_fvm_3d_rack_and_tube_adaptive_and_layout_audit():
    for layout in ("rack", "tube"):
        cfg = Config(
            layout=layout,
            gridResolution="fast",
            macroSteps=2,
            hours=10.0,
            hydrogenSiteSaturation="local",
            speciesConvergenceMode="adaptive",
            speciesRtol=1.0e-3,
            speciesMaxIterations=40,
        )
        row = audit_layout(cfg)
        json.dumps(row, allow_nan=False)
        assert row["solver"] == "3d"
        assert row["speciesConvergenceMode"] == "adaptive"
        assert row["speciesConvergence"]["speciesConverged"] is True
        assert row["speciesConvergence"]["failedSteps"] == 0
        assert row["instantaneousCarbonImbalancePct"] is not None
        assert row["instantaneousCarbonImbalancePct"] < 0.1
        assert all(row["checks"].values())


def test_li2008_transfer_adaptive_reporting():
    # With lagged-state under-relaxation (omega=0.7), late-time PAH ratio-inhibition
    # period-2 cycles are damped while preserving exact gas-solid conservation.
    run_damped = run_li2008_transfer(
        "fast",
        "local",
        steps=4,
        boundary="sealed-2mm",
        species_convergence_mode="adaptive",
        species_rtol=1.0e-3,
        species_max_iterations=40,
        species_relaxation=0.7,
    )
    json.dumps(run_damped, allow_nan=False)
    assert run_damped["speciesConvergenceMode"] == "adaptive"
    assert run_damped["speciesRelaxation"] == pytest.approx(0.7)
    assert len(run_damped["cases"]) == 2
    for case in run_damped["cases"]:
        sc = case["speciesConvergence"]
        assert sc["mode"] == "adaptive"
        assert sc["speciesConverged"] is True
        assert sc["failedSteps"] == 0
        assert case["speciesIterations"] == sc["maxIterations"]
        assert len(case["speciesConvergenceSteps"]) == 5
        assert case["audit"]["maxInstantaneousCarbonImbalancePct"] < 1.0e-4

    # With unrelaxed Picard (omega=1.0), any late-time PAH limit cycle must be honestly
    # surfaced as failed (oscillating) rather than silently reported as converged.
    run_unrelaxed = run_li2008_transfer(
        "fast",
        "local",
        steps=4,
        boundary="sealed-2mm",
        species_convergence_mode="adaptive",
        species_rtol=1.0e-3,
        species_max_iterations=40,
        species_relaxation=1.0,
    )
    json.dumps(run_unrelaxed, allow_nan=False)
    assert run_unrelaxed["speciesConvergenceMode"] == "adaptive"
    high_sc = run_unrelaxed["cases"][1]["speciesConvergence"]
    assert high_sc["mode"] == "adaptive"
    if high_sc["failedSteps"] > 0:
        assert high_sc["speciesConverged"] is False
        assert high_sc["firstFailureReason"] in ("oscillating", "max_iterations")


def test_staged_schedule_never_inherits_prior_stage_convergence(monkeypatch):
    # Step 0 converges normally; force step 1 (after gas switch) to hit non_finite
    orig_rate = solver_species._norinaga_c2h2_aromatic_rate
    solve_calls = 0
    orig_solve = solver_species.solve_species_2d

    def wrapped_solve(*args, **kwargs):
        nonlocal solve_calls
        solve_calls += 1
        return orig_solve(*args, **kwargs)

    def fail_on_second_stage(T_K, pressure_kpa, c_c2h2):
        out = orig_rate(T_K, pressure_kpa, c_c2h2)
        if solve_calls == 2:
            bad = np.array(out, dtype=np.float64, copy=True)
            bad[0, 0] = np.nan
            return bad
        return out

    monkeypatch.setattr("backend.cvi_sim.solver_coupled.solve_species_2d", wrapped_solve)
    monkeypatch.setattr(solver_species, "_norinaga_c2h2_aromatic_rate", fail_on_second_stage)
    cfg = Config(
        layout="single",
        solverMode="axisymmetric",
        gridResolution="fast",
        macroSteps=2,
        speciesConvergenceMode="adaptive",
        speciesRtol=1.0e-3,
        speciesMaxIterations=40,
        schedule=[
            dict(hours=2.0, temperature=1070.0, pressure=20.0, flow=4.0, gasFraction=50.0, carrier="nitrogen"),
            dict(hours=2.0, temperature=1070.0, pressure=25.0, flow=4.0, gasFraction=60.0, carrier="hydrogen"),
        ],
    )
    sim = run_simulation(cfg)
    json.dumps(sim, allow_nan=False)
    steps = sim["diagnostics"]["speciesConvergence"]
    assert steps[0]["converged"] is True
    assert steps[1]["converged"] is False
    assert steps[1]["stopReason"] == "non_finite"
    sc = sim["diagnostics"]["numericalAudit"]["speciesConvergence"]
    assert sc["speciesConverged"] is False
    assert sc["failedSteps"] == 1
    assert sc["firstFailureTimeHours"] == pytest.approx(2.0)
    assert sim["diagnostics"]["converged"] is False


def test_fixed_mode_observation_and_layout_audit_cli():
    import subprocess
    import sys

    cfg_fixed = Config(
        layout="single",
        solverMode="axisymmetric",
        gridResolution="fast",
        macroSteps=2,
        hours=5.0,
        speciesConvergenceMode="fixed",
    )
    sim = run_simulation(cfg_fixed)
    json.dumps(sim, allow_nan=False)
    diag = sim["diagnostics"]
    sc = diag["numericalAudit"]["speciesConvergence"]
    assert sc["mode"] == "fixed"
    assert sc["speciesConverged"] is None
    assert sc["stopReasons"] == ["fixed_completed"]
    assert sc["maxIterations"] == 3
    assert sc["totalIterations"] == 9
    assert diag["speciesIterations"] == 3
    assert diag["converged"] is True
    assert diag["numericalAudit"]["maxInstantaneousCarbonImbalancePct"] < 1.0e-4

    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "examples.layout_audit",
            "--grid",
            "fast",
            "--model",
            "local",
            "--layout",
            "tube",
            "--species-mode",
            "adaptive",
            "--species-rtol",
            "1e-3",
            "--species-max-iter",
            "40",
            "--species-relaxation",
            "0.7",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(proc.stdout.strip())
    assert payload["layout"] == "tube"
    assert payload["speciesConvergenceMode"] == "adaptive"
    assert payload["speciesConvergence"]["speciesConverged"] is True
    assert payload["speciesConvergence"]["relaxation"] == pytest.approx(0.7)
    assert all(payload["checks"].values())
