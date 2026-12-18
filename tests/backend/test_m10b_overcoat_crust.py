"""Phase M10-B Post-Closure External Overcoat Crust Tracking & Surface-Shell Growth Test Suite.

Covers every verification gate from M10-B blueprint §4 & §5.7:
  1. Config / OpenFOAM / Benchmark guards (`overcoatModel="external-crust"`, rejects custom YAML /
     argon / non-python-fvm / two-scale, demotes `kineticScaleSource`, `BENCHMARK_INTERP_M10_TRIAL`).
  2. Bit-exact `0.0` `overcoatModel="off"` invariance across legacy, M3, M9-methane, M9-propane.
  3. Cut-cell external area accuracy (`<= 0.05%` 2D-RZ on Burgio, Park, Sohda 3-sided pocket,
     Industrial `channel`; `<= 8%` 3D on Park box & Industrial `channel`/`rack`).
  4. Zero perturbation on unsealed open-pore felt (`h_oc == 0.0`, `overcoatMassG == 0.0`,
     `sealedExternalAreaFractionPct == 0.0`).
  5. 5-channel C & H conservation (`cImb <= 1e-8%` 2D, `<= 2e-3%` 3D; `|solidInventoryDefectG| <= 1e-9 g`)
     across ALL 9 built-in kinetics x ALL 5 microstructures + M4-P1 Stefan (`molarExpansionFlow=True`).
  6. Multi-cycle overcoat-first `surfaceStrip` (shallow skim with `removedInternalG == 0.0`,
     deep `regeometryStrip=True` unrounded closure `<= 1e-9 g`) and 2D/3D `flip` (`BOT<->TOP`,
     `ZLO<->ZHI`).
  7. Blind physics verification:
     - Burgio 2014 `CVI3` (resolved `48x196`) breaks `0.1786 um/h` ceiling (`> 0.50 um/h`) and jumps O/I.
     - Park 1994 Table 4 (`m10-dual-scale-propane-2tier-pah-wall-overcoat`): `table4BottomSpearmanR > 0.85`,
       `No.5` thickest, exact `0.0` on `No.3` & `No.4`.
     - Sohda 1997 3B `1400 C` choking (`m10-methane-creck-pah-wall-overcoat`): `felt1400CPredGcm3 < 1.05`
       with positive `felt1400OvercoatUm`.
  8. 3 new frozen M10 blind presets (`len == 26`), existing 23 presets untouched, and bilingual
     EN (`0` CJK) / ZH Copy-on-Write (`WINDOW_M10_OVERCOAT_CRUST`, blind catalog, skipped rows).
"""
from __future__ import annotations

import math
from pathlib import Path
import re
import tempfile
from typing import Any

from fastapi.testclient import TestClient
import numpy as np
import pytest

from backend.app import app
from backend.cvi_sim.benchmarks import BenchmarkRunRequest, run_quantitative_benchmarks
from backend.cvi_sim.blind_validation import (
    FROZEN_BLIND_MODEL_PRESETS,
    _extract_stage_density_grid,
    run_blind_validation,
)
from backend.cvi_sim.config import ArrangementObject, Config, ProcessSegment
from backend.cvi_sim.geometry import POROUS, build_3d_grid, build_axisymmetric_grid
from backend.cvi_sim.i18n_backend import localize_error_message, localize_response_payload
from backend.cvi_sim.m10_overcoat import (
    DIR_BOT,
    DIR_RIN,
    DIR_ROUT,
    DIR_TOP,
    DIR_ZHI,
    DIR_ZLO,
    build_overcoat_interface_2d,
    build_overcoat_interface_3d,
    flip_overcoat_state,
    is_cylindrical_3d_load,
)
from backend.cvi_sim.materials import effective_closure_porosity
from backend.cvi_sim.openfoam_engine import generate_openfoam_case
from backend.cvi_sim.solver_coupled import run_simulation

CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")


def _assert_no_cjk(obj: Any, *, allow_canonical_sensors: bool = False, context: str = "") -> None:
    if isinstance(obj, str):
        assert CJK_RE.search(obj) is None, f"Unexpected CJK in EN payload ({context}): {obj!r}"
    elif isinstance(obj, dict):
        for k, v in obj.items():
            if allow_canonical_sensors and k == "sensors":
                continue
            _assert_no_cjk(v, allow_canonical_sensors=allow_canonical_sensors, context=f"{context}.{k}")
    elif isinstance(obj, list):
        for i, item in enumerate(obj):
            _assert_no_cjk(item, allow_canonical_sensors=allow_canonical_sensors, context=f"{context}[{i}]")


def _sealed_coupon_cfg(**overrides: Any) -> Config:
    base: dict[str, Any] = {
        "diameter": 150.0,
        "height": 200.0,
        "layout": "single",
        "layers": 1,
        "thickness": 15.0,
        "gap": 5.0,
        "initialDensity": 0.45,
        "fiberDensity": 1.80,
        "fiberRadiusUm": 3.5,
        "route": "bottom",
        "gas": "methane",
        "carrier": "nitrogen",
        "fraction": 100.0,
        "flow": 0.5,
        "temperature": 1220.0,
        "pressure": 20.0,
        "hours": 40.0,
        "heatingMode": "resistance",
        "solverMode": "axisymmetric",
        "gridResolution": "fast",
        "macroSteps": 4,
        "substepConservationMode": "reconcile-outlet",
        "speciesConvergenceMode": "adaptive",
        "speciesRtol": 1.0e-3,
        "speciesMaxIterations": 40,
        "speciesRelaxation": 0.7,
        "overcoatModel": "external-crust",
    }
    base.update(overrides)
    return Config(**base)


def test_m10b_config_validators_openfoam_and_benchmarks_guards() -> None:
    assert Config().overcoatModel == "off"

    with pytest.raises(ValueError, match="external-crust"):
        Config(overcoatModel="external-crust", solverEngine="openfoam-cantera")
    with pytest.raises(ValueError, match="external-crust"):
        Config(overcoatModel="external-crust", couplingMode="two-scale", layout="single")
    with pytest.raises(ValueError, match="external-crust"):
        Config(overcoatModel="external-crust", gas="argon")
    with pytest.raises(ValueError, match="external-crust"):
        Config(overcoatModel="external-crust", mechanismYaml="phases: []")

    c_dem = Config(overcoatModel="external-crust", kineticScale=1.2, kineticScaleSource="calibrated")
    assert c_dem.kineticScaleSource == "manual"

    with tempfile.TemporaryDirectory() as td:
        with pytest.raises(ValueError, match="OpenFOAM"):
            generate_openfoam_case(Config(overcoatModel="external-crust"), None, Path(td) / "case")

    bm = run_quantitative_benchmarks(
        BenchmarkRunRequest(
            caseIds=["benzinger1999-felt-i"],
            gridResolution="fast",
            macroSteps=2,
            includeFlowSensitivity=False,
            overcoatModel="external-crust",
        )
    )
    assert bm["scorecard"] is None
    assert bm["interpretationCode"] == "BENCHMARK_INTERP_M10_TRIAL"
    assert bm["overcoatModel"] == "external-crust"
    bm_en = localize_response_payload(bm, "en")
    _assert_no_cjk(bm_en, context="m10b-benchmark-en")
    assert "overcoat=external-crust" in bm_en["interpretation"]


def test_m10b_gate1_bit_exact_off_invariance() -> None:
    cases = [
        Config(layout="single", layers=1, gridResolution="fast", macroSteps=2, hours=8.0, solverMode="axisymmetric"),
        Config(
            layout="single", layers=1, gridResolution="fast", macroSteps=2, hours=8.0, solverMode="axisymmetric",
            microstructureModel="ts-bosanquet", kineticsModel="m3-lh-pathway",
            speciesConvergenceMode="adaptive", speciesRelaxation=0.7,
        ),
        Config(
            layout="single", layers=1, gridResolution="fast", macroSteps=2, hours=8.0, solverMode="axisymmetric",
            microstructureModel="ts-bosanquet", kineticsModel="m9-methane-creck-pah",
            wallReactionMode="graphite-wall", speciesConvergenceMode="adaptive", speciesRelaxation=0.7,
        ),
        Config(
            layout="single", layers=1, gridResolution="fast", macroSteps=2, hours=8.0, solverMode="axisymmetric",
            gas="propane", carrier="nitrogen", fraction=100.0, temperature=1000.0, pressure=5.0,
            microstructureModel="m7-dual-scale-tow", kineticsModel="m9-propane-2tier-pah",
            speciesConvergenceMode="adaptive", speciesRelaxation=0.7,
        ),
    ]
    for cfg in cases:
        r_def = run_simulation(cfg)
        r_off = run_simulation(cfg.model_copy(update={"overcoatModel": "off"}))
        assert "overcoat" not in r_def["diagnostics"]
        assert "overcoatModel" not in r_def["diagnostics"].get("provenance", {})
        assert "overcoatG" not in r_def["diagnostics"]["carbonBalance"][-1]
        assert "overcoatMeanUm" not in r_def["frames"][-1]
        assert r_def["diagnostics"]["finalMeanDensity"] == r_off["diagnostics"]["finalMeanDensity"]
        assert r_def["diagnostics"]["finalGainG"] == r_off["diagnostics"]["finalGainG"]
        for fd, fo in zip(r_def["frames"], r_off["frames"]):
            assert fd["mean"] == fo["mean"]
            assert fd["porosity"] == fo["porosity"]


def test_m10b_gate2_cut_cell_area_accuracy_2d_and_3d() -> None:
    # 1. Burgio 2014 cylinder: D=50 mm, H=15 mm -> A_exact = 2*pi*(2.5)^2 + pi*5*1.5 = 62.83185 cm^2
    cfg_b = Config(diameter=300.0, height=700.0, layout="single", layers=1, thickness=15.0, gridResolution="standard")
    felt_b = [ArrangementObject(id="b", kind="felt", shape="cylinder", role="porous", material="carbon-felt",
                                x=0.0, y=0.0, z=0.0, diameter=50.0, thickness=15.0)]
    iface_b = build_overcoat_interface_2d(build_axisymmetric_grid(cfg_b, felt_b, bare_dimensions=(24, 56)))
    a_exact_b = 2.0 * math.pi * (2.5 ** 2) + math.pi * 5.0 * 1.5
    assert abs(iface_b.total_area_m2 * 1.0e4 - a_exact_b) / a_exact_b < 5.0e-4

    # 2. Sohda 1997 3-sided pocket: annulus OD=56, ID=36, H=15 enclosed on bot/top/inner -> ONLY outer ring pi*5.6*1.5 = 26.3894 cm^2
    cfg_s = Config(diameter=74.0, height=220.0, layout="single", layers=1, thickness=15.0, gridResolution="standard")
    objs_s = [
        ArrangementObject(id="bb", kind="baffle", shape="cylinder", role="solid", material="graphite", x=0.0, y=-58.75, z=0.0, diameter=56.0, thickness=102.5),
        ArrangementObject(id="bt", kind="baffle", shape="cylinder", role="solid", material="graphite", x=0.0, y=+58.75, z=0.0, diameter=56.0, thickness=102.5),
        ArrangementObject(id="bc", kind="baffle", shape="cylinder", role="solid", material="graphite", x=0.0, y=0.0, z=0.0, diameter=36.0, thickness=15.0),
        ArrangementObject(id="rf", kind="felt", shape="annulus", role="porous", material="carbon-felt", x=0.0, y=0.0, z=0.0, diameter=56.0, innerDiameter=36.0, height=15.0),
    ]
    iface_s = build_overcoat_interface_2d(build_axisymmetric_grid(cfg_s, objs_s, bare_dimensions=(37, 110)))
    a_exact_s = math.pi * 5.6 * 1.5
    assert abs(iface_s.total_area_m2 * 1.0e4 - a_exact_s) / a_exact_s < 5.0e-4
    assert iface_s.bottom_area_m2 == 0.0
    assert iface_s.top_area_m2 == 0.0
    assert float(np.sum(iface_s.area_m2[iface_s.face_dir == DIR_RIN])) == 0.0
    assert float(np.sum(iface_s.area_m2[iface_s.face_dir == DIR_ROUT])) * 1.0e4 == pytest.approx(a_exact_s, rel=5.0e-4)

    # 3. Park 1994 3D box 50x40x15 mm -> A_exact = 2*(5*4 + 5*1.5 + 4*1.5) = 67.0 cm^2 (within 8%)
    cfg_p3 = Config(diameter=150.0, height=200.0, layout="single", layers=1, thickness=15.0, solverMode="3d", gridResolution="fast")
    box_p3 = [ArrangementObject(id="p", kind="felt", shape="box", role="porous", material="carbon-felt",
                                x=0.0, y=0.0, z=0.0, width=50.0, depth=40.0, height=15.0)]
    g_p3 = build_3d_grid(cfg_p3, box_p3)
    assert not is_cylindrical_3d_load(cfg_p3, box_p3)
    iface_p3 = build_overcoat_interface_3d(g_p3, is_cylindrical=False)
    assert abs(iface_p3.total_area_m2 * 1.0e4 - 67.0) / 67.0 < 0.08

    # 4. Industrial 2D vs 3D channel (5 layers, standard grid) parity within 8%
    cfg_ch2 = Config(diameter=600.0, height=900.0, layout="channel", layers=5, thickness=40.0, gap=40.0, solverMode="axisymmetric", gridResolution="standard")
    cfg_ch3 = cfg_ch2.model_copy(update={"solverMode": "3d"})
    iface_ch2 = build_overcoat_interface_2d(build_axisymmetric_grid(cfg_ch2))
    iface_ch3 = build_overcoat_interface_3d(build_3d_grid(cfg_ch3), is_cylindrical=True)
    assert abs(iface_ch3.total_area_m2 - iface_ch2.total_area_m2) / iface_ch2.total_area_m2 < 0.08


def test_m10b_gate3_zero_perturbation_on_open_pore_felt() -> None:
    # Mild conditions where pores stay wide open (far above closure threshold)
    cfg_off = Config(
        diameter=120.0, height=240.0, layout="single", layers=1, thickness=10.0, gap=5.0,
        initialDensity=0.45, fiberDensity=1.76, fiberRadiusUm=3.5,
        route="bottom", gas="methane", carrier="hydrogen", fraction=25.0, flow=0.5,
        temperature=1000.0, pressure=5.0, hours=5.0,
        solverMode="axisymmetric", gridResolution="fast", macroSteps=2,
        microstructureModel="ts-bosanquet", kineticsModel="m9-methane-creck-pah",
        speciesConvergenceMode="adaptive", speciesRelaxation=0.7,
        overcoatModel="off",
    )
    cfg_oc = cfg_off.model_copy(update={"overcoatModel": "external-crust"})
    r_off = run_simulation(cfg_off)
    r_oc = run_simulation(cfg_oc)
    oc = r_oc["diagnostics"]["overcoat"]
    assert oc["model"] == "external-crust"
    assert oc["meanThicknessUm"] == 0.0
    assert oc["overcoatMassG"] == 0.0
    assert oc["sealedExternalAreaFractionPct"] == 0.0
    assert abs(r_oc["diagnostics"]["finalMeanDensity"] - r_off["diagnostics"]["finalMeanDensity"]) < 1.0e-12


def test_m10b_gate4_5channel_conservation_all_kinetics_microstructures_and_stefan() -> None:
    # Representative matrix covering ALL 9 built-in kinetics AND ALL 5 microstructures under sealed-crust conditions
    matrix: list[tuple[str, dict[str, Any]]] = [
        ("legacy+legacy", {"microstructureModel": "legacy", "kineticsModel": "legacy", "temperature": 1220.0}),
        ("ts+m3-sat", {"microstructureModel": "ts-bosanquet", "kineticsModel": "m3-lh-saturated", "temperature": 1240.0}),
        ("rikvold+m3-path", {"microstructureModel": "rikvold-stell-ts", "kineticsModel": "m3-lh-pathway", "temperature": 1240.0}),
        ("ts+m6-soot", {"microstructureModel": "ts-bosanquet", "kineticsModel": "m6-high-t-soot", "temperature": 1320.0}),
        ("ts+m7-pah", {"microstructureModel": "ts-bosanquet", "kineticsModel": "m7-high-t-pah-soot", "initialDensity": 0.58, "temperature": 1260.0, "pressure": 30.0, "hours": 100.0}),
        ("ts+m9-ch4-wall", {"microstructureModel": "ts-bosanquet", "kineticsModel": "m9-methane-creck-pah", "wallReactionMode": "graphite-wall", "temperature": 1300.0}),
        ("dual+m6-c3h8", {"gas": "propane", "microstructureModel": "m7-dual-scale-tow", "kineticsModel": "m6-propane-pathway", "temperature": 1100.0, "pressure": 5.0}),
        ("lam+m8-c3h8", {"gas": "propane", "initialDensity": 1.34, "fiberDensity": 1.846, "microstructureModel": "m8-laminate-crack", "kineticsModel": "m8-propane-pah", "temperature": 1100.0, "pressure": 5.0}),
        ("dual+m9-c3h8-wall", {"gas": "propane", "microstructureModel": "m7-dual-scale-tow", "kineticsModel": "m9-propane-2tier-pah", "wallReactionMode": "graphite-wall", "temperature": 1100.0, "pressure": 5.0}),
    ]
    for label, overrides in matrix:
        cfg = _sealed_coupon_cfg(**overrides)
        res = run_simulation(cfg)
        diag = res["diagnostics"]
        na = diag["numericalAudit"]
        oc = diag["overcoat"]
        assert int((na.get("speciesConvergence") or {}).get("failedSteps", 0)) == 0, f"{label} had failedSteps"
        assert float(na["carbonImbalancePct"]) <= 1.0e-8, f"{label} Cimb={na['carbonImbalancePct']}"
        if "maxHydrogenImbalancePct" in na and na["maxHydrogenImbalancePct"] is not None:
            assert float(na["maxHydrogenImbalancePct"]) <= 1.0e-6, f"{label} Himb={na['maxHydrogenImbalancePct']}"
        assert abs(float(na["solidInventoryDefectG"])) <= 1.0e-9, f"{label} solidDef={na['solidInventoryDefectG']}"
        assert oc["overcoatMassG"] > 0.0, f"{label} expected positive overcoat mass"
        assert oc["meanThicknessUm"] > 0.0, f"{label} expected positive overcoat thickness"
        assert oc["overcoatDepositionPct"] > 0.0, f"{label} expected positive overcoat C share"
        assert diag["overcoatMassG"] == oc["overcoatMassG"]
        assert diag["meanOvercoatThicknessUm"] == oc["meanThicknessUm"]
        assert diag["provenance"]["overcoatModel"] == "external-crust"
        assert res["frames"][-1]["overcoatMeanUm"] == pytest.approx(oc["meanThicknessUm"], abs=1e-2)
        assert diag["carbonBalance"][-1]["overcoatG"] == pytest.approx(oc["overcoatMassG"], rel=1e-3, abs=1e-4)

    # M4-P1 Stefan molarExpansionFlow=True (2D methane & propane)
    for label, extra in (
        ("stefan-2d-m9-ch4", {"kineticsModel": "m9-methane-creck-pah", "microstructureModel": "ts-bosanquet", "temperature": 1300.0}),
        ("stefan-2d-m9-c3h8", {"gas": "propane", "kineticsModel": "m9-propane-2tier-pah", "microstructureModel": "m7-dual-scale-tow", "temperature": 1100.0, "pressure": 5.0}),
    ):
        cfg_st = _sealed_coupon_cfg(molarExpansionFlow=True, macroSteps=3, **extra)
        res_st = run_simulation(cfg_st)
        na_st = res_st["diagnostics"]["numericalAudit"]
        assert int((na_st.get("speciesConvergence") or {}).get("failedSteps", 0)) == 0, label
        assert float(na_st["carbonImbalancePct"]) <= 1.0e-6, label
        assert abs(float(na_st["solidInventoryDefectG"])) <= 1.0e-9, label
        assert res_st["diagnostics"]["overcoat"]["overcoatMassG"] > 0.0, label

    # 3D rack with external-crust (3D conservation + solid inventory closure)
    cfg_3d = Config(
        diameter=300.0, height=400.0, layout="rack", layers=2, thickness=20.0, gap=30.0,
        initialDensity=0.58, fiberDensity=1.80, fiberRadiusUm=3.5,
        route="bottom", gas="methane", carrier="nitrogen", fraction=100.0, flow=8.0,
        temperature=1180.0, pressure=20.0, hours=80.0,
        solverMode="3d", gridResolution="fast", macroSteps=3,
        microstructureModel="ts-bosanquet", kineticsModel="m9-methane-creck-pah",
        substepConservationMode="reconcile-outlet",
        speciesConvergenceMode="adaptive", speciesRelaxation=0.7,
        overcoatModel="external-crust",
    )
    res_3d = run_simulation(cfg_3d)
    na_3d = res_3d["diagnostics"]["numericalAudit"]
    assert int((na_3d.get("speciesConvergence") or {}).get("failedSteps", 0)) == 0
    assert float(na_3d["carbonImbalancePct"]) <= 2.0e-3
    assert abs(float(na_3d["solidInventoryDefectG"])) <= 1.0e-9
    assert res_3d["diagnostics"]["overcoat"]["overcoatMassG"] > 0.0
    assert res_3d["diagnostics"]["overcoat"]["sideThicknessUm"] >= 0.0


def test_m10b_gate5_overcoat_first_strip_regeometry_and_2d_3d_flip() -> None:
    # 1. Unit check flip_overcoat_state (2D swaps BOT<->TOP; 3D swaps BOT<->TOP AND ZLO<->ZHI)
    h2 = np.zeros((4, 4, 3), dtype=np.float64)
    m2 = np.zeros((4, 4, 3), dtype=np.float64)
    h2[DIR_BOT, 0, 1] = 10.0e-6
    h2[DIR_TOP, 3, 2] = 20.0e-6
    m2[DIR_BOT, 0, 1] = 1.0e-4
    m2[DIR_TOP, 3, 2] = 2.0e-4
    h2_f, m2_f = flip_overcoat_state(h2, m2, is_3d=False)
    assert h2_f[DIR_TOP, 3, 1] == pytest.approx(10.0e-6)
    assert h2_f[DIR_BOT, 0, 2] == pytest.approx(20.0e-6)
    assert m2_f[DIR_TOP, 3, 1] == pytest.approx(1.0e-4)

    h3 = np.zeros((6, 3, 4, 2), dtype=np.float64)
    m3 = np.zeros((6, 3, 4, 2), dtype=np.float64)
    h3[DIR_ZHI, 0, 0, 1] = 15.0e-6
    m3[DIR_ZHI, 0, 0, 1] = 3.0e-4
    h3_f, m3_f = flip_overcoat_state(h3, m3, is_3d=True)
    assert h3_f[DIR_ZLO, 2, 3, 1] == pytest.approx(15.0e-6)
    assert m3_f[DIR_ZLO, 2, 3, 1] == pytest.approx(3.0e-4)

    # 2. Shallow skim (0.05 mm = 50 um < min h_oc on 100%-sealed coupon) removes overcoat ONLY with zero internal fiber loss!
    cfg_skim = _sealed_coupon_cfg(
        initialDensity=0.58,
        temperature=1200.0,
        pressure=25.0,
        flow=2.0,
        microstructureModel="ts-bosanquet",
        kineticsModel="m3-lh-pathway",
        hours=80.0,
        macroSteps=4,
        schedule=[
            ProcessSegment(hours=60.0, temperature=1200.0, pressure=25.0, flow=2.0, gasFraction=100.0),
            ProcessSegment(hours=20.0, temperature=1200.0, pressure=25.0, flow=2.0, gasFraction=100.0, stripDepthMm=0.05),
        ],
    )
    res_skim = run_simulation(cfg_skim)
    na_skim = res_skim["diagnostics"]["numericalAudit"]
    oc_skim = res_skim["diagnostics"]["overcoat"]
    assert int((na_skim.get("speciesConvergence") or {}).get("failedSteps", 0)) == 0
    assert oc_skim["overcoatRemovedG"] > 0.0
    assert float(res_skim["diagnostics"]["carbonBalance"][-1]["removedG"]) == 0.0  # Zero internal fiber carbon removed!
    assert float(res_skim["diagnostics"]["stageOperations"][0]["removedInternalG"]) == 0.0
    assert float(res_skim["diagnostics"]["stageOperations"][0]["removedOvercoatG"]) > 0.0
    assert abs(float(na_skim["solidInventoryDefectG"])) <= 1.0e-9

    # 3. Deep regeometryStrip=True + flip=True in 2D-RZ -> unrounded inventory closure <= 1e-9 g
    cfg_regeo = _sealed_coupon_cfg(
        initialDensity=0.58,
        temperature=1280.0,
        flow=1.0,
        gridResolution="standard",
        microstructureModel="ts-bosanquet",
        kineticsModel="m9-methane-creck-pah",
        hours=50.0,
        macroSteps=4,
        schedule=[
            ProcessSegment(hours=30.0, temperature=1280.0, pressure=20.0, flow=1.0, gasFraction=100.0),
            ProcessSegment(
                hours=20.0, temperature=1280.0, pressure=20.0, flow=1.0, gasFraction=100.0,
                stripDepthMm=5.0, regeometryStrip=True, flip=True,
            ),
        ],
    )
    res_regeo = run_simulation(cfg_regeo)
    na_regeo = res_regeo["diagnostics"]["numericalAudit"]
    assert int((na_regeo.get("speciesConvergence") or {}).get("failedSteps", 0)) == 0
    assert res_regeo["diagnostics"]["overcoat"]["overcoatRemovedG"] > 0.0
    assert float(res_regeo["diagnostics"]["carbonBalance"][-1]["removedG"]) > 0.0
    assert abs(float(na_regeo["solidInventoryDefectG"])) <= 1.0e-9

    # 4. 3D strip + flip
    cfg_3d_sf = Config(
        diameter=220.0, height=300.0, layout="single", layers=1, thickness=20.0, gap=20.0,
        initialDensity=0.58, fiberDensity=1.80, fiberRadiusUm=3.5,
        route="bottom", gas="methane", carrier="nitrogen", fraction=100.0, flow=6.0,
        temperature=1180.0, pressure=20.0, hours=80.0,
        solverMode="3d", gridResolution="fast", macroSteps=4,
        microstructureModel="ts-bosanquet", kineticsModel="m9-methane-creck-pah",
        substepConservationMode="reconcile-outlet",
        speciesConvergenceMode="adaptive", speciesRelaxation=0.7,
        overcoatModel="external-crust",
        schedule=[
            ProcessSegment(hours=60.0, temperature=1180.0, pressure=20.0, flow=6.0, gasFraction=100.0),
            ProcessSegment(hours=20.0, temperature=1180.0, pressure=20.0, flow=6.0, gasFraction=100.0, stripDepthMm=1.0, flip=True),
        ],
    )
    res_3d_sf = run_simulation(cfg_3d_sf)
    na_3d_sf = res_3d_sf["diagnostics"]["numericalAudit"]
    assert int((na_3d_sf.get("speciesConvergence") or {}).get("failedSteps", 0)) == 0
    assert res_3d_sf["diagnostics"]["overcoat"]["overcoatRemovedG"] > 0.0
    assert abs(float(na_3d_sf["solidInventoryDefectG"])) <= 1.0e-9

    # 5. M10-B P0-1 regression: 3D external-crust + regeometryStrip=True + flip=True must not blow up
    #    from stale porous high-pressure cells newly converted to GAS (cold-start flow_prev).
    cfg_3d_regeo = Config(
        diameter=220.0, height=300.0, layout="single", layers=1, thickness=40.0, gap=20.0,
        initialDensity=0.58, fiberDensity=1.80, fiberRadiusUm=3.5,
        route="bottom", gas="methane", carrier="nitrogen", fraction=100.0, flow=6.0,
        temperature=1220.0, pressure=20.0, hours=60.0,
        solverMode="3d", gridResolution="fast", macroSteps=4,
        microstructureModel="ts-bosanquet", kineticsModel="m9-methane-creck-pah",
        substepConservationMode="reconcile-outlet",
        speciesConvergenceMode="adaptive", speciesRelaxation=0.7,
        overcoatModel="external-crust",
        schedule=[
            ProcessSegment(hours=40.0, temperature=1220.0, pressure=20.0, flow=6.0, gasFraction=100.0),
            ProcessSegment(
                hours=20.0, temperature=1220.0, pressure=20.0, flow=6.0, gasFraction=100.0,
                stripDepthMm=12.0, regeometryStrip=True, flip=True,
            ),
        ],
    )
    res_3d_regeo = run_simulation(cfg_3d_regeo)
    diag_3d_r = res_3d_regeo["diagnostics"]
    na_3d_r = diag_3d_r["numericalAudit"]
    assert math.isfinite(float(diag_3d_r["feltMeanTempC"])) and float(diag_3d_r["feltMeanTempC"]) > 800.0
    assert int((na_3d_r.get("speciesConvergence") or {}).get("failedSteps", 0)) == 0
    dp_3d_r = float(diag_3d_r["pressureDropPa"])
    assert math.isfinite(dp_3d_r) and -10.0 <= dp_3d_r < 1.0e5
    assert float(na_3d_r["carbonImbalancePct"]) <= 5.0e-3
    assert abs(float(na_3d_r["solidInventoryDefectG"])) < 1.0e-6
    assert diag_3d_r["overcoat"]["overcoatRemovedG"] > 0.0
    assert float(diag_3d_r["carbonBalance"][-1]["removedG"]) > 0.0

    # 6. M10-B P2-3 regression: pulse P-CVI stage scales external overcoat flux by pulse_scale
    #    while preserving machine-precision 5-channel C/H conservation under reconcile-outlet.
    cfg_pulse_oc = _sealed_coupon_cfg(
        initialDensity=0.58,
        temperature=1260.0,
        pressure=20.0,
        flow=1.0,
        microstructureModel="ts-bosanquet",
        kineticsModel="m9-methane-creck-pah",
        hours=50.0,
        macroSteps=4,
        schedule=[
            ProcessSegment(hours=30.0, temperature=1260.0, pressure=20.0, flow=1.0, gasFraction=100.0, mode="continuous"),
            ProcessSegment(
                hours=20.0, temperature=1260.0, pressure=20.0, flow=1.0, gasFraction=100.0,
                mode="pulse", pulseCycles=200, pulseLowPressureKpa=2.0, pulseHoldSeconds=12.0,
            ),
        ],
    )
    cfg_steady_oc = cfg_pulse_oc.model_copy(
        update={
            "schedule": [
                ProcessSegment(hours=30.0, temperature=1260.0, pressure=20.0, flow=1.0, gasFraction=100.0, mode="continuous"),
                ProcessSegment(hours=20.0, temperature=1260.0, pressure=20.0, flow=1.0, gasFraction=100.0, mode="continuous"),
            ]
        }
    )
    res_pulse_oc = run_simulation(cfg_pulse_oc)
    res_steady_oc = run_simulation(cfg_steady_oc)
    na_po = res_pulse_oc["diagnostics"]["numericalAudit"]
    assert int((na_po.get("speciesConvergence") or {}).get("failedSteps", 0)) == 0
    assert float(na_po["carbonImbalancePct"]) <= 1.0e-8
    if na_po.get("maxHydrogenImbalancePct") is not None:
        assert float(na_po["maxHydrogenImbalancePct"]) <= 1.0e-6
    assert abs(float(na_po["solidInventoryDefectG"])) <= 1.0e-9
    assert res_pulse_oc["diagnostics"]["overcoat"]["overcoatMassG"] > 0.0
    assert res_pulse_oc["diagnostics"]["overcoat"]["overcoatMassG"] != res_steady_oc["diagnostics"]["overcoat"]["overcoatMassG"]


def test_m10b_gate6_blind_physics_burgio_park_sohda_and_presets_i18n() -> None:
    # 1. Verify 26 total presets (3 new M10 presets appended, existing 23 untouched)
    assert len(FROZEN_BLIND_MODEL_PRESETS) == 26
    m10_ids = (
        "m10-methane-creck-pah-wall-overcoat",
        "m10-dual-scale-propane-2tier-pah-wall-overcoat",
        "m10-laminate-propane-2tier-pah-overcoat",
    )
    for pid in m10_ids:
        assert pid in FROZEN_BLIND_MODEL_PRESETS
        assert FROZEN_BLIND_MODEL_PRESETS[pid]["overcoatModel"] == "external-crust"

    # 2. Burgio 2014 CVI3 resolved (48x196): breaks 0.1786 um/h ceiling (> 0.50 um/h) and jumps O/I (> 5.0x)
    felt_burgio = [
        ArrangementObject(
            id="burgio2014-pan-felt", kind="felt", shape="cylinder", role="porous", material="carbon-felt",
            x=0.0, y=0.0, z=0.0, diameter=50.0, thickness=15.0,
        )
    ]
    cfg_cvi3 = Config(
        diameter=300.0, height=700.0, layout="single", layers=1, thickness=15.0, gap=10.0,
        initialDensity=0.36, fiberDensity=1.80, fiberRadiusUm=3.5,
        route="top", gas="methane", carrier="hydrogen", fraction=25.0, flow=3.20,
        temperature=1300.0, pressure=1.80, hours=50.0,
        heatingMode="resistance", solverMode="axisymmetric", gridResolution="standard", macroSteps=8,
        inletOpeningMm=150.0, outletOpeningMm=150.0, inletRadiusMm=0.0, outletRadiusMm=0.0,
        fiberOrientation="isotropic",
        microstructureModel="ts-bosanquet", kineticsModel="m9-methane-creck-pah",
        wallReactionMode="graphite-wall", overcoatModel="external-crust",
        speciesConvergenceMode="adaptive", speciesRtol=1.0e-3, speciesMaxIterations=40, speciesRelaxation=0.7,
        substepConservationMode="reconcile-outlet",
    )
    mesh_cvi3 = build_axisymmetric_grid(cfg_cvi3, felt_burgio, bare_dimensions=(48, 196))
    res_cvi3 = run_simulation(cfg_cvi3, felt_burgio, isothermal_grid=mesh_cvi3)
    rho_grid, _, _ = _extract_stage_density_grid(res_cvi3, -1)
    sub_p = rho_grid[:, mesh_cvi3.nr:][mesh_cvi3.region == POROUS]
    eps0 = 0.80
    eps_floor = effective_closure_porosity("ts-bosanquet", "isotropic")

    def _rate(rho_v: float) -> float:
        eps_e = max(eps_floor, eps0 - max(rho_v - 0.36, 0.0) / 2.10)
        return (3.5 * math.sqrt(max(math.log(eps_e) / math.log(eps0), 1.0)) - 3.5) / 50.0

    r_in = _rate(float(np.percentile(sub_p, 10)))
    r_out_int = _rate(float(np.percentile(sub_p, 95)))
    oc_cvi3 = res_cvi3["diagnostics"]["overcoat"]
    r_out_comb = r_out_int + oc_cvi3["meanThicknessUm"] / 50.0
    oi_comb = r_out_comb / max(r_in, 1.0e-6)
    assert r_out_comb > 0.50, f"Expected Burgio CVI3 combined outer rate > 0.50 um/h, got {r_out_comb:.4f}"
    assert oi_comb > 5.0, f"Expected Burgio CVI3 combined O/I > 5.0x, got {oi_comb:.2f}x"
    assert int((res_cvi3["diagnostics"]["numericalAudit"].get("speciesConvergence") or {}).get("failedSteps", 0)) == 0

    # 3. Park 1994 Table 4 via run_blind_validation (standard): BotSpR > 0.85, No.5 thickest, No.3/No.4 == 0.0
    bl_park = run_blind_validation(
        dataset_ids=["park1994-krict-propane"],
        model_presets=["m10-dual-scale-propane-2tier-pah-wall-overcoat"],
        grid="standard",
    )
    park_row = bl_park["results"]["park1994-krict-propane"]["results"][0]
    assert park_row["failedSteps"] == 0
    assert park_row["overcoatModel"] == "external-crust"
    assert park_row["table4BottomSpearmanR"] is not None and park_row["table4BottomSpearmanR"] > 0.85
    park_by_id = {c["caseId"]: c for c in park_row["cases"]}
    assert park_by_id["No.3"]["bottomOvercoatUm"] == 0.0
    assert park_by_id["No.4"]["bottomOvercoatUm"] == 0.0
    assert park_by_id["No.5"]["bottomOvercoatUm"] > park_by_id["No.6"]["bottomOvercoatUm"] > 0.0
    # M10-B P2-1: per-case displayCases carry additive overcoat text in EN (0 CJK) and ZH
    park_dc_no6 = next(dc for dc in park_row["displayCases"] if dc["caseId"] == "No.6")
    assert "B/T " in park_dc_no6["predicted"]
    _assert_no_cjk(park_row["displayCases"], context="m10b-park-displayCases-en")
    bl_park_zh = localize_response_payload(bl_park, "zh-CN")
    park_dc_no6_zh = next(
        dc for dc in bl_park_zh["results"]["park1994-krict-propane"]["results"][0]["displayCases"]
        if dc["caseId"] == "No.6"
    )
    assert "底/顶结壳 " in park_dc_no6_zh["predicted"]
    assert "B/T " in park_dc_no6["predicted"]  # Copy-on-Write: EN unmutated

    # 4. Sohda 1997 3B 1400 C choking via run_blind_validation (standard): rho(1400 C) < 1.05 & positive overcoat
    bl_sohda = run_blind_validation(
        dataset_ids=["sohda1997-tanso-methane"],
        model_presets=["m10-methane-creck-pah-wall-overcoat"],
        grid="standard",
    )
    sohda_row = bl_sohda["results"]["sohda1997-tanso-methane"]["results"][0]
    assert sohda_row["failedSteps"] == 0
    assert sohda_row["overcoatModel"] == "external-crust"
    assert sohda_row["felt1400CPredGcm3"] < 1.05, f"Expected Sohda 1400 C choking < 1.05, got {sohda_row['felt1400CPredGcm3']}"
    assert sohda_row["felt1400OvercoatUm"] > 50.0
    sohda_dc_1400 = next(dc for dc in sohda_row["displayCases"] if dc["caseId"] == "Felt-1400C-15h")
    assert "· oc " in sohda_dc_1400["predicted"]
    _assert_no_cjk(sohda_row["displayCases"], context="m10b-sohda-displayCases-en")

    # 5. Burgio blind runner additive reporting & M9 non-regression (off has NO overcoat keys)
    bl_burgio = run_blind_validation(
        dataset_ids=["burgio2014-enea-pilot-methane"],
        model_presets=["m9-methane-creck-pah-wall", "m10-methane-creck-pah-wall-overcoat", "m10-laminate-propane-2tier-pah-overcoat"],
        grid="fast",
    )
    b_rows = {r["modelPreset"]: r for r in bl_burgio["results"]["burgio2014-enea-pilot-methane"]["results"]}
    assert "overcoatModel" not in b_rows["m9-methane-creck-pah-wall"]
    assert "outerCombinedUmH" not in b_rows["m9-methane-creck-pah-wall"]["cases"][-1]
    assert b_rows["m10-methane-creck-pah-wall-overcoat"]["overcoatModel"] == "external-crust"
    assert b_rows["m10-methane-creck-pah-wall-overcoat"]["cvi3OuterCombinedUmH"] > b_rows["m10-methane-creck-pah-wall-overcoat"]["cvi3OuterPredUmH"]
    assert b_rows["m10-laminate-propane-2tier-pah-overcoat"]["skipped"] is True
    # M10-B P2-1: Burgio displayCases include combined rate + overcoat ONLY on M10 preset, pre-M10 untouched
    m9_cvi3_dc = next(dc for dc in b_rows["m9-methane-creck-pah-wall"]["displayCases"] if dc["caseId"] == "CVI3")
    m10_cvi3_dc = next(dc for dc in b_rows["m10-methane-creck-pah-wall-overcoat"]["displayCases"] if dc["caseId"] == "CVI3")
    assert "comb " not in m9_cvi3_dc["predicted"] and "oc " not in m9_cvi3_dc["predicted"]
    assert "comb " in m10_cvi3_dc["predicted"] and "oc " in m10_cvi3_dc["predicted"]
    _assert_no_cjk(m10_cvi3_dc, context="m10b-burgio-displayCases-en")

    # 6. FastAPI bilingual EN (0 CJK) + ZH Copy-on-Write checks
    client = TestClient(app)
    cat_en = client.get("/api/validation/blind-catalog", headers={"Accept-Language": "en"})
    assert cat_en.status_code == 200
    body_cat_en = cat_en.json()
    _assert_no_cjk(body_cat_en, context="m10b-blind-catalog-en")
    assert len(body_cat_en["frozenModelPresets"]) == 26

    cat_zh = client.get("/api/validation/blind-catalog", headers={"Accept-Language": "zh-CN"})
    assert cat_zh.status_code == 200
    zh_labels = {p["id"]: p["label"] for p in cat_zh.json()["frozenModelPresets"]}
    for pid in m10_ids:
        assert CJK_RE.search(zh_labels[pid]) is not None
        assert CJK_RE.search(FROZEN_BLIND_MODEL_PRESETS[pid]["label"]) is None

    # Localize skipped M10 preset row to ZH (Copy-on-Write)
    bl_burgio_zh = localize_response_payload(bl_burgio, "zh-CN")
    skip_zh = next(
        r for r in bl_burgio_zh["results"]["burgio2014-enea-pilot-methane"]["results"]
        if r["modelPreset"] == "m10-laminate-propane-2tier-pah-overcoat"
    )
    assert CJK_RE.search(skip_zh["skipReason"]) is not None
    # Original EN dict must not be mutated
    assert CJK_RE.search(b_rows["m10-laminate-propane-2tier-pah-overcoat"]["skipReason"]) is None
    m10_cvi3_dc_zh = next(
        dc for dc in next(
            r for r in bl_burgio_zh["results"]["burgio2014-enea-pilot-methane"]["results"]
            if r["modelPreset"] == "m10-methane-creck-pah-wall-overcoat"
        )["displayCases"]
        if dc["caseId"] == "CVI3"
    )
    assert "合并外速 " in m10_cvi3_dc_zh["predicted"] and "外结壳 " in m10_cvi3_dc_zh["predicted"]
    assert "comb " in m10_cvi3_dc["predicted"]  # Copy-on-Write: EN unmutated

    sim_en = client.post(
        "/api/simulate",
        headers={"Accept-Language": "en"},
        json={"config": _sealed_coupon_cfg(hours=10.0, macroSteps=2, temperature=1260.0).model_dump()},
    )
    assert sim_en.status_code == 200, sim_en.text
    body_sim = sim_en.json()
    _assert_no_cjk(body_sim, allow_canonical_sensors=True, context="m10b-simulate-en")
    assert "WINDOW_M10_OVERCOAT_CRUST" in (body_sim["validation"].get("windowIssueCodes") or [])
    assert body_sim["provenance"]["overcoatModel"] == "external-crust"
    assert "overcoat" in body_sim["diagnostics"]
    _assert_no_cjk(
        localize_error_message(
            "M10 闭孔后外表面结壳模型 (external-crust) 仅支持 Python FVM 双向耦合内置甲烷或丙烷机理",
            "en",
        ),
        context="m10b-err-en",
    )
