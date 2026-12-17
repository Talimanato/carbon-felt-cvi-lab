"""Phase M8-B pre-carbonized cloth-laminate crack microstructure (`m8-laminate-crack`) &
independent blind GT expansion (`burgio2014-enea-pilot-methane`, `sohda1998-tanso-part2-gap-flow`) test suite.

Covers every verification gate in the Phase M8-B blueprint:
  1. Stereology `-d(eps)/d(delta) == S_v_geom` (< 1e-6), Lavaggi 2025/2026 K_par & K_perp within 15%,
     8% crack pinch-off closure, ultra-low eps0 guard, orientation mapping, and zero Cantera runtime import.
  2. 2D-RZ & 3D conservation (`|solidInventoryDefectG| <= 1e-12 g`, `reconcile-outlet` C% < 1e-5%,
     `failedSteps == 0`), Stefan ON finite, 2D/3D cylinder parity (< 1%), Park 3D unheated exact 1.3400 g/cm3.
  3. Physical signature gate: Nam 2020 >=60 kPa overshoot cut >= 60% vs m3-lh-pathway & All-9 rho RMSE < 0.040;
     Park 1994 m8-laminate + legacy 64-slice dSC RMSE < 0.08 & Spearman r > 0.80;
     WINDOW_M8_LAMINATE_HIGH_POROSITY_OOW emitted at eps0 > 0.45.
  4. CVI-7/1 exclusion (`scorecard=None`, `BENCHMARK_INTERP_M8_TRIAL`), OpenFOAM/two-scale rejection,
     cache-key isolation, and bit-exact 0.0 invariance on M0_CVI7_BASELINE.
  5. Track 1 Blind Catalog (8 datasets, 17 frozen presets, exact gap ledger 55/38/36/138/86/15,
     large_tube_experimental 3/3 met with pilot caveats, multilayer_furnace 0/3 open, industrial_blind 0/10 open),
     live fast runs on burgio2014-enea-pilot-methane & sohda1998-tanso-part2-gap-flow (`failedSteps == 0`),
     and bilingual EN (0 CJK) / ZH without mutating module constants.
"""
from __future__ import annotations

import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from typing import Any

from fastapi.testclient import TestClient
import numpy as np
import pytest

from backend.app import app
from backend.cvi_sim.benchmarks import BenchmarkRunRequest, run_quantitative_benchmarks
from backend.cvi_sim.blind_validation import (
    BLIND_DATASETS,
    FROZEN_BLIND_MODEL_PRESETS,
    INDEPENDENT_GT_GAP_LEDGER,
    BlindValidationRequest,
    run_blind_validation,
)
from backend.cvi_sim.config import ArrangementObject, Config
from backend.cvi_sim.geometry import build_axisymmetric_grid
from backend.cvi_sim.m8_laminate import (
    EPS_CLOSED_LAM,
    H_CRACK_0_LAM_M,
    LAM_CLOSURE_BAND,
    LAM_SHEET_CONSTRICTION_FACTOR,
    M8_LAMINATE_PROVENANCE,
    felt_microstructure_laminate_crack,
    laminate_closure_porosity,
    laminate_crack_geometry,
)
from backend.cvi_sim.materials import (
    effective_closure_porosity,
    felt_microstructure,
    felt_surface_area,
    mixture_gas_properties,
    stefan_percolation_porosity,
)
from backend.cvi_sim.openfoam_engine import generate_openfoam_case
from backend.cvi_sim.runtime import make_cache_key
from backend.cvi_sim.solver_coupled import run_simulation

CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\u3000-\u303f\uff00-\uffef]")

M0_CVI7_BASELINE: dict[str, float] = {
    "meanGainPct": 9.14395877965463,
    "worstEndpointPct": 20.357892389333664,
    "worstRadialRMSE": 0.28519722461625696,
    "worstCarbonPct": 0.5467530084451834,
}


def _assert_no_cjk(obj: Any, *, allow_canonical_sensors: bool = False, context: str = "") -> None:
    if isinstance(obj, str):
        assert CJK_RE.search(obj) is None, f"Unexpected CJK in {context}: {obj!r}"
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            _assert_no_cjk(item, allow_canonical_sensors=allow_canonical_sensors, context=f"{context}[{idx}]")
    elif isinstance(obj, dict):
        for key, val in obj.items():
            if allow_canonical_sensors and key == "sensors" and isinstance(val, list):
                for s_idx, reading in enumerate(val):
                    if isinstance(reading, dict):
                        for sk, sv in reading.items():
                            if sk in ("label", "id"):
                                continue
                            _assert_no_cjk(sv, allow_canonical_sensors=True, context=f"{context}.sensors[{s_idx}].{sk}")
                continue
            _assert_no_cjk(val, allow_canonical_sensors=allow_canonical_sensors, context=f"{context}.{key}")


# ---------------------------------------------------------------------------
# 1. Stereology, Lavaggi K_par/K_perp anchor, closure, and zero Cantera import
# ---------------------------------------------------------------------------

def test_m8_laminate_stereology_lavaggi_anchor_and_zero_cantera():
    assert H_CRACK_0_LAM_M == pytest.approx(11.46e-6)
    assert EPS_CLOSED_LAM == pytest.approx(0.08)
    assert LAM_CLOSURE_BAND == pytest.approx(0.04)
    assert LAM_SHEET_CONSTRICTION_FACTOR == pytest.approx(2.19)
    assert M8_LAMINATE_PROVENANCE["modelId"] == "m8-laminate-crack"
    assert M8_LAMINATE_PROVENANCE["zeroFitting"] is True
    assert M8_LAMINATE_PROVENANCE["runtimeCanteraRequired"] is False
    assert effective_closure_porosity("m8-laminate-crack") == pytest.approx(0.08)
    assert stefan_percolation_porosity("m8-laminate-crack") == pytest.approx(0.08)
    assert laminate_closure_porosity(0.25) == pytest.approx(0.08)
    assert laminate_closure_porosity(0.10) == pytest.approx(0.05)

    # Exact stereological identity: -d(eps)/d(delta) == s_v_geom
    eps0 = 0.274
    eps_probe = 0.18
    de = 1.0e-6
    g_lo = laminate_crack_geometry(np.array([eps_probe - de]), eps0)
    g_hi = laminate_crack_geometry(np.array([eps_probe + de]), eps0)
    g_mid = laminate_crack_geometry(np.array([eps_probe]), eps0)
    ddelta = float(g_lo["delta_um"][0] - g_hi["delta_um"][0]) * 1.0e-6
    sv_fd = (2.0 * de) / ddelta
    rel_err = abs(sv_fd - float(g_mid["s_v_geom"][0])) / float(g_mid["s_v_geom"][0])
    assert rel_err < 1.0e-6, f"Stereology error {rel_err}"

    # Open surface area vanishes smoothly at eps <= 0.08
    sv_g, sv_open = felt_surface_area(np.array([0.08, 0.21325]), 0.21325, 3.5e-6, model="m8-laminate-crack")
    assert float(sv_open[0]) == 0.0 and float(sv_g[0]) > 0.0
    assert float(sv_open[1]) == pytest.approx(float(sv_g[1]))

    # Independent Lavaggi & Advani (2025/2026) Table 4.3 permeability anchor at eps=0.21325
    eps_ref = np.full((2, 2), 0.21325, dtype=np.float64)
    T_ref = np.full((2, 2), 298.15, dtype=np.float64)
    gas_ref = mixture_gas_properties(T_ref, 101325.0, "methane", "nitrogen", 100.0)
    micro_pxy = felt_microstructure_laminate_crack(
        eps_ref, 0.21325, T_ref, gas_ref, "methane", fiber_orientation="planar-xy",
    )
    k_par = float(micro_pxy.kappa_radial[0, 0])
    k_perp = float(micro_pxy.kappa_axial[0, 0])
    assert abs(k_par - 2.80e-13) / 2.80e-13 < 0.15, f"K_par={k_par:.3e} vs 2.80e-13"
    assert abs(k_perp - 4.60e-14) / 4.60e-14 < 0.15, f"K_perp={k_perp:.3e} vs 4.60e-14"
    assert 4.5 <= k_par / k_perp <= 7.0

    # Orientation mapping check across all 4 orientations
    for orient in ("isotropic", "planar-xy", "cylindrical-radial", "axial-y"):
        m = felt_microstructure(eps_ref, 0.21325, T_ref, gas_ref, "methane", 3.5e-6, 0.0, model="m8-laminate-crack", fiber_orientation=orient)
        assert m.microstructure_model == "m8-laminate-crack"
        assert np.all(np.isfinite(m.kappa)) and np.all(m.kappa > 0.0)
        for d_arr in m.d_eff:
            assert np.all(np.isfinite(d_arr)) and np.all(d_arr > 0.0)

    # Zero runtime Cantera subprocess check
    env = {**os.environ, "PYTHONPATH": str(Path.cwd())}
    code = (
        "import sys; "
        "sys.modules['cantera'] = None; "
        "import backend.cvi_sim.m8_laminate as m8b; "
        "import backend.cvi_sim.materials; "
        "assert abs(m8b.EPS_CLOSED_LAM - 0.08) < 1e-12; "
        "print('ok')"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, check=False)
    assert proc.returncode == 0, f"M8-B failed without Cantera: {proc.stderr}"
    assert proc.stdout.strip() == "ok"


# ---------------------------------------------------------------------------
# 2. 2D/3D Conservation, Stefan ON, 2D/3D Cylinder Parity, Park 3D Unheated
# ---------------------------------------------------------------------------

def test_m8_laminate_conservation_stefan_parity_and_unheated_3d():
    rho0 = 1.34
    rho_skel = rho0 / (1.0 - 0.274)
    d_eq = math.sqrt(4.0 * 50.0 * 40.0 / math.pi)
    felt = ArrangementObject(
        id="lam-cyl", kind="felt", shape="cylinder", role="porous", material="carbon-felt",
        x=0.0, y=0.0, z=0.0, diameter=d_eq, thickness=15.0,
    )
    for stefan in (False, True):
        cfg = Config(
            diameter=150.0, height=200.0, layout="single", layers=1, thickness=15.0,
            initialDensity=0.45, fiberDensity=rho_skel, fiberRadiusUm=3.5,
            route="bottom", gas="propane", carrier="nitrogen", fraction=100.0,
            flow=0.10, temperature=1100.0, pressure=6.6661, hours=50.0,
            heatingMode="resistance", solverMode="axisymmetric", gridResolution="fast", macroSteps=4,
            inletOpeningMm=75.0, outletOpeningMm=75.0, inletRadiusMm=0.0, outletRadiusMm=0.0,
            fiberOrientation="planar-xy",
            microstructureModel="m8-laminate-crack",
            kineticsModel="m6-propane-pathway",
            speciesConvergenceMode="adaptive", speciesRtol=1.0e-3, speciesMaxIterations=40, speciesRelaxation=0.7,
            substepConservationMode="reconcile-outlet",
            molarExpansionFlow=stefan,
        ).model_copy(update={"initialDensity": rho0, "flow": 0.010})
        mesh = build_axisymmetric_grid(cfg, [felt], bare_dimensions=(20, 48))
        res = run_simulation(cfg, [felt], isothermal_grid=mesh)
        na = res["diagnostics"]["numericalAudit"]
        assert na["speciesConvergence"]["failedSteps"] == 0, f"stefan={stefan}"
        assert abs(float(na["solidInventoryDefectG"])) <= 1.0e-12, f"stefan={stefan}"
        assert float(na["carbonImbalancePct"]) < 1.0e-5, f"stefan={stefan}"
        assert res["diagnostics"]["provenance"]["microstructure"]["modelId"] == "m8-laminate-crack"

    # 2D-RZ vs 3D cylinder parity (< 1%)
    cyl = ArrangementObject(
        id="lam-parity-cyl", kind="felt", shape="cylinder", role="porous", material="carbon-felt",
        x=0.0, y=0.0, z=0.0, diameter=30.0, thickness=15.0,
    )
    heater = ArrangementObject(
        id="lam-parity-heater", kind="heater-tube", shape="annulus", role="heater", material="graphite",
        x=0.0, y=0.0, z=0.0, diameter=78.0, innerDiameter=70.0, height=130.0,
    )
    cfg_p2 = Config(
        diameter=80.0, height=140.0, layout="single", layers=1, thickness=15.0,
        initialDensity=0.45, fiberDensity=rho_skel, fiberRadiusUm=3.5,
        route="bottom", gas="methane", carrier="hydrogen", fraction=50.0,
        flow=0.5, temperature=1100.0, pressure=30.0, hours=12.0,
        heatingMode="resistance", solverMode="axisymmetric", gridResolution="fast", macroSteps=2,
        inletOpeningMm=40.0, outletOpeningMm=40.0, inletRadiusMm=0.0, outletRadiusMm=0.0,
        fiberOrientation="planar-xy",
        microstructureModel="m8-laminate-crack", kineticsModel="m3-lh-pathway",
        speciesConvergenceMode="adaptive", speciesRtol=1.0e-3, speciesMaxIterations=40, speciesRelaxation=0.7,
        substepConservationMode="reconcile-outlet",
    ).model_copy(update={"initialDensity": rho0})
    r2 = run_simulation(cfg_p2, [cyl, heater])
    r3 = run_simulation(cfg_p2.model_copy(update={"solverMode": "3d"}), [cyl, heater])
    rho2 = float(r2["frames"][-1]["mean"])
    rho3 = float(r3["frames"][-1]["mean"])
    assert abs(rho2 - rho3) / max(rho2, 1.0e-9) < 0.01, f"2D/3D parity: {rho2:.4f} vs {rho3:.4f}"
    assert r2["diagnostics"]["numericalAudit"]["speciesConvergence"]["failedSteps"] == 0
    assert r3["diagnostics"]["numericalAudit"]["speciesConvergence"]["failedSteps"] == 0

    # Park 3D unheated box exact 1.3400 g/cm3
    park_box = ArrangementObject(
        id="park-box-cold", kind="felt", shape="box", role="porous", material="carbon-felt",
        x=0.0, y=0.0, z=0.0, width=50.0, thickness=15.0, depth=40.0,
    )
    cfg_cold = Config(
        diameter=150.0, height=200.0, layout="single", layers=1, thickness=15.0,
        initialDensity=0.45, fiberDensity=rho_skel, fiberRadiusUm=3.5,
        route="bottom", gas="propane", carrier="nitrogen", fraction=100.0,
        flow=0.10, temperature=900.0, pressure=6.6661, hours=20.0,
        heatingMode="resistance", solverMode="3d", gridResolution="fast", macroSteps=2,
        inletOpeningMm=75.0, outletOpeningMm=75.0, inletRadiusMm=0.0, outletRadiusMm=0.0,
        fiberOrientation="planar-xy",
        microstructureModel="m8-laminate-crack", kineticsModel="m6-propane-pathway",
        speciesConvergenceMode="adaptive", speciesRtol=1.0e-3, speciesMaxIterations=40, speciesRelaxation=0.7,
    ).model_copy(update={"initialDensity": rho0})
    r_cold = run_simulation(cfg_cold, [park_box])
    assert abs(float(r_cold["frames"][-1]["mean"]) - 1.3400) < 1.0e-6
    assert r_cold["diagnostics"]["numericalAudit"]["speciesConvergence"]["failedSteps"] == 0


# ---------------------------------------------------------------------------
# 3. Physical Signatures: Nam 2020 high-P plateau, Park 1994 64-slice & OOW guard
# ---------------------------------------------------------------------------

def test_m8_laminate_nam2020_plateau_and_high_porosity_oow_warning():
    # High-porosity raw carbon felt (eps0 ~ 0.85 > 0.45) emits WINDOW_M8_LAMINATE_HIGH_POROSITY_OOW
    cfg_hi = Config(
        diameter=60.0, height=100.0, layout="single", layers=1, thickness=10.0,
        initialDensity=0.27, fiberDensity=1.80,  # eps0 = 0.85
        gas="methane", carrier="nitrogen", fraction=100.0, flow=0.5,
        temperature=1100.0, pressure=20.0, hours=2.0,
        gridResolution="fast", macroSteps=2,
        microstructureModel="m8-laminate-crack", kineticsModel="m3-lh-pathway",
    )
    res_hi = run_simulation(cfg_hi)
    codes_hi = set(res_hi["validation"]["windowIssueCodes"])
    assert "WINDOW_M8_LAMINATE_CRACK" in codes_hi
    assert "WINDOW_M8_LAMINATE_HIGH_POROSITY_OOW" in codes_hi

    # Nam 2020 blind comparison: m8-laminate-methane cuts >= 60 kPa overshoot >= 60% vs m3-lh-pathway & RMSE < 0.040
    res_nam = run_blind_validation(
        dataset_ids=["nam2020-vast"],
        model_presets=["m3-lh-pathway", "m8-laminate-methane"],
        grid="standard",
    )
    by_preset = {row["modelPreset"]: row for row in res_nam["datasets"][0]["results"]}
    m3_row = by_preset["m3-lh-pathway"]
    m8_row = by_preset["m8-laminate-methane"]
    assert m8_row["failedSteps"] == 0
    assert float(m8_row["allCasesRhoRmseGcm3"]) < 0.040, f"Nam All-9 RMSE={m8_row['allCasesRhoRmseGcm3']}"
    m3_cases = {c["caseId"]: c for c in m3_row["cases"]}
    m8_cases = {c["caseId"]: c for c in m8_row["cases"]}
    for cid in ("C4-P60.0-T1100", "C5-P93.3-T1100"):
        err_m3 = abs(m3_cases[cid]["rhoPred"] - m3_cases[cid]["rhoExp"])
        err_m8 = abs(m8_cases[cid]["rhoPred"] - m8_cases[cid]["rhoExp"])
        assert err_m8 <= 0.40 * err_m3, f"{cid}: expected >=60% overshoot cut ({err_m3:.4f} -> {err_m8:.4f})"

    # Park 1994 with m8-laminate-crack + legacy kinetics: 64-slice dSC RMSE < 0.08 & Spearman r > 0.80
    from backend.cvi_sim.blind_validation import _eval_park1994

    park_custom = _eval_park1994(
        [
            {
                "id": "m8-laminate-legacy",
                "label": "M8 Laminate + Legacy",
                "microstructureModel": "m8-laminate-crack",
                "kineticsModel": "legacy",
                "wallReactionMode": "off",
                "supportedGases": ["propane"],
            }
        ],
        grid="standard",
    )
    p_row = park_custom["results"][0]
    assert p_row["failedSteps"] == 0
    assert float(p_row["surfMinusCoreRmseGcm3"]) < 0.08, f"Park dSC RMSE={p_row['surfMinusCoreRmseGcm3']}"
    assert float(p_row["spearmanRankRho"]) > 0.80, f"Park Spearman r={p_row['spearmanRankRho']}"


# ---------------------------------------------------------------------------
# 4. Guards, CVI-7/1 Exclusion & Bit-Exact M0_CVI7_BASELINE Invariance
# ---------------------------------------------------------------------------

def test_m8_laminate_guards_cvi7_exclusion_and_bit_exact_baseline():
    # Reject two-scale and OpenFOAM
    with pytest.raises(ValueError, match="m8-laminate-crack"):
        Config(microstructureModel="m8-laminate-crack", couplingMode="two-scale")
    with pytest.raises(ValueError, match="m8-laminate-crack"):
        Config(microstructureModel="m8-laminate-crack", solverEngine="openfoam-cantera")
    with tempfile.TemporaryDirectory() as tmpdir:
        with pytest.raises(ValueError, match="OpenFOAM"):
            generate_openfoam_case(Config(microstructureModel="m8-laminate-crack"), None, Path(tmpdir))

    # Cache-key isolation
    c_leg = Config(microstructureModel="legacy")
    c_lam = Config(microstructureModel="m8-laminate-crack")
    assert make_cache_key(c_leg, None) != make_cache_key(c_lam, None)

    # CVI-7/1 with m8-laminate-crack is excluded from fixed scorecard
    m8_trial = run_quantitative_benchmarks(
        BenchmarkRunRequest(
            caseIds=["benzinger1999-felt-i"],
            microstructureModel="m8-laminate-crack",
        )
    )
    assert m8_trial["scorecard"] is None
    assert m8_trial["interpretationCode"] == "BENCHMARK_INTERP_M8_TRIAL"

    # Bit-exact 0.0 invariance on fixed CVI-7/1 baseline
    fixed = run_quantitative_benchmarks(BenchmarkRunRequest(includeFlowSensitivity=False))
    assert fixed["scorecard"] is not None
    sc = fixed["scorecard"]["metrics"]
    for key, ref_val in M0_CVI7_BASELINE.items():
        diff = abs(float(sc[key]["value"]) - ref_val)
        assert diff == 0.0, f"CVI-7/1 drift on {key}: got {sc[key]['value']} vs {ref_val}"


# ---------------------------------------------------------------------------
# 5. Track 1 Blind Catalog (8 Datasets / 17 Presets) + Live Runs + Bilingual API
# ---------------------------------------------------------------------------

def test_m8_blind_catalog_17_presets_burgio_sohda98_and_bilingual_api():
    assert len(BLIND_DATASETS) == 8
    assert len(FROZEN_BLIND_MODEL_PRESETS) == 17

    # BlindValidationRequest accepts all 17 presets cleanly (no 422 max_length error)
    req_all = BlindValidationRequest(
        datasetIds=list(BLIND_DATASETS.keys()),
        modelPresets=list(FROZEN_BLIND_MODEL_PRESETS.keys()),
        grid="fast",
    )
    assert len(req_all.modelPresets or []) == 17

    client = TestClient(app)

    # Catalog in EN: 0 CJK, exact 8 datasets / 17 presets / 55-38-36-138-86-15 ledger
    cat_en_resp = client.get("/api/validation/blind-catalog", headers={"Accept-Language": "en"})
    assert cat_en_resp.status_code == 200
    assert cat_en_resp.headers.get("content-language") == "en"
    cat_en = cat_en_resp.json()
    _assert_no_cjk(cat_en, context="m8-blind-catalog-en")
    assert cat_en["datasetCount"] == 8
    assert len(cat_en["frozenModelPresets"]) == 17

    ds_map = {d["sourceId"]: d for d in cat_en["datasets"]}
    assert "burgio2014-enea-pilot-methane" in ds_map
    assert "sohda1998-tanso-part2-gap-flow" in ds_map
    burgio = ds_map["burgio2014-enea-pilot-methane"]
    assert burgio["doi"] == "10.3221/IGF-ESIS.30.10"
    assert burgio["labLineage"] == "independent-lab"
    assert burgio["digitizedFlag"] is False
    assert burgio["caseCount"] == 3 and burgio["spatialReadingCount"] == 6
    assert "preform_dims_from_ref10" in burgio["caveatTags"]
    assert "fig6_he_skeletal_density_not_bulk" in burgio["caveatTags"]

    sohda98 = ds_map["sohda1998-tanso-part2-gap-flow"]
    assert sohda98["doi"] == "10.7209/tanso.1998.109"
    assert sohda98["labLineage"] == "same-lab-extension"
    assert sohda98["digitizedFlag"] is True
    assert sohda98["caseCount"] == 7 and sohda98["spatialReadingCount"] == 7

    gl = cat_en["gapLedger"]
    assert gl["cumulativeCases"] == 55
    assert gl["independentLabCases"] == 38
    assert gl["fibrousIndependentCases"] == 36
    assert gl["cumulativeSpatialReadings"] == 138
    assert gl["fibrousSpatialReadings"] == 86
    assert gl["propaneCases"] == 15
    targets = {t["id"]: t for t in gl["targets"]}
    assert targets["large_tube_experimental"]["status"] == "pilot-met"
    assert targets["large_tube_experimental"]["achieved"] == 3
    assert targets["multilayer_furnace"]["status"] == "open" and targets["multilayer_furnace"]["achieved"] == 0
    assert targets["industrial_blind"]["status"] == "open" and targets["industrial_blind"]["required"] == 10

    # Catalog in ZH: localizes all 5 M8 preset labels & gap ledger without mutating module constants
    cat_zh_resp = client.get("/api/validation/blind-catalog", headers={"Accept-Language": "zh-CN"})
    assert cat_zh_resp.status_code == 200
    cat_zh = cat_zh_resp.json()
    zh_labels = {p["id"]: p["label"] for p in cat_zh["frozenModelPresets"]}
    for pid in (
        "m8-propane-pah",
        "m8-dual-scale-propane-pah",
        "m8-dual-scale-propane-pah-wall",
        "m8-laminate-methane",
        "m8-laminate-propane-pah",
    ):
        assert CJK_RE.search(zh_labels[pid]) is not None, f"Missing ZH label for {pid}"
        assert CJK_RE.search(FROZEN_BLIND_MODEL_PRESETS[pid]["label"]) is None
    assert CJK_RE.search(INDEPENDENT_GT_GAP_LEDGER["targets"][4]["detail"]) is None

    # Live fast blind runs on BOTH new datasets (including propane preset auto-skip)
    run_en = client.post(
        "/api/validation/blind",
        headers={"Accept-Language": "en"},
        json={
            "datasetIds": ["burgio2014-enea-pilot-methane", "sohda1998-tanso-part2-gap-flow"],
            "modelPresets": ["m3-lh-pathway", "m7-high-t-pah-soot-wall", "m8-laminate-propane-pah"],
            "grid": "fast",
        },
    )
    assert run_en.status_code == 200, run_en.text
    body_run = run_en.json()
    _assert_no_cjk(body_run, context="m8-blind-run-en")
    for ds_id, expected_cases in (("burgio2014-enea-pilot-methane", 3), ("sohda1998-tanso-part2-gap-flow", 7)):
        ds_res = body_run["results"][ds_id]
        rows_by_p = {r["modelPreset"]: r for r in ds_res["results"]}
        for active_p in ("m3-lh-pathway", "m7-high-t-pah-soot-wall"):
            assert rows_by_p[active_p]["skipped"] is False
            assert rows_by_p[active_p]["failedSteps"] == 0
            assert len(rows_by_p[active_p]["cases"]) == expected_cases
        assert rows_by_p["m8-laminate-propane-pah"]["skipped"] is True
        assert rows_by_p["m8-laminate-propane-pah"]["skipCode"] == "PRESET_PROPANE_ONLY"

    # Regression guard for peer-review P0 (_eval_sohda1998 9mm gap GAS cell probe) & P1 (_eval_burgio2014 fast O/I > 1)
    sohda98_m7 = {r["modelPreset"]: r for r in body_run["results"]["sohda1998-tanso-part2-gap-flow"]["results"]}["m7-high-t-pah-soot-wall"]
    sohda98_cases = {c["caseId"]: c for c in sohda98_m7["cases"]}
    assert sohda98_cases["G9-10Torr"]["predCenterRateUmH"] > 0.0, f"G9-10Torr probed solid cell: {sohda98_cases['G9-10Torr']}"
    assert sohda98_cases["G9-20Torr"]["predCenterRateUmH"] > 0.0, f"G9-20Torr probed solid cell: {sohda98_cases['G9-20Torr']}"
    ratio_15_9 = float(sohda98_m7["pred10TorrRatio15Over9"])
    assert 0.2 < ratio_15_9 < 10.0, f"Unphysical 15mm/9mm 10Torr ratio: {ratio_15_9}"

    burgio_m3 = {r["modelPreset"]: r for r in body_run["results"]["burgio2014-enea-pilot-methane"]["results"]}["m3-lh-pathway"]
    burgio_cvi3 = {c["caseId"]: c for c in burgio_m3["cases"]}["CVI3"]
    assert burgio_cvi3["predOuterUmH"] > burgio_cvi3["predInnerUmH"], f"Burgio fast CVI3 O/I collapsed: {burgio_cvi3}"

    # EN/ZH simulation with high-porosity warning & error translation
    sim_hi_payload = {
        "config": Config(
            diameter=60.0, height=100.0, layout="single", layers=1, thickness=10.0,
            initialDensity=0.27, fiberDensity=1.80,
            gas="methane", carrier="nitrogen", fraction=100.0, flow=0.5,
            temperature=1100.0, pressure=20.0, hours=2.0,
            gridResolution="fast", macroSteps=2,
            microstructureModel="m8-laminate-crack", kineticsModel="m3-lh-pathway",
        ).model_dump(),
    }
    sim_en = client.post("/api/simulate", json=sim_hi_payload, headers={"Accept-Language": "en"})
    assert sim_en.status_code == 200
    _assert_no_cjk(sim_en.json(), allow_canonical_sensors=True, context="m8-laminate-sim-en")
    assert "WINDOW_M8_LAMINATE_HIGH_POROSITY_OOW" in sim_en.json()["validation"]["windowIssueCodes"]

    err_en = client.post(
        "/api/simulate",
        json={"config": {**sim_hi_payload["config"], "couplingMode": "two-scale"}},
        headers={"Accept-Language": "en"},
    )
    assert err_en.status_code == 422
    _assert_no_cjk(err_en.json(), context="m8-laminate-err-en")

    # Conditional initialDensity unlock (<= 1.85 g/cm3 for m8-laminate-crack; <= 0.60 otherwise)
    cfg_dense_ok = Config(
        diameter=80.0, height=120.0, layout="single", layers=1, thickness=15.0,
        initialDensity=1.34, fiberDensity=1.8457,
        gas="propane", carrier="nitrogen", fraction=100.0, flow=0.10,
        temperature=1050.0, pressure=5.0, hours=2.0,
        gridResolution="fast", macroSteps=2,
        microstructureModel="m8-laminate-crack", kineticsModel="m8-propane-pah",
    )
    assert cfg_dense_ok.initialDensity == 1.34
    err_dense = client.post(
        "/api/simulate",
        json={"config": {**cfg_dense_ok.model_dump(), "microstructureModel": "legacy", "kineticsModel": "legacy"}},
        headers={"Accept-Language": "en"},
    )
    assert err_dense.status_code == 422
    _assert_no_cjk(err_dense.json(), context="m8-laminate-dense-err-en")
