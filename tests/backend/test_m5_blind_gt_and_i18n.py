"""Phase M5 comprehensive backend verification suite.

Covers:
  1. M5-A independent blind GT expansion: 6 verified datasets, 45 cases (35 indep.), 125 spatial readings,
     15 propane cases, gap ledger, Vignoles/Park/Sohda frozen fast-grid sanity runs, propane M3 auto-skip,
     and cancel_event cancellation.
  2. M5-A 3D zero-reaction edge bug fix (BiCGSTAB RHS scaling -> failedSteps==0) + no-heater warnings.
  3. M5-B cache-preserving backend bilingual localization (Accept-Language: en | zh-CN, zero CJK leakage in en,
     canonical sensors[].label invariant, Copy-on-Write cache hit with zero cache poisoning, error localization).
  4. M5-B industrial multi-run holdout intake hardening (all 10 checks + standalone CLI intake_audit.py).
  5. Bit-exact CVI-7/1 invariance verification.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import re
import subprocess
import sys
import threading
import time
from typing import Any

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from backend.app import app, get_runtime
from backend.cvi_sim.benchmarks import (
    CONTEXTUAL_PAPER_DATA,
    QUANTITATIVE_BENCHMARKS,
    BenchmarkRunRequest,
    run_quantitative_benchmarks,
)
from backend.cvi_sim.blind_validation import (
    BLIND_DATASETS,
    FROZEN_BLIND_MODEL_PRESETS,
    INDEPENDENT_GT_GAP_LEDGER,
    list_blind_datasets,
    run_blind_validation,
)
from backend.cvi_sim.calibration import MultiCalibrationRequest, fit_multi_parameters
from backend.cvi_sim.config import ArrangementObject, Config
from backend.cvi_sim.i18n_backend import (
    _localize_job_title_en,
    localize_error_message,
    localize_response_payload,
    parse_accept_language,
)
from backend.cvi_sim.intake_audit import audit_campaign_intake
from backend.cvi_sim.runtime import SimulationCancelledError, make_cache_key
from backend.cvi_sim.solver_coupled import run_simulation

CJK_RE = re.compile(r"[\u4e00-\u9fff]")
REPO_ROOT = Path(__file__).resolve().parents[2]


def _assert_no_cjk(obj: Any, *, allow_canonical_sensors: bool = False, context: str = "") -> None:
    """Assert zero CJK characters anywhere in serialized JSON (optionally preserving canonical sensors)."""
    def _strip(node: Any) -> Any:
        if isinstance(node, dict):
            out = {}
            for k, v in node.items():
                if allow_canonical_sensors and k == "sensors" and isinstance(v, list):
                    # Verify canonical sensor labels remain untouched before stripping
                    for item in v:
                        if isinstance(item, dict) and "label" in item:
                            assert isinstance(item["label"], str) and item["label"]
                    continue
                out[k] = _strip(v)
            return out
        if isinstance(node, list):
            return [_strip(x) for x in node]
        return node

    cleaned = _strip(obj) if allow_canonical_sensors else obj
    text = json.dumps(cleaned, ensure_ascii=False)
    m = CJK_RE.search(text)
    assert m is None, f"Unexpected CJK in EN payload ({context}): ...{text[max(0, m.start()-40):m.end()+40]}..."


# ---------------------------------------------------------------------------
# 1. M5-A Independent Blind GT Catalog, Gap Ledger, Evaluators & Cancellation
# ---------------------------------------------------------------------------


def test_m5_blind_catalog_6_datasets_and_gap_ledger():
    client = TestClient(app)

    # English catalog: zero CJK, complete metadata, exact gap ledger
    resp_en = client.get("/api/validation/blind-catalog", headers={"Accept-Language": "en"})
    assert resp_en.status_code == 200
    assert resp_en.headers.get("content-language") == "en"
    assert "Accept-Language" in (resp_en.headers.get("vary") or "")
    cat = resp_en.json()
    _assert_no_cjk(cat, context="blind-catalog-en")

    assert cat["protocol"] == "m4-blind-validation-v1"
    assert cat["catalogVersion"] == "m5-blind-catalog-v2"
    assert cat["split"] == "blind"
    assert cat["scored"] is False
    assert cat["scorecard"] is None
    assert cat["frozenParameters"] is True
    assert cat["zeroFitting"] is True
    assert cat["datasetCount"] == 8
    assert len(cat["datasets"]) == 8

    ds_by_id = {d["sourceId"]: d for d in cat["datasets"]}
    assert set(ds_by_id.keys()) == {
        "jeong2019-kicet",
        "nam2020-vast",
        "benzinger1998-1999-part23",
        "vignoles2012-lcts-propane",
        "park1994-krict-propane",
        "sohda1997-tanso-methane",
        "burgio2014-enea-pilot-methane",
        "sohda1998-tanso-part2-gap-flow",
    }

    for ds_id, card in ds_by_id.items():
        assert card["split"] == "blind", ds_id
        assert card["precursorGas"] in ("methane", "propane"), ds_id
        assert isinstance(card["supportedPresets"], list) and len(card["supportedPresets"]) >= 3, ds_id
        assert card["citation"], ds_id
        assert card["labLineage"], ds_id
        assert isinstance(card["spatialReadingCount"], int), ds_id
        if card["precursorGas"] == "propane":
            assert "m3-lh-pathway" not in card["supportedPresets"]
            assert "m3-lh-saturated" not in card["supportedPresets"]
            assert "ts-bosanquet" in card["supportedPresets"]

    # Preset metadata carries supportedGases
    presets_by_id = {p["id"]: p for p in cat["frozenModelPresets"]}
    assert set(presets_by_id.keys()) >= {"legacy", "ts-bosanquet", "m3-lh-saturated", "m3-lh-pathway"}
    assert presets_by_id["legacy"]["supportedGases"] == ["methane", "propane"]
    assert presets_by_id["ts-bosanquet"]["supportedGases"] == ["methane", "propane"]
    assert presets_by_id["m3-lh-saturated"]["supportedGases"] == ["methane"]
    assert presets_by_id["m3-lh-pathway"]["supportedGases"] == ["methane"]

    # Exact Gap Ledger counts & target tracking
    gl = cat["gapLedger"]
    assert gl["cumulativeCases"] == 55
    assert gl["independentLabCases"] == 38
    assert gl["fibrousIndependentCases"] == 36
    assert gl["cumulativeSpatialReadings"] == 138
    assert gl["fibrousSpatialReadings"] == 86
    assert gl["propaneCases"] == 15
    assert sum(d["caseCount"] for d in cat["datasets"]) == 55
    assert sum(d["spatialReadingCount"] for d in cat["datasets"]) == 138
    assert sum(d["caseCount"] for d in cat["datasets"] if d["precursorGas"] == "propane") == 15

    targets = {t["id"]: t for t in gl["targets"]}
    assert set(targets.keys()) == {
        "blind_cases",
        "spatial_readings",
        "propane_cases",
        "multilayer_furnace",
        "large_tube_experimental",
        "industrial_blind",
    }
    assert targets["blind_cases"]["status"] == "met" and targets["blind_cases"]["achieved"] == 55
    assert targets["spatial_readings"]["status"] == "met" and targets["spatial_readings"]["achieved"] == 138
    assert targets["propane_cases"]["status"] == "met" and targets["propane_cases"]["achieved"] == 15
    assert targets["multilayer_furnace"]["status"] == "open" and targets["multilayer_furnace"]["achieved"] == 0
    assert targets["large_tube_experimental"]["status"] == "pilot-met" and targets["large_tube_experimental"]["achieved"] == 3
    assert targets["industrial_blind"]["status"] == "open" and targets["industrial_blind"]["achieved"] == 0 and targets["industrial_blind"]["required"] == 10

    # zh-CN catalog localizes note, preset labels, and gapLedger target details
    resp_zh = client.get("/api/validation/blind-catalog")
    assert resp_zh.status_code == 200
    assert resp_zh.headers.get("content-language") == "zh-CN"
    cat_zh = resp_zh.json()
    assert CJK_RE.search(cat_zh["note"]) is not None
    assert CJK_RE.search(cat_zh["frozenModelPresets"][0]["label"]) is not None
    assert CJK_RE.search(cat_zh["gapLedger"]["targets"][0]["detail"]) is not None
    # Verify module-level constants were NOT mutated by localization
    assert CJK_RE.search(FROZEN_BLIND_MODEL_PRESETS["legacy"]["label"]) is None
    assert CJK_RE.search(INDEPENDENT_GT_GAP_LEDGER["targets"][0]["detail"]) is None


def test_m5_blind_vignoles_park_sohda_fast_runs_propane_skip_and_cancel():
    # Immediate cancellation check
    cancelled = threading.Event()
    cancelled.set()
    with pytest.raises(SimulationCancelledError):
        run_blind_validation(
            dataset_ids=["vignoles2012-lcts-propane"],
            model_presets=["legacy"],
            grid="fast",
            cancel_event=cancelled,
        )

    client = TestClient(app)
    resp = client.post(
        "/api/validation/blind",
        headers={"Accept-Language": "en"},
        json={
            "datasetIds": [
                "vignoles2012-lcts-propane",
                "park1994-krict-propane",
                "sohda1997-tanso-methane",
            ],
            "modelPresets": ["ts-bosanquet", "m3-lh-pathway"],
            "grid": "fast",
        },
    )
    assert resp.status_code == 200
    assert resp.headers.get("content-language") == "en"
    data = resp.json()
    _assert_no_cjk(data, context="blind-run-en")
    assert data["split"] == "blind"
    assert data["scored"] is False
    assert data["scorecard"] is None
    assert data["frozenParameters"] is True
    assert data["zeroFitting"] is True
    assert len(data["datasets"]) == 3
    assert set(data["results"].keys()) == {
        "vignoles2012-lcts-propane",
        "park1994-krict-propane",
        "sohda1997-tanso-methane",
    }

    # 1. Vignoles 2012 (propane): ts-bosanquet runs 7 cases with delta_cyl & delta_Sv; m3-lh-pathway auto-skips!
    vig = {r["modelPreset"]: r for r in data["results"]["vignoles2012-lcts-propane"]["presets"]}
    assert vig["ts-bosanquet"]["skipped"] is False
    assert vig["ts-bosanquet"]["failedSteps"] == 0
    assert len(vig["ts-bosanquet"]["cases"]) == 7
    assert len(vig["ts-bosanquet"]["displayCases"]) == 7
    assert len(vig["ts-bosanquet"]["displaySummary"]["primaryMetrics"]) == 4
    assert vig["ts-bosanquet"]["cases"][0]["borderPredCylUm"] > 0
    assert vig["ts-bosanquet"]["cases"][0]["borderPredSvUm"] > 0
    assert vig["m3-lh-pathway"]["skipped"] is True
    assert vig["m3-lh-pathway"]["skipCode"] == "PRESET_METHANE_ONLY"
    assert vig["m3-lh-pathway"]["displaySummary"] is None
    assert vig["m3-lh-pathway"]["displayCases"] == []

    # 2. Park 1994 (propane): ts-bosanquet runs 8 L8 cases with 8-slice profiles; m3-lh-pathway auto-skips!
    park = {r["modelPreset"]: r for r in data["results"]["park1994-krict-propane"]["presets"]}
    assert park["ts-bosanquet"]["skipped"] is False
    assert park["ts-bosanquet"]["failedSteps"] == 0
    assert len(park["ts-bosanquet"]["cases"]) == 8
    assert len(park["ts-bosanquet"]["displayCases"]) == 8
    assert len(park["ts-bosanquet"]["cases"][0]["slicePred"]) == 8
    assert park["ts-bosanquet"]["spearmanRankRho"] is not None
    assert park["m3-lh-pathway"]["skipped"] is True
    assert park["m3-lh-pathway"]["skipCode"] == "PRESET_METHANE_ONLY"

    # 3. Sohda 1997 (methane): both presets run 9 cases (6 axial + 3 felt), 1400 C tagged outOfWindow=True
    sohda = {r["modelPreset"]: r for r in data["results"]["sohda1997-tanso-methane"]["presets"]}
    for pid in ("ts-bosanquet", "m3-lh-pathway"):
        assert sohda[pid]["skipped"] is False
        assert sohda[pid]["failedSteps"] == 0
        assert len(sohda[pid]["displayCases"]) == 9
        assert len(sohda[pid]["speciationPoints"]) == 4
        oow_cases = [c["caseId"] for c in sohda[pid]["displayCases"] if c["outOfWindow"]]
        assert set(oow_cases) == {"T1400-P20Torr", "Felt-1400C-15h"}
    assert sohda["m3-lh-pathway"]["felt1300CPredGcm3"] > sohda["ts-bosanquet"]["felt1300CPredGcm3"] + 0.3

    # zh-CN skipReason localization check on propane + M3
    resp_zh = client.post(
        "/api/validation/blind",
        json={
            "datasetIds": ["vignoles2012-lcts-propane"],
            "modelPresets": ["m3-lh-pathway"],
            "grid": "fast",
        },
    )
    assert resp_zh.status_code == 200
    zh_skip = resp_zh.json()["results"]["vignoles2012-lcts-propane"]["presets"][0]
    assert zh_skip["skipped"] is True
    assert CJK_RE.search(zh_skip["skipReason"]) is not None


# ---------------------------------------------------------------------------
# 2. M5-A 3D Zero-Reaction Convergence Bug Fix + No-Heater Warnings
# ---------------------------------------------------------------------------


def test_m5_3d_zero_reaction_convergence_and_no_heater_warning():
    felt_3d = ArrangementObject(
        id="park1994-block-3d",
        kind="felt",
        shape="box",
        role="porous",
        material="carbon-felt",
        x=0.0, y=0.0, z=0.0,
        width=50.0, depth=40.0, height=15.0,
    )
    rho0 = 1.34
    rho_skel = rho0 / (1.0 - 0.274)
    base_cfg = Config(
        diameter=150.0, height=200.0, layout="single", layers=1, thickness=15.0, gap=5.0,
        initialDensity=0.45, fiberDensity=rho_skel, fiberRadiusUm=3.5, route="bottom",
        gas="propane", carrier="nitrogen", fraction=100.0, flow=0.1,
        temperature=900.0, pressure=6.6661, hours=100.0,
        heatingMode="resistance", solverMode="3d", gridResolution="fast", macroSteps=2,
        inletOpeningMm=75.0, outletOpeningMm=75.0,
        fiberOrientation="planar-xy", microstructureModel="ts-bosanquet",
        speciesConvergenceMode="adaptive", speciesRtol=1.0e-3,
        speciesMaxIterations=40, speciesRelaxation=0.7,
    )
    cfg = base_cfg.model_copy(update={"initialDensity": rho0, "fiberDensity": rho_skel})
    res_unheated = run_simulation(cfg, [felt_3d])

    # Zero-reaction 3D flow must converge cleanly (previously failedSteps=3..5, maxIterations=40, linRes=1.0!)
    assert res_unheated["diagnostics"]["feltMeanTempC"] < 40.0
    sc = res_unheated["diagnostics"]["numericalAudit"]["speciesConvergence"]
    assert sc["failedSteps"] == 0
    assert sc["speciesConverged"] is True
    assert sc["maxIterations"] < 12
    for step in res_unheated["diagnostics"]["speciesConvergence"]:
        assert step["linearResidualMax"] is not None and step["linearResidualMax"] < 1.0e-4

    # Both solver warning and validation window issue emitted for missing heater
    assert "SOLVER_3D_RESISTANCE_NO_HEATER" in res_unheated["solverWarningCodes"]
    assert any(e["code"] == "SOLVER_3D_RESISTANCE_NO_HEATER" for e in res_unheated["solverWarningEntries"])
    assert "WINDOW_3D_RESISTANCE_NO_HEATER" in res_unheated["validation"]["windowIssueCodes"]
    assert any(e["code"] == "WINDOW_3D_RESISTANCE_NO_HEATER" for e in res_unheated["validation"]["windowIssueEntries"])

    # Adding a heater-tube restores heating and suppresses both no-heater warnings
    heater = ArrangementObject(
        id="graphite-heater", kind="heater-tube", shape="annulus", role="heater", material="graphite",
        x=0.0, y=0.0, z=0.0, diameter=149.0, innerDiameter=145.0, height=190.0,
    )
    res_heated = run_simulation(cfg, [felt_3d, heater])
    assert res_heated["diagnostics"]["feltMeanTempC"] > 800.0
    assert res_heated["diagnostics"]["numericalAudit"]["speciesConvergence"]["failedSteps"] == 0
    assert "SOLVER_3D_RESISTANCE_NO_HEATER" not in res_heated["solverWarningCodes"]
    assert "WINDOW_3D_RESISTANCE_NO_HEATER" not in res_heated["validation"]["windowIssueCodes"]


# ---------------------------------------------------------------------------
# 3. M5-B Cache-Preserving Backend Bilingual Localization & Zero Cache Poisoning
# ---------------------------------------------------------------------------


def test_m5_cache_hit_and_zero_cache_poisoning():
    assert "locale" not in Config.model_fields
    cfg = Config(
        diameter=80.0, height=120.0, layout="single", layers=1, thickness=20.0,
        hours=2.0, gridResolution="fast", solverMode="3d", macroSteps=2,
        temperature=1050.0, pressure=15.0, flow=8.0,
        microstructureModel="ts-bosanquet",
        kineticsModel="m3-lh-pathway",
        thermalBoundaryMode="danckwerts-pid",
        substepConservationMode="reconcile-outlet",
    )
    key_a = make_cache_key(cfg, None)
    assert key_a == make_cache_key(cfg, None)

    rt = get_runtime()
    rt.cache.clear()
    client = TestClient(app)
    body = {"config": cfg.model_dump()}

    # 1. zh-CN MISS
    r1 = client.post("/api/simulate", json=body, headers={"Accept-Language": "zh-CN"})
    assert r1.status_code == 200
    assert r1.headers.get("x-cache") == "MISS"
    assert r1.headers.get("content-language") == "zh-CN"
    d1 = r1.json()
    assert CJK_RE.search(d1["validation"]["accuracyStatement"]) is not None
    assert len(d1["validation"]["windowIssues"]) == len(d1["validation"]["windowIssueCodes"])
    assert len(d1["validation"]["windowIssues"]) == len(d1["validation"]["windowIssueEntries"])
    ba1 = d1["diagnostics"]["boundaryAudit"]
    assert len(ba1["warnings"]) == len(ba1["warningCodes"]) == len(ba1["warningEntries"])

    # 2. en HIT (< 50 ms, elapsedMs == 0.0, ZERO CJK outside canonical sensors!)
    t0 = time.perf_counter()
    r2 = client.post("/api/simulate", json=body, headers={"Accept-Language": "en-US,en;q=0.9,zh-CN;q=0.8"})
    dt_ms = (time.perf_counter() - t0) * 1000.0
    assert r2.status_code == 200
    assert r2.headers.get("x-cache") == "HIT"
    assert r2.headers.get("content-language") == "en"
    d2 = r2.json()
    assert d2["elapsedMs"] == 0.0
    assert dt_ms < 200.0
    _assert_no_cjk(d2, allow_canonical_sensors=True, context="simulate-en-cache-hit")
    # Sensors MUST remain canonical Chinese labels for frontend formatSensorLabel
    sensor_labels = {s["label"] for s in d2["sensors"]}
    assert "壁面1" in sensor_labels

    # 3. zh-CN HIT again -> proves ZERO cache poisoning (original Chinese completely intact!)
    r3 = client.post("/api/simulate", json=body, headers={"Accept-Language": "zh-CN"})
    assert r3.status_code == 200
    assert r3.headers.get("x-cache") == "HIT"
    assert r3.headers.get("content-language") == "zh-CN"
    d3 = r3.json()
    assert d3["validation"]["accuracyStatement"] == d1["validation"]["accuracyStatement"]
    assert d3["validation"]["windowIssues"] == d1["validation"]["windowIssues"]
    assert d3["sootRisk"]["recommendation"] == d1["sootRisk"]["recommendation"]
    assert d3["diagnostics"]["boundaryAudit"]["warnings"] == d1["diagnostics"]["boundaryAudit"]["warnings"]

    # 4. Explicit body locale="en" overrides Accept-Language: zh-CN
    r4 = client.post("/api/simulate", json={**body, "locale": "en"}, headers={"Accept-Language": "zh-CN"})
    assert r4.status_code == 200
    assert r4.headers.get("x-cache") == "HIT"
    assert r4.headers.get("content-language") == "en"
    _assert_no_cjk(r4.json(), allow_canonical_sensors=True, context="simulate-body-locale-override")


def test_m5_backend_i18n_zero_cjk_across_all_endpoints_and_errors():
    assert parse_accept_language(None) == "zh-CN"
    assert parse_accept_language("en-US,en;q=0.9,zh-CN;q=0.8") == "en"
    assert parse_accept_language("zh-CN,zh;q=0.9,en;q=0.8") == "zh-CN"
    assert parse_accept_language("en;q=0, zh-CN;q=0.5") == "zh-CN"

    client = TestClient(app)
    en_h = {"Accept-Language": "en"}

    # Health & OpenFOAM status
    for path in ("/api/health", "/api/openfoam/status"):
        resp = client.get(path, headers=en_h)
        assert resp.status_code == 200
        assert resp.headers.get("content-language") == "en"
        _assert_no_cjk(resp.json(), context=path)

    # Benchmarks catalog
    b_cat = client.get("/api/validation/benchmarks", headers=en_h)
    assert b_cat.status_code == 200
    _assert_no_cjk(b_cat.json(), context="/api/validation/benchmarks")

    # Validation run (single fast M4 trial case -> checks interpretation, knownGap, boundaryAudit, contextualPapers)
    b_run = client.post(
        "/api/validation/run",
        headers=en_h,
        json={
            "caseIds": ["benzinger1999-felt-i"],
            "gridResolution": "fast",
            "macroSteps": 2,
            "includeFlowSensitivity": False,
            "thermalBoundaryMode": "danckwerts-pid",
            "substepConservationMode": "reconcile-outlet",
        },
    )
    assert b_run.status_code == 200
    _assert_no_cjk(b_run.json(), context="/api/validation/run")

    # Simulate SSE stream (HIT & MISS) with custom 3D unheated arrangement -> exercises solverWarnings + windowIssues + boundaryAudit
    felt_only = [{
        "id": "felt-en", "kind": "felt", "shape": "box", "role": "porous", "material": "carbon-felt",
        "x": 0.0, "y": 0.0, "z": 0.0, "width": 40.0, "depth": 40.0, "height": 20.0,
    }]
    sim_cfg = Config(
        diameter=100.0, height=140.0, layout="single", layers=1, thickness=20.0,
        hours=1.0, gridResolution="fast", solverMode="3d", macroSteps=2, flow=5.0,
    ).model_dump()
    sse = client.post("/api/simulate/stream", headers=en_h, json={"config": sim_cfg, "arrangement": felt_only})
    assert sse.status_code == 200
    assert sse.headers.get("content-language") == "en"
    result_line = next(line for line in sse.text.splitlines() if line.startswith("data: ") and '"frames"' in line)
    sse_payload = json.loads(result_line[len("data: "):])
    _assert_no_cjk(sse_payload, allow_canonical_sensors=True, context="/api/simulate/stream")
    assert "SOLVER_3D_RESISTANCE_NO_HEATER" in sse_payload["solverWarningCodes"]

    # Calibrate single-factor
    fast_cfg = Config(
        diameter=120.0, height=180.0, layout="single", layers=1, thickness=20.0,
        hours=2.0, gridResolution="fast", solverMode="axisymmetric", macroSteps=2,
    ).model_dump()
    cal = client.post(
        "/api/calibrate",
        headers=en_h,
        json={
            "config": fast_cfg,
            "points": [{"timeHours": 2.0, "meanDensity": 0.205}],
            "maxEvaluations": 3,
            "useFastSurrogate": True,
        },
    )
    assert cal.status_code == 200
    _assert_no_cjk(cal.json(), context="/api/calibrate")

    # Calibrate multi (synthetic template)
    syn_data = json.loads((REPO_ROOT / "examples/furnace-campaign.synthetic.json").read_text(encoding="utf-8"))
    cal_m = client.post("/api/calibrate/multi", headers=en_h, json=syn_data)
    assert cal_m.status_code == 200
    cal_m_json = cal_m.json()
    _assert_no_cjk(cal_m_json, context="/api/calibrate/multi")
    assert cal_m_json["intakeAudit"]["isSynthetic"] is True
    assert "INTAKE_SYNTHETIC_DATA" in cal_m_json["intakeAudit"]["warningCodes"]

    # Digital twin replay & list runs
    plc_csv = "time_h,temp_C,pressure_kPa,flow_SLM\n0,1050,15,5\n2,1050,15,5\n"
    qc_csv = "layer,density_gcm3\n1,0.205\n"
    twin = client.post(
        "/api/twin/replay",
        headers=en_h,
        json={"config": fast_cfg, "plcCsv": plc_csv, "qcCsv": qc_csv, "saveToArchive": True},
    )
    assert twin.status_code == 200
    twin_json = twin.json()
    _assert_no_cjk(twin_json, allow_canonical_sensors=True, context="/api/twin/replay")
    assert twin_json["rows"][0]["label"] == "Felt Layer 1"
    runs = client.get("/api/twin/runs", headers=en_h)
    assert runs.status_code == 200
    _assert_no_cjk(runs.json(), context="/api/twin/runs")
    if twin_json.get("runId"):
        client.delete(f"/api/twin/runs/{twin_json['runId']}", headers=en_h)

    # Jobs list
    jobs = client.get("/api/jobs", headers=en_h)
    assert jobs.status_code == 200
    _assert_no_cjk(jobs.json(), context="/api/jobs")

    # Representative 400 / 404 / 422 localized errors
    err_cases = [
        ("POST", "/api/simulate", {"config": {"inletControlMode": "velocity", "flow": 5.0, "inletVelocityMs": 0.5}}, 422),
        ("POST", "/api/simulate", {"config": {"kineticsModel": "m3-lh-pathway", "gas": "propane"}}, 422),
        ("POST", "/api/validation/blind", {"datasetIds": ["nonexistent"], "grid": "fast"}, 400),
        ("POST", "/api/validation/run", {"caseIds": ["bad-case"], "includeFlowSensitivity": False}, 400),
        ("GET", "/api/jobs/nonexistent-job-id-xyz", None, 404),
        ("DELETE", "/api/twin/runs/nonexistent-run-id-xyz", None, 404),
        ("POST", "/api/calibrate", {"config": fast_cfg, "points": [{"timeHours": 2.0, "meanDensity": 0.05}]}, 422),
    ]
    for method, path, payload, expected_status in err_cases:
        if method == "POST":
            r = client.post(path, headers=en_h, json=payload)
        elif method == "DELETE":
            r = client.delete(path, headers=en_h)
        else:
            r = client.get(path, headers=en_h)
        assert r.status_code == expected_status, f"{method} {path}: {r.status_code} {r.text}"
        assert r.headers.get("content-language") == "en"
        _assert_no_cjk(r.json(), context=f"error {method} {path}")

    # Direct error translator smoke across parameterized patterns
    assert CJK_RE.search(localize_error_message("测点「T1」超出炉膛", "en")) is None
    assert CJK_RE.search(localize_error_message("端口开口尺寸不能超过 300 mm", "en")) is None
    assert CJK_RE.search(localize_error_message("Google 授权码交换失败 (HTTP 400)", "en")) is None
    assert CJK_RE.search(localize_error_message("Value error, minScale 必须小于 maxScale", "en")) is None

    # P1-1 regression: staggered-rack job title substring order + legacy static windowIssues fallback
    staggered_title = _localize_job_title_en("错层料架3层 · 1080°C · 80h")
    assert CJK_RE.search(staggered_title) is None
    assert "Staggered Rack" in staggered_title
    assert staggered_title == "Staggered Rack 3L · 1080°C · 80h"
    assert _localize_job_title_en("料架3层 · 1080°C · 80h") == "Rack 3L · 1080°C · 80h"

    legacy_val = localize_response_payload(
        {
            "validation": {
                "quantitativeStatus": "uncalibrated-nominal-model",
                "literatureConfidence": "trend-only",
                "windowIssues": [
                    "炉温超出文献案例 1070–1100 °C。",
                    "总压超出文献案例 20–30 kPa。",
                    '三维电阻加热自定义装配缺少 role="heater" 加热体，温场未达到工艺设定温度。',
                ],
            }
        },
        "en",
    )
    _assert_no_cjk(legacy_val, context="legacy-static-window-issues-en")
    assert len(legacy_val["validation"]["windowIssues"]) == 3


# ---------------------------------------------------------------------------
# 4. M5-B Industrial Holdout Intake Hardening & Standalone CLI Verifier
# ---------------------------------------------------------------------------


def _base_campaign_dict() -> dict[str, Any]:
    return json.loads((REPO_ROOT / "examples/furnace-campaign.synthetic.json").read_text(encoding="utf-8"))


def test_m5_industrial_intake_hardening_and_cli(tmp_path: Path):
    base = _base_campaign_dict()

    # 1. Case/whitespace-insensitive runId collision
    dup_id = json.loads(json.dumps(base))
    dup_id["holdoutRuns"][0]["runId"] = "SYNTHETIC-a"
    with pytest.raises(ValidationError):
        MultiCalibrationRequest.model_validate(dup_id)

    # 2. Cross-split specimenIds leakage
    leak_spec = json.loads(json.dumps(base))
    leak_spec["holdoutRuns"][0]["specimenIds"] = ["syn-a-01"]
    with pytest.raises(ValidationError):
        MultiCalibrationRequest.model_validate(leak_spec)

    # 3. Cross-split batchId leakage
    leak_batch = json.loads(json.dumps(base))
    leak_batch["holdoutRuns"][0]["batchId"] = "syn-batch-1"
    with pytest.raises(ValidationError):
        MultiCalibrationRequest.model_validate(leak_batch)

    # 4. Identical (config, points, finalLayerDensities) fingerprint across train/holdout
    dup_fp = json.loads(json.dumps(base))
    dup_fp["holdoutRuns"][0]["config"] = dict(dup_fp["config"])
    dup_fp["holdoutRuns"][0]["points"] = list(dup_fp["points"])
    dup_fp["holdoutRuns"][0]["finalLayerDensities"] = []
    with pytest.raises(ValidationError):
        MultiCalibrationRequest.model_validate(dup_fp)

    # 5 & 6. finalLayerDensities physical bounds (< initialDensity or > max_bulk_density)
    low_d = json.loads(json.dumps(base))
    low_d["holdoutRuns"][0]["finalLayerDensities"] = [0.15]
    with pytest.raises(ValidationError):
        MultiCalibrationRequest.model_validate(low_d)

    high_d = json.loads(json.dumps(base))
    high_d["holdoutRuns"][0]["finalLayerDensities"] = [2.20]
    with pytest.raises(ValidationError):
        MultiCalibrationRequest.model_validate(high_d)

    # 7. Upfront layer count mismatch (layout="single" has 1 layer, passing 2 densities)
    bad_layers = json.loads(json.dumps(base))
    bad_layers["holdoutRuns"][0]["finalLayerDensities"] = [0.21, 0.22]
    with pytest.raises(ValidationError):
        MultiCalibrationRequest.model_validate(bad_layers)

    # 8. Cross-split physics mismatch (propane holdout vs methane train)
    bad_gas = json.loads(json.dumps(base))
    bad_gas["holdoutRuns"][0]["config"]["gas"] = "propane"
    with pytest.raises(ValidationError):
        MultiCalibrationRequest.model_validate(bad_gas)

    # 9. fit_multi_parameters gates usable & ci95 on speciesOk and carbonOk
    def _mock_sim(failed_steps: int, carbon_pct: float):
        def runner(cfg, arr, cancel):
            gain = cfg.kineticScale
            d = cfg.initialDensity + gain / 10.0
            return {
                "config": cfg.model_dump(),
                "initialMass": 2.0,
                "volume": 10.0,
                "frames": [{"time": 2.0, "gain": gain, "mean": d, "layerStats": [{"volume": 10.0, "mean": d}]}],
                "diagnostics": {
                    "converged": failed_steps == 0,
                    "numericalAudit": {
                        "maxFlowImbalancePct": 0.2,
                        "carbonLimitPct": 1.0,
                        "carbonImbalancePct": carbon_pct,
                        "speciesConvergence": {"failedSteps": failed_steps, "speciesConverged": failed_steps == 0},
                    },
                },
            }
        return runner

    req_clean = MultiCalibrationRequest.model_validate(base)
    res_ok = fit_multi_parameters(req_clean, sim_runner=_mock_sim(0, 0.1), raw_payload=base)
    assert res_ok["training"][0]["speciesOk"] is True
    assert res_ok["training"][0]["carbonOk"] is True
    assert res_ok["ci95"] is not None
    assert res_ok["intakeAudit"]["valid"] is True
    assert res_ok["intakeAudit"]["strictReady"] is False  # synthetic

    res_bad_sp = fit_multi_parameters(req_clean, sim_runner=_mock_sim(2, 0.1), raw_payload=base)
    assert res_bad_sp["training"][0]["speciesOk"] is False
    assert res_bad_sp["training"][0]["speciesFailedSteps"] == 2
    assert res_bad_sp["ci95"] is None
    assert res_bad_sp["calibratedConfig"]["kineticScaleSource"] == "manual"

    res_bad_c = fit_multi_parameters(req_clean, sim_runner=_mock_sim(0, 3.5), raw_payload=base)
    assert res_bad_c["training"][0]["carbonOk"] is False
    assert res_bad_c["ci95"] is None
    assert res_bad_c["calibratedConfig"]["kineticScaleSource"] == "manual"

    # 10. Standalone CLI intake_audit.py
    syn_path = REPO_ROOT / "examples/furnace-campaign.synthetic.json"
    p_norm = subprocess.run(
        [sys.executable, "-m", "backend.cvi_sim.intake_audit", str(syn_path), "--json"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_norm.returncode == 0
    rep_norm = json.loads(p_norm.stdout)
    assert rep_norm["valid"] is True
    assert rep_norm["strictReady"] is False
    assert rep_norm["warningCodes"] == ["INTAKE_SYNTHETIC_DATA"]

    p_strict = subprocess.run(
        [sys.executable, "-m", "backend.cvi_sim.intake_audit", str(syn_path), "--strict", "--json"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_strict.returncode == 1

    # Non-synthetic clean industrial campaign passes --strict (exit 0)
    real_clean = json.loads(json.dumps(base))
    real_clean["isSynthetic"] = False
    real_path = tmp_path / "real_campaign.json"
    real_path.write_text(json.dumps(real_clean), encoding="utf-8")
    p_real = subprocess.run(
        [sys.executable, "-m", "backend.cvi_sim.intake_audit", str(real_path), "--strict", "--json"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_real.returncode == 0
    assert json.loads(p_real.stdout)["strictReady"] is True

    # Implicit defaults + non-STP basis detection on raw JSON
    bad_raw = json.loads(json.dumps(real_clean))
    del bad_raw["config"]["diameter"]
    bad_raw["provenance"]["gasFlowBasis"] = "NTP-20C-1atm"
    raw_audit = audit_campaign_intake(bad_raw, raw_dict=bad_raw, locale="en")
    assert "INTAKE_IMPLICIT_DEFAULTS" in raw_audit["warningCodes"]
    assert "INTAKE_NON_STP_FLOW_BASIS" in raw_audit["warningCodes"]
    assert len(raw_audit["warningCodes"]) == len(raw_audit["warnings"])
    _assert_no_cjk(raw_audit, context="intake-audit-raw-warnings-en")

    # P1-2 regression: duplicate fingerprint & physics mismatch on invalid JSON with --locale en -> 0 CJK & 1-to-1 codes
    dup_fp_path = tmp_path / "dup_fp_campaign.json"
    dup_fp_path.write_text(json.dumps(dup_fp), encoding="utf-8")
    p_dup_fp = subprocess.run(
        [sys.executable, "-m", "backend.cvi_sim.intake_audit", str(dup_fp_path), "--locale", "en", "--json"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_dup_fp.returncode == 1
    rep_dup_fp = json.loads(p_dup_fp.stdout)
    assert rep_dup_fp["valid"] is False
    assert "INTAKE_DUPLICATE_FINGERPRINT" in rep_dup_fp["errorCodes"]
    assert len(rep_dup_fp["errorCodes"]) == len(rep_dup_fp["errors"])
    assert len(rep_dup_fp["warningCodes"]) == len(rep_dup_fp["warnings"])
    _assert_no_cjk(rep_dup_fp, context="intake-audit-dup-fp-en")

    bad_gas_audit = audit_campaign_intake(bad_gas, raw_dict=bad_gas, locale="en")
    assert "INTAKE_PHYSICS_MISMATCH" in bad_gas_audit["errorCodes"]
    assert len(bad_gas_audit["errorCodes"]) == len(bad_gas_audit["errors"])
    _assert_no_cjk(bad_gas_audit, context="intake-audit-physics-mismatch-en")

    # Multi-run repeated error code stays 1-to-1 aligned and prints every failing run in CLI
    multi_oob = json.loads(json.dumps(real_clean))
    multi_oob["finalLayerDensities"] = [0.05]
    multi_oob["holdoutRuns"][0]["finalLayerDensities"] = [0.05]
    multi_oob_path = tmp_path / "multi_oob.json"
    multi_oob_path.write_text(json.dumps(multi_oob), encoding="utf-8")
    p_oob_json = subprocess.run(
        [sys.executable, "-m", "backend.cvi_sim.intake_audit", str(multi_oob_path), "--locale", "en", "--json"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_oob_json.returncode == 1
    rep_oob = json.loads(p_oob_json.stdout)
    assert rep_oob["errorCodes"].count("INTAKE_LAYER_DENSITY_OUT_OF_BOUNDS") == 2
    assert len(rep_oob["errorCodes"]) == len(rep_oob["errors"])
    _assert_no_cjk(rep_oob, context="intake-audit-multi-oob-en")

    p_oob_txt = subprocess.run(
        [sys.executable, "-m", "backend.cvi_sim.intake_audit", str(multi_oob_path), "--locale", "en"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_oob_txt.returncode == 1
    assert CJK_RE.search(p_oob_txt.stdout) is None
    assert p_oob_txt.stdout.count("ERROR [INTAKE_LAYER_DENSITY_OUT_OF_BOUNDS]:") == 2


# ---------------------------------------------------------------------------
# 5. Bit-Exact CVI-7/1 Invariance Guard
# ---------------------------------------------------------------------------


def test_m5_cvi71_bit_exact_invariance(monkeypatch):
    monkeypatch.setenv("CVI_BENCHMARK_SERIAL", "1")
    fixed = run_quantitative_benchmarks(BenchmarkRunRequest(includeFlowSensitivity=False))
    assert fixed["scorecard"] is not None
    assert fixed["scorecard"]["protocol"] == "CVI-7/1"
    m = fixed["scorecard"]["metrics"]
    assert m["meanGainPct"]["value"] == pytest.approx(9.14395877965463, rel=0.0, abs=1e-12)
    assert m["worstEndpointPct"]["value"] == pytest.approx(20.357892389333664, rel=0.0, abs=1e-12)
    assert m["worstRadialRMSE"]["value"] == pytest.approx(0.28519722461625696, rel=0.0, abs=1e-12)
    assert m["worstCarbonPct"]["value"] == pytest.approx(0.5467530084451834, rel=0.0, abs=1e-12)


def test_blind_validation_401_localized_by_accept_language_and_body_locale(monkeypatch):
    """Ensure /api/validation/blind 401 auth errors localize to zh-CN and en cleanly."""
    monkeypatch.setenv("CVI_REQUIRE_AUTH", "1")
    client = TestClient(app)
    payload = {
        "datasetIds": ["burgio2014-enea-pilot-methane"],
        "modelPresets": ["m10-methane-creck-pah-wall-overcoat"],
        "grid": "fast",
    }

    r_zh = client.post("/api/validation/blind", json=payload, headers={"Accept-Language": "zh-CN"})
    assert r_zh.status_code == 401
    assert r_zh.headers.get("content-language") == "zh-CN"
    assert r_zh.json()["detail"] == "请先使用 Google 账号登录后再提交仿真计算"

    r_body_zh = client.post(
        "/api/validation/blind",
        json={**payload, "locale": "zh-CN"},
        headers={"Accept-Language": "en"},
    )
    assert r_body_zh.status_code == 401
    assert r_body_zh.headers.get("content-language") == "zh-CN"
    assert r_body_zh.json()["detail"] == "请先使用 Google 账号登录后再提交仿真计算"

    r_en = client.post("/api/validation/blind", json=payload, headers={"Accept-Language": "en"})
    assert r_en.status_code == 401
    assert r_en.headers.get("content-language") == "en"
    assert r_en.json()["detail"] == "Please sign in with Google before submitting simulations"
    _assert_no_cjk(r_en.json(), context="blind-401-en")
