import json
import threading
import time
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from backend import app as app_module
from backend.app import app, get_runtime
from backend.cvi_sim.config import ArrangementObject, Config, SweepRequest
from backend.cvi_sim.runtime import SimulationCancelledError
from backend.cvi_sim.solver_coupled import run_simulation
from backend.cvi_sim.sweep import run_parameter_sweep

client = TestClient(app)


def _parse_sse(raw_text: str) -> list[tuple[str, dict]]:
    events: list[tuple[str, dict]] = []
    for block in raw_text.strip().split("\n\n"):
        if not block.strip():
            continue
        ev_name = "message"
        data_lines: list[str] = []
        for line in block.splitlines():
            if line.startswith(":"):
                continue
            if line.startswith("event:"):
                ev_name = line[6:].strip()
            elif line.startswith("data:"):
                data_lines.append(line[5:].strip())
        if data_lines:
            events.append((ev_name, json.loads("".join(data_lines))))
    return events


def test_health_metrics_and_security_headers():
    h = client.get("/api/health", headers={"X-Request-ID": "trace-health-01"})
    assert h.status_code == 200
    assert h.headers.get("x-request-id") == "trace-health-01"
    assert h.headers.get("x-content-type-options") == "nosniff"
    assert h.headers.get("referrer-policy") == "strict-origin-when-cross-origin"
    assert h.headers.get("x-frame-options") == "SAMEORIGIN"

    payload = h.json()
    assert payload["status"] == "ok"
    assert payload["version"] == "2.2.0"
    assert "sse-stream-cancel" in payload["capabilities"]
    assert "lru-cache" in payload["capabilities"]
    assert "sweep-stream" in payload["capabilities"]

    m = client.get("/api/metrics")
    assert m.status_code == 200
    m_data = m.json()
    assert "totalSimulations" in m_data
    assert "cache" in m_data
    assert "avgSimulationMs" in m_data


def _wait_for_job(job_id: str, *states: str) -> dict:
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        response = client.get(f"/api/jobs/{job_id}")
        assert response.status_code == 200
        payload = response.json()
        assert "result" not in payload
        if payload["state"] in states:
            return payload
        time.sleep(0.01)
    pytest.fail(f"Job {job_id} did not reach {states}")


def test_background_simulation_result_after_reconnect():
    response = client.post("/api/jobs", json={
        "config": {"gridResolution": "fast", "hours": 0, "layout": "single"},
        "arrangement": [],
    })
    assert response.status_code == 202
    job_id = response.json()["id"]
    assert _wait_for_job(job_id, "complete", "failed")["state"] == "complete"
    result = TestClient(app).get(f"/api/jobs/{job_id}", params={"result": "true"}).json()
    assert result["arrangement"] == []
    assert result["result"]["config"]["hours"] == 0
    assert len(result["result"]["provenance"]["parameterHash"]) == 64
    assert client.delete(f"/api/jobs/{job_id}").json()["state"] == "complete"


def test_background_study_can_be_cancelled(monkeypatch):
    def cancellable_study(_request, _runtime, cancel):
        assert cancel.wait(timeout=10)
        raise SimulationCancelledError("study cancelled")

    monkeypatch.setattr(app_module, "run_mesh_study", cancellable_study)
    response = client.post("/api/jobs/mesh-study", json={"config": {}})
    assert response.status_code == 202
    job_id = response.json()["id"]
    _wait_for_job(job_id, "running")
    assert client.delete(f"/api/jobs/{job_id}").status_code == 202
    _wait_for_job(job_id, "cancelled")


def test_lru_cache_and_selective_gzip_middleware():
    get_runtime().cache.clear()
    unique_cfg = {
        "temperature": 1037,
        "pressure": 11,
        "flow": 6.5,
        "hours": 18,
        "gridResolution": "fast",
        "macroSteps": 3,
    }

    r1 = client.post(
        "/api/simulate",
        json={"config": unique_cfg},
        headers={"Accept-Encoding": "gzip"},
    )
    assert r1.status_code == 200
    assert r1.headers.get("x-cache") == "MISS"
    assert r1.headers.get("content-encoding") == "gzip"
    d1 = r1.json()
    assert d1["diagnostics"]["cacheHit"] is False
    assert d1["diagnostics"]["converged"] is True
    assert len(d1["diagnostics"]["gridShape"]) == 3

    hits_before = client.get("/api/metrics").json()["cache"]["hits"]
    r2 = client.post("/api/simulate", json={"config": unique_cfg})
    assert r2.status_code == 200
    assert r2.headers.get("x-cache") == "HIT"
    d2 = r2.json()
    assert d2["diagnostics"]["cacheHit"] is True
    assert d2["elapsedMs"] == 0.0
    hits_after = client.get("/api/metrics").json()["cache"]["hits"]
    assert hits_after == hits_before + 1


def test_input_hardening_and_structured_errors():
    # Invalid sweep min >= max
    bad_sweep = client.post(
        "/api/sweep",
        json={
            "config": {"hours": 20},
            "parameter": "temperature",
            "minValue": 1100.0,
            "maxValue": 1000.0,
            "steps": 3,
        },
    )
    assert bad_sweep.status_code == 422
    err = bad_sweep.json()
    assert err["code"] == "VALIDATION_ERROR"
    assert err["requestId"]
    assert "detail" in err

    # Out-of-bounds parameter sweep
    oob_sweep = client.post(
        "/api/sweep",
        json={
            "config": {"hours": 20},
            "parameter": "temperature",
            "minValue": 700.0,
            "maxValue": 1100.0,
            "steps": 3,
        },
    )
    assert oob_sweep.status_code == 422

    # Height-violating thickness sweep fails fast in validation instead of mid-sweep
    tall_sweep = client.post(
        "/api/sweep",
        json={
            "config": {"layers": 10, "gap": 35.0, "height": 900.0},
            "parameter": "thickness",
            "minValue": 20.0,
            "maxValue": 60.0,
            "steps": 3,
        },
    )
    assert tall_sweep.status_code == 422

    # NaN arrangement float rejected
    with pytest.raises(ValidationError):
        ArrangementObject(
            id="bad",
            kind="felt",
            shape="cylinder",
            role="porous",
            x=float("nan"),
            y=0.0,
            z=0.0,
        )

    # >128 arrangement objects rejected
    too_many = [
        {"id": f"f-{i}", "kind": "felt", "shape": "cylinder", "role": "porous", "x": 0.0, "y": 0.0, "z": 0.0}
        for i in range(129)
    ]
    r_many = client.post("/api/simulate", json={"config": {"hours": 10}, "arrangement": too_many})
    assert r_many.status_code == 422


def test_sse_simulate_stream_uncompressed_and_sweep_stream():
    get_runtime().cache.clear()
    sim_stream = client.post(
        "/api/simulate/stream",
        json={
            "config": {
                "temperature": 1015,
                "hours": 15,
                "gridResolution": "fast",
                "macroSteps": 2,
            }
        },
        headers={"Accept-Encoding": "gzip"},
    )
    assert sim_stream.status_code == 200
    assert "text/event-stream" in sim_stream.headers.get("content-type", "")
    assert sim_stream.headers.get("content-encoding") is None

    sim_events = _parse_sse(sim_stream.text)
    names = [n for n, _ in sim_events]
    assert "progress" in names
    assert names[-1] == "result"
    final_res = sim_events[-1][1]
    assert final_res["diagnostics"]["converged"] is True
    assert len(final_res["diagnostics"]["gridShape"]) >= 2

    sw_stream = client.post(
        "/api/sweep/stream",
        json={
            "config": {"hours": 20, "flow": 10.0},
            "parameter": "temperature",
            "minValue": 960.0,
            "maxValue": 1120.0,
            "steps": 3,
        },
        headers={"Accept-Encoding": "gzip"},
    )
    assert sw_stream.status_code == 200
    assert sw_stream.headers.get("content-encoding") is None
    sw_events = _parse_sse(sw_stream.text)
    prog_events = [p for n, p in sw_events if n == "progress"]
    assert len(prog_events) == 3
    assert [p["completed"] for p in prog_events] == [1, 2, 3]
    assert sw_events[-1][0] == "result"
    sw_res = sw_events[-1][1]
    assert len(sw_res["points"]) == 3
    assert 0 <= sw_res["recommendedIndex"] < 3


def test_cooperative_cancellation_raises_cancelled_error():
    ev = threading.Event()
    ev.set()
    with pytest.raises(SimulationCancelledError):
        run_simulation(Config(hours=10.0, gridResolution="fast", macroSteps=2), cancel_event=ev)

    with pytest.raises(SimulationCancelledError):
        run_parameter_sweep(
            SweepRequest(
                config=Config(hours=10.0),
                parameter="temperature",
                minValue=950.0,
                maxValue=1050.0,
                steps=3,
            ),
            cancel_event=ev,
        )


def test_auth_hardening_on_sensitive_endpoints(monkeypatch):
    from backend.cvi_sim.auth import AuthUser, SESSION_COOKIE_NAME, create_session_cookie_value

    monkeypatch.setenv("GOOGLE_CLIENT_ID", "cid-test.apps.googleusercontent.com")
    monkeypatch.setenv("GOOGLE_CLIENT_SECRET", "csec-test")
    monkeypatch.setenv("AUTH_SESSION_SECRET", "test-session-secret-for-api-hardening")
    monkeypatch.setenv("CVI_REQUIRE_AUTH", "true")
    monkeypatch.delenv("CVI_AUTH_ENABLED", raising=False)
    monkeypatch.delenv("CVI_API_TOKENS", raising=False)

    anon_client = TestClient(app)
    for path in (
        "/api/audit/logs",
        "/api/metrics",
        "/api/metrics/prometheus",
        "/api/twin/runs",
        "/api/artifacts/nonexistent/meta",
        "/api/artifacts/nonexistent/slice",
        "/api/artifacts/nonexistent/line",
        "/api/artifacts/nonexistent/vtu",
    ):
        assert anon_client.get(path).status_code == 401, f"Expected 401 for anonymous GET {path}"

    mech_resp = anon_client.post(
        "/api/mechanism/check",
        json={"gas": "methane", "carrier": "argon", "yaml": "test"},
    )
    assert mech_resp.status_code == 401

    eng_cookie = create_session_cookie_value(
        AuthUser(id="google:eng1", email="eng@example.com", name="Eng", picture="", role="engineer")
    )
    eng_client = TestClient(app, cookies={SESSION_COOKIE_NAME: eng_cookie})
    assert eng_client.get("/api/twin/runs").status_code == 200
    assert eng_client.get("/api/artifacts/0000000000000000/meta").status_code == 404
    assert eng_client.get("/api/audit/logs").status_code == 403
    assert eng_client.get("/api/metrics").status_code == 403
    assert eng_client.get("/api/metrics/prometheus").status_code == 403

    adm_cookie = create_session_cookie_value(
        AuthUser(id="google:adm1", email="admin@example.com", name="Admin", picture="", role="admin")
    )
    adm_client = TestClient(app, cookies={SESSION_COOKIE_NAME: adm_cookie})
    assert adm_client.get("/api/audit/logs").status_code == 200
    assert adm_client.get("/api/metrics").status_code == 200
    assert adm_client.get("/api/metrics/prometheus").status_code == 200
