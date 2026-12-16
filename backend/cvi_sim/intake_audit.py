"""Industrial multi-run CVI campaign intake verification & standalone CLI audit.

Usage:
    python -m backend.cvi_sim.intake_audit <campaign.json> [--strict] [--json] [--locale en|zh-CN]
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
from typing import Any, Literal, Optional

from pydantic import ValidationError

from .config import Config, layer_count
from .i18n_backend import localize_error_message
from .materials import EPS_CLOSED

Locale = Literal["zh-CN", "en"]

EXPLICIT_GEOMETRY_PROCESS_KEYS: tuple[str, ...] = (
    "diameter",
    "height",
    "thickness",
    "pressure",
    "gas",
    "fraction",
)


def _is_stp_flow_basis(raw_basis: Optional[str]) -> bool:
    if not raw_basis:
        return False
    norm = raw_basis.strip().lower().replace(" ", "")
    return ("stp" in norm) and ("273.15" in norm) and ("101.325" in norm)


def _run_fingerprint(run_cfg: dict[str, Any], points: list[dict[str, Any]], layer_densities: list[float]) -> str:
    payload = {
        "config": run_cfg,
        "points": points,
        "finalLayerDensities": [round(float(x), 8) for x in layer_densities],
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _format_audit_msg(code: str, locale: Locale, **params: Any) -> str:
    if locale == "en":
        templates = {
            "INTAKE_SCHEMA_INVALID": "Campaign schema validation failed: {detail}",
            "INTAKE_DUPLICATE_RUN_ID": "Duplicate runId (case/whitespace-insensitive) across splits: {ids}",
            "INTAKE_SPECIMEN_LEAKAGE": "Cross-split specimen leakage detected between training and holdout runs: {ids}",
            "INTAKE_BATCH_LEAKAGE": "Cross-split furnace batch leakage detected between training and holdout runs: {ids}",
            "INTAKE_DUPLICATE_FINGERPRINT": "Identical (config, points, finalLayerDensities) fingerprint found across training and holdout splits ({runs})",
            "INTAKE_LAYER_DENSITY_OUT_OF_BOUNDS": "Run {runId} has finalLayerDensities outside physical range [{lo:.4f}, {hi:.4f}] g/cm³",
            "INTAKE_LAYER_COUNT_MISMATCH": "Run {runId} provides {got} finalLayerDensities, expected {expected} from configured layout/layers",
            "INTAKE_PHYSICS_MISMATCH": "Inconsistent gas, microstructureModel, or kineticsModel across training/holdout runs",
            "INTAKE_SYNTHETIC_DATA": "Campaign is marked isSynthetic=true (demo/template data, not real industrial furnace measurements)",
            "INTAKE_NO_HOLDOUT_RUNS": "No blind holdoutRuns provided; multi-run generalization cannot be independently verified",
            "INTAKE_IMPLICIT_DEFAULTS": "Raw config omits explicit geometry/process fields and falls back to Config() defaults: {missing}",
            "INTAKE_MISSING_PROVENANCE": "Missing required campaign provenance metadata: {missing}",
            "INTAKE_NON_STP_FLOW_BASIS": "gasFlowBasis '{basis}' does not explicitly specify STP (273.15 K / 101.325 kPa); verify MFC unit conversion before ingestion",
        }
    else:
        templates = {
            "INTAKE_SCHEMA_INVALID": "炉次数据格式校验失败：{detail}",
            "INTAKE_DUPLICATE_RUN_ID": "训练与盲测炉次存在重复编号（忽略大小写与空白）：{ids}",
            "INTAKE_SPECIMEN_LEAKAGE": "训练与盲测炉次存在重复试样编号（数据泄漏）：{ids}",
            "INTAKE_BATCH_LEAKAGE": "训练与盲测炉次存在重复炉批号（数据泄漏）：{ids}",
            "INTAKE_DUPLICATE_FINGERPRINT": "训练与盲测炉次存在完全相同的工况与观测指纹（数据泄漏：{runs}）",
            "INTAKE_LAYER_DENSITY_OUT_OF_BOUNDS": "炉次 {runId} 的分层密度超出物理范围 [{lo:.4f}, {hi:.4f}] g/cm³",
            "INTAKE_LAYER_COUNT_MISMATCH": "炉次 {runId} 提供了 {got} 个分层密度，但当前装填配置对应 {expected} 层",
            "INTAKE_PHYSICS_MISMATCH": "多炉次标定的训练与盲测炉次必须使用一致的气源、微结构模型与动力学模型",
            "INTAKE_SYNTHETIC_DATA": "该炉次包标记为 isSynthetic=true（合成示例数据，非真实工业炉实测数据）",
            "INTAKE_NO_HOLDOUT_RUNS": "未提供任何盲测留出炉次 (holdoutRuns)，无法独立评估跨炉次泛化误差",
            "INTAKE_IMPLICIT_DEFAULTS": "原始 JSON 的 config 省略了显式几何/工艺字段并回退到 Config() 默认值：{missing}",
            "INTAKE_MISSING_PROVENANCE": "缺少工业入库必需的溯源元数据：{missing}",
            "INTAKE_NON_STP_FLOW_BASIS": "gasFlowBasis「{basis}」未明确声明标准状态 STP (273.15 K / 101.325 kPa)，请确认质量流量计换算基准",
        }
    return templates[code].format(**params)


def audit_campaign_intake(
    payload: Any,
    *,
    raw_dict: Optional[dict[str, Any]] = None,
    locale: Locale = "zh-CN",
) -> dict[str, Any]:
    """Audit a MultiCalibrationRequest or raw campaign dict for data leakage, bounds, and provenance."""
    from .calibration import CalibrationPoint, MultiCalibrationRequest

    error_codes: list[str] = []
    errors: list[str] = []
    warning_codes: list[str] = []
    warnings: list[str] = []

    def add_error(code: str, **params: Any) -> None:
        error_codes.append(code)
        errors.append(_format_audit_msg(code, locale, **params))

    def add_warning(code: str, **params: Any) -> None:
        warning_codes.append(code)
        warnings.append(_format_audit_msg(code, locale, **params))

    raw: Optional[dict[str, Any]] = raw_dict
    req: Optional[MultiCalibrationRequest] = None

    if isinstance(payload, MultiCalibrationRequest):
        req = payload
    elif isinstance(payload, dict):
        raw = payload if raw is None else raw
        try:
            req = MultiCalibrationRequest.model_validate(payload)
        except ValidationError as exc:
            first_msg = str(exc.errors()[0].get("msg", str(exc))) if exc.errors() else str(exc)
            if locale == "en":
                first_msg = localize_error_message(first_msg, "en")
            add_error("INTAKE_SCHEMA_INVALID", detail=first_msg)
    else:
        bad_type_detail = (
            "Expected JSON object or MultiCalibrationRequest"
            if locale == "en"
            else "需要 JSON 对象或 MultiCalibrationRequest"
        )
        add_error("INTAKE_SCHEMA_INVALID", detail=bad_type_detail)

    # Inspect raw dict (even if schema failed, also surface leakage/implicit-default issues cleanly)
    if raw is not None and isinstance(raw, dict):
        raw_train_runs: list[dict[str, Any]] = [raw] + [
            r for r in (raw.get("trainingRuns") or []) if isinstance(r, dict)
        ]
        raw_holdout_runs: list[dict[str, Any]] = [
            r for r in (raw.get("holdoutRuns") or []) if isinstance(r, dict)
        ]
        all_raw_runs = raw_train_runs + raw_holdout_runs

        # 1. Explicit geometry/process keys in raw JSON BEFORE Pydantic defaults
        missing_by_run: list[str] = []
        for idx, r in enumerate(all_raw_runs):
            rid = str(r.get("runId") or ("primary" if idx == 0 else f"run-{idx}"))
            rcfg = r.get("config") if isinstance(r.get("config"), dict) else {}
            missing_keys = [k for k in EXPLICIT_GEOMETRY_PROCESS_KEYS if k not in rcfg or rcfg.get(k) is None]
            has_flow_or_vel = (
                ("flow" in rcfg and rcfg.get("flow") is not None)
                or ("inletVelocityMs" in rcfg and rcfg.get("inletVelocityMs") is not None)
            )
            if not has_flow_or_vel:
                missing_keys.append("flow|inletVelocityMs")
            if missing_keys:
                missing_by_run.append(f"{rid}({', '.join(missing_keys)})")
        if missing_by_run:
            add_warning("INTAKE_IMPLICIT_DEFAULTS", missing="; ".join(missing_by_run))

        # 2. If schema validation failed, still run structural leakage checks on raw dict for crisp errorCodes
        if req is None:
            norm_ids = [
                str(r.get("runId") or ("primary" if i == 0 else "")).strip().lower()
                for i, r in enumerate(all_raw_runs)
            ]
            seen_ids: set[str] = set()
            dup_ids: list[str] = []
            for nid in norm_ids:
                if nid and nid in seen_ids and nid not in dup_ids:
                    dup_ids.append(nid)
                seen_ids.add(nid)
            if dup_ids:
                add_error("INTAKE_DUPLICATE_RUN_ID", ids=", ".join(dup_ids))

            train_specs = {
                str(s).strip().lower()
                for r in raw_train_runs
                for s in (r.get("specimenIds") or [])
                if str(s).strip()
            }
            hold_specs = {
                str(s).strip().lower()
                for r in raw_holdout_runs
                for s in (r.get("specimenIds") or [])
                if str(s).strip()
            }
            if train_specs & hold_specs:
                add_error("INTAKE_SPECIMEN_LEAKAGE", ids=", ".join(sorted(train_specs & hold_specs)))

            train_batches = {
                str(r.get("batchId")).strip().lower()
                for r in raw_train_runs
                if r.get("batchId") and str(r.get("batchId")).strip()
            }
            hold_batches = {
                str(r.get("batchId")).strip().lower()
                for r in raw_holdout_runs
                if r.get("batchId") and str(r.get("batchId")).strip()
            }
            if train_batches & hold_batches:
                add_error("INTAKE_BATCH_LEAKAGE", ids=", ".join(sorted(train_batches & hold_batches)))

            # Cross-split identical (config, points, finalLayerDensities) fingerprint detection
            def _raw_run_fp(r_dict: dict[str, Any]) -> Optional[str]:
                rcfg = r_dict.get("config")
                if not isinstance(rcfg, dict):
                    return None
                try:
                    cfg_dump = Config.model_validate(rcfg).model_dump()
                except Exception:
                    cfg_dump = dict(rcfg)
                pts_raw = r_dict.get("points")
                pts_list: list[dict[str, Any]] = []
                if isinstance(pts_raw, list):
                    for pt in pts_raw:
                        if isinstance(pt, dict):
                            try:
                                pts_list.append(CalibrationPoint.model_validate(pt).model_dump())
                            except Exception:
                                pts_list.append(dict(pt))
                fl_raw = r_dict.get("finalLayerDensities")
                fl_list: list[float] = []
                if isinstance(fl_raw, list):
                    try:
                        fl_list = [float(x) for x in fl_raw]
                    except Exception:
                        return None
                return _run_fingerprint(cfg_dump, pts_list, fl_list)

            train_fps: dict[str, str] = {}
            for idx, r in enumerate(raw_train_runs):
                fp = _raw_run_fp(r)
                if fp is not None:
                    rid = str(r.get("runId") or ("primary" if idx == 0 else f"train-{idx}"))
                    train_fps.setdefault(fp, rid)
            for idx, r in enumerate(raw_holdout_runs):
                fp = _raw_run_fp(r)
                if fp is not None and fp in train_fps:
                    rid = str(r.get("runId") or f"holdout-{idx}")
                    add_error("INTAKE_DUPLICATE_FINGERPRINT", runs=f"{train_fps[fp]} == {rid}")

            # Cross-split physics consistency check (gas, microstructureModel, kineticsModel, wallReactionMode)
            physics_sigs: set[tuple[str, str, str, str]] = set()
            for r in all_raw_runs:
                rcfg = r.get("config")
                if not isinstance(rcfg, dict):
                    continue
                try:
                    cfg_obj = Config.model_validate(rcfg)
                    physics_sigs.add((cfg_obj.gas, cfg_obj.microstructureModel, cfg_obj.kineticsModel, cfg_obj.wallReactionMode))
                except Exception:
                    physics_sigs.add((
                        str(rcfg.get("gas") or "methane"),
                        str(rcfg.get("microstructureModel") or "legacy"),
                        str(rcfg.get("kineticsModel") or "legacy"),
                        str(rcfg.get("wallReactionMode") or "off"),
                    ))
            if len(physics_sigs) > 1:
                add_error("INTAKE_PHYSICS_MISMATCH")

            # Upfront bounds & layer count check on raw runs if parseable
            for idx, r in enumerate(all_raw_runs):
                rid = str(r.get("runId") or ("primary" if idx == 0 else f"run-{idx}"))
                fl = r.get("finalLayerDensities") or []
                if isinstance(fl, list) and fl and isinstance(r.get("config"), dict):
                    try:
                        cfg_obj = Config.model_validate(r["config"])
                        init_por = max(0.0, 1.0 - cfg_obj.initialDensity / max(cfg_obj.fiberDensity, 1.0e-9))
                        max_d = cfg_obj.initialDensity + cfg_obj.pyrocarbonDensity * max(init_por - EPS_CLOSED, 0.0)
                        if any(float(d) < cfg_obj.initialDensity - 1.0e-9 or float(d) > max_d + 1.0e-9 for d in fl):
                            add_error(
                                "INTAKE_LAYER_DENSITY_OUT_OF_BOUNDS",
                                runId=rid, lo=cfg_obj.initialDensity, hi=max_d,
                            )
                        if not cfg_obj.feltMesh and not r.get("arrangement"):
                            exp_layers = layer_count(cfg_obj)
                            if len(fl) != exp_layers:
                                add_error(
                                    "INTAKE_LAYER_COUNT_MISMATCH",
                                    runId=rid, got=len(fl), expected=exp_layers,
                                )
                    except Exception:
                        pass

    # Inspect validated request for provenance, synthetic flag, holdout count, layer count
    is_synthetic = bool(req.isSynthetic) if req is not None else bool((raw or {}).get("isSynthetic", False))
    train_runs = ([req, *req.trainingRuns] if req is not None else [])
    holdout_runs = (list(req.holdoutRuns) if req is not None else [])
    train_count = len(train_runs) if req is not None else (1 + len((raw or {}).get("trainingRuns") or []))
    holdout_count = len(holdout_runs) if req is not None else len((raw or {}).get("holdoutRuns") or [])

    if req is not None:
        all_runs = train_runs + holdout_runs
        # Layer-count check (strict check when raw JSON is audited, even if layout/layers were defaulted)
        if raw is not None:
            for r in all_runs:
                if r.finalLayerDensities and not r.config.feltMesh and r.arrangement is None:
                    exp_layers = layer_count(r.config)
                    if len(r.finalLayerDensities) != exp_layers:
                        add_error(
                            "INTAKE_LAYER_COUNT_MISMATCH",
                            runId=r.runId, got=len(r.finalLayerDensities), expected=exp_layers,
                        )

        # Provenance & metadata warnings
        missing_prov: list[str] = []
        prov = req.provenance
        if prov is None:
            missing_prov.append("provenance")
        else:
            if not (prov.gasFlowBasis and prov.gasFlowBasis.strip()):
                missing_prov.append("provenance.gasFlowBasis")
            elif not _is_stp_flow_basis(prov.gasFlowBasis):
                add_warning("INTAKE_NON_STP_FLOW_BASIS", basis=prov.gasFlowBasis.strip())
            if not (prov.measurementMethod and prov.measurementMethod.strip()) and not all(
                r.measurementMethod and r.measurementMethod.strip() for r in all_runs
            ):
                missing_prov.append("measurementMethod")
        if not all(len(r.specimenIds) > 0 for r in all_runs):
            missing_prov.append("specimenIds")
        if missing_prov:
            add_warning("INTAKE_MISSING_PROVENANCE", missing=", ".join(missing_prov))
    else:
        prov_raw = (raw or {}).get("provenance")
        if not isinstance(prov_raw, dict):
            add_warning("INTAKE_MISSING_PROVENANCE", missing="provenance")
        else:
            basis = str(prov_raw.get("gasFlowBasis") or "").strip()
            if not basis:
                add_warning("INTAKE_MISSING_PROVENANCE", missing="provenance.gasFlowBasis")
            elif not _is_stp_flow_basis(basis):
                add_warning("INTAKE_NON_STP_FLOW_BASIS", basis=basis)

    if is_synthetic:
        add_warning("INTAKE_SYNTHETIC_DATA")
    if holdout_count == 0:
        add_warning("INTAKE_NO_HOLDOUT_RUNS")

    valid = len(error_codes) == 0
    strict_ready = valid and len(warning_codes) == 0
    return {
        "valid": valid,
        "strictReady": strict_ready,
        "isSynthetic": is_synthetic,
        "trainRunCount": train_count,
        "holdoutRunCount": holdout_count,
        "errorCodes": error_codes,
        "errors": errors,
        "warningCodes": warning_codes,
        "warnings": warnings,
    }


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m backend.cvi_sim.intake_audit",
        description="Audit a multi-run CVI furnace campaign JSON for leakage, physical bounds, and provenance.",
    )
    parser.add_argument("file", help="Path to campaign JSON file")
    parser.add_argument("--strict", action="store_true", help="Fail (exit 1) if any warnings or synthetic/implicit defaults exist")
    parser.add_argument("--json", dest="as_json", action="store_true", help="Print machine-readable JSON audit report")
    parser.add_argument("--locale", choices=["en", "zh-CN"], default="en", help="Output language for messages")
    args = parser.parse_args(argv)

    path = Path(args.file)
    try:
        raw_obj = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        report = {
            "valid": False,
            "strictReady": False,
            "isSynthetic": False,
            "trainRunCount": 0,
            "holdoutRunCount": 0,
            "errorCodes": ["INTAKE_SCHEMA_INVALID"],
            "errors": [f"Failed to read JSON file {path}: {exc}"],
            "warningCodes": [],
            "warnings": [],
        }
        if args.as_json:
            print(json.dumps(report, indent=2, ensure_ascii=False))
        else:
            print(f"[FAIL] {report['errors'][0]}", file=sys.stderr)
        return 1

    report = audit_campaign_intake(raw_obj, raw_dict=raw_obj if isinstance(raw_obj, dict) else None, locale=args.locale)
    passed = report["strictReady"] if args.strict else report["valid"]

    if args.as_json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
    else:
        status_label = "PASS" if passed else "FAIL"
        mode_label = "strict" if args.strict else "standard"
        print(
            f"[{status_label}] Campaign Intake Audit ({mode_label}) — "
            f"train={report['trainRunCount']}, holdout={report['holdoutRunCount']}, "
            f"isSynthetic={report['isSynthetic']}, valid={report['valid']}, strictReady={report['strictReady']}"
        )
        for code, msg in zip(report["errorCodes"], report["errors"]):
            print(f"  ERROR [{code}]: {msg}")
        for code, msg in zip(report["warningCodes"], report["warnings"]):
            print(f"  WARN  [{code}]: {msg}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
