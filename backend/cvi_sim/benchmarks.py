from __future__ import annotations

from typing import Any, Literal, Optional
from concurrent.futures import ProcessPoolExecutor
import base64
import math
import time

import numpy as np
import os

from pydantic import BaseModel, Field, model_validator

from . import li2008
from .acceptance import fixed_scorecard
from .boundary_audit import slm_to_actual_volumetric_flow, velocity_to_slm
from .config import (
    ArrangementObject,
    BuoyancyMode,
    Config,
    FiberOrientation,
    InletControlMode,
    KineticsModel,
    MicrostructureModel,
    OvercoatModel,
    PROPANE_KINETICS_MODELS,
    SiteSaturation,
    SpeciesConvergenceMode,
    SubstepConservationMode,
    TextureDensityModel,
    ThermalBoundaryMode,
    WallReactionMode,
)
from .geometry import CylindricalGrid, build_3d_grid, build_axisymmetric_grid, is_axisymmetric_case
from .solver_coupled import run_simulation

RHO_PYC = 2.10


def benzinger_arrangement() -> list[ArrangementObject]:
    # Benzinger/Hüttinger 1999: cylindrical felt specimens about 36 mm diameter x 20 mm.
    # Radial infiltration was excluded experimentally, so the reduced quantitative benchmark
    # intentionally uses an axisymmetric specimen rather than the large industrial charge.
    return [
        ArrangementObject(
            id="benzinger-felt",
            kind="felt",
            shape="cylinder",
            role="porous",
            material="carbon-felt",
            x=0.0,
            y=0.0,
            z=0.0,
            diameter=36.0,
            thickness=20.0,
        ),
        ArrangementObject(
            id="benzinger-radial-seal",
            kind="baffle",
            shape="annulus",
            role="solid",
            material="graphite",
            x=0.0,
            y=0.0,
            z=0.0,
            diameter=40.0,
            innerDiameter=36.0,
            height=24.0,
        ),
    ]


def _benzinger_config(case_id: str) -> Config:
    common: dict[str, Any] = dict(
        diameter=80.0,
        height=300.0,
        layout="single",
        layers=1,
        thickness=20.0,
        gap=5.0,
        initialDensity=1.80 * (1.0 - 0.88),
        fiberDensity=1.80,
        route="bottom",
        gas="methane",
        temperature=1100.0,
        flow=5.0,
        heatingMode="resistance",
        solverMode="axisymmetric",
        gridResolution="standard",
        macroSteps=4,
    )
    if case_id == "benzinger1999-felt-i":
        return Config(**common, hours=144.0, pressure=20.0, carrier="hydrogen", fraction=87.5)
    if case_id == "benzinger1999-felt-ii":
        return Config(**common, hours=96.0, pressure=30.0, carrier="hydrogen", fraction=87.5)
    if case_id == "benzinger1999-felt-iii":
        return Config(**common, hours=120.0, pressure=20.0, carrier="nitrogen", fraction=100.0)
    raise KeyError(case_id)


def tang_arrangement(config: Config) -> list[ArrangementObject]:
    # Tang et al. 2018: rectangular randomly distributed carbon felt,
    # 36 x 16 x 58 mm, initially 0.12 g/cm3 and 93% porosity. Fig. 1 shows the
    # sample holder inside a small externally heated graphite tube with only a
    # narrow gas channel; the paper does not print the tube diameter/length.
    # A 50 x 100 mm tube with a 1 mm heated wall is therefore a transparent
    # proxy: it leaves only about 1.4 mm radial clearance around the graphite
    # sample-holder cup, preserving the reported narrow-channel configuration.
    felt = ArrangementObject(
        id="tang2018-felt",
        kind="felt",
        shape="box",
        role="porous",
        material="carbon-felt",
        x=0.0,
        y=0.0,
        z=0.0,
        width=36.0,
        depth=16.0,
        height=58.0,
    )
    wall = ArrangementObject(
        id="tang2018-heated-graphite-wall",
        kind="heater-tube",
        shape="annulus",
        role="heater",
        material="graphite",
        x=0.0,
        y=0.0,
        z=0.0,
        diameter=config.diameter - 0.5,
        innerDiameter=config.diameter - 2.5,
        height=80.0,
    )
    def holder_box(obj_id: str, x: float, y: float, z: float, width: float, depth: float, height: float) -> ArrangementObject:
        return ArrangementObject(
            id=obj_id,
            kind="baffle",
            shape="box",
            role="solid",
            material="graphite",
            x=x,
            y=y,
            z=z,
            width=width,
            depth=depth,
            height=height,
        )

    # Graphite holder support proxy. Fig. 1 shows the preform lying in the lower
    # part of the tube with the gas channel above it; it does not justify a
    # sealed cup around the side walls. A bottom graphite support therefore
    # blocks underside bypass while leaving the exposed top/side surfaces open.
    # Its exact shape is not printed, so this remains an explicit inference.
    holder = [
        holder_box("tang2018-holder-bottom", 0.0, -30.0, 0.0, 40.0, 20.0, 2.0),
    ]
    return [felt, wall] + holder


def _tang_config() -> Config:
    # 1343 K = 1070 C. fiberDensity is inferred directly from rho0/(1-eps0)=0.12/0.07.
    # flow=0.5 SLM gives order-0.5 s residence in the narrow hot channel proxy;
    # it remains an inference because the exact graphite-holder passage area is not printed.
    return Config(
        diameter=50.0,
        height=100.0,
        layout="single",
        layers=1,
        thickness=58.0,
        initialDensity=0.12,
        fiberDensity=1.714,
        fiberRadiusUm=6.5,
        route="bottom",
        gas="methane",
        carrier="nitrogen",
        fraction=100.0,
        temperature=1070.0,
        pressure=30.0,
        flow=0.5,
        heatingMode="resistance",
        solverMode="3d",
        gridResolution="standard",
        macroSteps=2,
        hours=120.0,
    )


def li2006_arrangement(config: Config) -> list[ArrangementObject]:
    # Li/Norinaga/Deutschmann Fig. 5: axisymmetric carbon felt cylinder of
    # radius 20 mm and height 40 mm, with a narrow free-flow annulus outside it.
    # The central bottom support plate blocks artificial axial feed through the
    # felt so the annular side channel is the active inlet, as in the figure.
    felt = ArrangementObject(
        id="li2006-felt-cylinder",
        kind="felt",
        shape="cylinder",
        role="porous",
        material="carbon-felt",
        x=0.0,
        y=0.0,
        z=0.0,
        diameter=40.0,
        thickness=40.0,
    )
    bottom_plate = ArrangementObject(
        id="li2006-bottom-support",
        kind="baffle",
        shape="cylinder",
        role="solid",
        material="graphite",
        x=0.0,
        y=-22.5,
        z=0.0,
        diameter=40.0,
        thickness=5.0,
    )
    heated_wall = ArrangementObject(
        id="li2006-heated-wall-proxy",
        kind="heater-tube",
        shape="annulus",
        role="heater",
        material="graphite",
        x=0.0,
        y=0.0,
        z=0.0,
        diameter=49.0,
        innerDiameter=47.0,
        height=45.0,
    )
    return [felt, bottom_plate, heated_wall]


def _li2006_config(case_id: str) -> Config:
    h2_kpa = 0.0
    if case_id.endswith("-h2-4kpa"):
        h2_kpa = 4.0
    elif case_id.endswith("-h2-10kpa"):
        h2_kpa = 10.0
    # "20 kPa CH4 with x kPa H2": the hydrogen pressure is additional.
    return _li_reactor_config(20.0, h2_kpa, 0.071)


def _li_reactor_config(methane_kpa: float, h2_kpa: float, fiber_fraction: float) -> Config:
    total_pressure = methane_kpa + h2_kpa
    methane_fraction = 100.0 * methane_kpa / total_pressure
    return Config(
        diameter=50.0,
        height=50.0,
        layout="single",
        layers=1,
        thickness=40.0,
        initialDensity=1.714 * fiber_fraction,
        fiberDensity=1.714,
        # Zhang/Zhu/Hüttinger report initial A/V=33 mm^-1 for the 7.1% felt.
        # For non-overlapping cylindrical fibers A/V=2 phi/r, giving r≈4.3 μm
        # (fiber diameter ≈8.6 μm), rather than Tang's 13 μm-diameter felt fibers.
        fiberRadiusUm=4.3,
        route="bottom",
        gas="methane",
        carrier="nitrogen" if h2_kpa == 0.0 else "hydrogen",
        fraction=methane_fraction,
        temperature=1095.0,
        pressure=total_pressure,
        # Historical CVI-7/1 proxy: convert 0.45 m/s over a nominal 20–25 mm
        # hot annulus. This is not the area of the discretized inlet port.
        flow=0.752 * total_pressure / 20.0,
        heatingMode="resistance",
        solverMode="axisymmetric",
        gridResolution="standard",
        macroSteps=4,
        hours=120.0,
        inletRadiusMm=21.0,
        outletRadiusMm=21.0,
    )


def _benchmark_config(case_id: str) -> Config:
    if case_id == "tang2018-felt-transient":
        return _tang_config()
    if case_id.startswith("li2006-felt"):
        return _li2006_config(case_id)
    return _benzinger_config(case_id)


def _benchmark_arrangement(case_id: str, config: Config) -> list[ArrangementObject]:
    if case_id == "tang2018-felt-transient":
        return tang_arrangement(config)
    if case_id.startswith("li2006-felt"):
        return li2006_arrangement(config)
    return benzinger_arrangement()


_LI2006_GAP = (
    "Fig. 7 只给出 120 h 径向密度分布曲线；目标孔隙率由开放实验点近似体积平均反推，不是论文表格真值。"
    "历史代理按 Ø40 × 40 mm 毡和 5 mm 名义环隙折算供气，非 Fig. 5 实测尺寸，网格入口也非全环。"
)

QUANTITATIVE_BENCHMARKS: list[dict[str, Any]] = [
    {
        "id": "benzinger1999-felt-i",
        "paper": "Benzinger & Hüttinger, Carbon 37 (1999) 941–946",
        "doi": "10.1016/S0008-6223(98)00247-4",
        "evidenceLevel": "quantitative-endpoint-proxy",
        "sample": {"diameterMm": 36.0, "thicknessMm": 20.0, "initialPorosityPct": 88.0},
        "conditions": {"temperatureC": 1100.0, "pressureKPa": 20.0, "gas": "CH4/H2=7:1", "residenceTimeS": 0.33},
        "target": {"timeHours": 144.0, "finalTotalPorosityPct": 14.53},
        "knownGap": "原文可访问摘要给出端点、样品直径、厚度和停留时间，但未给出可唯一换算流量的完整反应管尺寸；flow=5 SLM 是工程代理工况。",
    },
    {
        "id": "benzinger1999-felt-ii",
        "paper": "Benzinger & Hüttinger, Carbon 37 (1999) 941–946",
        "doi": "10.1016/S0008-6223(98)00247-4",
        "evidenceLevel": "quantitative-endpoint-proxy",
        "sample": {"diameterMm": 36.0, "thicknessMm": 20.0, "initialPorosityPct": 88.0},
        "conditions": {"temperatureC": 1100.0, "pressureKPa": 30.0, "gas": "CH4/H2=7:1", "residenceTimeS": 0.33},
        "target": {"timeHours": 96.0, "finalTotalPorosityPct": 19.02},
        "knownGap": "缺少唯一反应管几何/流量；氢气抑制与孔口封闭耦合使单 kineticScale 不应被当作跨工况普适参数。",
    },
    {
        "id": "benzinger1999-felt-iii",
        "paper": "Benzinger & Hüttinger, Carbon 37 (1999) 941–946",
        "doi": "10.1016/S0008-6223(98)00247-4",
        "evidenceLevel": "quantitative-endpoint-proxy",
        "sample": {"diameterMm": 36.0, "thicknessMm": 20.0, "initialPorosityPct": 88.0},
        "conditions": {"temperatureC": 1100.0, "pressureKPa": 20.0, "gas": "pure CH4", "residenceTimeS": 0.33},
        "target": {"timeHours": 120.0, "finalTotalPorosityPct": 19.87},
        "knownGap": "纯甲烷末端出现外表面沉积；端点可用于时间尺度检查，但不能单独验证完整瞬态曲线。",
    },
    {
        "id": "tang2018-felt-transient",
        "paper": "Tang et al., Chemical Engineering Science 176 (2018) 107–115",
        "doi": "10.1016/j.ces.2017.10.029",
        "evidenceLevel": "quantitative-transient-curve-digitized-proxy",
        "sample": {"widthMm": 36.0, "depthMm": 16.0, "heightMm": 58.0, "initialPorosityPct": 93.0, "initialDensityGcm3": 0.12, "fiberDiameterUm": 13.0},
        "conditions": {"temperatureC": 1070.0, "pressureKPa": 30.0, "gas": "pure CH4", "residenceTimeS": 0.5},
        "target": {
            "timeHours": 120.0,
            "finalTotalPorosityPct": 24.0,
            "transientDensityGcm3": [
                {"timeHours": 0.0, "densityGcm3": 0.12},
                {"timeHours": 12.0, "densityGcm3": 0.25},
                {"timeHours": 24.0, "densityGcm3": 0.43},
                {"timeHours": 48.0, "densityGcm3": 0.81},
                {"timeHours": 72.0, "densityGcm3": 1.15},
                {"timeHours": 96.0, "densityGcm3": 1.53},
                {"timeHours": 120.0, "densityGcm3": 1.66},
            ],
        },
        "knownGap": "曲线点从论文 Fig. 8 数字化读取，约有图像读数误差；原文给出停留时间但未印出石墨管内径/长度和样品 holder 的精确通道截面；50×100 mm、0.5 SLM 和底部石墨 holder 支撑是按 Fig. 1 窄通道结构和停留时间推断的透明代理边界。",
    },
    {
        "id": "li2006-felt-h2-0kpa",
        "paper": "Li, Norinaga & Deutschmann, ECCOMAS CFD 2006, Modelling and simulation of materials synthesis",
        "evidenceLevel": "quantitative-spatial-endpoint-digitized-proxy",
        "sample": {"diameterMm": 40.0, "thicknessMm": 40.0, "initialPorosityPct": 92.9, "initialDensityGcm3": 0.122},
        "conditions": {"temperatureC": 1095.0, "pressureKPa": 20.0, "gas": "pure CH4", "durationHours": 120.0},
        "target": {"timeHours": 120.0, "finalTotalPorosityPct": 10.95, "meanDensityGcm3": 1.87005, "radialDensityGcm3": [
            {"radiusMm": 5.0, "densityGcm3": 1.85, "simulationDensityGcm3": 1.855},
            {"radiusMm": 15.0, "densityGcm3": 1.88, "simulationDensityGcm3": 1.885},
        ]},
        "knownGap": _LI2006_GAP + "20 kPa 总流量约 0.752 SLM。",
    },
    {
        "id": "li2006-felt-h2-4kpa",
        "paper": "Li, Norinaga & Deutschmann, ECCOMAS CFD 2006, Modelling and simulation of materials synthesis",
        "evidenceLevel": "quantitative-spatial-endpoint-digitized-proxy",
        "sample": {"diameterMm": 40.0, "thicknessMm": 40.0, "initialPorosityPct": 92.9, "initialDensityGcm3": 0.122},
        "conditions": {"temperatureC": 1095.0, "pressureKPa": 24.0, "gas": "20 kPa CH4 + 4 kPa H2", "durationHours": 120.0},
        "target": {"timeHours": 120.0, "finalTotalPorosityPct": 15.7, "meanDensityGcm3": 1.7703, "radialDensityGcm3": [
            {"radiusMm": 5.0, "densityGcm3": 1.84, "simulationDensityGcm3": 1.85},
            {"radiusMm": 15.0, "densityGcm3": 1.76, "simulationDensityGcm3": 1.82},
        ]},
        "knownGap": _LI2006_GAP + "24 kPa 总流量约 0.902 SLM。",
    },
    {
        "id": "li2006-felt-h2-10kpa",
        "paper": "Li, Norinaga & Deutschmann, ECCOMAS CFD 2006, Modelling and simulation of materials synthesis",
        "evidenceLevel": "quantitative-spatial-endpoint-digitized-proxy",
        "sample": {"diameterMm": 40.0, "thicknessMm": 40.0, "initialPorosityPct": 92.9, "initialDensityGcm3": 0.122},
        "conditions": {"temperatureC": 1095.0, "pressureKPa": 30.0, "gas": "20 kPa CH4 + 10 kPa H2", "durationHours": 120.0},
        "target": {"timeHours": 120.0, "finalTotalPorosityPct": 30.95, "meanDensityGcm3": 1.45005, "radialDensityGcm3": [
            {"radiusMm": 5.0, "densityGcm3": 1.55, "simulationDensityGcm3": 1.74},
            {"radiusMm": 15.0, "densityGcm3": 1.35, "simulationDensityGcm3": 1.60},
        ]},
        "knownGap": _LI2006_GAP + "30 kPa 总流量约 1.128 SLM。",
    },
]

CONTEXTUAL_PAPER_DATA: list[dict[str, Any]] = [
    {
        "id": "coindreau2005-cmt",
        "paper": "Coindreau & Vignoles, Journal of Materials Research 20 (2005) 2328–2339",
        "doi": "10.1557/JMR.2005.0311",
        "manuscript": "https://hal.science/hal-00407500v1",
        "sourceLocation": "§2.1、§4.1、Table 1",
        "evidenceLevel": "journal-microstructure-only",
        "conditions": {"process": "isothermal isobaric CVI", "material": "needled C/C"},
        "observations": [
            {"sample": "CC0", "densityKgM3": 470, "densityPlusMinusKgM3": 25,
             "bulkPorosityPct": 73, "bulkPorosityPlusMinusPct": 1.5, "cmtPorosityPct": 71.0},
            {"sample": "CC1", "densityKgM3": 770, "densityPlusMinusKgM3": 35,
             "bulkPorosityPct": 58, "bulkPorosityPlusMinusPct": 2, "cmtPorosityPct": 49.2},
            {"sample": "CC2", "densityKgM3": 1520, "densityPlusMinusKgM3": 45,
             "bulkPorosityPct": 20, "bulkPorosityPlusMinusPct": 2.5, "cmtPorosityPct": 22.8,
             "cmtOpenPorosityPct": 21.6},
        ],
        "use": "整体孔隙率由称重换算，局部 CMT 孔隙率来自图像分割。CC1、CC2 取样深度不同，不是同件时间序列。",
    },
    {
        "id": "kim2021-industrial-icvi",
        "paper": "Kim et al., Carbon 172 (2021) 174–188",
        "doi": "10.1016/j.carbon.2020.10.001",
        "sourceLocation": "Abstract",
        "evidenceLevel": "journal-abstract-geometry-only",
        "conditions": {"gas": "methane", "material": "non-crimp fabric and felt"},
        "use": "工业炉的多层织物/毡预制体。摘要对照的是平均密度；空间演化是模拟，不能作为多件逐层实测。",
    },
    {
        "id": "zhang2002-cvi-felt-conditions",
        "paper": "Zhang, Hu & Hüttinger, Carbon 40 (2002) 2529–2545",
        "doi": "10.1016/S0008-6223(02)00206-3",
        "evidenceLevel": "conditions-cross-check-only",
        "conditions": {"temperatureC": [1070.0, 1095.0], "methanePressureKPa": [5.0, 30.0], "fiberVolumeFractionPct": 7.1, "durationHours": [20.0, 120.0]},
        "use": "用于检查模型工况覆盖范围和内外致密化趋势；当前可访问摘要未提供足够端点数值，不能伪造定量真值。",
    },
    {
        "id": "zhang2006-surface-area-ratio",
        "paper": "Zhang, Zhu & Hüttinger, Advances in Science and Technology 50 (2006) 107–114",
        "doi": "10.4028/www.scientific.net/AST.50.107",
        "evidenceLevel": "microstructure-cross-check-only",
        "conditions": {"temperatureC": 1095.0, "methanePressureKPa": 22.5, "fiberVolumeFractionPct": [7.1, 14.2], "surfaceAreaVolumeMmInv": [33.0, 71.0], "durationHours": [20.0, 120.0]},
        "use": "用于约束纤维半径/比表面积对渗流—沉积耦合的影响；摘要没有给出可审计的密度表，不能作为定量真值。",
    },
    {
        "id": "zhou2024-industrial-geometry",
        "paper": "Zhou et al., Coatings 14 (2024) 756",
        "doi": "10.3390/coatings14060756",
        "evidenceLevel": "industrial-geometry-cross-check",
        "conditions": {"tubeOuterDiameterMm": 1185.0, "tubeInnerDiameterMm": 1130.0, "tubeHeightMm": 560.0, "reportedAverageDensityImprovementPct": 5.7, "reportedDensificationRateIncreasePct": 26.5},
        "use": "工业圆筒优化比例来自模拟。§2.3 图 4 的实验对照引用 Tang 2018，不是新增圆筒实测。",
    },
    # Keep these observations outside QUANTITATIVE_BENCHMARKS: the missing
    # boundary conditions cannot be replaced by the default furnace or gas.
    {
        "id": "wang2021-needled-blocks",
        "paper": "王梦千等，材料科学与工艺 29(4) (2021) 25–32",
        "doi": "10.11951/j.issn.1005-0299.20200330",
        "sourceLocation": "§1、§2.1 图 3–5 对应实验正文",
        "evidenceLevel": "experimental-summary-only",
        "conditions": {
            "lengthMm": 150, "widthMm": 15, "initialDensityGcm3": 0.45,
            "temperatureC": 1075, "durationHours": 120, "gas": "甲烷 92%、乙烷 5%、丙烷 3%（按 §1）",
        },
        "observations": [
            {"figure": 3, "pressureKPa": 10, "residenceTimeS": 1, "thicknessMm": 16,
             "meanDensityGcm3": 1.06, "openPorosityPct": 43.02, "axialDensityRangeGcm3": [0.81, 1.36]},
            {"figure": 3, "pressureKPa": 10, "residenceTimeS": 1, "thicknessMm": 26,
             "meanDensityGcm3": 0.91, "openPorosityPct": 51.61, "axialDensityRangeGcm3": [0.77, 1.08]},
            {"figure": 4, "pressureKPa": 20, "residenceTimeS": 1, "thicknessMm": 16,
             "meanDensityGcm3": 1.45, "openPorosityPct": 20.97, "axialDensityRangeGcm3": [1.40, 1.56]},
            {"figure": 4, "pressureKPa": 20, "residenceTimeS": 1, "thicknessMm": 26,
             "meanDensityGcm3": 1.43, "openPorosityPct": 22.33, "axialDensityRangeGcm3": [1.34, 1.55]},
            {"figure": 5, "pressureKPa": 20, "residenceTimeS": 0.1, "thicknessMm": 16,
             "meanDensityGcm3": 1.74, "openPorosityPct": 9.65, "axialDensityRangeGcm3": [1.71, 1.78]},
            {"figure": 5, "pressureKPa": 20, "residenceTimeS": 0.1, "thicknessMm": 26,
             "meanDensityGcm3": 1.72, "openPorosityPct": 10.87, "axialDensityRangeGcm3": [1.68, 1.74]},
        ],
        "use": "针刺长条试样，不是多层料架。需复原混合气和流道；开孔率不是总孔隙率，轴向范围不是逐点剖面。",
    },
    {
        "id": "li2015-thermal-gradient",
        "paper": "李艳等，无机材料学报 30(2) (2015) 153–158",
        "doi": "10.15541/jim20140291",
        "sourceLocation": "摘要及图 1 图注",
        "evidenceLevel": "experimental-abstract-only",
        "conditions": {"process": "整体毡 TG-CVI"},
        "observations": [
            {"sample": "A", "controlledWall": "outer", "densityGcm3": 0.64, "wallProfile": "两边高中间低"},
            {"sample": "B", "controlledWall": "inner", "densityGcm3": 0.98, "wallProfile": "均匀"},
        ],
        "use": "内外壁分别控温的热梯度实验；未复原热边界，不能用默认等温圆筒评分。",
    },
    {
        "id": "goujard2004-channel-stack",
        "paper": "Goujard 等，专利公开 US20040071877A1",
        "url": "https://patents.google.com/patent/US20040071877A1/en",
        "sourceLocation": "[0103]、[0123]–[0133]，试验 1–5",
        "evidenceLevel": "patent-reported-only",
        "conditions": {
            "layers": 23, "outerDiameterMm": 480, "innerDiameterMm": 260, "thicknessMm": 36,
            "fiberVolumeFractionPct": 23, "gas": "甲烷/丙烷", "approxFlowLMin": 70, "approxExternalPressureMbar": 14,
        },
        "observations": [
            {"test": 1, "mode": "forced", "durationHours": 200, "meanRelativeDensity": 1.44},
            {"test": 2, "mode": "directed", "durationHours": 250, "meanRelativeDensity": 1.19},
            {"test": 3, "mode": "spacer", "leakAreaCm2": 11, "durationHours": 250, "meanRelativeDensity": 1.47},
            {"test": 4, "mode": "spacer", "leakAreaCm2": 3.6, "durationHours": 250, "meanRelativeDensity": 1.47},
            {"test": 5, "mode": "preheater", "leakAreaCm2": 2.35, "durationHours": 250, "meanRelativeDensity": 1.48},
        ],
        "use": "23 层中心通道环片，超过内置 12 层上限；混合气和旁路工装不等价。原文平均相对密度不是逐层绝对密度。",
    },
]


LiBoundary = Literal["proxy", "isothermal", "sealed-5mm", "sealed-2mm-fixed-flow", "sealed-2mm"]


class BenchmarkRunRequest(BaseModel):
    caseIds: Optional[list[str]] = Field(default=None, max_length=8)
    kineticScale: float = Field(default=1.0, ge=0.02, le=50.0)
    gridResolution: Literal["fast", "standard", "fine"] = "standard"
    macroSteps: int = Field(default=4, ge=2, le=8)
    fitSharedScale: bool = False
    includeHoldoutValidation: bool = True
    includeGridSensitivity: bool = False
    includeFlowSensitivity: bool = True
    includeLi2008: bool = False
    li2008Boundary: LiBoundary = "proxy"
    li2008MinIterations: Literal[3, 8, 16] = 3
    hydrogenInhibitionScale: float = Field(default=1.0, ge=0.1, le=10.0)
    surfaceActivationScale: float = Field(default=1.0, ge=0.5, le=1.5)
    hydrogenSiteSaturation: SiteSaturation = False
    speciesConvergenceMode: SpeciesConvergenceMode = "fixed"
    speciesRtol: float = Field(default=1.0e-3, ge=1.0e-6, le=1.0e-1, allow_inf_nan=False)
    speciesMaxIterations: int = Field(default=40, ge=2, le=128)
    speciesRelaxation: float = Field(default=1.0, ge=0.2, le=1.0, allow_inf_nan=False)
    inletControlMode: InletControlMode = "flow"
    microstructureModel: MicrostructureModel = "legacy"
    kineticsModel: KineticsModel = "legacy"
    wallReactionMode: WallReactionMode = "off"
    fiberOrientation: FiberOrientation = "isotropic"
    thermalBoundaryMode: ThermalBoundaryMode = "legacy"
    substepConservationMode: SubstepConservationMode = "legacy-frozen"
    textureDensityCoupling: bool = False
    textureDensityModel: TextureDensityModel = "legacy"
    molarExpansionFlow: bool = False
    buoyancyMode: BuoyancyMode = "legacy"
    overcoatModel: OvercoatModel = "off"
    locale: Optional[Literal["en", "zh-CN"]] = None

    @model_validator(mode="after")
    def validate_species_convergence(self) -> "BenchmarkRunRequest":
        if self.speciesConvergenceMode == "fixed" and self.speciesRelaxation != 1.0:
            raise ValueError("固定迭代模式不支持自定义欠松弛系数，请切换到自适应组分收敛模式")
        if self.kineticsModel in PROPANE_KINETICS_MODELS:
            if self.kineticsModel == "m9-propane-2tier-pah":
                raise ValueError("CVI-7/1 文献基准仅包含甲烷工况，不支持丙烷动力学模型 (m9-propane-2tier-pah)")
            if self.kineticsModel == "m8-propane-pah":
                raise ValueError("CVI-7/1 文献基准仅包含甲烷工况，不支持丙烷动力学模型 (m8-propane-pah)")
            raise ValueError("CVI-7/1 文献基准仅包含甲烷工况，不支持丙烷动力学模型 (m6-propane-pathway)")
        if self.kineticsModel == "m9-methane-creck-pah" and bool(self.hydrogenSiteSaturation):
            raise ValueError("M9 甲烷双层多环芳烃与 CRECK 表面动力学模型不能与传统氢气双位点/局部饱和模型同时启用")
        if self.kineticsModel == "m7-high-t-pah-soot" and bool(self.hydrogenSiteSaturation):
            raise ValueError("M7 高温多环芳烃炭黑动力学模型不能与传统氢气双位点/局部饱和模型同时启用")
        if self.kineticsModel == "m6-high-t-soot" and bool(self.hydrogenSiteSaturation):
            raise ValueError("M6 高温/低压甲烷动力学模型 (m6-high-t-soot) 不能与传统氢气双位点/局部饱和模型同时启用")
        if self.kineticsModel != "legacy" and bool(self.hydrogenSiteSaturation):
            raise ValueError("M3 动力学模型不能与传统氢气双位点/局部饱和模型同时启用")
        if self.textureDensityModel != "legacy" and not self.textureDensityCoupling:
            raise ValueError("启用 M4 织构-密度耦合模型 (zhang2002-h2-ch4) 必须同时启用 textureDensityCoupling")
        if self.hydrogenSiteSaturation and self.textureDensityCoupling:
            raise ValueError("氢气双位点模型不能与织构-密度耦合同时启用")
        return self


def _sample_volume_m3(case_id: str) -> float:
    if case_id == "tang2018-felt-transient":
        return 0.036 * 0.016 * 0.058
    if case_id.startswith("li2006-felt"):
        return math.pi * (0.020 ** 2) * 0.040
    return math.pi * (0.018 ** 2) * 0.020


def _interpolated_frame_value(frames: list[dict[str, Any]], key: str, time_h: float) -> float:
    ordered = sorted(frames, key=lambda frame: float(frame.get("time", 0.0)))
    if not ordered:
        return 0.0
    if time_h <= float(ordered[0].get("time", 0.0)):
        return float(ordered[0][key])
    if time_h >= float(ordered[-1].get("time", 0.0)):
        return float(ordered[-1][key])
    for before, after in zip(ordered[:-1], ordered[1:]):
        t0 = float(before.get("time", 0.0))
        t1 = float(after.get("time", 0.0))
        if t0 <= time_h <= t1 and t1 > t0:
            alpha = (time_h - t0) / (t1 - t0)
            return float(before[key]) * (1.0 - alpha) + float(after[key]) * alpha
    return float(ordered[-1][key])


def _benchmark_worker_init() -> None:
    # Each benchmark case already occupies a process; avoid BLAS thread oversubscription.
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")


def _decode_f32(encoded: str) -> np.ndarray:
    return np.frombuffer(base64.b64decode(encoded), dtype=np.float32)


def _radial_density_rows(result: dict[str, Any], target_points: list[dict[str, float]]) -> list[dict[str, float]]:
    voxel = result.get("voxel") or {}
    stages = voxel.get("densityStagesB64") or []
    if not stages or not target_points:
        return []
    nx, ny, nz = int(voxel["nx"]), int(voxel["ny"]), int(voxel["nz"])
    arr = _decode_f32(stages[-1]).reshape((nz, ny, nx))
    dx, dy, dz = float(voxel["dx"]), float(voxel["dy"]), float(voxel["dz"])
    r_f = (nx * dx) / 2.0
    height = ny * dy
    x = -r_f + (np.arange(nx) + 0.5) * dx
    z = -r_f + (np.arange(nz) + 0.5) * dz
    y = -height / 2.0 + (np.arange(ny) + 0.5) * dy
    zz, xx = np.meshgrid(z, x, indexing="ij")
    radial_mm = np.hypot(xx, zz)
    # Keep the central-third sampling region fixed across export revisions.
    central_y = np.abs(y) <= height / 6.0
    if not np.any(central_y):
        central_y[int(ny // 2)] = True
    arr = arr[:, central_y, :]
    rows = []
    tol = max(dx, dz) * 0.8
    for point in target_points:
        target_r = float(point["radiusMm"])
        radial_sel = np.abs(radial_mm - target_r) <= tol
        vals = arr[radial_sel[:, None, :] & (arr > 0.05)]
        if vals.size == 0:
            iz, ix = np.unravel_index(np.argmin(np.abs(radial_mm - target_r)), radial_mm.shape)
            vals = arr[iz, :, ix][arr[iz, :, ix] > 0.05]
        pred = float(np.mean(vals)) if vals.size else 0.0
        target = float(point["densityGcm3"])
        row = {
            "radiusMm": target_r,
            "targetDensityGcm3": target,
            "predictedDensityGcm3": pred,
            "densityErrorGcm3": pred - target,
        }
        if point.get("simulationDensityGcm3") is not None:
            reference = float(point["simulationDensityGcm3"])
            row["referenceSimulationDensityGcm3"] = reference
            row["referenceSimulationErrorGcm3"] = pred - reference
        rows.append(row)
    return rows


def _evaluate_case_row(
    case_id: str,
    grid_resolution: str,
    macro_steps: int,
    kinetic_scale: float,
    flow_multiplier: float,
    hydrogen_scale: float = 1.0,
    activation_scale: float = 1.0,
    methane_activation_scale: float = 1.0,
    hydrogen_site_saturation: SiteSaturation = False,
    species_convergence_mode: SpeciesConvergenceMode = "fixed",
    species_rtol: float = 1.0e-3,
    species_max_iterations: int = 40,
    species_relaxation: float = 1.0,
    inlet_control_mode: InletControlMode = "flow",
    microstructure_model: MicrostructureModel = "legacy",
    kinetics_model: KineticsModel = "legacy",
    wall_reaction_mode: WallReactionMode = "off",
    fiber_orientation: FiberOrientation = "isotropic",
    thermal_boundary_mode: ThermalBoundaryMode = "legacy",
    substep_conservation_mode: SubstepConservationMode = "legacy-frozen",
    texture_density_coupling: bool = False,
    texture_density_model: TextureDensityModel = "legacy",
    molar_expansion_flow: bool = False,
    buoyancy_mode: BuoyancyMode = "legacy",
    overcoat_model: OvercoatModel = "off",
) -> dict[str, Any]:
    meta = next(case for case in QUANTITATIVE_BENCHMARKS if case["id"] == case_id)
    config = _benchmark_config(case_id)
    data = config.model_dump()
    data["gridResolution"] = grid_resolution
    data["macroSteps"] = macro_steps
    data["kineticScale"] = kinetic_scale
    data["kineticScaleSource"] = "manual" if kinetic_scale != 1.0 else "nominal"
    scaled_flow = min(100.0, max(0.1, float(data["flow"]) * flow_multiplier))
    data["flow"] = scaled_flow
    data["hydrogenInhibitionScale"] = hydrogen_scale
    data["surfaceActivationScale"] = activation_scale
    data["methaneActivationScale"] = methane_activation_scale
    data["hydrogenSiteSaturation"] = hydrogen_site_saturation
    data["speciesConvergenceMode"] = species_convergence_mode
    data["speciesRtol"] = species_rtol
    data["speciesMaxIterations"] = species_max_iterations
    data["speciesRelaxation"] = species_relaxation
    data["microstructureModel"] = microstructure_model
    data["kineticsModel"] = kinetics_model
    data["wallReactionMode"] = wall_reaction_mode
    data["fiberOrientation"] = fiber_orientation
    data["thermalBoundaryMode"] = thermal_boundary_mode
    data["substepConservationMode"] = substep_conservation_mode
    data["textureDensityCoupling"] = texture_density_coupling
    data["textureDensityModel"] = texture_density_model
    data["molarExpansionFlow"] = molar_expansion_flow
    data["buoyancyMode"] = buoyancy_mode
    data["overcoatModel"] = overcoat_model
    config = Config(**data)
    arrangement = _benchmark_arrangement(case_id, config)
    if inlet_control_mode == "velocity":
        grid_probe = (
            build_axisymmetric_grid(config, arrangement)
            if is_axisymmetric_case(config, arrangement)
            else build_3d_grid(config, arrangement)
        )
        q_hot = slm_to_actual_volumetric_flow(scaled_flow, config.pressure * 1000.0, config.temperature + 273.15)
        u_hot = min(50.0, max(1.0e-4, q_hot / max(grid_probe.inlet_area, 1.0e-12)))
        vel_data = {
            **data,
            "inletControlMode": "velocity",
            "inletVelocityMs": u_hot,
            "inletVelocityTemperatureBasis": "hot-setpoint",
            "inletAreaBasis": "open-grid",
            "flow": None,
        }
        config = Config(**vel_data)
    result = run_simulation(config, arrangement)
    final = result["frames"][-1]
    target_porosity = float(meta["target"]["finalTotalPorosityPct"])
    predicted_porosity = float(final["porosity"])
    predicted_density = float(final["mean"])
    initial_density = float(meta["sample"].get("initialDensityGcm3", config.initialDensity))
    transient_target = meta["target"].get("transientDensityGcm3") or []
    if transient_target:
        target_density = float(transient_target[-1]["densityGcm3"])
    elif meta["target"].get("meanDensityGcm3") is not None:
        # Li's porosity values are reverse-engineered from the digitized radial
        # density profile rather than independently measured. Keep the density
        # target in the same basis instead of round-tripping through porosity.
        target_density = float(meta["target"]["meanDensityGcm3"])
    else:
        # Porosity is a volume fraction, not a bulk-density measurement. Convert it
        # to deposited mass by adding only the pore-volume reduction times the
        # pyrocarbon density to the already present fiber mass; counting the fibers
        # as 2.10 g/cm3 pyrocarbon would overstate the target gain.
        initial_porosity = float(meta["sample"].get("initialPorosityPct", 100.0 * (1.0 - initial_density / max(config.fiberDensity, 1.0e-9))))
        target_density = initial_density + RHO_PYC * max(initial_porosity - target_porosity, 0.0) / 100.0
    density_error_pct = (predicted_density - target_density) / max(target_density - initial_density, 1e-9) * 100.0

    transient_rows: list[dict[str, float]] = []
    transient_abs_errors: list[float] = []
    transient_signed_errors: list[float] = []
    transient_sq_errors: list[float] = []
    for point in transient_target:
        t_h = float(point["timeHours"])
        target_d = float(point["densityGcm3"])
        pred_d = _interpolated_frame_value(result["frames"], "mean", t_h)
        if t_h <= 0.0:
            rel_err = 0.0 if abs(pred_d - target_d) < 0.02 else (pred_d - target_d) / max(target_d, 1e-9) * 100.0
        else:
            rel_err = (pred_d - target_d) / max(target_d - initial_density, 1e-9) * 100.0
            transient_abs_errors.append(abs(rel_err))
            transient_signed_errors.append(rel_err)
            transient_sq_errors.append(rel_err ** 2)
        transient_rows.append({
            "timeHours": t_h,
            "targetDensityGcm3": target_d,
            "predictedDensityGcm3": pred_d,
            "densityGainRelativeErrorPct": rel_err,
        })

    if transient_sq_errors:
        objective_error = math.sqrt(sum(transient_sq_errors) / len(transient_sq_errors))
        transient_mean_abs = sum(transient_abs_errors) / len(transient_abs_errors)
        transient_signed_mean = sum(transient_signed_errors) / len(transient_signed_errors)
    else:
        objective_error = density_error_pct
        transient_mean_abs = None
        transient_signed_mean = density_error_pct

    radial_rows = _radial_density_rows(result, meta["target"].get("radialDensityGcm3") or [])
    radial_abs = [abs(row["densityErrorGcm3"]) for row in radial_rows]
    radial_mean_abs = sum(radial_abs) / len(radial_abs) if radial_abs else None
    radial_rms = math.sqrt(sum(row["densityErrorGcm3"] ** 2 for row in radial_rows) / len(radial_rows)) if radial_rows else None
    reference_errors = [row["referenceSimulationErrorGcm3"] for row in radial_rows if row.get("referenceSimulationErrorGcm3") is not None]
    reference_rms = math.sqrt(sum(err ** 2 for err in reference_errors) / len(reference_errors)) if reference_errors else None

    volume_cm3 = _sample_volume_m3(case_id) * 1.0e6
    return {
        **meta,
        "prediction": {
            "solverModeUsed": result["solverModeUsed"],
            "audit": result.get("diagnostics", {}).get("numericalAudit"),
            "boundaryAudit": result.get("diagnostics", {}).get("boundaryAudit"),
            "speciesConvergenceSteps": result.get("diagnostics", {}).get("speciesConvergence"),
            "finalPorosityPct": predicted_porosity,
            "finalDensityGcm3": predicted_density,
            "massGainG": float(final["gain"]),
            "sampleVolumeCm3": volume_cm3,
            "transientDensityCurve": transient_rows,
            "radialDensityProfile": radial_rows,
        },
        "targetDerived": {
            "finalDensityGcm3": target_density,
            "massGainG": (target_density - initial_density) * volume_cm3,
        },
        "error": {
            "porosityPointPct": predicted_porosity - target_porosity,
            "densityGainRelativePct": density_error_pct,
            "objectiveDensityGainRelativePct": objective_error,
            "transientMeanAbsDensityGainRelativePct": transient_mean_abs,
            "transientSignedMeanDensityGainRelativePct": transient_signed_mean,
            "radialMeanAbsDensityErrorGcm3": radial_mean_abs,
            "radialRmsDensityErrorGcm3": radial_rms,
            "radialReferenceSimulationRmsDensityErrorGcm3": reference_rms,
        },
    }


CasePayload = tuple[BenchmarkRunRequest, str, float, float]


def _evaluate_case_worker(payload: CasePayload) -> dict[str, Any]:
    req, case_id, kinetic_scale, flow_multiplier = payload
    return _evaluate_case_row(
        case_id, req.gridResolution, req.macroSteps, kinetic_scale, flow_multiplier,
        req.hydrogenInhibitionScale, req.surfaceActivationScale,
        hydrogen_site_saturation=req.hydrogenSiteSaturation,
        species_convergence_mode=req.speciesConvergenceMode,
        species_rtol=req.speciesRtol,
        species_max_iterations=req.speciesMaxIterations,
        species_relaxation=req.speciesRelaxation,
        inlet_control_mode=req.inletControlMode,
        microstructure_model=req.microstructureModel,
        kinetics_model=req.kineticsModel,
        wall_reaction_mode=req.wallReactionMode,
        fiber_orientation=req.fiberOrientation,
        thermal_boundary_mode=req.thermalBoundaryMode,
        substep_conservation_mode=req.substepConservationMode,
        texture_density_coupling=req.textureDensityCoupling,
        texture_density_model=req.textureDensityModel,
        molar_expansion_flow=req.molarExpansionFlow,
        buoyancy_mode=req.buoyancyMode,
        overcoat_model=req.overcoatModel,
    )


def _evaluate_payloads_parallel(payloads: list[CasePayload]) -> list[dict[str, Any]]:
    if len(payloads) <= 1 or os.getenv("CVI_BENCHMARK_SERIAL") == "1":
        return [_evaluate_case_worker(payload) for payload in payloads]
    workers = min(len(payloads), max(1, min(8, (os.cpu_count() or 2) - 1)))
    with ProcessPoolExecutor(max_workers=workers, initializer=_benchmark_worker_init) as pool:
        return list(pool.map(_evaluate_case_worker, payloads, chunksize=1))


def _mean_abs_error(rows: list[dict[str, Any]]) -> float:
    abs_errors = [abs(row["error"]["transientMeanAbsDensityGainRelativePct"] if row["error"]["transientMeanAbsDensityGainRelativePct"] is not None else row["error"]["densityGainRelativePct"]) for row in rows]
    return sum(abs_errors) / len(abs_errors) if abs_errors else 0.0


def _unique_preserving_order(values: list[str]) -> list[str]:
    return list(dict.fromkeys(values))


def _evaluate_rows(req: BenchmarkRunRequest, kinetic_scale: float, flow_multiplier: float = 1.0) -> tuple[list[dict[str, Any]], float]:
    selected = {case["id"]: case for case in QUANTITATIVE_BENCHMARKS}
    if req.caseIds:
        missing = [case_id for case_id in req.caseIds if case_id not in selected]
        if missing:
            raise ValueError("未知文献基准: " + ", ".join(missing))
        selected = {case_id: selected[case_id] for case_id in _unique_preserving_order(req.caseIds)}

    payloads = [(req, case_id, kinetic_scale, flow_multiplier) for case_id in selected]
    rows = _evaluate_payloads_parallel(payloads)
    return rows, _mean_abs_error(rows)


def _li2008_reactor(
    config: Config, boundary: LiBoundary,
) -> tuple[Config, list[ArrangementObject], CylindricalGrid | None]:
    objects = li2006_arrangement(config)
    if boundary == "proxy":
        return config, objects, None
    if boundary == "isothermal":
        return config, objects, build_axisymmetric_grid(config, objects)
    if boundary not in ("sealed-5mm", "sealed-2mm-fixed-flow", "sealed-2mm"):
        raise ValueError("未知 Li 2008 边界对照")

    # Li 2006 Fig. 5 shows only a narrow free-flow channel at the two
    # ends. Hold the felt fixed; the gap is a sensitivity assumption.
    felt, bottom, _ = objects
    objects = [felt, bottom, bottom.model_copy(update={"id": "top-seal", "y": -bottom.y})]
    radius_mm = 25 if boundary == "sealed-5mm" else 22
    config = Config(**{**config.model_dump(), "diameter": 2 * radius_mm,
                       "inletOpeningMm": radius_mm, "outletOpeningMm": radius_mm,
                       "inletRadiusMm": 0.0, "outletRadiusMm": 0.0})
    cells_per_mm = {"fast": 1, "standard": 2, "fine": 3}[config.gridResolution]
    mesh = build_axisymmetric_grid(config, objects, bare_dimensions=(
        radius_mm * cells_per_mm, round(config.height * cells_per_mm),
    ))
    if boundary != "sealed-2mm-fixed-flow":
        # Convert the hot velocity over the actual open ring to standard L/min (273.15 K / 101.325 kPa).
        flow = velocity_to_slm(
            li2008.SOURCE["conditions"]["inletVelocityMS"],
            mesh.inlet_area,
            config.pressure * 1000.0,
            config.temperature + 273.15,
        )
        config = Config(**{**config.model_dump(), "flow": flow})
    return config, objects, mesh


def run_li2008_transfer(
    grid: str, site_model: SiteSaturation, steps: int = 8, *,
    boundary: LiBoundary = "proxy", min_iterations: int = 3,
    species_convergence_mode: SpeciesConvergenceMode = "fixed",
    species_rtol: float = 1.0e-3,
    species_max_iterations: int = 40,
    species_relaxation: float = 1.0,
    inlet_control_mode: InletControlMode = "flow",
    microstructure_model: MicrostructureModel = "legacy",
    kinetics_model: KineticsModel = "legacy",
    wall_reaction_mode: WallReactionMode = "off",
    fiber_orientation: FiberOrientation = "isotropic",
    thermal_boundary_mode: ThermalBoundaryMode = "legacy",
    substep_conservation_mode: SubstepConservationMode = "legacy-frozen",
    texture_density_coupling: bool = False,
    texture_density_model: TextureDensityModel = "legacy",
    molar_expansion_flow: bool = False,
    buoyancy_mode: BuoyancyMode = "legacy",
    overcoat_model: OvercoatModel = "off",
) -> dict:
    """Separate forward solves: never feed these errors back into the shared fit."""
    if kinetics_model in PROPANE_KINETICS_MODELS:
        if kinetics_model == "m9-propane-2tier-pah":
            raise ValueError("CVI-7/1 文献基准仅包含甲烷工况，不支持丙烷动力学模型 (m9-propane-2tier-pah)")
        if kinetics_model == "m8-propane-pah":
            raise ValueError("CVI-7/1 文献基准仅包含甲烷工况，不支持丙烷动力学模型 (m8-propane-pah)")
        raise ValueError("CVI-7/1 文献基准仅包含甲烷工况，不支持丙烷动力学模型 (m6-propane-pathway)")
    if steps not in (4, 8, 16):
        raise ValueError("Li 2008 需要在 30 和 90 h 精确保存截面")
    if species_convergence_mode == "fixed" and min_iterations not in (3, 8, 16):
        raise ValueError("Li 2008 组分迭代下限仅支持 3、8 或 16")
    conditions = li2008.SOURCE["conditions"]
    cases = []
    for fiber_pct in li2008.CURVES:
        base = _li_reactor_config(conditions["methanePressureKPa"], 0, fiber_pct / 100)
        config = Config(**{
            **base.model_dump(), "temperature": conditions["temperatureK"] - 273.15,
            "gridResolution": grid, "macroSteps": steps, "hydrogenSiteSaturation": site_model,
            "speciesConvergenceMode": species_convergence_mode,
            "speciesRtol": species_rtol,
            "speciesMaxIterations": species_max_iterations,
            "speciesRelaxation": species_relaxation,
            "microstructureModel": microstructure_model,
            "kineticsModel": kinetics_model,
            "wallReactionMode": wall_reaction_mode,
            "fiberOrientation": fiber_orientation,
            "thermalBoundaryMode": thermal_boundary_mode,
            "substepConservationMode": substep_conservation_mode,
            "textureDensityCoupling": texture_density_coupling,
            "textureDensityModel": texture_density_model,
            "molarExpansionFlow": molar_expansion_flow,
            "buoyancyMode": buoyancy_mode,
            "overcoatModel": overcoat_model,
        })
        config, objects, mesh = _li2008_reactor(config, boundary)
        if inlet_control_mode == "velocity":
            ref_area = mesh.inlet_area if mesh is not None else build_axisymmetric_grid(config, objects).inlet_area
            if boundary in ("sealed-5mm", "sealed-2mm"):
                u_hot = float(conditions["inletVelocityMS"])
            else:
                q_hot_ref = slm_to_actual_volumetric_flow(
                    float(config.flow), config.pressure * 1000.0, conditions["temperatureK"]
                )
                u_hot = q_hot_ref / max(ref_area, 1.0e-12)
            config = Config(**{
                **config.model_dump(),
                "inletControlMode": "velocity",
                "inletVelocityMs": u_hot,
                "inletVelocityTemperatureBasis": "hot-setpoint",
                "inletAreaBasis": "open-grid",
                "flow": None,
            })
        result = run_simulation(config, objects, isothermal_grid=mesh, species_iterations=min_iterations)
        area = result["diagnostics"]["meshStats"]["inletAreaMm2"]
        sc_summary = result["diagnostics"]["numericalAudit"]["speciesConvergence"]
        boundary_audit = result["diagnostics"].get("boundaryAudit")
        iterations = int(sc_summary["maxIterations"])
        effective_flow = (
            float(boundary_audit["flowAndVelocity"]["effectiveFlowSlm"])
            if boundary_audit and boundary_audit["flowAndVelocity"]["effectiveFlowSlm"] is not None
            else float(config.flow or 0.0)
        )
        # Compare all ports at the paper's hot reference state, not the
        # actual cold-face velocity in the coupled furnace proxy.
        hot_flow = slm_to_actual_volumetric_flow(
            effective_flow, config.pressure * 1000.0, conditions["temperatureK"]
        )
        cases.append({**li2008.evaluate(result, fiber_pct), "flowSLM": effective_flow,
                      "inletAreaMm2": area, "hotEquivalentVelocityMS": hot_flow / (area * 1e-6),
                      "boundaryAudit": boundary_audit,
                      "speciesIterations": iterations,
                      "speciesConvergence": sc_summary,
                      "speciesConvergenceSteps": result["diagnostics"]["speciesConvergence"],
                      "initialDensityGcm3": config.initialDensity, "fiberRadiusUm": config.fiberRadiusUm})
    return {"source": li2008.SOURCE, "gridResolution": grid, "macroSteps": steps,
            "boundary": boundary, "minIterations": min_iterations,
            "inletControlMode": inlet_control_mode,
            "speciesConvergenceMode": species_convergence_mode,
            "speciesRtol": species_rtol,
            "speciesMaxIterations": species_max_iterations,
            "speciesRelaxation": species_relaxation,
            "microstructureModel": microstructure_model,
            "kineticsModel": kinetics_model,
            "wallReactionMode": wall_reaction_mode,
            "fiberOrientation": fiber_orientation,
            "thermalBoundaryMode": thermal_boundary_mode,
            "substepConservationMode": substep_conservation_mode,
            "textureDensityCoupling": texture_density_coupling,
            "textureDensityModel": texture_density_model,
            "molarExpansionFlow": molar_expansion_flow,
            "buoyancyMode": buoyancy_mode,
            "overcoatModel": overcoat_model,
            "hydrogenSiteSaturation": site_model, "cases": cases}


def run_quantitative_benchmarks(req: BenchmarkRunRequest) -> dict[str, Any]:
    nominal_scales = req.kineticScale == req.hydrogenInhibitionScale == req.surfaceActivationScale == 1.0
    if req.includeLi2008 and (req.fitSharedScale or not nominal_scales):
        raise ValueError("Li 2008 跨工况复核需关闭拟合并保持名义倍率")
    kinetic_scale = req.kineticScale
    scale_trials: list[dict[str, float]] = []
    if req.fitSharedScale and req.caseIds and len(req.caseIds) < 3:
        raise ValueError("共享跨工况拟合必须至少同时包含三个独立文献工况；单端点请关闭 fitSharedScale")
    if req.fitSharedScale:
        # Shared-scale cross-validation: one coefficient must simultaneously explain all
        # selected literature cases. Coarse candidates are evaluated in parallel first;
        # a bounded continuous refinement then removes the arbitrary grid spacing.
        candidates = [0.05, 0.1, 0.14, 0.18, 0.25, 0.5, 1.0]
        case_ids = _unique_preserving_order(req.caseIds or [case["id"] for case in QUANTITATIVE_BENCHMARKS])
        known_ids = {case["id"] for case in QUANTITATIVE_BENCHMARKS}
        missing = [case_id for case_id in case_ids if case_id not in known_ids]
        if missing:
            raise ValueError("未知文献基准: " + ", ".join(missing))
        payloads = [
            (req, case_id, candidate, 1.0)
            for candidate in candidates
            for case_id in case_ids
        ]
        all_rows = _evaluate_payloads_parallel(payloads)
        rows_by_scale: dict[float, dict[str, dict[str, Any]]] = {}
        offset = 0
        for candidate in candidates:
            trial_rows = all_rows[offset:offset + len(case_ids)]
            offset += len(case_ids)
            rows_by_scale[candidate] = {row["id"]: row for row in trial_rows}
            scale_trials.append({"kineticScale": candidate, "meanAbsDensityGainRelativeErrorPct": _mean_abs_error(trial_rows)})

        def objective_rows(scale: float, subset_ids: list[str]) -> float:
            return sum(rows_by_scale[scale][case_id]["error"]["objectiveDensityGainRelativePct"] ** 2 for case_id in subset_ids) / max(len(subset_ids), 1)

        def rows_at_scale(scale: float) -> dict[str, dict[str, Any]]:
            key = round(float(scale), 8)
            if key not in rows_by_scale:
                trial_payloads = [(req, case_id, key, 1.0) for case_id in case_ids]
                trial_rows = _evaluate_payloads_parallel(trial_payloads)
                rows_by_scale[key] = {row["id"]: row for row in trial_rows}
                scale_trials.append({"kineticScale": key, "meanAbsDensityGainRelativeErrorPct": _mean_abs_error(trial_rows)})
            return rows_by_scale[key]

        def objective(scale: float, subset_ids: list[str]) -> float:
            rows_at_scale(scale)
            return objective_rows(round(float(scale), 8), subset_ids)

        def fit_scale(subset_ids: list[str]) -> float:
            best_coarse = min(candidates, key=lambda scale: objective_rows(scale, subset_ids))
            best_idx = candidates.index(best_coarse)
            if best_idx == 0 or best_idx == len(candidates) - 1:
                return best_coarse
            try:
                from scipy.optimize import minimize_scalar
            except ImportError:
                return best_coarse
            lower = candidates[best_idx - 1]
            upper = candidates[best_idx + 1]
            opt = minimize_scalar(
                lambda x: objective(float(x), subset_ids),
                bounds=(lower, upper),
                method="bounded",
                options={"xatol": 0.004, "maxiter": 7},
            )
            refined = round(float(opt.x), 8)
            if opt.success and lower < refined < upper and objective(refined, subset_ids) <= objective(best_coarse, subset_ids):
                return refined
            return best_coarse

        kinetic_scale = fit_scale(case_ids)
        rows_at_scale(kinetic_scale)
        rows = [rows_by_scale[kinetic_scale][case_id] for case_id in case_ids]
        mean_abs = _mean_abs_error(rows)
    else:
        rows, mean_abs = _evaluate_rows(req, kinetic_scale)

    holdout_rows: list[dict[str, Any]] = []
    if req.fitSharedScale and req.includeHoldoutValidation and len(rows) >= 3:
        for held_out in rows:
            training_ids = [row["id"] for row in rows if row["id"] != held_out["id"]]
            best_scale = fit_scale(training_ids)
            rows_at_scale(best_scale)
            validation_row = rows_by_scale[best_scale][held_out["id"]]
            holdout_rows.append({
                "caseId": held_out["id"],
                "trainingCases": training_ids,
                "kineticScale": best_scale,
                "predictedFinalPorosityPct": validation_row["prediction"]["finalPorosityPct"],
                "targetFinalPorosityPct": validation_row["target"]["finalTotalPorosityPct"],
                "densityGainRelativeErrorPct": validation_row["error"]["densityGainRelativePct"],
            })

    holdout_mean_abs = (
        sum(abs(row["densityGainRelativeErrorPct"]) for row in holdout_rows) / len(holdout_rows)
        if holdout_rows else None
    )
    conservative_error = max(mean_abs, holdout_mean_abs or 0.0)
    if conservative_error <= 10.0:
        time_scale_status = "endpoint-time-scale-close-under-proxy"
    elif conservative_error <= 30.0:
        time_scale_status = "endpoint-time-scale-moderate-proxy"
    else:
        time_scale_status = "endpoint-time-scale-not-validated"

    grid_sensitivity: dict[str, Any] | None = None
    if req.includeGridSensitivity and req.gridResolution != "standard":
        standard_req = req.model_copy(update={"gridResolution": "standard", "fitSharedScale": False, "includeGridSensitivity": False})
        standard_rows, standard_mean_abs = _evaluate_rows(standard_req, kinetic_scale)
        grid_sensitivity = {
            "referenceGrid": "standard",
            "meanAbsDensityGainRelativeErrorPct": standard_mean_abs,
            "meanAbsoluteErrorShiftPctPoints": standard_mean_abs - mean_abs,
            "casePorosityShiftPctPoints": {
                row["id"]: row["prediction"]["finalPorosityPct"] - next(base for base in rows if base["id"] == row["id"])["prediction"]["finalPorosityPct"]
                for row in standard_rows
            },
        }

    flow_sensitivity: dict[str, Any] | None = None
    if req.includeFlowSensitivity:
        flow_case_rows: dict[str, dict[str, Any]] = {}
        for row in rows:
            entry = flow_case_rows.setdefault(row["id"], {"caseId": row["id"], "factorResults": []})
            entry["factorResults"].append({
                "flowMultiplier": 1.0,
                "finalPorosityPct": row["prediction"]["finalPorosityPct"],
                "densityGainRelativeErrorPct": row["error"]["densityGainRelativePct"],
            })
        for factor in (0.5, 1.5):
            factor_rows, _ = _evaluate_rows(req, kinetic_scale, flow_multiplier=factor)
            for row in factor_rows:
                entry = flow_case_rows.setdefault(row["id"], {"caseId": row["id"], "factorResults": []})
                entry["factorResults"].append({
                    "flowMultiplier": factor,
                    "finalPorosityPct": row["prediction"]["finalPorosityPct"],
                    "densityGainRelativeErrorPct": row["error"]["densityGainRelativePct"],
                })
        for entry in flow_case_rows.values():
            porosity_values = [item["finalPorosityPct"] for item in entry["factorResults"]]
            error_values = [item["densityGainRelativeErrorPct"] for item in entry["factorResults"]]
            entry["finalPorosityRangePct"] = [min(porosity_values), max(porosity_values)]
            entry["densityGainErrorRangePct"] = [min(error_values), max(error_values)]
        flow_sensitivity = {
            "assumption": "论文停留时间已知但反应管几何/流量不能唯一复原；此处显示流量 ±50% 对端点误差的敏感性。",
            "cases": list(flow_case_rows.values()),
        }

    scale_trials.sort(key=lambda trial: trial["kineticScale"])
    fixed_suite = (
        not req.fitSharedScale and req.gridResolution == "standard" and req.macroSteps == 4
        and nominal_scales
        and {row["id"] for row in rows} == {case["id"] for case in QUANTITATIVE_BENCHMARKS}
    )
    any_velocity_row = any(
        ((row.get("prediction") or {}).get("boundaryAudit") or {}).get("controlMode") not in (None, "flow")
        for row in rows
    )
    is_m10_trial = (
        req.buoyancyMode != "legacy"
        or req.overcoatModel != "off"
    )
    is_m9_trial = req.kineticsModel in ("m9-methane-creck-pah", "m9-propane-2tier-pah")
    is_m8_trial = (
        req.microstructureModel == "m8-laminate-crack"
        or req.kineticsModel == "m8-propane-pah"
    )
    is_m7_trial = (
        req.microstructureModel == "m7-dual-scale-tow"
        or req.kineticsModel == "m7-high-t-pah-soot"
    )
    is_m6_trial = (
        req.kineticsModel == "m6-high-t-soot"
        or req.wallReactionMode != "off"
    )
    is_m3_trial = (
        req.microstructureModel not in ("legacy", "m7-dual-scale-tow", "m8-laminate-crack")
        or (
            req.kineticsModel not in (
                "legacy",
                "m6-high-t-soot",
                "m7-high-t-pah-soot",
                "m8-propane-pah",
                "m9-methane-creck-pah",
                "m9-propane-2tier-pah",
            )
        )
        or req.fiberOrientation != "isotropic"
    )
    is_m4_trial = (
        req.thermalBoundaryMode != "legacy"
        or req.substepConservationMode != "legacy-frozen"
        or req.textureDensityCoupling
        or req.textureDensityModel != "legacy"
        or req.molarExpansionFlow
    )
    is_trial = (
        bool(req.hydrogenSiteSaturation)
        or req.speciesConvergenceMode != "fixed"
        or req.inletControlMode != "flow"
        or any_velocity_row
        or is_m3_trial
        or is_m4_trial
        or is_m6_trial
        or is_m7_trial
        or is_m8_trial
        or is_m9_trial
        or is_m10_trial
    )
    score = fixed_scorecard(rows, mean_abs) if fixed_suite else None
    interpretation_params: dict[str, Any] = {}
    if is_m10_trial:
        m10_parts: list[str] = []
        if req.buoyancyMode != "legacy":
            m10_parts.append(f"浮力对流={req.buoyancyMode}")
        if req.overcoatModel != "off":
            m10_parts.append(f"外表面结壳={req.overcoatModel}")
        if req.microstructureModel != "legacy":
            m10_parts.append(f"微结构={req.microstructureModel}")
        if req.kineticsModel != "legacy":
            m10_parts.append(f"动力学={req.kineticsModel}")
        if req.wallReactionMode != "off":
            m10_parts.append(f"炉壁反应={req.wallReactionMode}")
        if req.fiberOrientation != "isotropic":
            m10_parts.append(f"纤维取向={req.fiberOrientation}")
        if req.thermalBoundaryMode != "legacy":
            m10_parts.append(f"热边界={req.thermalBoundaryMode}")
        if req.substepConservationMode != "legacy-frozen":
            m10_parts.append(f"子步守恒={req.substepConservationMode}")
        if req.textureDensityModel != "legacy":
            m10_parts.append(f"织构密度={req.textureDensityModel}")
        elif req.textureDensityCoupling:
            m10_parts.append("织构密度耦合=legacy")
        if req.molarExpansionFlow:
            m10_parts.append("摩尔膨胀流=on")
        interpretation_code = "BENCHMARK_INTERP_M10_TRIAL"
        interpretation = (
            f"M10 物理候选试算（{'，'.join(m10_parts)}），不计入固定 CVI-7/1 验收；"
            "仅在 developmentMetrics 中汇报对照指标。"
        )
    elif is_m9_trial:
        m9_parts: list[str] = []
        if req.microstructureModel != "legacy":
            m9_parts.append(f"微结构={req.microstructureModel}")
        if req.kineticsModel != "legacy":
            m9_parts.append(f"动力学={req.kineticsModel}")
        if req.wallReactionMode != "off":
            m9_parts.append(f"炉壁反应={req.wallReactionMode}")
        if req.fiberOrientation != "isotropic":
            m9_parts.append(f"纤维取向={req.fiberOrientation}")
        if req.thermalBoundaryMode != "legacy":
            m9_parts.append(f"热边界={req.thermalBoundaryMode}")
        if req.substepConservationMode != "legacy-frozen":
            m9_parts.append(f"子步守恒={req.substepConservationMode}")
        if req.textureDensityModel != "legacy":
            m9_parts.append(f"织构密度={req.textureDensityModel}")
        elif req.textureDensityCoupling:
            m9_parts.append("织构密度耦合=legacy")
        if req.molarExpansionFlow:
            m9_parts.append("摩尔膨胀流=on")
        interpretation_code = "BENCHMARK_INTERP_M9_TRIAL"
        interpretation = (
            f"M9 物理候选试算（{'，'.join(m9_parts)}），不计入固定 CVI-7/1 验收；"
            "仅在 developmentMetrics 中汇报对照指标。"
        )
    elif is_m8_trial:
        m8_parts: list[str] = []
        if req.microstructureModel != "legacy":
            m8_parts.append(f"微结构={req.microstructureModel}")
        if req.kineticsModel != "legacy":
            m8_parts.append(f"动力学={req.kineticsModel}")
        if req.wallReactionMode != "off":
            m8_parts.append(f"炉壁反应={req.wallReactionMode}")
        if req.fiberOrientation != "isotropic":
            m8_parts.append(f"纤维取向={req.fiberOrientation}")
        if req.thermalBoundaryMode != "legacy":
            m8_parts.append(f"热边界={req.thermalBoundaryMode}")
        if req.substepConservationMode != "legacy-frozen":
            m8_parts.append(f"子步守恒={req.substepConservationMode}")
        if req.textureDensityModel != "legacy":
            m8_parts.append(f"织构密度={req.textureDensityModel}")
        elif req.textureDensityCoupling:
            m8_parts.append("织构密度耦合=legacy")
        if req.molarExpansionFlow:
            m8_parts.append("摩尔膨胀流=on")
        interpretation_code = "BENCHMARK_INTERP_M8_TRIAL"
        interpretation = (
            f"M8 物理候选试算（{'，'.join(m8_parts)}），不计入固定 CVI-7/1 验收；"
            "仅在 developmentMetrics 中汇报对照指标。"
        )
    elif is_m7_trial:
        m7_parts: list[str] = []
        if req.microstructureModel != "legacy":
            m7_parts.append(f"微结构={req.microstructureModel}")
        if req.kineticsModel != "legacy":
            m7_parts.append(f"动力学={req.kineticsModel}")
        if req.wallReactionMode != "off":
            m7_parts.append(f"炉壁反应={req.wallReactionMode}")
        if req.fiberOrientation != "isotropic":
            m7_parts.append(f"纤维取向={req.fiberOrientation}")
        if req.thermalBoundaryMode != "legacy":
            m7_parts.append(f"热边界={req.thermalBoundaryMode}")
        if req.substepConservationMode != "legacy-frozen":
            m7_parts.append(f"子步守恒={req.substepConservationMode}")
        if req.textureDensityModel != "legacy":
            m7_parts.append(f"织构密度={req.textureDensityModel}")
        elif req.textureDensityCoupling:
            m7_parts.append("织构密度耦合=legacy")
        if req.molarExpansionFlow:
            m7_parts.append("摩尔膨胀流=on")
        interpretation_code = "BENCHMARK_INTERP_M7_TRIAL"
        interpretation = (
            f"M7 物理候选试算（{'，'.join(m7_parts)}），不计入固定 CVI-7/1 验收；"
            "仅在 developmentMetrics 中汇报对照指标。"
        )
    elif is_m6_trial:
        m6_parts: list[str] = []
        if req.kineticsModel != "legacy":
            m6_parts.append(f"动力学={req.kineticsModel}")
        if req.wallReactionMode != "off":
            m6_parts.append(f"炉壁反应={req.wallReactionMode}")
        if req.microstructureModel != "legacy":
            m6_parts.append(f"微结构={req.microstructureModel}")
        if req.fiberOrientation != "isotropic":
            m6_parts.append(f"纤维取向={req.fiberOrientation}")
        if req.thermalBoundaryMode != "legacy":
            m6_parts.append(f"热边界={req.thermalBoundaryMode}")
        if req.substepConservationMode != "legacy-frozen":
            m6_parts.append(f"子步守恒={req.substepConservationMode}")
        if req.textureDensityModel != "legacy":
            m6_parts.append(f"织构密度={req.textureDensityModel}")
        elif req.textureDensityCoupling:
            m6_parts.append("织构密度耦合=legacy")
        if req.molarExpansionFlow:
            m6_parts.append("摩尔膨胀流=on")
        interpretation_code = "BENCHMARK_INTERP_M6_TRIAL"
        interpretation = (
            f"M6 物理候选试算（{'，'.join(m6_parts)}），不计入固定 CVI-7/1 验收；"
            "仅在 developmentMetrics 中汇报对照指标。"
        )
    elif is_m4_trial:
        m4_parts: list[str] = []
        if req.thermalBoundaryMode != "legacy":
            m4_parts.append(f"热边界={req.thermalBoundaryMode}")
        if req.substepConservationMode != "legacy-frozen":
            m4_parts.append(f"子步守恒={req.substepConservationMode}")
        if req.textureDensityModel != "legacy":
            m4_parts.append(f"织构密度={req.textureDensityModel}")
        elif req.textureDensityCoupling:
            m4_parts.append("织构密度耦合=legacy")
        if req.molarExpansionFlow:
            m4_parts.append("摩尔膨胀流=on")
        if req.microstructureModel != "legacy":
            m4_parts.append(f"微结构={req.microstructureModel}")
        if req.kineticsModel != "legacy":
            m4_parts.append(f"动力学={req.kineticsModel}")
        if req.fiberOrientation != "isotropic":
            m4_parts.append(f"纤维取向={req.fiberOrientation}")
        interpretation_code = "BENCHMARK_INTERP_M4_TRIAL"
        interpretation = (
            f"M4 物理候选试算（{'，'.join(m4_parts)}），不计入固定 CVI-7/1 验收；"
            "仅在 developmentMetrics 中汇报对照指标。"
        )
    elif is_m3_trial:
        m3_parts: list[str] = []
        if req.microstructureModel != "legacy":
            m3_parts.append(f"微结构={req.microstructureModel}")
        if req.kineticsModel != "legacy":
            m3_parts.append(f"动力学={req.kineticsModel}")
        if req.fiberOrientation != "isotropic":
            m3_parts.append(f"纤维取向={req.fiberOrientation}")
        interpretation_code = "BENCHMARK_INTERP_M3_TRIAL"
        interpretation = (
            f"M3 物理候选试算（{'，'.join(m3_parts)}），不计入固定 CVI-7/1 验收；"
            "仅在 developmentMetrics 中汇报对照指标。"
        )
    elif req.inletControlMode != "flow" or any_velocity_row:
        interpretation_code = "BENCHMARK_INTERP_VELOCITY_TRIAL"
        interpretation = "入口速度控制模式试算，不计入固定 CVI-7/1 验收；请结合边界一致性审计表核查名义面积、通流面积与有效流量。"
    elif req.speciesConvergenceMode == "adaptive":
        if req.hydrogenSiteSaturation == "local":
            interpretation_code = "BENCHMARK_INTERP_ADAPTIVE_LOCAL_SAT"
            interpretation = "局部温氢饱和模型叠加非线性自适应组分收敛试算，属于样本内与数值收敛试算，不计入固定 CVI-7/1 验收或独立验证。"
        elif req.hydrogenSiteSaturation:
            interpretation_code = "BENCHMARK_INTERP_ADAPTIVE_FEED_SAT"
            interpretation = "氢气双位点候选模型叠加非线性自适应组分收敛试算，属于样本内与数值收敛试算，不计入固定 CVI-7/1 验收或独立验证。"
        else:
            interpretation_code = "BENCHMARK_INTERP_ADAPTIVE"
            interpretation = "非线性自适应组分收敛试算，不计入固定 CVI-7/1 验收；请结合每步收敛诊断与高迭代参考解核查数值稳定性。"
    elif req.hydrogenSiteSaturation == "local":
        interpretation_code = "BENCHMARK_INTERP_LOCAL_SAT"
        interpretation = "局部温氢饱和模型用 Li 和 Tang 等文献数据开发，属于样本内试算，不计入固定验收或独立验证。"
    elif req.hydrogenSiteSaturation:
        interpretation_code = "BENCHMARK_INTERP_FEED_SAT"
        interpretation = "氢气双位点候选模型用 Li 径向数据开发，属于样本内试算，不计入固定验收或独立验证。"
    else:
        interpretation_code = "BENCHMARK_INTERP_NOMINAL"
        interpretation = "这是跨论文/跨工况端点代理验证，不是严格原始数据复现；误差大时表示时间尺度、氢气抑制、流动穿透或几何边界仍有物理缺口。"
    return {
        "status": "ok",
        "hydrogenSiteSaturation": req.hydrogenSiteSaturation,
        "inletControlMode": req.inletControlMode,
        "speciesConvergenceMode": req.speciesConvergenceMode,
        "speciesRtol": req.speciesRtol,
        "speciesMaxIterations": req.speciesMaxIterations,
        "speciesRelaxation": req.speciesRelaxation,
        "microstructureModel": req.microstructureModel,
        "kineticsModel": req.kineticsModel,
        "wallReactionMode": req.wallReactionMode,
        "fiberOrientation": req.fiberOrientation,
        "thermalBoundaryMode": req.thermalBoundaryMode,
        "substepConservationMode": req.substepConservationMode,
        "textureDensityCoupling": req.textureDensityCoupling,
        "textureDensityModel": req.textureDensityModel,
        "molarExpansionFlow": req.molarExpansionFlow,
        "buoyancyMode": req.buoyancyMode,
        "overcoatModel": req.overcoatModel,
        # Never publish in-sample, velocity-controlled, adaptive convergence, or M3/M4/M6/M10 trials as a nominal CVI-7/1 acceptance score.
        "scorecard": None if is_trial else score,
        "developmentMetrics": score["metrics"] if is_trial and score else None,
        "timeScaleStatus": time_scale_status,
        "meanAbsDensityGainRelativeErrorPct": mean_abs,
        "kineticScale": kinetic_scale,
        "hydrogenInhibitionScale": req.hydrogenInhibitionScale,
        "surfaceActivationScale": req.surfaceActivationScale,
        "sharedScaleFitted": req.fitSharedScale,
        "scaleTrials": scale_trials,
        "quantitativeCases": rows,
        "holdoutValidation": holdout_rows,
        "holdoutMeanAbsDensityGainRelativeErrorPct": holdout_mean_abs,
        "gridSensitivity": grid_sensitivity,
        "flowSensitivity": flow_sensitivity,
        "contextualPapers": CONTEXTUAL_PAPER_DATA,
        "li2008Transfer": run_li2008_transfer(
            req.gridResolution, req.hydrogenSiteSaturation,
            boundary=req.li2008Boundary, min_iterations=req.li2008MinIterations,
            species_convergence_mode=req.speciesConvergenceMode,
            species_rtol=req.speciesRtol,
            species_max_iterations=req.speciesMaxIterations,
            species_relaxation=req.speciesRelaxation,
            inlet_control_mode=req.inletControlMode,
            microstructure_model=req.microstructureModel,
            kinetics_model=req.kineticsModel,
            wall_reaction_mode=req.wallReactionMode,
            fiber_orientation=req.fiberOrientation,
            thermal_boundary_mode=req.thermalBoundaryMode,
            substep_conservation_mode=req.substepConservationMode,
            texture_density_coupling=req.textureDensityCoupling,
            texture_density_model=req.textureDensityModel,
            molar_expansion_flow=req.molarExpansionFlow,
            buoyancy_mode=req.buoyancyMode,
            overcoat_model=req.overcoatModel,
        ) if req.includeLi2008 else None,
        "interpretation": interpretation,
        "interpretationCode": interpretation_code,
        "interpretationParams": interpretation_params,
    }


SEALED2MM_ABLATION_SPECS: dict[str, dict[str, Any]] = {
    "A0": {"label": "Baseline anchor (sealed-2mm, standard, iso 1368 K, 0.315918 SLM / 0.45 m/s)", "gapMm": 2, "grid": "standard", "isothermal": True, "ch4Kpa": 22.5, "h2Kpa": 0.0, "flowMode": "velocity-match-0.45"},
    "A1a": {"label": "Flow 0.5x (0.157959 SLM / 0.225 m/s)", "gapMm": 2, "grid": "standard", "isothermal": True, "ch4Kpa": 22.5, "h2Kpa": 0.0, "flowMode": "scale-0.5"},
    "A1b": {"label": "Flow 2.0x (0.631836 SLM / 0.90 m/s)", "gapMm": 2, "grid": "standard", "isothermal": True, "ch4Kpa": 22.5, "h2Kpa": 0.0, "flowMode": "scale-2.0"},
    "A1c": {"label": "Flow legacy 0.846 SLM (1.205 m/s, sealed-2mm-fixed-flow)", "gapMm": 2, "grid": "standard", "isothermal": True, "ch4Kpa": 22.5, "h2Kpa": 0.0, "flowMode": "fixed-0.846"},
    "A2": {"label": "Non-isothermal bare sealed-2mm (T_in=300 K, heated outer wall 1368 K)", "gapMm": 2, "grid": "standard", "isothermal": False, "ch4Kpa": 22.5, "h2Kpa": 0.0, "flowMode": "velocity-match-0.45"},
    "A3a": {"label": "Gap 5 mm at matched velocity 0.45 m/s (0.846392 SLM)", "gapMm": 5, "grid": "standard", "isothermal": True, "ch4Kpa": 22.5, "h2Kpa": 0.0, "flowMode": "velocity-match-0.45"},
    "A3b": {"label": "Gap 5 mm at constant A0 flow (0.315918 SLM, 0.1680 m/s)", "gapMm": 5, "grid": "standard", "isothermal": True, "ch4Kpa": 22.5, "h2Kpa": 0.0, "flowMode": "anchor-flow"},
    "A4a": {"label": "Grid fast (1 cell/mm, 22x50, exact A_open=263.89 mm^2)", "gapMm": 2, "grid": "fast", "isothermal": True, "ch4Kpa": 22.5, "h2Kpa": 0.0, "flowMode": "velocity-match-0.45"},
    "A4b": {"label": "Grid fine (3 cells/mm, 66x150, exact A_open=263.89 mm^2)", "gapMm": 2, "grid": "fine", "isothermal": True, "ch4Kpa": 22.5, "h2Kpa": 0.0, "flowMode": "velocity-match-0.45"},
    "A5a": {"label": "20 kPa CH4 + 0 kPa H2 (0.280816 SLM / 0.45 m/s)", "gapMm": 2, "grid": "standard", "isothermal": True, "ch4Kpa": 20.0, "h2Kpa": 0.0, "flowMode": "velocity-match-0.45"},
    "A5b": {"label": "20 kPa CH4 + 4 kPa H2 (0.336979 SLM / 0.45 m/s)", "gapMm": 2, "grid": "standard", "isothermal": True, "ch4Kpa": 20.0, "h2Kpa": 4.0, "flowMode": "velocity-match-0.45"},
    "A5c": {"label": "20 kPa CH4 + 10 kPa H2 (0.421224 SLM / 0.45 m/s)", "gapMm": 2, "grid": "standard", "isothermal": True, "ch4Kpa": 20.0, "h2Kpa": 10.0, "flowMode": "velocity-match-0.45"},
    "A6a": {"label": "Velocity mode (0.45 m/s, hot-setpoint, open-grid) on A0", "gapMm": 2, "grid": "standard", "isothermal": True, "ch4Kpa": 22.5, "h2Kpa": 0.0, "flowMode": "velocity-control-hot"},
    "A6b": {"label": "Velocity mode (0.45 m/s, inlet temp basis, open-grid) on A2", "gapMm": 2, "grid": "standard", "isothermal": False, "ch4Kpa": 22.5, "h2Kpa": 0.0, "flowMode": "velocity-control-inlet"},
    "H0": {"label": "Historical proxy (standard, coupled thermal, 0.8460 SLM, A_open=246.66 mm^2)", "proxy": True, "grid": "standard", "isothermal": False, "ch4Kpa": 22.5, "h2Kpa": 0.0},
}


def run_sealed2mm_ablation(
    case_ids: Optional[list[str]] = None,
    *,
    site_models: tuple[SiteSaturation, ...] = (False, "local"),
    fiber_pcts: tuple[float, ...] = (7.1, 14.2),
    macro_steps: int = 8,
    species_convergence_mode: SpeciesConvergenceMode = "adaptive",
    species_rtol: float = 1.0e-3,
    species_max_iterations: int = 40,
    species_relaxation: float = 0.7,
    microstructure_model: MicrostructureModel = "legacy",
    kinetics_model: KineticsModel = "legacy",
    wall_reaction_mode: WallReactionMode = "off",
    fiber_orientation: FiberOrientation = "isotropic",
    thermal_boundary_mode: ThermalBoundaryMode = "legacy",
    substep_conservation_mode: SubstepConservationMode = "legacy-frozen",
    texture_density_coupling: bool = False,
    texture_density_model: TextureDensityModel = "legacy",
    molar_expansion_flow: bool = False,
    buoyancy_mode: BuoyancyMode = "legacy",
    overcoat_model: OvercoatModel = "off",
) -> dict[str, Any]:
    """Execute the M2 single-variable sealed-2mm ablation matrix (A0–A6 + H0) on fixed M1 adaptive settings."""
    if kinetics_model in PROPANE_KINETICS_MODELS:
        if kinetics_model == "m9-propane-2tier-pah":
            raise ValueError("CVI-7/1 文献基准仅包含甲烷工况，不支持丙烷动力学模型 (m9-propane-2tier-pah)")
        if kinetics_model == "m8-propane-pah":
            raise ValueError("CVI-7/1 文献基准仅包含甲烷工况，不支持丙烷动力学模型 (m8-propane-pah)")
        raise ValueError("CVI-7/1 文献基准仅包含甲烷工况，不支持丙烷动力学模型 (m6-propane-pathway)")
    selected_ids = list(case_ids) if case_ids is not None else list(SEALED2MM_ABLATION_SPECS.keys())
    unknown = [cid for cid in selected_ids if cid not in SEALED2MM_ABLATION_SPECS]
    if unknown:
        raise ValueError("未知 sealed-2mm 消融算例: " + ", ".join(unknown))
    if kinetics_model == "m9-methane-creck-pah" and any(bool(sm) for sm in site_models):
        raise ValueError("M9 甲烷双层多环芳烃与 CRECK 表面动力学模型不能与传统氢气双位点/局部饱和模型同时启用")
    if kinetics_model == "m7-high-t-pah-soot" and any(bool(sm) for sm in site_models):
        raise ValueError("M7 高温多环芳烃炭黑动力学模型不能与传统氢气双位点/局部饱和模型同时启用")
    if kinetics_model == "m6-high-t-soot" and any(bool(sm) for sm in site_models):
        raise ValueError("M6 高温/低压甲烷动力学模型 (m6-high-t-soot) 不能与传统氢气双位点/局部饱和模型同时启用")
    if kinetics_model != "legacy" and any(bool(sm) for sm in site_models):
        raise ValueError("M3 动力学模型不能与传统氢气双位点/局部饱和模型同时启用")
    if texture_density_model != "legacy" and not texture_density_coupling:
        raise ValueError("启用 M4 织构-密度耦合模型 (zhang2002-h2-ch4) 必须同时启用 texture_density_coupling")
    if texture_density_coupling and any(bool(sm) for sm in site_models):
        raise ValueError("氢气双位点模型不能与织构-密度耦合同时启用")

    t_k_ref = float(li2008.SOURCE["conditions"]["temperatureK"])
    u_ref = float(li2008.SOURCE["conditions"]["inletVelocityMS"])
    a0_area_m2 = math.pi * (0.022 ** 2 - 0.020 ** 2)
    a0_flow_slm = velocity_to_slm(u_ref, a0_area_m2, 22500.0, t_k_ref)

    rows: list[dict[str, Any]] = []
    for cid in selected_ids:
        spec = SEALED2MM_ABLATION_SPECS[cid]
        for site_model in site_models:
            for fiber_pct in fiber_pcts:
                t0 = time.perf_counter()
                ch4_kpa = float(spec["ch4Kpa"])
                h2_kpa = float(spec["h2Kpa"])
                base = _li_reactor_config(ch4_kpa, h2_kpa, fiber_pct / 100.0)
                common = {
                    **base.model_dump(),
                    "temperature": t_k_ref - 273.15,
                    "gridResolution": spec["grid"],
                    "macroSteps": macro_steps,
                    "hydrogenSiteSaturation": site_model,
                    "speciesConvergenceMode": species_convergence_mode,
                    "speciesRtol": species_rtol,
                    "speciesMaxIterations": species_max_iterations,
                    "speciesRelaxation": species_relaxation,
                    "microstructureModel": microstructure_model,
                    "kineticsModel": kinetics_model,
                    "wallReactionMode": wall_reaction_mode,
                    "fiberOrientation": fiber_orientation,
                    "thermalBoundaryMode": thermal_boundary_mode,
                    "substepConservationMode": substep_conservation_mode,
                    "textureDensityCoupling": texture_density_coupling,
                    "textureDensityModel": texture_density_model,
                    "molarExpansionFlow": molar_expansion_flow,
                    "buoyancyMode": buoyancy_mode,
                    "overcoatModel": overcoat_model,
                }
                if spec.get("proxy"):
                    cfg = Config(**common)
                    objs = li2006_arrangement(cfg)
                    result = run_simulation(cfg, objs)
                else:
                    gap_mm = int(spec["gapMm"])
                    radius_mm = 20 + gap_mm
                    felt, bottom, _ = li2006_arrangement(base)
                    objs = [felt, bottom, bottom.model_copy(update={"id": "top-seal", "y": -bottom.y})]
                    cells_per_mm = {"fast": 1, "standard": 2, "fine": 3}[spec["grid"]]
                    bare_data = {
                        **common,
                        "diameter": 2.0 * radius_mm,
                        "inletOpeningMm": float(radius_mm),
                        "outletOpeningMm": float(radius_mm),
                        "inletRadiusMm": 0.0,
                        "outletRadiusMm": 0.0,
                    }
                    probe_cfg = Config(**bare_data)
                    mesh = build_axisymmetric_grid(
                        probe_cfg,
                        objs,
                        bare_dimensions=(radius_mm * cells_per_mm, round(probe_cfg.height * cells_per_mm)),
                    )
                    flow_mode = spec["flowMode"]
                    if flow_mode == "velocity-match-0.45":
                        flow_slm = velocity_to_slm(u_ref, mesh.inlet_area, probe_cfg.pressure * 1000.0, t_k_ref)
                        cfg = Config(**{**bare_data, "flow": flow_slm})
                    elif flow_mode == "scale-0.5":
                        cfg = Config(**{**bare_data, "flow": 0.5 * a0_flow_slm})
                    elif flow_mode == "scale-2.0":
                        cfg = Config(**{**bare_data, "flow": 2.0 * a0_flow_slm})
                    elif flow_mode == "fixed-0.846":
                        cfg = Config(**{**bare_data, "flow": 0.846})
                    elif flow_mode == "anchor-flow":
                        cfg = Config(**{**bare_data, "flow": a0_flow_slm})
                    elif flow_mode == "velocity-control-hot":
                        cfg = Config(**{
                            **bare_data,
                            "inletControlMode": "velocity",
                            "inletVelocityMs": u_ref,
                            "inletVelocityTemperatureBasis": "hot-setpoint",
                            "inletAreaBasis": "open-grid",
                            "flow": None,
                        })
                    elif flow_mode == "velocity-control-inlet":
                        cfg = Config(**{
                            **bare_data,
                            "inletControlMode": "velocity",
                            "inletVelocityMs": u_ref,
                            "inletVelocityTemperatureBasis": "inlet",
                            "inletAreaBasis": "open-grid",
                            "flow": None,
                        })
                    else:
                        raise ValueError(f"Unknown flowMode: {flow_mode}")

                    if spec["isothermal"]:
                        result = run_simulation(cfg, objs, isothermal_grid=mesh)
                    else:
                        result = run_simulation(cfg, objs, custom_grid=mesh)

                elapsed_s = time.perf_counter() - t0
                diag = result["diagnostics"]
                final_frame = result["frames"][-1]
                li_eval = (
                    li2008.evaluate(result, fiber_pct)
                    if (math.isclose(ch4_kpa, 22.5) and math.isclose(h2_kpa, 0.0) and fiber_pct in li2008.CURVES)
                    else None
                )
                rows.append({
                    "caseId": cid,
                    "label": spec["label"],
                    "siteModel": site_model,
                    "microstructureModel": microstructure_model,
                    "kineticsModel": kinetics_model,
                    "wallReactionMode": wall_reaction_mode,
                    "fiberOrientation": fiber_orientation,
                    "thermalBoundaryMode": thermal_boundary_mode,
                    "substepConservationMode": substep_conservation_mode,
                    "textureDensityCoupling": texture_density_coupling,
                    "textureDensityModel": texture_density_model,
                    "molarExpansionFlow": molar_expansion_flow,
                    "buoyancyMode": buoyancy_mode,
                    "overcoatModel": overcoat_model,
                    "fiberVolumeFractionPct": fiber_pct,
                    "gridResolution": spec["grid"],
                    "macroSteps": macro_steps,
                    "finalMeanDensityGcm3": float(final_frame["mean"]),
                    "finalPorosityPct": float(final_frame["porosity"]),
                    "massGainG": float(final_frame["gain"]),
                    "feltMeanTempC": diag["feltMeanTempC"],
                    "boundaryAudit": diag["boundaryAudit"],
                    "numericalAudit": diag["numericalAudit"],
                    "li2008": li_eval,
                    "elapsedSec": round(elapsed_s, 3),
                })

    return {
        "protocol": "M2-sealed2mm-single-variable-ablation",
        "solver": {
            "speciesConvergenceMode": species_convergence_mode,
            "speciesRtol": species_rtol,
            "speciesMaxIterations": species_max_iterations,
            "speciesRelaxation": species_relaxation,
            "macroSteps": macro_steps,
            "microstructureModel": microstructure_model,
            "kineticsModel": kinetics_model,
            "wallReactionMode": wall_reaction_mode,
            "fiberOrientation": fiber_orientation,
            "thermalBoundaryMode": thermal_boundary_mode,
            "substepConservationMode": substep_conservation_mode,
            "textureDensityCoupling": texture_density_coupling,
            "textureDensityModel": texture_density_model,
            "molarExpansionFlow": molar_expansion_flow,
            "buoyancyMode": buoyancy_mode,
            "overcoatModel": overcoat_model,
        },
        "rows": rows,
    }


M3_ABLATION_PRESETS: dict[str, dict[str, Any]] = {
    "legacy-baseline": {
        "label": "Legacy baseline (M0)",
        "stage": "baseline",
        "microstructureModel": "legacy",
        "kineticsModel": "legacy",
        "fiberOrientation": "isotropic",
    },
    "m3a-ts-isotropic": {
        "label": "Single-hypothesis M3-A1: TS-Bosanquet + TR (3D isotropic)",
        "stage": "single-hypothesis",
        "microstructureModel": "ts-bosanquet",
        "kineticsModel": "legacy",
        "fiberOrientation": "isotropic",
    },
    "m3a-ts-cylindrical": {
        "label": "Single-hypothesis M3-A1: TS-Bosanquet + TR (cylindrical-radial)",
        "stage": "single-hypothesis",
        "microstructureModel": "ts-bosanquet",
        "kineticsModel": "legacy",
        "fiberOrientation": "cylindrical-radial",
    },
    "m3a-rikvold-stell": {
        "label": "Single-hypothesis M3-A3: Rikvold-Stell + TS/TR (cylindrical-radial, experimental)",
        "stage": "single-hypothesis",
        "microstructureModel": "rikvold-stell-ts",
        "kineticsModel": "legacy",
        "fiberOrientation": "cylindrical-radial",
    },
    "m3b-lh-saturated": {
        "label": "Single-hypothesis M3-B: F1 single-site LH + wall-sat CH4 (legacy micro)",
        "stage": "single-hypothesis",
        "microstructureModel": "legacy",
        "kineticsModel": "m3-lh-saturated",
        "fiberOrientation": "isotropic",
    },
    "m3b-lh-pathway": {
        "label": "Single-hypothesis M3-B: F4 competitive LH + wall-sat CH4 + GRI 1% C2H4 (legacy micro)",
        "stage": "single-hypothesis",
        "microstructureModel": "legacy",
        "kineticsModel": "m3-lh-pathway",
        "fiberOrientation": "isotropic",
    },
    "m3-staged-f1": {
        "label": "Staged M3 Tier 1 (F1): TS-Bosanquet (cylindrical-radial) + m3-lh-saturated",
        "stage": "staged",
        "microstructureModel": "ts-bosanquet",
        "kineticsModel": "m3-lh-saturated",
        "fiberOrientation": "cylindrical-radial",
    },
    "m3-staged-f4": {
        "label": "Staged M3 Tier 2 (F4): TS-Bosanquet (cylindrical-radial) + m3-lh-pathway",
        "stage": "staged",
        "microstructureModel": "ts-bosanquet",
        "kineticsModel": "m3-lh-pathway",
        "fiberOrientation": "cylindrical-radial",
    },
}


def run_m3_ablation(
    preset_ids: Optional[list[str]] = None,
    *,
    case_id: str = "A0",
    fiber_pcts: tuple[float, ...] = (7.1, 14.2),
    macro_steps: int = 8,
    species_convergence_mode: SpeciesConvergenceMode = "adaptive",
    species_rtol: float = 1.0e-3,
    species_max_iterations: int = 40,
    species_relaxation: float = 0.7,
) -> dict[str, Any]:
    """Run reproducible single-hypothesis and staged M3 ablations on Li 2008 (7.1%, 14.2%, 30 h, 90 h).

    Returns curve/profile RMSE, maxAbs, Δ30/Δ90 top-minus-bottom contrasts, and full pointwise residuals.
    """
    if macro_steps not in (4, 8, 16):
        raise ValueError("Li 2008 M3 消融需要 macro_steps 为 4、8 或 16 以在 30 h 与 90 h 精确保存截面")
    selected_ids = list(preset_ids) if preset_ids is not None else list(M3_ABLATION_PRESETS.keys())
    unknown = [pid for pid in selected_ids if pid not in M3_ABLATION_PRESETS]
    if unknown:
        raise ValueError("未知 M3 消融预设: " + ", ".join(unknown))

    results: list[dict[str, Any]] = []
    for pid in selected_ids:
        preset = M3_ABLATION_PRESETS[pid]
        ablation = run_sealed2mm_ablation(
            [case_id],
            site_models=(False,),
            fiber_pcts=fiber_pcts,
            macro_steps=macro_steps,
            species_convergence_mode=species_convergence_mode,
            species_rtol=species_rtol,
            species_max_iterations=species_max_iterations,
            species_relaxation=species_relaxation,
            microstructure_model=preset["microstructureModel"],
            kinetics_model=preset["kineticsModel"],
            fiber_orientation=preset["fiberOrientation"],
        )
        rows = ablation["rows"]
        row_71 = next((r for r in rows if math.isclose(r["fiberVolumeFractionPct"], 7.1)), None)
        row_142 = next((r for r in rows if math.isclose(r["fiberVolumeFractionPct"], 14.2)), None)

        li_71 = row_71["li2008"] if row_71 and row_71.get("li2008") else None
        li_142 = row_142["li2008"] if row_142 and row_142.get("li2008") else None
        prof_30 = next((p for p in (li_71["profiles"] if li_71 else []) if p["timeHours"] == 30), None)
        prof_90 = next((p for p in (li_71["profiles"] if li_71 else []) if p["timeHours"] == 90), None)

        carbon_imbs = [
            float(r["numericalAudit"]["carbonImbalancePct"])
            for r in rows
            if r["numericalAudit"].get("carbonImbalancePct") is not None
        ]
        failed_steps = sum(int(r["numericalAudit"]["speciesConvergence"]["failedSteps"]) for r in rows)
        max_iters = max((int(r["numericalAudit"]["speciesConvergence"]["maxIterations"]) for r in rows), default=0)

        results.append({
            "presetId": pid,
            "label": preset["label"],
            "stage": preset["stage"],
            "caseId": case_id,
            "microstructureModel": preset["microstructureModel"],
            "kineticsModel": preset["kineticsModel"],
            "fiberOrientation": preset["fiberOrientation"],
            "metrics": {
                "vf071CurveRmseGcm3": float(li_71["curve"]["rmseGcm3"]) if li_71 else None,
                "vf071CurveMaxAbsGcm3": float(li_71["curve"]["maxAbsErrorGcm3"]) if li_71 else None,
                "vf142CurveRmseGcm3": float(li_142["curve"]["rmseGcm3"]) if li_142 else None,
                "vf142CurveMaxAbsGcm3": float(li_142["curve"]["maxAbsErrorGcm3"]) if li_142 else None,
                "profile30hRmseGcm3": float(prof_30["rmseGcm3"]) if prof_30 else None,
                "profile30hMaxAbsGcm3": float(prof_30["maxAbsErrorGcm3"]) if prof_30 else None,
                "delta30hPredictedGcm3": float(prof_30["topMinusBottom"]["predictedGcm3"]) if prof_30 else None,
                "delta30hTargetGcm3": float(prof_30["topMinusBottom"]["targetGcm3"]) if prof_30 else None,
                "delta30hErrorGcm3": float(prof_30["topMinusBottom"]["errorGcm3"]) if prof_30 else None,
                "profile90hRmseGcm3": float(prof_90["rmseGcm3"]) if prof_90 else None,
                "profile90hMaxAbsGcm3": float(prof_90["maxAbsErrorGcm3"]) if prof_90 else None,
                "delta90hPredictedGcm3": float(prof_90["topMinusBottom"]["predictedGcm3"]) if prof_90 else None,
                "delta90hTargetGcm3": float(prof_90["topMinusBottom"]["targetGcm3"]) if prof_90 else None,
                "delta90hErrorGcm3": float(prof_90["topMinusBottom"]["errorGcm3"]) if prof_90 else None,
                "maxCarbonImbalancePct": max(carbon_imbs) if carbon_imbs else None,
                "failedSteps": failed_steps,
                "maxIterations": max_iters,
            },
            "pointwiseResiduals": {
                "vf071Curve": li_71["curve"]["points"] if li_71 else [],
                "vf142Curve": li_142["curve"]["points"] if li_142 else [],
                "profile30h": prof_30["points"] if prof_30 else [],
                "profile90h": prof_90["points"] if prof_90 else [],
            },
            "rows": rows,
        })

    return {
        "protocol": "M3-microstructure-kinetics-ablation",
        "caseId": case_id,
        "fiberPcts": list(fiber_pcts),
        "solver": {
            "speciesConvergenceMode": species_convergence_mode,
            "speciesRtol": species_rtol,
            "speciesMaxIterations": species_max_iterations,
            "speciesRelaxation": species_relaxation,
            "macroSteps": macro_steps,
        },
        "results": results,
    }
