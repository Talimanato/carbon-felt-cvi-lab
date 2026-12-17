from __future__ import annotations

import math
from typing import Any, Literal, Optional
from pydantic import BaseModel, ConfigDict, Field, model_validator

from .mesh_import import validate_surface_mesh

Layout = Literal["stack", "channel", "single", "annular", "rack", "staggered", "tube"]
Route = Literal["bottom", "top", "side"]
Gas = Literal["methane", "propane", "argon"]
Carrier = Literal["nitrogen", "hydrogen", "argon"]
HeatingMode = Literal["resistance", "induction", "ecvi"]
SensorLayout = Literal["none", "wall", "load", "distributed", "custom", "points"]
SolverMode = Literal["auto", "axisymmetric", "3d"]
SolverEngine = Literal["python-fvm", "openfoam-cantera"]
FiberOrientation = Literal["isotropic", "planar-xy", "axial-y", "cylindrical-radial"]
MicrostructureModel = Literal[
    "legacy",
    "ts-bosanquet",
    "rikvold-stell-ts",
    "m7-dual-scale-tow",
    "m8-laminate-crack",
]
KineticsModel = Literal[
    "legacy",
    "m3-lh-saturated",
    "m3-lh-pathway",
    "m6-propane-pathway",
    "m6-high-t-soot",
    "m7-high-t-pah-soot",
    "m8-propane-pah",
    "m9-methane-creck-pah",
    "m9-propane-2tier-pah",
]
WallReactionMode = Literal["off", "graphite-wall"]
BuoyancyMode = Literal["legacy", "off", "boussinesq", "variable-density"]
AxialWallProfileMode = Literal["off", "preheat-ramp", "trapezoid", "tabulated"]
OvercoatModel = Literal["off", "external-crust"]
METHANE_KINETICS_MODELS: frozenset[str] = frozenset({
    "m3-lh-saturated",
    "m3-lh-pathway",
    "m6-high-t-soot",
    "m7-high-t-pah-soot",
    "m9-methane-creck-pah",
})
HIGH_T_METHANE_KINETICS_MODELS: frozenset[str] = frozenset({
    "m6-high-t-soot",
    "m7-high-t-pah-soot",
    "m9-methane-creck-pah",
})
PROPANE_KINETICS_MODELS: frozenset[str] = frozenset({
    "m6-propane-pathway",
    "m8-propane-pah",
    "m9-propane-2tier-pah",
})
EXTENDED_TP_KINETICS_MODELS: frozenset[str] = frozenset({
    "m6-high-t-soot",
    "m7-high-t-pah-soot",
    "m8-propane-pah",
    "m9-methane-creck-pah",
    "m9-propane-2tier-pah",
})
RadiationModel = Literal["auto", "p1", "surface", "fvDOM"]
TurbulenceModel = Literal["laminar", "kOmegaSST"]
GridResolution = Literal["fast", "standard", "fine"]
# Keep saved inputs and API requests reproducible: False = nominal, True = feed model.
SiteSaturation = bool | Literal["local"]
KineticScaleSource = Literal["nominal", "manual", "calibrated", "multi-calibrated"]
SpeciesConvergenceMode = Literal["fixed", "adaptive"]
InletControlMode = Literal["flow", "velocity"]
InletVelocityTemperatureBasis = Literal["inlet", "hot-setpoint"]
InletAreaBasis = Literal["open-grid", "nominal"]
ThermalBoundaryMode = Literal["legacy", "danckwerts-pid"]
SubstepConservationMode = Literal["legacy-frozen", "reconcile-outlet", "pfr-damped"]
TextureDensityModel = Literal["legacy", "zhang2002-h2-ch4"]


KINETIC_MODEL_VERSION = "methane-li2008-split-v3"


class AssemblyPart(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1, max_length=48)
    label: str = Field(min_length=1, max_length=64)
    role: Literal["porous", "solid", "baffle", "shroud", "heater", "tray", "post"] = "porous"
    material: str = Field(default="carbon-felt", max_length=48)
    emissivity: float = Field(default=0.85, ge=0.05, le=1.0)
    fiberOrientation: FiberOrientation = "isotropic"
    triangles: list[float] = Field(default_factory=list, max_length=90000, repr=False)


class ProcessSegment(BaseModel):
    model_config = ConfigDict(extra="forbid")

    hours: float = Field(ge=0.01, le=500.0)
    temperature: float = Field(ge=800.0, le=1450.0)
    pressure: float = Field(ge=0.25, le=100.0)
    flow: float = Field(ge=0.1, le=100.0)
    ramp: bool = False
    flip: bool = False
    stripDepthMm: float = Field(default=0.0, ge=0.0, le=25.0)
    mode: Literal["continuous", "pulse"] = "continuous"
    pulseCycles: int = Field(default=0, ge=0, le=5000)
    pulseLowPressureKpa: float = Field(default=0.5, ge=0.05, le=50.0)
    pulseHoldSeconds: float = Field(default=15.0, ge=1.0, le=600.0)
    gasFraction: Optional[float] = Field(default=None, ge=0.0, le=100.0)
    carrier: Optional[Carrier] = None
    targetMeanDensity: Optional[float] = Field(default=None, ge=0.2, le=2.1)
    regeometryStrip: bool = False


class SensorPoint(BaseModel):
    label: str = Field(min_length=1, max_length=24)
    x: float = Field(ge=-700, le=700)
    y: float = Field(ge=-1000, le=1000)
    z: float = Field(ge=-700, le=700)

    @model_validator(mode="after")
    def check_label(self) -> "SensorPoint":
        self.label = self.label.strip()
        if not self.label or any(ord(char) < 32 or ord(char) == 127 for char in self.label):
            raise ValueError("测点名称须为 1–24 个可显示字符")
        return self


class Config(BaseModel):
    model_config = ConfigDict(extra="ignore")

    diameter: float = Field(default=600.0, ge=30.0, le=1400.0)
    height: float = Field(default=900.0, ge=50.0, le=2000.0)
    layout: Layout = "channel"
    layers: int = Field(default=5, ge=1, le=12)
    thickness: float = Field(default=25.0, ge=10.0, le=80.0)
    tubeHeight: float = Field(default=560.0, ge=100.0, le=1600.0)
    gap: float = Field(default=45.0, ge=5.0, le=100.0)
    loadingDiameter: float = Field(default=74.0, ge=55.0, le=92.0)
    channels: float = Field(default=18.0, ge=5.0, le=40.0)
    rings: int = Field(default=3, ge=2, le=5)
    bore: float = Field(default=30.0, ge=10.0, le=60.0)
    rows: int = Field(default=3, ge=2, le=4)
    columns: int = Field(default=3, ge=2, le=4)
    stagger: float = Field(default=40.0, ge=0.0, le=50.0)
    initialDensity: float = Field(default=0.20, ge=0.10, le=1.85)
    fiberDensity: float = Field(default=1.80, ge=1.50, le=2.30)
    pyrocarbonDensity: float = Field(default=2.10, ge=1.40, le=2.25)
    fiberRadiusUm: float = Field(default=4.5, ge=2.0, le=15.0)
    poreDiameterLogStd: float = Field(default=0.0, ge=0.0, le=1.5)
    permeabilityRadial: float = Field(default=1.0, ge=0.05, le=10.0)
    permeabilityAxial: float = Field(default=1.0, ge=0.05, le=10.0)
    diffusivityRadial: float = Field(default=1.0, ge=0.05, le=3.0)
    diffusivityAxial: float = Field(default=1.0, ge=0.05, le=3.0)
    route: Route = "bottom"
    gas: Gas = "methane"
    mechanismYaml: str = Field(default="", max_length=65536, repr=False)
    carrier: Carrier = "nitrogen"
    fraction: float = Field(default=45.0, ge=0.0, le=100.0)
    flow: Optional[float] = Field(default=15.0, ge=0.1, le=100.0, allow_inf_nan=False)
    inletControlMode: InletControlMode = "flow"
    inletVelocityMs: Optional[float] = Field(default=None, gt=0.0, le=50.0, allow_inf_nan=False)
    inletVelocityTemperatureBasis: InletVelocityTemperatureBasis = "hot-setpoint"
    inletAreaBasis: InletAreaBasis = "open-grid"
    temperature: float = Field(default=1050.0, ge=800.0, le=1450.0)
    pressure: float = Field(default=10.0, ge=0.25, le=100.0)
    hours: float = Field(default=100.0, ge=0.0, le=500.0)
    schedule: list[ProcessSegment] = Field(default_factory=list, max_length=8)
    feltMesh: list[float] = Field(default_factory=list, max_length=45000, repr=False)
    gravity: float = Field(default=9.81, ge=0.0, le=20.0)
    humidityPpm: float = Field(default=20.0, ge=0.0, le=5000.0)
    heatingMode: HeatingMode = "resistance"
    radiationMode: Literal["default", "surface"] = "default"
    couplingMode: Literal["coupled", "two-scale"] = "coupled"
    coilCurrent: float = Field(default=350.0, ge=0.0, le=1200.0)
    coilFrequency: float = Field(default=20.0, ge=1.0, le=100.0)
    electrodeCurrent: float = Field(default=80.0, ge=0.0, le=500.0)
    sensorLayout: SensorLayout = "wall"
    sensorPoints: list[SensorPoint] = Field(default_factory=list, max_length=24)
    # Axisymmetric radial port positions [mm]. Zero keeps the default central nozzle;
    # positive values represent an annular port centered at that radius. These are
    # primarily needed for small literature reactors with side/annular feed channels.
    inletRadiusMm: float = Field(default=0.0, ge=0.0, le=700.0)
    outletRadiusMm: float = Field(default=0.0, ge=0.0, le=700.0)
    inletOpeningMm: float = Field(default=0.0, ge=0.0, le=700.0)
    outletOpeningMm: float = Field(default=0.0, ge=0.0, le=700.0)
    inletX: float = Field(default=0.0, ge=-700.0, le=700.0)
    inletY: float = Field(default=0.0, ge=-1000.0, le=1000.0)
    inletZ: float = Field(default=0.0, ge=-700.0, le=700.0)
    outletX: float = Field(default=0.0, ge=-700.0, le=700.0)
    outletY: float = Field(default=0.0, ge=-1000.0, le=1000.0)
    outletZ: float = Field(default=0.0, ge=-700.0, le=700.0)
    sensor1X: float = Field(default=234.0, ge=-700.0, le=700.0)
    sensor1Y: float = Field(default=0.0, ge=-1000.0, le=1000.0)
    sensor1Z: float = Field(default=0.0, ge=-700.0, le=700.0)
    sensor2X: float = Field(default=0.0, ge=-700.0, le=700.0)
    sensor2Y: float = Field(default=0.0, ge=-1000.0, le=1000.0)
    sensor2Z: float = Field(default=0.0, ge=-700.0, le=700.0)
    sensor3X: float = Field(default=0.0, ge=-700.0, le=700.0)
    sensor3Y: float = Field(default=130.0, ge=-1000.0, le=1000.0)
    sensor3Z: float = Field(default=0.0, ge=-700.0, le=700.0)
    sensorAccuracy: float = Field(default=2.0, ge=0.1, le=10.0)

    # Reduced-order kinetic calibration. A value of 1 keeps the literature-informed
    # nominal surface kinetic constants; paper-specific mass-gain data should fit this
    # factor instead of silently treating the nominal constants as universal truth.
    kineticScale: float = Field(default=1.0, ge=0.02, le=50.0)
    kineticScaleSource: KineticScaleSource = "nominal"
    # Version of the heterogeneous mechanism used when a coefficient was calibrated.
    # Saved cases without this field predate the Li split-species/no-direct-methane
    # mechanism and must not keep the misleading "calibrated" provenance.
    kineticScaleModelVersion: str = "legacy"
    # Multiplier on the literature ratio-inhibition coefficients a_i in
    # I_i=a_i/(a_i+[H2]/[precursor]). Values below 1 strengthen hydrogen inhibition;
    # values above 1 weaken it. This is a literature-uncertainty parameter, not a
    # user process control, and is primarily used by cross-paper validation.
    hydrogenInhibitionScale: float = Field(default=1.0, ge=0.1, le=10.0)
    # Multiplier on the reduced surface-reaction activation temperatures used for
    # cross-temperature literature inversion. 1 preserves the published constants.
    surfaceActivationScale: float = Field(default=1.0, ge=0.5, le=1.5)
    # Surface-assisted methane activation multiplier. Hu et al. (Science China
    # Materials 2019) show that pyrocarbon deposition/active sites enhance methane
    # consumption; a purely homogeneous mechanism therefore misses the dominant
    # initiation path inside a high-area felt. 1 uses the calibrated nominal
    # surface-assisted contribution; 0 leaves only homogeneous GRI-Mech initiation.
    methaneActivationScale: float = Field(default=1.0, ge=0.0, le=10.0)

    # New multiphysics backend controls
    solverMode: SolverMode = "auto"
    solverEngine: SolverEngine = "python-fvm"
    radiationModel: RadiationModel = "auto"
    fiberOrientation: FiberOrientation = "isotropic"
    microstructureModel: MicrostructureModel = "legacy"
    kineticsModel: KineticsModel = "legacy"
    wallReactionMode: WallReactionMode = "off"
    buoyancyMode: BuoyancyMode = "legacy"
    axialWallProfileMode: AxialWallProfileMode = "off"
    inletGasTempC: float = Field(default=26.85, ge=20.0, le=1450.0, allow_inf_nan=False)
    inletPreheatLengthMm: float = Field(default=0.0, ge=0.0, le=1600.0, allow_inf_nan=False)
    outletCooldownLengthMm: float = Field(default=0.0, ge=0.0, le=1600.0, allow_inf_nan=False)
    wallInletTempC: Optional[float] = Field(default=None, ge=20.0, le=1450.0, allow_inf_nan=False)
    wallOutletTempC: Optional[float] = Field(default=None, ge=20.0, le=1450.0, allow_inf_nan=False)
    axialWallProfilePts: list[list[float]] = Field(default_factory=list, max_length=64)
    overcoatModel: OvercoatModel = "off"
    assemblyParts: list[AssemblyPart] = Field(default_factory=list, max_length=32, repr=False)
    openfoamParallelProcs: int = Field(default=4, ge=1, le=64)
    openfoamMeshTargetCells: int = Field(default=250_000, ge=10_000, le=5_000_000)
    openfoamTurbulence: TurbulenceModel = "laminar"
    forchheimerBeta: float = Field(default=0.0, ge=0.0, le=10000.0)
    em3dEnabled: bool = False
    computeMechanics: bool = False
    zoneTemperatures: list[float] = Field(default_factory=list, max_length=3)
    wallInsulationU: float = Field(default=5.5, ge=0.5, le=80.0)
    includeReactionEnthalpy: bool = True
    textureDensityCoupling: bool = False
    textureDensityModel: TextureDensityModel = "legacy"
    thermalBoundaryMode: ThermalBoundaryMode = "legacy"
    substepConservationMode: SubstepConservationMode = "legacy-frozen"
    molarExpansionFlow: bool = False
    hydrogenSiteSaturation: SiteSaturation = False
    adaptiveTimeStepping: bool = False
    macroSteps: int = Field(default=8, ge=2, le=16)
    gridResolution: GridResolution = "standard"
    speciesConvergenceMode: SpeciesConvergenceMode = "fixed"
    speciesRtol: float = Field(default=1.0e-3, ge=1.0e-6, le=1.0e-1, allow_inf_nan=False)
    speciesMaxIterations: int = Field(default=40, ge=2, le=128)
    speciesRelaxation: float = Field(default=1.0, ge=0.2, le=1.0, allow_inf_nan=False)

    @model_validator(mode="before")
    @classmethod
    def validate_inlet_control_inputs(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        mode = data.get("inletControlMode", "flow")
        has_flow = "flow" in data and data.get("flow") is not None
        has_vel = "inletVelocityMs" in data and data.get("inletVelocityMs") is not None
        if mode == "velocity":
            if has_flow:
                raise ValueError(
                    "给定标准流量 (flow) 与给定入口速度 (inletVelocityMs) 不得同时强制指定；velocity 模式请省略 flow 或设为 null"
                )
            updated = dict(data)
            updated["flow"] = None
            return updated
        if mode == "flow" and has_vel:
            raise ValueError(
                "流量控制模式 (flow) 与给定入口速度 (inletVelocityMs) 不得同时强制指定；若需定速请将 inletControlMode 设为 'velocity' 且不提供 flow"
            )
        return data

    @model_validator(mode="after")
    def validate_loading_height(self) -> "Config":
        if self.inletControlMode == "flow":
            if self.inletVelocityMs is not None:
                raise ValueError(
                    "流量控制模式 (flow) 与给定入口速度 (inletVelocityMs) 不得同时强制指定；若需定速请将 inletControlMode 设为 'velocity' 且不提供 flow"
                )
            if self.flow is None:
                raise ValueError("流量控制模式 (flow) 必须提供 0.1–100 SLM 的标准流量")
        else:
            if self.flow is not None:
                raise ValueError(
                    "给定标准流量 (flow) 与给定入口速度 (inletVelocityMs) 不得同时强制指定；velocity 模式请省略 flow 或设为 null"
                )
            if self.inletVelocityMs is None:
                raise ValueError("速度控制模式 (velocity) 必须提供 (0, 50] m/s 范围内的入口速度 inletVelocityMs")
            if self.solverEngine != "python-fvm":
                raise ValueError("速度控制模式 (velocity) 仅支持 Python FVM 求解器")
            if self.couplingMode != "coupled":
                raise ValueError("速度控制模式 (velocity) 仅支持双向耦合模式 (coupled)")
            if self.schedule:
                raise ValueError("速度控制模式 (velocity) 暂不支持工艺时间表 (schedule)，多段工艺请使用流量控制模式")
        if self.speciesConvergenceMode == "adaptive":
            if self.solverEngine != "python-fvm":
                raise ValueError("自适应组分收敛仅支持 Python FVM 求解器")
            if self.mechanismYaml:
                raise ValueError("自适应组分收敛暂不支持自定义 Cantera 机理，请使用固定迭代模式")
        elif self.speciesRelaxation != 1.0:
            raise ValueError("固定迭代模式不支持自定义欠松弛系数，请切换到自适应组分收敛模式")
        if (self.textureDensityCoupling or self.hydrogenSiteSaturation) and (
            self.couplingMode == "two-scale" or self.solverEngine != "python-fvm"
        ):
            raise ValueError("织构或双位点模型仅支持 Python FVM 双向耦合")
        if self.hydrogenSiteSaturation and (self.textureDensityCoupling or self.gas != "methane" or self.mechanismYaml):
            raise ValueError("氢气双位点模型仅支持内置甲烷机理，不能叠加原织构模型")
        if self.microstructureModel != "legacy" and (self.solverEngine != "python-fvm" or self.couplingMode != "coupled"):
            if self.microstructureModel == "m8-laminate-crack":
                raise ValueError("M8 碳布层合板裂纹微结构模型 (m8-laminate-crack) 仅支持 Python FVM 双向耦合求解器")
            if self.microstructureModel == "m7-dual-scale-tow":
                raise ValueError("M7 双尺度微结构模型 (m7-dual-scale-tow) 仅支持 Python FVM 双向耦合求解器")
            raise ValueError("M3 微结构模型仅支持 Python FVM 双向耦合求解器")
        if self.kineticsModel in METHANE_KINETICS_MODELS:
            if (
                self.solverEngine != "python-fvm"
                or self.couplingMode != "coupled"
                or self.gas != "methane"
                or bool(self.mechanismYaml)
            ):
                if self.kineticsModel == "m9-methane-creck-pah":
                    raise ValueError("M9 甲烷双层多环芳烃与 CRECK 表面动力学模型 (m9-methane-creck-pah) 仅支持 Python FVM 双向耦合内置甲烷机理")
                if self.kineticsModel == "m7-high-t-pah-soot":
                    raise ValueError("M7 高温多环芳烃炭黑动力学模型 (m7-high-t-pah-soot) 仅支持 Python FVM 双向耦合内置甲烷机理")
                if self.kineticsModel == "m6-high-t-soot":
                    raise ValueError("M6 高温炭黑动力学模型 (m6-high-t-soot) 仅支持 Python FVM 双向耦合内置甲烷机理")
                raise ValueError("M3 动力学模型仅支持 Python FVM 双向耦合内置甲烷机理")
            if bool(self.hydrogenSiteSaturation):
                if self.kineticsModel == "m9-methane-creck-pah":
                    raise ValueError("M9 甲烷双层多环芳烃与 CRECK 表面动力学模型不能与传统氢气双位点/局部饱和模型同时启用")
                if self.kineticsModel == "m7-high-t-pah-soot":
                    raise ValueError("M7 高温多环芳烃炭黑动力学模型不能与传统氢气双位点/局部饱和模型同时启用")
                if self.kineticsModel == "m6-high-t-soot":
                    raise ValueError("M6 高温炭黑动力学模型不能与传统氢气双位点/局部饱和模型同时启用")
                raise ValueError("M3 动力学模型不能与传统氢气双位点/局部饱和模型同时启用")
        elif self.kineticsModel in PROPANE_KINETICS_MODELS:
            if (
                self.solverEngine != "python-fvm"
                or self.couplingMode != "coupled"
                or self.gas != "propane"
                or bool(self.mechanismYaml)
            ):
                if self.kineticsModel == "m9-propane-2tier-pah":
                    raise ValueError("M9 丙烷双层多环芳烃烟炱动力学模型 (m9-propane-2tier-pah) 仅支持 Python FVM 双向耦合内置丙烷机理")
                if self.kineticsModel == "m8-propane-pah":
                    raise ValueError("M8 丙烷重芳烃烟炱动力学模型 (m8-propane-pah) 仅支持 Python FVM 双向耦合内置丙烷机理")
                raise ValueError("M6 丙烷动力学模型 (m6-propane-pathway) 仅支持 Python FVM 双向耦合内置丙烷机理")
            if bool(self.hydrogenSiteSaturation):
                if self.kineticsModel == "m9-propane-2tier-pah":
                    raise ValueError("M9 丙烷双层多环芳烃烟炱动力学模型不能与传统氢气双位点/局部饱和模型同时启用")
                if self.kineticsModel == "m8-propane-pah":
                    raise ValueError("M8 丙烷重芳烃烟炱动力学模型不能与传统氢气双位点/局部饱和模型同时启用")
                raise ValueError("M6 丙烷动力学模型不能与传统氢气双位点/局部饱和模型同时启用")
        if self.wallReactionMode == "graphite-wall" and (
            self.solverEngine != "python-fvm"
            or self.couplingMode != "coupled"
            or bool(self.mechanismYaml)
            or self.gas == "argon"
        ):
            raise ValueError("高温石墨壁面反应模式 (graphite-wall) 仅支持 Python FVM 双向耦合内置甲烷或丙烷机理")
        if self.buoyancyMode != "legacy" and (
            self.solverEngine != "python-fvm" or self.couplingMode != "coupled"
        ):
            raise ValueError("M10 热浮力对流模式 (buoyancyMode) 仅支持 Python FVM 双向耦合求解器")
        if (self.axialWallProfileMode != "off" or abs(self.inletGasTempC - 26.85) > 1.0e-6) and (
            self.solverEngine != "python-fvm" or self.couplingMode != "coupled"
        ):
            raise ValueError("M10 轴向壁温分布与进气预热模式仅支持 Python FVM 双向耦合求解器")
        if self.axialWallProfileMode == "preheat-ramp":
            if not (0.0 < self.inletPreheatLengthMm <= 0.8 * self.height):
                raise ValueError("预热斜坡模式 (preheat-ramp) 要求 0 < inletPreheatLengthMm <= 0.8 × 炉膛高度")
        elif self.axialWallProfileMode == "trapezoid":
            if (self.inletPreheatLengthMm <= 0.0 and self.outletCooldownLengthMm <= 0.0) or (
                self.inletPreheatLengthMm + self.outletCooldownLengthMm > 0.9 * self.height
            ):
                raise ValueError("梯形壁温模式 (trapezoid) 要求预热段与冷却段至少一项大于 0 且之和不超过 0.9 × 炉膛高度")
        elif self.axialWallProfileMode == "tabulated":
            if len(self.axialWallProfilePts) < 2:
                raise ValueError("查表壁温模式 (tabulated) 至少需要 2 组 [y_mm, T_C] 测温点")
            prev_y = -1.0
            for pt in self.axialWallProfilePts:
                if len(pt) != 2:
                    raise ValueError("查表壁温模式 (tabulated) 每个测温点必须包含 [y_mm, T_C] 两个数值")
                y_mm, t_c = float(pt[0]), float(pt[1])
                if not (math.isfinite(y_mm) and math.isfinite(t_c)):
                    raise ValueError("查表壁温模式 (tabulated) 测温点必须为有限数值")
                if not (0.0 <= y_mm <= self.height):
                    raise ValueError("查表壁温模式 (tabulated) 高度坐标 y_mm 必须在 [0, 炉膛高度] 范围内")
                if not (20.0 <= t_c <= 1450.0):
                    raise ValueError("查表壁温模式 (tabulated) 温度 T_C 必须在 [20, 1450] °C 范围内")
                if prev_y >= 0.0 and y_mm <= prev_y:
                    raise ValueError("查表壁温模式 (tabulated) 高度坐标 y_mm 必须严格递增")
                prev_y = y_mm
        if self.overcoatModel == "external-crust" and (
            self.solverEngine != "python-fvm"
            or self.couplingMode != "coupled"
            or bool(self.mechanismYaml)
            or self.gas == "argon"
        ):
            raise ValueError("M10 闭孔后外表面结壳模型 (external-crust) 仅支持 Python FVM 双向耦合内置甲烷或丙烷机理")
        if self.kineticsModel not in EXTENDED_TP_KINETICS_MODELS:
            if self.temperature > 1300.0:
                raise ValueError("炉温超过 1300 °C 仅支持 M6/M7/M8/M9 高温炭黑动力学模型 (m6-high-t-soot / m7-high-t-pah-soot / m8-propane-pah / m9-methane-creck-pah / m9-propane-2tier-pah)，当前模型须满足 800–1300 °C")
            if self.pressure < 1.0:
                raise ValueError("低于 1.0 kPa 的超低压工况仅支持 M6/M7/M8/M9 高温炭黑动力学模型 (m6-high-t-soot / m7-high-t-pah-soot / m8-propane-pah / m9-methane-creck-pah / m9-propane-2tier-pah)，当前模型须满足 1.0–100 kPa")
            if any(seg.temperature > 1300.0 for seg in self.schedule):
                raise ValueError("工艺时间表温度超过 1300 °C 仅支持 M6/M7/M8/M9 高温炭黑动力学模型 (m6-high-t-soot / m7-high-t-pah-soot / m8-propane-pah / m9-methane-creck-pah / m9-propane-2tier-pah)，当前模型须满足 800–1300 °C")
            if any(seg.pressure < 1.0 for seg in self.schedule):
                raise ValueError("工艺时间表压力低于 1.0 kPa 仅支持 M6/M7/M8/M9 高温炭黑动力学模型 (m6-high-t-soot / m7-high-t-pah-soot / m8-propane-pah / m9-methane-creck-pah / m9-propane-2tier-pah)，当前模型须满足 1.0–100 kPa")
        if self.microstructureModel != "m8-laminate-crack" and self.initialDensity > 0.60:
            raise ValueError("初始密度超过 0.60 g/cm³ 仅支持 M8 预碳化碳布层合板裂纹模型 (m8-laminate-crack)，当前模型须满足 0.10–0.60 g/cm³")
        if self.thermalBoundaryMode != "legacy" and (
            self.solverEngine != "python-fvm" or self.couplingMode != "coupled"
        ):
            raise ValueError("M4 热边界模式 (danckwerts-pid) 仅支持 Python FVM 双向耦合求解器")
        if self.substepConservationMode != "legacy-frozen" and (
            self.solverEngine != "python-fvm" or self.couplingMode != "coupled"
        ):
            raise ValueError("M4 子步守恒模式仅支持 Python FVM 双向耦合求解器")
        if self.textureDensityModel != "legacy" and (
            self.solverEngine != "python-fvm"
            or self.couplingMode != "coupled"
            or self.gas != "methane"
            or not self.textureDensityCoupling
        ):
            raise ValueError("M4 织构-密度耦合模型 (zhang2002-h2-ch4) 仅支持 Python FVM 双向耦合甲烷机理且需同时启用 textureDensityCoupling")
        if self.molarExpansionFlow and (
            self.solverEngine != "python-fvm"
            or self.couplingMode != "coupled"
            or bool(self.mechanismYaml)
        ):
            raise ValueError("M4 化学摩尔膨胀 / Stefan 流仅支持 Python FVM 双向耦合内置机理（暂不支持自定义 Cantera 机理）")
        if self.poreDiameterLogStd and (self.couplingMode == "two-scale" or self.solverEngine != "python-fvm"):
            raise ValueError("双孔径扩散仅支持 Python FVM 双向耦合")
        if len({point.label for point in self.sensorPoints}) != len(self.sensorPoints):
            raise ValueError("测点名称须唯一")
        if self.sensorLayout == "points":
            for point in self.sensorPoints:
                if math.hypot(point.x, point.z) > self.diameter / 2 or abs(point.y) > self.height / 2:
                    raise ValueError(f"测点「{point.label}」超出炉膛")
        if self.mechanismYaml and self.gas == "argon":
            raise ValueError("导入气相机理需要甲烷或丙烷进料")
        if self.couplingMode == "two-scale" and (self.layout not in ("stack", "single") or self.schedule or self.feltMesh):
            raise ValueError("两尺度求解适用于恒定工况下的平板单层或堆叠装填")
        if self.radiationMode == "surface" and self.solverMode == "axisymmetric":
            raise ValueError("面对面辐射需要自动或三维求解")
        if self.zoneTemperatures:
            max_zone_t = 1450.0 if self.kineticsModel in EXTENDED_TP_KINETICS_MODELS else 1300.0
            if len(self.zoneTemperatures) != 3 or any(not (800.0 <= t <= max_zone_t) for t in self.zoneTemperatures):
                if max_zone_t > 1300.0:
                    raise ValueError("多温区温度须提供下/中/上 3 个 800–1450 °C 的数值")
                raise ValueError("多温区温度须提供下/中/上 3 个 800–1300 °C 的数值")
        if self.feltMesh:
            if self.solverMode == "axisymmetric":
                raise ValueError("STL 装填需要使用自动或三维求解")
            validate_surface_mesh(self.feltMesh, self.diameter, self.height)
        if self.schedule:
            if self.schedule[0].flip or self.schedule[0].stripDepthMm:
                raise ValueError("翻转和表层去积碳只能在已有沉积段之后执行")
            duration = math.fsum(segment.hours for segment in self.schedule)
            if duration > 500.0:
                raise ValueError("工艺时间表总时长不得超过 500 h")
            self.hours = duration
        if (
            self.gas == "methane"
            and self.kineticScaleSource in ("calibrated", "multi-calibrated")
            and self.kineticScaleModelVersion != KINETIC_MODEL_VERSION
        ):
            # Preserve the numeric coefficient as an explicit manual tuning value, but
            # do not present an old-model inverse fit as calibration of the current
            # split-species methane mechanism.
            self.kineticScaleSource = "manual"
        if (
            self.mechanismYaml
            or self.hydrogenSiteSaturation
            or self.microstructureModel != "legacy"
            or self.kineticsModel != "legacy"
            or self.wallReactionMode != "off"
            or self.thermalBoundaryMode != "legacy"
            or self.substepConservationMode != "legacy-frozen"
            or self.textureDensityModel != "legacy"
            or self.molarExpansionFlow
            or self.buoyancyMode != "legacy"
            or self.axialWallProfileMode != "off"
            or abs(self.inletGasTempC - 26.85) > 1.0e-6
            or self.overcoatModel != "off"
        ) and self.kineticScaleSource in ("calibrated", "multi-calibrated"):
            self.kineticScaleSource = "manual"
        if self.initialDensity / self.fiberDensity >= 0.92:
            raise ValueError("初始密度相对纤维骨架密度过高，初始孔隙率必须至少保留 8%")
        if not self.feltMesh and loading_height(self) * 100.0 > self.height * 82.0:
            raise ValueError("装填高度超出炉膛有效区域，请减少层数、厚度或层间距")
        max_opening = min(self.diameter, self.height) / 2 if self.route == "side" else self.diameter / 2
        if max(self.inletOpeningMm, self.outletOpeningMm) > max_opening:
            raise ValueError(f"端口开口尺寸不能超过 {max_opening:g} mm")
        if self.solverMode == "axisymmetric" and (self.route == "side" or any(abs(v) > 1.0e-9 for v in (self.inletX, self.inletZ, self.outletX, self.outletZ))):
            raise ValueError("偏心进出气口不能用轴对称求解表示，请使用自动或全三维求解")
        if self.layout == "tube" and not self.feltMesh:
            outer = self.diameter * self.loadingDiameter / 100.0
            if outer - 2.0 * self.thickness < 20.0:
                raise ValueError("竖直圆筒壁厚过大，内径必须至少保留 20 mm")
        return self


class ArrangementObject(BaseModel):
    model_config = ConfigDict(extra="ignore")

    id: str
    label: Optional[str] = Field(default=None, max_length=40)
    kind: Literal["felt", "tray", "post", "baffle", "heater-tube", "coil", "electrode"]
    shape: Literal["cylinder", "annulus", "box", "grate-disc", "grate-box"]
    role: Literal["porous", "solid", "heater", "electrode"]
    x: float
    y: float
    z: float
    rotationY: float = 0.0
    diameter: Optional[float] = None
    innerDiameter: Optional[float] = None
    width: Optional[float] = None
    depth: Optional[float] = None
    thickness: Optional[float] = None
    height: Optional[float] = None
    spokes: Optional[int] = None
    barWidth: Optional[float] = None
    material: Literal["carbon-felt", "graphite", "metal"] = "graphite"


    @model_validator(mode="after")
    def check_finite_floats(self) -> "ArrangementObject":
        for field_name in (
            "x",
            "y",
            "z",
            "rotationY",
            "diameter",
            "innerDiameter",
            "width",
            "depth",
            "thickness",
            "height",
            "barWidth",
        ):
            val = getattr(self, field_name)
            if val is not None and not math.isfinite(val):
                raise ValueError(f"装配对象字段 {field_name} 必须为有限数值")
        return self


class SimulationRequest(BaseModel):
    config: Config
    arrangement: Optional[list[ArrangementObject]] = Field(default=None, max_length=128)
    locale: Optional[Literal["en", "zh-CN"]] = None


SWEEPABLE_PARAMETERS = Literal[
    "temperature",
    "pressure",
    "flow",
    "fraction",
    "hours",
    "initialDensity",
    "thickness",
    "gap",
    "coilCurrent",
    "coilFrequency",
    "electrodeCurrent",
    "humidityPpm",
    "gravity",
]

PARAM_BOUNDS: dict[str, tuple[float, float]] = {
    "temperature": (800.0, 1300.0),
    "pressure": (1.0, 100.0),
    "flow": (0.1, 20.0),
    "fraction": (0.0, 100.0),
    "hours": (0.0, 200.0),
    "initialDensity": (0.10, 0.60),
    "thickness": (10.0, 80.0),
    "gap": (5.0, 100.0),
    "coilCurrent": (0.0, 1200.0),
    "coilFrequency": (1.0, 100.0),
    "electrodeCurrent": (0.0, 500.0),
    "humidityPpm": (0.0, 5000.0),
    "gravity": (0.0, 20.0),
}


class SweepRequest(BaseModel):
    config: Config
    arrangement: Optional[list[ArrangementObject]] = Field(default=None, max_length=128)
    parameter: SWEEPABLE_PARAMETERS
    minValue: float
    maxValue: float
    steps: int = Field(default=6, ge=3, le=11)
    locale: Optional[Literal["en", "zh-CN"]] = None

    @model_validator(mode="after")
    def validate_sweep_bounds(self) -> "SweepRequest":
        if self.config.inletControlMode == "velocity" and self.parameter == "flow":
            raise ValueError("速度控制模式 (velocity) 下不能扫描标准流量 (flow)，请切换到 flow 模式或选择其他扫描参数")
        schedule = self.config.schedule
        if schedule and (self.parameter in {"hours", "pressure", "flow"}
                         or (self.parameter == "temperature" and not schedule[0].ramp)):
            raise ValueError("该参数由工艺时间表控制，请调整工艺段或选择其他扫描参数")
        if not math.isfinite(self.minValue) or not math.isfinite(self.maxValue):
            raise ValueError("扫描区间端点必须为有限数值")
        if self.minValue >= self.maxValue:
            raise ValueError("扫描最小值必须严格小于最大值")
        lo, hi = PARAM_BOUNDS[self.parameter]
        if self.config.kineticsModel in EXTENDED_TP_KINETICS_MODELS:
            if self.parameter == "temperature":
                hi = 1450.0
            elif self.parameter == "pressure":
                lo = 0.25
        if self.minValue < lo or self.maxValue > hi:
            raise ValueError(f"参数 {self.parameter} 扫描范围必须在 [{lo}, {hi}] 内")
        base_data = self.config.model_dump()
        for boundary in (self.minValue, self.maxValue):
            Config(**{**base_data, self.parameter: float(boundary)})
        return self


def layer_count(config: Config) -> int:
    return 1 if config.layout in ("single", "tube") else config.layers


def loading_height(config: Config) -> float:
    if config.layout == "tube":
        return config.tubeHeight
    count = layer_count(config)
    return count * config.thickness + (count - 1) * config.gap


def layer_center(config: Config, layer: int) -> float:
    return (-loading_height(config) + config.thickness) / 2.0 + layer * (config.thickness + config.gap)


def is_rack(config: Config) -> bool:
    return config.layout in ("rack", "staggered")


def support_radius(config: Config) -> float:
    furnace_radius = config.diameter / 2.0
    loading_radius = config.diameter * config.loadingDiameter / 200.0
    if config.layout == "tube":
        return min(furnace_radius * 0.93, loading_radius + 12.0)
    return min(furnace_radius * 0.86, loading_radius * 1.08 + 15.0)


def tray_thickness(config: Config) -> float:
    effective_gap = config.gap if layer_count(config) > 1 else 35.0
    return min(7.2, max(1.8, effective_gap * 0.45))


def generate_felt_objects(config: Config) -> list[ArrangementObject]:
    objects: list[ArrangementObject] = []
    layers = layer_count(config)
    loading_radius = config.diameter * config.loadingDiameter / 200.0
    for layer in range(layers):
        y = layer_center(config, layer)
        if is_rack(config):
            span = config.diameter * config.loadingDiameter / (100.0 * math.SQRT2 if hasattr(math, "SQRT2") else 100.0 * math.sqrt(2.0))
            offset = config.stagger / 100.0 if (config.layout == "staggered" and layers > 1) else 0.0
            x_pitch = span / (config.columns + offset)
            z_pitch = span / config.rows
            width = x_pitch * (1.0 - config.channels / 100.0)
            depth = z_pitch * (1.0 - config.channels / 100.0)
            for row in range(config.rows):
                for col in range(config.columns):
                    x_shift = (-1.0 if layer % 2 == 0 else 1.0) * offset * x_pitch / 2.0
                    objects.append(
                        ArrangementObject(
                            id=f"felt-{layer}-{row}-{col}",
                            kind="felt",
                            shape="box",
                            role="porous",
                            material="carbon-felt",
                            x=(col + 0.5 - config.columns / 2.0) * x_pitch + x_shift,
                            y=y,
                            z=(row + 0.5 - config.rows / 2.0) * z_pitch,
                            width=width,
                            depth=depth,
                            thickness=config.thickness,
                        )
                    )
        elif config.layout == "tube":
            outer = loading_radius * 2.0
            inner = outer - 2.0 * config.thickness
            objects.append(
                ArrangementObject(
                    id="felt-vertical-tube",
                    kind="felt",
                    shape="annulus",
                    role="porous",
                    material="carbon-felt",
                    x=0.0,
                    y=0.0,
                    z=0.0,
                    diameter=outer,
                    innerDiameter=inner,
                    height=config.tubeHeight,
                )
            )
        elif config.layout == "annular":
            pitch = loading_radius / config.rings
            channel = pitch * config.channels / 100.0
            for ring in range(config.rings):
                inner = pitch * ring + channel / 2.0
                outer = pitch * (ring + 1) - (channel / 2.0 if ring < config.rings - 1 else 0.0)
                objects.append(
                    ArrangementObject(
                        id=f"felt-{layer}-{ring}",
                        kind="felt",
                        shape="annulus",
                        role="porous",
                        material="carbon-felt",
                        x=0.0,
                        y=y,
                        z=0.0,
                        diameter=outer * 2.0,
                        innerDiameter=inner * 2.0,
                        thickness=config.thickness,
                    )
                )
        else:
            inner_diameter = loading_radius * config.bore / 50.0 if config.layout == "channel" else 0.0
            objects.append(
                ArrangementObject(
                    id=f"felt-{layer}",
                    kind="felt",
                    shape="annulus" if inner_diameter > 0.0 else "cylinder",
                    role="porous",
                    material="carbon-felt",
                    x=0.0,
                    y=y,
                    z=0.0,
                    diameter=loading_radius * 2.0,
                    innerDiameter=inner_diameter,
                    thickness=config.thickness,
                )
            )
    return objects


def generate_support_objects(
    config: Config, felt_objects: Optional[list[ArrangementObject]] = None
) -> list[ArrangementObject]:
    if felt_objects is None:
        felt_objects = generate_felt_objects(config)
    objects: list[ArrangementObject] = []
    tray_t = tray_thickness(config)
    radius = support_radius(config)
    layer_ys = sorted({item.y for item in felt_objects})
    loading_radius = config.diameter * config.loadingDiameter / 200.0
    for layer, y in enumerate(layer_ys):
        tray_y = y - (config.tubeHeight if config.layout == "tube" else config.thickness) / 2.0 - tray_t / 2.0
        if is_rack(config):
            pieces = [item for item in felt_objects if abs(item.y - y) < 1e-6]
            min_x = min(item.x - (item.width or 0.0) / 2.0 for item in pieces)
            max_x = max(item.x + (item.width or 0.0) / 2.0 for item in pieces)
            min_z = min(item.z - (item.depth or 0.0) / 2.0 for item in pieces)
            max_z = max(item.z + (item.depth or 0.0) / 2.0 for item in pieces)
            objects.append(
                ArrangementObject(
                    id=f"tray-{layer}",
                    kind="tray",
                    shape="grate-box",
                    role="solid",
                    material="graphite",
                    x=(min_x + max_x) / 2.0,
                    y=tray_y,
                    z=(min_z + max_z) / 2.0,
                    width=max_x - min_x + 21.0,
                    depth=max_z - min_z + 21.0,
                    thickness=tray_t,
                    barWidth=10.8,
                )
            )
        else:
            objects.append(
                ArrangementObject(
                    id=f"tray-{layer}",
                    kind="tray",
                    shape="grate-disc",
                    role="solid",
                    material="graphite",
                    x=0.0,
                    y=tray_y,
                    z=0.0,
                    diameter=radius * 2.0,
                    innerDiameter=loading_radius * config.bore / 50.0 if config.layout == "channel" else 0.0,
                    thickness=tray_t,
                    spokes=6,
                    barWidth=9.0,
                )
            )
    bottom_y = -config.height / 2.0 + 16.8
    top_tray = max([y - (config.tubeHeight if config.layout == "tube" else config.thickness) / 2.0 - tray_t / 2.0 for y in layer_ys] + [bottom_y + 24.0])
    for post in range(3):
        angle = post * math.pi * 2.0 / 3.0 + math.pi / 6.0
        post_x = math.cos(angle) * radius
        post_z = math.sin(angle) * radius
        if abs(post_x) < 1.0e-12:
            post_x = 0.0
        if abs(post_z) < 1.0e-12:
            post_z = 0.0
        objects.append(
            ArrangementObject(
                id=f"post-{post}",
                kind="post",
                shape="cylinder",
                role="solid",
                material="graphite",
                x=post_x,
                y=(bottom_y + top_tray) / 2.0,
                z=post_z,
                diameter=10.8,
                height=max(24.0, top_tray - bottom_y),
            )
        )
    return objects


def generate_heater_objects(config: Config, count: int = 6) -> list[ArrangementObject]:
    if config.heatingMode != "resistance":
        return []
    furnace_radius = config.diameter / 2.0
    loading_radius = config.diameter * config.loadingDiameter / 200.0
    annular_gap = max(0.0, furnace_radius - loading_radius)
    diameter = max(4.0, min(18.0, annular_gap * 0.75))
    radius = loading_radius + annular_gap / 2.0
    return [
        ArrangementObject(
            id=f"heater-{idx}",
            kind="heater-tube",
            shape="cylinder",
            role="heater",
            material="graphite",
            x=math.cos(idx * math.pi * 2.0 / count) * radius,
            y=0.0,
            z=math.sin(idx * math.pi * 2.0 / count) * radius,
            diameter=diameter,
            height=config.height * 0.78,
        )
        for idx in range(count)
    ]


def generate_arrangement(config: Config) -> list[ArrangementObject]:
    felt = generate_felt_objects(config)
    return felt + generate_support_objects(config, felt) + generate_heater_objects(config)
