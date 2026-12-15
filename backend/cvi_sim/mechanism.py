"""Cantera gas-phase chemistry on the FVM's five transported species."""

from functools import lru_cache
import json

import numpy as np
try:
    from cantera import CanteraError, Solution, SolutionArray
    HAS_CANTERA = True
except ImportError:  # pragma: no cover - optional on lean serverless deploys
    HAS_CANTERA = False
    CanteraError = RuntimeError  # type: ignore[misc,assignment]
    Solution = None  # type: ignore[assignment]
    SolutionArray = None  # type: ignore[assignment]
from pydantic import BaseModel, Field
from ruamel.yaml import YAML
from ruamel.yaml.error import YAMLError
from ruamel.yaml.events import AliasEvent, CollectionEndEvent, CollectionStartEvent, ScalarEvent

from .config import Carrier, Gas


_FORMULAS = {
    "CH4": {"C": 1, "H": 4}, "C3H8": {"C": 3, "H": 8}, "C2H4": {"C": 2, "H": 4},
    "C6H6": {"C": 6, "H": 6}, "H2": {"H": 2}, "C2H2": {"C": 2, "H": 2},
    "N2": {"N": 2}, "AR": {"Ar": 1}, "Ar": {"Ar": 1},
}
_REACTION_TYPES = {"elementary", "three-body", "falloff", "chemically-activated", "pressure-dependent-Arrhenius", "Chebyshev"}


class MechanismRequest(BaseModel):
    yaml: str = Field(min_length=1, max_length=65536)
    gas: Gas
    carrier: Carrier


@lru_cache(maxsize=8)
def _canonical_mechanism(source: str) -> str:
    yaml = YAML(typ="safe", pure=True)
    depth = 0
    try:
        for event in yaml.parse(source):
            if isinstance(event, AliasEvent) or (
                isinstance(event, (ScalarEvent, CollectionStartEvent)) and (event.anchor or event.tag)
            ):
                raise ValueError("Cantera YAML 需要内联定义，且不能使用 YAML 锚点、别名及标签")
            depth += isinstance(event, CollectionStartEvent) - isinstance(event, CollectionEndEvent)
            if depth > 16:
                raise ValueError("Cantera YAML 的嵌套层数过多")
        document = yaml.load(source)
    except (YAMLError, RecursionError) as error:
        raise ValueError("Cantera YAML 格式无效") from error

    if not isinstance(document, dict):
        raise ValueError("Cantera YAML 顶层需要定义 phases、species 和 reactions")
    phases = document.get("phases")
    if not isinstance(phases, list) or len(phases) != 1 or not isinstance(phases[0], dict):
        raise ValueError("Cantera YAML 需要单个内联气相")
    phase = phases[0]
    if phase.get("thermo") != "ideal-gas" or phase.get("kinetics") != "gas" or phase.get("reactions", "all") != "all":
        raise ValueError("气相必须使用 ideal-gas、gas kinetics 和内联 reactions")
    names = phase.get("species")
    if not isinstance(names, list) or not names or any(not isinstance(name, str) or name not in _FORMULAS for name in names):
        raise ValueError("机理只能使用当前 FVM 支持的组分，且必须逐一列出")
    if len(names) != len(set(names)):
        raise ValueError("机理组分名称重复")
    species = document.get("species")
    if not isinstance(species, list) or len(species) != len(names):
        raise ValueError("机理组分须包含完整的内联定义")
    definitions = []
    for item in species:
        if not isinstance(item, dict) or not isinstance(item.get("name"), str) or item["name"] not in names:
            raise ValueError("无效的机理组分定义")
        thermo = item.get("thermo")
        if item.get("composition") != _FORMULAS[item["name"]] or not isinstance(thermo, dict) or thermo.get("model") not in ("NASA7", "NASA9", "constant-cp"):
            raise ValueError("机理组分的元素式或热力学模型不受支持")
        definitions.append({key: item[key] for key in ("name", "composition", "thermo")})
    if set(names) != {item["name"] for item in definitions}:
        raise ValueError("机理组分定义缺失或重复")
    reactions = document.get("reactions")
    if not isinstance(reactions, list) or not 1 <= len(reactions) <= 96 or any(
        not isinstance(reaction, dict) or not isinstance(reaction.get("equation"), str)
        or str(reaction.get("type", "elementary")) not in _REACTION_TYPES
        or "orders" in reaction
        for reaction in reactions
    ):
        raise ValueError("需要 1–96 个受支持的质量作用气相反应")
    canonical = {
        "phases": [{"name": "cvi-gas", "thermo": "ideal-gas", "kinetics": "gas", "species": names, "reactions": "all"}],
        "species": definitions,
        "reactions": reactions,
    }
    if "units" in document:
        canonical["units"] = document["units"]
    try:
        return json.dumps(canonical, allow_nan=False)
    except (ValueError, TypeError) as error:
        raise ValueError("Cantera YAML 包含无效数值或类型") from error


class GasMechanism:
    def __init__(self, source: str, gas: str, carrier: str):
        if not HAS_CANTERA or Solution is None:
            raise ValueError("当前服务端未安装 Cantera，无法加载自定义气相 YAML 机理；内置机理可正常运行")
        precursor = {"methane": "CH4", "propane": "C3H8"}.get(gas)
        if precursor is None:
            raise ValueError("导入气相机理需要甲烷或丙烷进料")
        try:
            self.gas = Solution(yaml=_canonical_mechanism(source), transport_model=None)
        except CanteraError as error:
            raise ValueError("Cantera 无法加载机理，请检查反应式、物质守恒、热力学数据和单位") from error
        names = self.gas.species_names
        tracked = [precursor, "C2H4", "C6H6", "H2", "C2H2"]
        inert_argon = "AR" if "AR" in names else "Ar"
        carrier_name = {"nitrogen": "N2", "argon": inert_argon, "hydrogen": "H2"}[carrier]
        if set(tracked + [carrier_name]) - set(names) or ({"CH4", "C3H8"} - {precursor}) & set(names):
            raise ValueError("机理须包含当前前驱体、C₂H₄、C₂H₂、C₆H₆、H₂ 和当前载气")
        self.transported = [self.gas.species_index(name) for name in tracked]
        self.carrier = self.gas.species_index(carrier_name)
        self.state = None

    def linearize(self, temperature, pressure_pa, reference_total, fields, void):
        shape = temperature.shape
        active = void.ravel() > 0
        count = int(active.sum())
        if self.state is None or len(self.state) != count:
            self.state = SolutionArray(self.gas, count)
        tracked = np.maximum(0, np.stack([field.ravel()[active] for field in fields], axis=1))
        mole = np.zeros((count, self.gas.n_species))
        mole[:, self.transported] = tracked
        # Recover mole fractions against local total molar density (or a
        # caller-supplied scalar reference) before applying T/P.
        ref = np.asarray(reference_total, dtype=np.float64)
        ref_active = ref.ravel()[active] if ref.ndim > 0 else ref
        mole[:, self.carrier] += np.maximum(0.0, ref_active - tracked.sum(axis=1))
        temp = temperature.ravel()[active].clip(280, 2600)
        self.state.TPX = temp, pressure_pa, mole
        production = self.state.creation_rates[:, self.transported] * 1000
        destruction = self.state.destruction_rates[:, self.transported] * 1000
        coefficient = destruction / np.maximum(tracked, 1e-20)
        if not np.isfinite(production).all() or not np.isfinite(coefficient).all():
            raise ValueError("自定义气相机理在当前温压条件生成了非有限速率")
        output = np.zeros((2, len(fields), temperature.size))
        output[0][:, active] = production.T * void.ravel()[active]
        output[1][:, active] = coefficient.T * void.ravel()[active]
        return output.reshape((2, len(fields), *shape))
