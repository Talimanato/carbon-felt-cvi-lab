from dataclasses import dataclass

import numpy as np

from .config import Config


@dataclass(frozen=True)
class ProcessStep:
    start: float
    end: float
    config: Config
    flip: bool = False
    strip_depth_mm: float = 0
    discontinuity: bool = False
    ramp_endpoint: bool = False
    mode: str = "continuous"
    pulse_cycles: int = 0
    pulse_low_pressure_kpa: float = 0.5
    pulse_hold_seconds: float = 15.0
    target_mean_density: float | None = None
    regeometry_strip: bool = False


def process_steps(config: Config) -> list[ProcessStep]:
    if not config.schedule:
        n = config.macroSteps if config.hours > 0 else 1
        times = [i / n * config.hours for i in range(n + 1)]
        return [ProcessStep(start, end, config) for start, end in zip(times, times[1:])] + [
            ProcessStep(config.hours, config.hours, config)
        ]

    steps = []
    start = 0.0
    previous_temperature = config.temperature
    previous_ramp = False
    for segment in config.schedule:
        # Allocate the requested time resolution proportionally, with an exact solve at
        # each boundary and at least two subintervals per ramp.
        n = max(2 if segment.ramp else 1, round(config.macroSteps * segment.hours / config.hours))
        times = np.linspace(start, start + segment.hours, n + 1).tolist()
        conditions: dict[str, object] = {"pressure": segment.pressure, "flow": segment.flow}
        if segment.gasFraction is not None:
            conditions["fraction"] = segment.gasFraction
        if segment.carrier is not None:
            conditions["carrier"] = segment.carrier
        discontinuity = bool(steps) and (
            segment.flip or segment.stripDepthMm > 0
            or (not segment.ramp and segment.temperature != previous_temperature)
            or any(getattr(steps[-1].config, name) != value for name, value in conditions.items())
        )
        if discontinuity and previous_ramp:
            # Solve at the scheduled ramp target with the old pressure and flow
            # before applying the next segment's changes at the same instant.
            endpoint = steps[-1].config.model_copy(update={"temperature": previous_temperature})
            steps.append(ProcessStep(start, start, endpoint, ramp_endpoint=True))
        for i, (a, b) in enumerate(zip(times, times[1:])):
            temperature = previous_temperature + (segment.temperature - previous_temperature) * i / n if segment.ramp else segment.temperature
            steps.append(ProcessStep(
                a, b,
                config.model_copy(update={**conditions, "temperature": temperature}),
                i == 0 and segment.flip,
                segment.stripDepthMm if i == 0 else 0,
                i == 0 and discontinuity,
                False,
                segment.mode,
                segment.pulseCycles,
                segment.pulseLowPressureKpa,
                segment.pulseHoldSeconds,
                segment.targetMeanDensity,
                i == 0 and segment.regeometryStrip,
            ))
        start = times[-1]
        previous_temperature = segment.temperature
        previous_ramp = segment.ramp

    last = config.schedule[-1]
    terminal = config.model_copy(update={"temperature": last.temperature, "pressure": last.pressure, "flow": last.flow})
    steps.append(ProcessStep(config.hours, config.hours, terminal))
    return steps


def flip_loading_state(field: np.ndarray) -> np.ndarray:
    # Axial reversal in RZ. In 3D, rotate 180° about the furnace's X axis.
    return field[::-1, :] if field.ndim == 2 else field[::-1, ::-1, :]
