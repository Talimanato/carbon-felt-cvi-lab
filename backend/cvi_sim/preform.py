"""One-way through-thickness reaction–diffusion refinement for flat preforms."""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import solve_banded

from .config import Config
from .materials import EPS_CLOSED, felt_surface_area
from .solver_species import M_CARBON, SpeciesResult


N_CELLS = 48


@dataclass
class Preform:
    layer: int
    thickness_mm: float
    mask: np.ndarray
    axial_index: np.ndarray
    projection: np.ndarray
    volume: float
    phi: float
    depletion_rate: float
    density: np.ndarray

    def project(self, field: np.ndarray) -> np.ndarray:
        return (self.projection @ field)[self.axial_index]

    def profile(self) -> dict:
        return {
            "layer": self.layer + 1,
            "depthMm": ((np.arange(N_CELLS) + 0.5) / N_CELLS * self.thickness_mm).tolist(),
            "density": (self.density / 1000).tolist(),
        }


def reaction_diffusion(phi: float, surface_ratio: np.ndarray, open_fraction: np.ndarray) -> np.ndarray:
    """Normalized slab solution with unit concentration on both exposed faces."""
    diffusion = np.maximum(open_fraction, 1e-4) ** 1.785
    faces = 2 * diffusion[1:] * diffusion[:-1] / (diffusion[1:] + diffusion[:-1])
    conductance = np.r_[2 * diffusion[0], faces, 2 * diffusion[-1]]
    sink = surface_ratio * (2 * phi / len(diffusion))**2
    rhs = np.zeros_like(diffusion)
    rhs[[0, -1]] = conductance[[0, -1]]
    matrix = np.zeros((3, len(diffusion)))
    matrix[0, 1:] = -faces
    matrix[1] = conductance[:-1] + conductance[1:] + sink
    matrix[2, :-1] = -faces
    return surface_ratio * np.clip(solve_banded((1, 1), matrix, rhs), 0, 1)


def build_preforms(config: Config, owner: np.ndarray, volume: np.ndarray, fill: np.ndarray,
                   species: SpeciesResult) -> list[Preform]:
    intrinsic_phi = species.thiele_allocation if species.thiele_allocation is not None else species.thiele
    preforms = []
    edges = np.linspace(0.0, 1.0, N_CELLS + 1)
    for layer in np.unique(owner[volume > 0]):
        mask = (volume > 0) & (owner == layer)
        axial = np.where(mask)[-2]
        axial_positions, indices = np.unique(axial, return_inverse=True)
        volumes = np.bincount(indices, weights=volume[mask], minlength=len(axial_positions))
        total_vol = float(volumes.sum())
        # Match represented volumes at the coarse and fine scales along thickness.
        # Using cumulative volumes also handles partially filled boundary cells.
        breaks = np.r_[0.0, np.cumsum(volumes) / total_vol]
        overlap = np.maximum(0.0,
                             np.minimum(breaks[1:, None], edges[1:]) -
                             np.maximum(breaks[:-1, None], edges[:-1]))
        projection = overlap / np.diff(breaks)[:, None]
        weights = volume[mask]
        phi = float(np.average(intrinsic_phi[mask], weights=weights)) / np.sqrt(config.diffusivityAxial)
        # Normalize the fine initial rate to the resolved carbon mass uptake so
        # the local model redistributes uptake without creating additional feed.
        initial = reaction_diffusion(phi, np.ones(N_CELLS), np.ones(N_CELLS))
        coarse_kg_s = float(np.sum(species.r_c[mask] * (volume[mask] / fill[mask]))) * M_CARBON
        rate = coarse_kg_s / max(total_vol * float(initial.mean()), 1e-30)
        preforms.append(Preform(int(layer), config.thickness, mask, indices, projection, total_vol, phi, rate,
                                np.full(N_CELLS, config.initialDensity * 1000)))
    return preforms


def preform_rates(config: Config, preforms: list[Preform], eps0: float) -> list[np.ndarray]:
    rho0 = config.initialDensity * 1000
    pyrocarbon = config.pyrocarbonDensity * 1000
    radius = config.fiberRadiusUm * 1e-6
    _, initial_area = felt_surface_area(np.array([eps0]), eps0, radius)
    rates = []
    for preform in preforms:
        eps = np.maximum(EPS_CLOSED, eps0 - (preform.density - rho0) / pyrocarbon)
        _, surface = felt_surface_area(eps, eps0, radius)
        opening = (eps - EPS_CLOSED) / (eps0 - EPS_CLOSED)
        rates.append(preform.depletion_rate * reaction_diffusion(preform.phi, surface / initial_area[0], opening))
    return rates
