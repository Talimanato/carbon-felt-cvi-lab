import math
from typing import get_args

import numpy as np
import pytest
from scipy.ndimage import label

from backend.cvi_sim.benchmarks import _tang_config, tang_arrangement
from backend.cvi_sim.config import Config, GridResolution, Layout, generate_arrangement, layer_count
from backend.cvi_sim.geometry import POROUS, SOLID_GRAPHITE, build_3d_grid
from examples.layout_audit import design_volume_cm3


@pytest.mark.parametrize("layout", get_args(Layout))
@pytest.mark.parametrize("resolution", get_args(GridResolution))
def test_default_felt_volume_by_layer(layout, resolution):
    config = Config(layout=layout, gridResolution=resolution)
    objects = generate_arrangement(config)
    objects[0].label = "My preform"
    grid = build_3d_grid(config, objects)  # The coupled solver supplies the objects explicitly.
    design_mm3 = design_volume_cm3(config) * 1000

    mask = grid.region == POROUS
    np.testing.assert_array_equal(grid.porous_frac > 0, mask)
    np.testing.assert_array_equal(grid.owner_layer >= 0, mask)
    assert np.all((grid.porous_frac[mask] > 0.01) & (grid.porous_frac[mask] <= 1))
    assert not np.any(grid.solid_frac[mask])
    volumes = np.bincount(grid.owner_layer[mask], weights=grid.porous_frac[mask]) * grid.cell_vol * 1e9
    count = layer_count(config)
    assert len(volumes) == count
    np.testing.assert_allclose(volumes, design_mm3 / count, rtol=0.01)
    assert volumes.sum() == pytest.approx(design_mm3, rel=0.01)


def test_rack_corner_uses_three_independent_overlap_lengths():
    config = Config(layout="rack", layers=1, rows=2, columns=2, channels=20, gridResolution="standard")
    grid = build_3d_grid(config)
    # First positive x,z cell straddles two channels and the layer midplane.
    pitch = config.diameter * config.loadingDiameter / 100 / math.sqrt(2) / 2
    half_gap = pitch * 0.1
    expected = (1 - half_gap / (grid.dx * 1000)) * (1 - half_gap / (grid.dz * 1000))
    expected *= config.thickness / (2 * grid.dy * 1000)
    assert grid.porous_frac[grid.nz // 2, grid.ny // 2, grid.nx // 2] == pytest.approx(expected)


@pytest.mark.parametrize("resolution", ["fast", "standard"])
def test_subcell_tube_is_one_connected_closed_wall_with_open_bore(resolution):
    config = Config(layout="tube", gridResolution=resolution)
    grid = build_3d_grid(config)
    wall = grid.region[:, grid.ny // 2, :] == POROUS
    assert label(wall)[1] == 1
    assert label(~wall)[1] == 2  # Separate interior and exterior, no radial holes.
    assert not wall[grid.nz // 2, grid.nx // 2]
    assert wall[grid.nz // 2].sum() == 2  # One radial cell per side for the subgrid profile.
    np.testing.assert_allclose(grid.porous_frac, grid.porous_frac[::-1, :, ::-1], atol=1e-12)
    radius = grid.r_load_m
    area = math.pi * (radius**2 - (radius - config.thickness / 1000)**2)
    assert grid.porous_frac[:, grid.ny // 2, :].sum() * grid.dx * grid.dz == pytest.approx(area)


def test_editing_a_generated_piece_keeps_custom_point_sampling():
    config = Config(layout="single", gridResolution="fast")
    objects = generate_arrangement(config)
    # Keep the generated ID but shrink the disk to a radius of half a cell.
    # One of four sample points hits in each of the four central cells.
    objects[0].diameter = config.diameter / 18
    grid = build_3d_grid(config, objects)
    central = grid.porous_frac[grid.nz // 2, grid.ny // 2, grid.nx // 2]
    assert central == pytest.approx(0.25 * config.thickness / (2 * grid.dy * 1000))


def test_tang_custom_holder_and_felt_keep_standard_rasterization():
    config = _tang_config()
    grid = build_3d_grid(config, tang_arrangement(config))
    solid = grid.region == SOLID_GRAPHITE
    assert solid.sum() == 360
    assert np.all(grid.porous_frac[solid] == 0)
    assert np.all(grid.owner_layer[solid] == -1)
    assert (grid.region == POROUS).sum() == 2432
    assert grid.porous_frac.sum() == pytest.approx(2112.32)
