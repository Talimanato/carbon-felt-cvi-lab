import numpy as np
from backend.cvi_sim.materials import EPS_CLOSED, felt_microstructure, mixture_gas_properties


def test_gas_diffusivity_scales_with_temperature_pressure_and_carrier():
    T_low = np.array([1000.0])
    T_high = np.array([1400.0])
    g_n2_low_p = mixture_gas_properties(T_low, 10000.0, "methane", "nitrogen", 35.0)
    g_n2_high_p = mixture_gas_properties(T_low, 50000.0, "methane", "nitrogen", 35.0)
    g_n2_hot = mixture_gas_properties(T_high, 10000.0, "methane", "nitrogen", 35.0)
    g_h2 = mixture_gas_properties(T_low, 10000.0, "methane", "hydrogen", 35.0)

    # D ~ T^1.75 / P
    assert np.isclose(g_n2_low_p.d_mol[0][0] / g_n2_high_p.d_mol[0][0], 5.0, rtol=1e-3)
    assert np.isclose(g_n2_hot.d_mol[0][0] / g_n2_low_p.d_mol[0][0], (1400.0 / 1000.0) ** 1.75, rtol=1e-3)
    # Faster molecular diffusion and thermal conductivity in H2 carrier than N2
    assert g_h2.d_mol[0][0] > g_n2_low_p.d_mol[0][0] * 1.5
    assert g_h2.k_g[0] > g_n2_low_p.k_g[0] * 2.5


def test_microstructure_evolves_monotonically_with_porosity():
    T = np.array([1323.15, 1323.15, 1323.15, 1323.15])
    gas = mixture_gas_properties(T, 10000.0, "methane", "nitrogen", 35.0)
    eps = np.array([0.90, 0.65, 0.35, EPS_CLOSED])
    micro = felt_microstructure(eps, 0.90, T, gas, "methane")

    # Permeability drops dramatically (> 1e5x at closure)
    assert micro.kappa[0] > micro.kappa[1] > micro.kappa[2] > micro.kappa[3]
    assert micro.kappa[0] / micro.kappa[2] > 40.0
    assert micro.kappa[0] / micro.kappa[3] > 1e5

    # Effective diffusivity drops toward zero at pore closure
    assert micro.d_eff[1][0] > micro.d_eff[1][1] > micro.d_eff[1][2] > micro.d_eff[1][3]
    assert micro.d_eff[1][3] < micro.d_eff[1][0] * 1e-3

    # Electrical & thermal conductivity rise as dense pyrolytic carbon matrix builds
    assert micro.sigma[3] > micro.sigma[0] * 5.0
    assert micro.k_eff[3] > micro.k_eff[0]
