"""Testes do simulador e das métricas (pytest)."""
import numpy as np
import pytest

import metrics
import rd
import theory
from rd import Config, advance, init_state, laplacian_numpy


@pytest.mark.parametrize("stencil", ["moore", "vonneumann"])
@pytest.mark.parametrize("bc", ["periodic", "neumann"])
def test_laplaciano_de_constante_e_zero(stencil, bc):
    cfg = Config(L=16, stencil=stencil, bc=bc)
    assert np.allclose(laplacian_numpy(np.full((16, 16), 3.7), cfg), 0.0)


def test_estado_homogeneo_trivial_e_ponto_fixo():
    cfg = Config(L=32)
    u, v = np.ones((32, 32)), np.zeros((32, 32))
    advance(u, v, 0.04, 0.06, 500, cfg)
    assert np.allclose(u, 1.0) and np.allclose(v, 0.0)


@pytest.mark.parametrize("stencil", ["moore", "vonneumann"])
@pytest.mark.parametrize("bc", ["periodic", "neumann"])
def test_nucleo_c_igual_a_referencia_numpy(stencil, bc):
    if rd._load() is None:
        pytest.skip("sem compilador C: núcleo em C indisponível")
    cfg = Config(L=32, stencil=stencil, bc=bc, n_seeds=4)
    u1, v1 = init_state(cfg, 3)
    u2, v2 = u1.copy(), v1.copy()
    advance(u1, v1, 0.037, 0.065, 300, cfg, "c")
    u2, v2 = advance(u2, v2, 0.037, 0.065, 300, cfg, "numpy")
    assert np.max(np.abs(v1 - v2)) < 1e-9 and np.max(np.abs(u1 - u2)) < 1e-9


def test_invariancia_por_translacao_no_toro():
    cfg = Config(L=32, n_seeds=4)
    u, v = init_state(cfg, 5)
    u2, v2 = np.roll(u, (7, 11), (0, 1)), np.roll(v, (7, 11), (0, 1))
    advance(u, v, 0.037, 0.065, 400, cfg)
    advance(u2, v2, 0.037, 0.065, 400, cfg)
    assert np.allclose(np.roll(v, (7, 11), (0, 1)), v2, atol=1e-9)


def test_mesma_semente_mesmo_resultado_e_sementes_diferentes_diferem():
    cfg = Config(L=32)
    a = rd.simulate(0.037, 0.065, 1, cfg, [200])[200]
    b = rd.simulate(0.037, 0.065, 1, cfg, [200])[200]
    c = rd.simulate(0.037, 0.065, 2, cfg, [200])[200]
    assert np.array_equal(a, b) and not np.array_equal(a, c)


def test_estados_homogeneos_sao_pontos_fixos_da_reacao():
    F, k = 0.03, 0.055
    states = theory.nontrivial_states(F, k)
    assert len(states) == 2
    for u, v in states:
        assert abs(-u * v * v + F * (1 - u)) < 1e-12
        assert abs(u * v * v - (F + k) * v) < 1e-12
    assert theory.nontrivial_states(0.03, 0.08) == []   # acima da curva sela-nó


def test_componentes_periodicos_unem_bordas():
    m = np.zeros((10, 10), bool)
    m[4, 0] = m[4, 9] = True               # um componente que atravessa a fronteira
    assert len(metrics.components(m, metrics.S4, periodic=True)) == 1
    assert len(metrics.components(m, metrics.S4, periodic=False)) == 2


def test_comprimento_de_onda_de_senoide():
    L = 128
    x = np.arange(L)
    v = np.tile(np.sin(2 * np.pi * 8 * x / L), (L, 1))       # 8 ciclos -> λ = 16
    lam, kstar, c4 = metrics.wavelength_and_alignment(v)
    assert abs(lam - 16.0) < 0.2
    assert c4 > 0.9                                          # listras alinhadas ao eixo


def test_classificacao_de_casos_triviais():
    z = np.zeros((32, 32))
    assert metrics.describe(z, z)["classe"] == "extinto"
    assert metrics.describe(z + 0.3, z + 0.3)["classe"] == "uniforme"
