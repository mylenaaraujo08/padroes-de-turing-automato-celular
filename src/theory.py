"""Análise linear do sistema de Gray-Scott (estados homogêneos e instabilidade de Turing)."""
from __future__ import annotations

import numpy as np


def k_saddle_node(F):
    """Curva sela-nó: acima dela só existe o estado homogêneo (u=1, v=0)."""
    return np.sqrt(F) / 2.0 - F


def nontrivial_states(F, k):
    """Estados homogêneos com v>0 (lista vazia se k > k_saddle_node(F))."""
    disc = F * F - 4.0 * F * (F + k) ** 2
    if disc < 0:
        return []
    out = []
    for sgn in (+1, -1):
        v = (F + sgn * np.sqrt(disc)) / (2.0 * (F + k))
        out.append((( F + k) / v, v))
    return out  # [(u, v) com v maior, (u, v) com v menor]


def jacobian(F, k, u, v):
    return np.array([[-v * v - F, -2.0 * u * v],
                     [v * v, 2.0 * u * v - (F + k)]])


def turing_unstable(F, k, Du, Dv):
    """Para cada estado não trivial: (estável sem difusão?, instável com difusão?, q* se instável)."""
    res = []
    for (u, v) in nontrivial_states(F, k):
        J = jacobian(F, k, u, v)
        tr, det = np.trace(J), np.linalg.det(J)
        stable0 = (tr < 0) and (det > 0)
        b = Dv * J[0, 0] + Du * J[1, 1]
        turing = stable0 and (b > 0) and (b * b > 4 * Du * Dv * det)
        qstar = np.sqrt(b / (2 * Du * Dv)) if turing else np.nan
        res.append(dict(u=u, v=v, stable0=bool(stable0), turing=bool(turing), qstar=qstar))
    return res


def lattice_symbol(qx, qy, stencil="moore"):
    """Autovalor (<=0) do Laplaciano discreto para o modo de Fourier (qx, qy), em rad/célula."""
    if stencil == "moore":
        return (2 / 3) * (2 * np.cos(qx) + 2 * np.cos(qy)) + (1 / 6) * 4 * np.cos(qx) * np.cos(qy) - 10 / 3
    return 2 * np.cos(qx) + 2 * np.cos(qy) - 4


def lattice_growth(F, k, Du, Dv, L, stencil="moore", state="high"):
    """Modo axial mais instável na grade LxL em torno do estado homogêneo (v alto ou baixo).

    Devolve (taxa de crescimento máxima, n*, comprimento de onda L/n*) ou None se o estado não existe.
    """
    st = nontrivial_states(F, k)
    if not st:
        return None
    u, v = st[0] if state == "high" else st[1]
    J = jacobian(F, k, u, v)
    best = (-np.inf, 0)
    for n in range(1, L // 2 + 1):
        s = lattice_symbol(2 * np.pi * n / L, 0.0, stencil)
        A = J + np.diag([Du * s, Dv * s])
        g = np.max(np.linalg.eigvals(A).real)
        if g > best[0]:
            best = (g, n)
    return best[0], best[1], L / best[1]
