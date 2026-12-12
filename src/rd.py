"""Simulador de Gray-Scott como autômato celular.

Cada célula da grade guarda dois números: u (alimento) e v (o que se multiplica).
A cada passo, todas as células mudam ao mesmo tempo, usando só os vizinhos:

    u muda por: difusão de u  - u*v*v + F*(1 - u)
    v muda por: difusão de v  + u*v*v - (F + k)*v

A grade é L x L. A vizinhança pode ser de Moore (9 pontos) ou von Neumann (5 pontos).
Há duas versões da conta: em C (rápida, backend="c") e em NumPy (mais lenta, backend="numpy").
Se não houver compilador C, o programa usa o NumPy sozinho.
"""
from __future__ import annotations

import ctypes
import shutil
import subprocess
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
_LIB = None
_C_UNAVAILABLE = False


def _load():
    """Carrega o código em C (compila se precisar). Devolve None se não for possível."""
    global _LIB, _C_UNAVAILABLE
    if _LIB is not None:
        return _LIB
    if _C_UNAVAILABLE:
        return None
    src, so = HERE / "rd_kernel.c", HERE / "rd_kernel.so"
    try:
        if not so.exists() or so.stat().st_mtime < src.stat().st_mtime:
            if shutil.which("gcc") is None:
                raise FileNotFoundError("gcc não encontrado")
            subprocess.run(["gcc", "-O3", "-march=native", "-shared", "-fPIC",
                            str(src), "-o", str(so)], check=True)
        lib = ctypes.CDLL(str(so))
    except (OSError, subprocess.CalledProcessError) as e:
        _C_UNAVAILABLE = True
        warnings.warn(f"Núcleo em C indisponível ({e}); usando NumPy (mais lento, mesmo resultado).")
        return None
    dp = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    lib.gs_advance.argtypes = [ctypes.c_int, ctypes.c_int] + [ctypes.c_double] * 5 + \
                              [ctypes.c_int, ctypes.c_int, dp, dp]
    lib.gs_advance.restype = None
    _LIB = lib
    return lib


@dataclass(frozen=True)
class Config:
    L: int = 128
    Du: float = 0.16
    Dv: float = 0.08
    dt: float = 1.0
    stencil: str = "moore"      # vizinhança: "moore" (9 pontos) ou "vonneumann" (5 pontos)
    bc: str = "periodic"        # borda: "periodic" (as bordas se ligam) ou "neumann" (borda fechada)
    n_seeds: int = 16           # quantos quadrados de partida
    seed_side: int = 5          # lado de cada quadrado (em células)


def init_state(cfg: Config, seed: int):
    """Começa com u=1 e v=0 em tudo, e põe alguns quadrados com v>0 em lugares sorteados."""
    rng = np.random.default_rng(seed)
    L = cfg.L
    u = np.ones((L, L))
    v = np.zeros((L, L))
    idx = np.arange(cfg.seed_side)
    for _ in range(cfg.n_seeds):
        r0, c0 = rng.integers(0, L, size=2)
        rr = (r0 + idx) % L
        cc = (c0 + idx) % L
        sl = np.ix_(rr, cc)
        shape = (cfg.seed_side, cfg.seed_side)
        u[sl] = 0.50 + 0.02 * rng.uniform(-1, 1, size=shape)
        v[sl] = 0.25 + 0.02 * rng.uniform(-1, 1, size=shape)
    return u, v


def laplacian_numpy(a, cfg: Config):
    if cfg.bc == "periodic":
        n, s = np.roll(a, 1, 0), np.roll(a, -1, 0)
        w, e = np.roll(a, 1, 1), np.roll(a, -1, 1)
        nw, ne = np.roll(n, 1, 1), np.roll(n, -1, 1)
        sw, se = np.roll(s, 1, 1), np.roll(s, -1, 1)
    else:
        p = np.pad(a, 1, mode="edge")
        n, s, w, e = p[:-2, 1:-1], p[2:, 1:-1], p[1:-1, :-2], p[1:-1, 2:]
        nw, ne, sw, se = p[:-2, :-2], p[:-2, 2:], p[2:, :-2], p[2:, 2:]
    if cfg.stencil == "moore":
        return (2 / 3) * (n + s + w + e) + (1 / 6) * (nw + ne + sw + se) - (10 / 3) * a
    return (n + s + w + e) - 4 * a


def advance(u, v, F, k, nsteps, cfg: Config, backend: str = "c"):
    """Roda `nsteps` passos. Os arrays u e v são alterados no lugar."""
    lib = _load() if backend == "c" else None
    if lib is not None:
        lib.gs_advance(cfg.L, int(nsteps), F, k, cfg.Du, cfg.Dv, cfg.dt,
                       0 if cfg.stencil == "moore" else 1,
                       0 if cfg.bc == "periodic" else 1, u, v)
        return u, v
    for _ in range(int(nsteps)):
        uvv = u * v * v
        du = cfg.Du * laplacian_numpy(u, cfg) - uvv + F * (1 - u)
        dv = cfg.Dv * laplacian_numpy(v, cfg) + uvv - (F + k) * v
        u += cfg.dt * du
        v += cfg.dt * dv
    return u, v


def simulate(F, k, seed, cfg: Config, times, backend: str = "c"):
    """Roda uma simulação e devolve um dicionário {tempo: campo v} para cada tempo pedido."""
    u, v = init_state(cfg, seed)
    out, step = {}, 0
    for t in sorted(set(times)):
        target = int(round(t / cfg.dt))
        if target > step:
            u, v = advance(u, v, F, k, target - step, cfg, backend)
            step = target
        out[t] = v.copy()
    return out
