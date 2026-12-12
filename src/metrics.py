"""Medidas do desenho final e classificação (pontos, buracos, labirinto...)."""
from __future__ import annotations

import numpy as np
from scipy import ndimage

# Limites usados para classificar (definidos à mão)
EXT_VMAX = 0.01      # se o maior v é menor que isso: V sumiu (extinto)
UNI_STD = 0.005      # se v quase não varia na grade: uniforme
ACT_LIM = 0.02       # se v ainda muda mais que isso: dinâmico
MANY_N = 8           # mínimo de pedaços para dizer que uma fase está fragmentada
MANY_F = 0.5         # ...e o maior pedaço deve ter menos que essa fração da fase
SPARSE = 0.10        # se uma fase ocupa menos que isso da área: esparso

S4 = ndimage.generate_binary_structure(2, 1)   # vizinhos só em cima, baixo, esquerda, direita
S8 = ndimage.generate_binary_structure(2, 2)   # vizinhos também nas diagonais


def components(mask, structure, periodic=True):
    """Tamanho de cada pedaço separado em `mask`. Se periodic, as bordas opostas se ligam."""
    if not mask.any():
        return np.array([], dtype=int)
    if not periodic:
        lab, n = ndimage.label(mask, structure=structure)
        return np.bincount(lab[mask])[1:] if n else np.array([], dtype=int)
    L = mask.shape[0]
    pad = np.pad(mask, 1, mode="wrap")
    lab, n = ndimage.label(pad, structure=structure)
    parent = np.arange(n + 1)

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for a in (0, L + 1):
        for b in range(L + 2):
            if pad[a, b]:
                union(lab[a, b], lab[(a - 1) % L + 1, (b - 1) % L + 1])
    for b in (0, L + 1):
        for a in range(L + 2):
            if pad[a, b]:
                union(lab[a, b], lab[(a - 1) % L + 1, (b - 1) % L + 1])
    roots = np.array([find(i) for i in range(n + 1)])
    r = roots[lab[1:-1, 1:-1][mask]]
    sizes = np.bincount(r)
    return sizes[sizes > 0]


def spectrum(v):
    """Mostra quais tamanhos de mancha aparecem mais (espectro de potência)."""
    L = v.shape[0]
    P = np.abs(np.fft.fft2(v - v.mean())) ** 2
    ky = np.fft.fftfreq(L) * L
    KX, KY = np.meshgrid(ky, ky)
    kk = np.hypot(KX, KY)
    kb = np.rint(kk).astype(int)
    keep = kb <= L // 2
    sums = np.bincount(kb[keep], weights=P[keep], minlength=L // 2 + 1)
    cnts = np.bincount(kb[keep], minlength=L // 2 + 1)
    Pm = sums / np.maximum(cnts, 1)
    return Pm, P, KX, KY, kk


def wavelength_and_alignment(v):
    """Tamanho típico da mancha (em células) e o quanto o padrão segue os eixos da grade (C4)."""
    L = v.shape[0]
    Pm, P, KX, KY, kk = spectrum(v)
    Pm[0] = 0.0
    kp = int(np.argmax(Pm))
    if kp == 0 or Pm[kp] <= 0:
        return np.nan, np.nan, np.nan
    kstar = float(kp)
    if 1 <= kp < len(Pm) - 1:
        a, b, c = Pm[kp - 1], Pm[kp], Pm[kp + 1]
        den = a - 2 * b + c
        if den < 0:
            kstar = kp + 0.5 * (a - c) / den
    ring = (kk > 0.75 * kstar) & (kk < 1.25 * kstar)
    th = np.arctan2(KY, KX)
    w = P[ring]
    c4 = float(np.sum(w * np.cos(4 * th[ring])) / np.sum(w)) if w.sum() > 0 else np.nan
    return L / kstar, kstar, c4


def describe(v, v_prev, periodic=True, act_lim=None, many_n=None, many_f=None):
    """Mede e classifica uma \"foto\" do campo v. v_prev é a foto de um tempo antes."""
    L = v.shape[0]
    d = dict(vmax=float(v.max()), vmean=float(v.mean()), vstd=float(v.std()),
             activity=float(np.mean(np.abs(v - v_prev))))
    d.update(phi=np.nan, f_fg=np.nan, f_bg=np.nan, n_fg=0, n_bg=0, lam=np.nan, kstar=np.nan, c4=np.nan)
    if d["vmax"] < EXT_VMAX:
        d["morph"] = "extinto"
    elif d["vstd"] < UNI_STD:
        d["morph"] = "uniforme"
    else:
        thr = 0.5 * (v.min() + v.max())
        B = v > thr
        fg = components(B, S4, periodic)
        bg = components(~B, S8, periodic)
        d["phi"] = float(B.mean())
        d["n_fg"], d["n_bg"] = int(len(fg)), int(len(bg))
        d["f_fg"] = float(fg.max() / fg.sum()) if len(fg) else np.nan
        d["f_bg"] = float(bg.max() / bg.sum()) if len(bg) else np.nan
        d["lam"], d["kstar"], d["c4"] = wavelength_and_alignment(v)
        mn = MANY_N if many_n is None else many_n
        mf = MANY_F if many_f is None else many_f
        many_fg = d["n_fg"] >= mn and d["f_fg"] < mf
        many_bg = d["n_bg"] >= mn and d["f_bg"] < mf
        if many_fg and many_bg:
            d["morph"] = "misto"
        elif many_fg:
            d["morph"] = "pontos"
        elif many_bg:
            d["morph"] = "buracos"
        elif min(d["phi"], 1 - d["phi"]) < SPARSE:
            d["morph"] = "esparso"
        else:
            d["morph"] = "listras/labirinto"
    al = ACT_LIM if act_lim is None else act_lim
    d["classe"] = "dinâmico" if (d["activity"] > al and d["morph"] not in ("extinto", "uniforme")) else d["morph"]
    return d
