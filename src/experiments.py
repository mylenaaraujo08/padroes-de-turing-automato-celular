"""Experimentos Monte Carlo: mapa F-k, pontos de referência e análise de sensibilidade.

Uso:  python3 experiments.py coarse | reference | sensitivity
"""
from __future__ import annotations

import sys
import time
from dataclasses import asdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

import metrics
import rd
from rd import Config

OUT = Path(__file__).resolve().parents[1] / "experiments" / "results"
OUT.mkdir(parents=True, exist_ok=True)

HORIZONS = (5000, 10000, 20000)   # unidades de tempo (passos com dt = 1)
LAG = 500                         # janela para medir não estacionariedade

F_VALS = np.round(np.linspace(0.010, 0.062, 14), 4)
K_VALS = np.round(np.linspace(0.040, 0.0725, 14), 4)


def run_one(task):
    """Uma simulação; devolve (linhas por horizonte, campo final em float16)."""
    tag, F, k, rep, cfg_kw = task
    cfg = Config(**cfg_kw)
    times = sorted(set([h - LAG for h in HORIZONS] + list(HORIZONS)))
    snaps = rd.simulate(F, k, rep, cfg, times)
    rows = []
    for h in HORIZONS:
        d = metrics.describe(snaps[h], snaps[h - LAG], periodic=(cfg.bc == "periodic"))
        d.update(tag=tag, F=F, k=k, rep=rep, T=h, L=cfg.L, dt=cfg.dt,
                 stencil=cfg.stencil, bc=cfg.bc)
        rows.append(d)
    return rows, (snaps[HORIZONS[-1]].astype(np.float32), snaps[HORIZONS[-1] - LAG].astype(np.float32)), (tag, F, k, rep)


def run_all(tasks, name, keep_fields=False, procs=2):
    t0 = time.time()
    rows, fields = [], {}
    with Pool(procs) as pool:
        for i, (r, fld, key) in enumerate(pool.imap_unordered(run_one, tasks, chunksize=4), 1):
            rows.extend(r)
            if keep_fields:
                fields["|".join(map(str, key)) + "|v"] = fld[0]
                fields["|".join(map(str, key)) + "|prev"] = fld[1]
            if i % 50 == 0 or i == len(tasks):
                print(f"[{name}] {i}/{len(tasks)}  {time.time() - t0:.0f}s", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / f"{name}.csv", index=False)
    if keep_fields:
        np.savez_compressed(OUT / f"{name}_fields.npz", **fields)
    return df


def coarse(reps=5):
    base = asdict(Config())
    tasks = [("coarse", float(F), float(k), r, base) for F in F_VALS for k in K_VALS for r in range(reps)]
    return run_all(tasks, "coarse", keep_fields=True)


REF_FILE = OUT / "reference_points.json"


def load_refs():
    import json
    return json.loads(REF_FILE.read_text())          # {nome: [F, k]}


def reference(reps=30):
    base = asdict(Config())
    refs = load_refs()
    tasks = [("ref:" + n, F, k, r, base) for n, (F, k) in refs.items() for r in range(reps)]
    return run_all(tasks, "reference", keep_fields=True)


VARIANTS = {
    "base": {},
    "vonneumann": dict(stencil="vonneumann"),
    "contorno_neumann": dict(bc="neumann"),
    "dt0.5": dict(dt=0.5),
    "dt1.25": dict(dt=1.25),
    "L64": dict(L=64, n_seeds=4),         # mantém a densidade de perturbações iniciais (1 por 1024 células)
    "L256": dict(L=256, n_seeds=64),
    "sementes2": dict(n_seeds=2),
    "sementes64": dict(n_seeds=64),
}


def sensitivity(reps=10):
    refs = load_refs()
    tasks = []
    for vname, kw in VARIANTS.items():
        cfg = asdict(Config(**kw))
        for n, (F, k) in refs.items():
            for r in range(reps):
                tasks.append((f"{vname}|{n}", F, k, r, cfg))
    return run_all(tasks, "sensitivity", keep_fields=False)


def run_linear(task):
    """Parte do estado homogêneo (v alto) + ruído pequeno e acompanha o desvio espacial de v."""
    import theory
    F, k, rep, amp = task
    cfg = Config()
    st = theory.nontrivial_states(F, k)
    out = dict(F=F, k=k, rep=rep, amp=amp)
    if not st:
        return out | dict(estado="inexistente")
    u0, v0 = st[0]
    rng = np.random.default_rng(1000 + rep)
    u = u0 + amp * rng.standard_normal((cfg.L, cfg.L))
    v = v0 + amp * rng.standard_normal((cfg.L, cfg.L))
    step = 0
    for t in (500, 1000, 2000, 5000, 10000, 20000):
        rd.advance(u, v, F, k, t - step, cfg)
        step = t
        out[f"std_{t}"] = float(v.std())
    out["lam_20000"] = metrics.wavelength_and_alignment(v)[0] if v.std() > 1e-4 else np.nan
    out["estado"] = "ok"
    return out


def linear(reps=5, amp=1e-3):
    import theory
    tasks, info = [], []
    for F in (0.055, 0.060, 0.065):
        ks = F_k_points(F)
        for tag, k in ks.items():
            pred = theory.turing_unstable(F, k, 0.16, 0.08)
            turing = bool(pred and pred[0]["turing"])
            lg = theory.lattice_growth(F, k, 0.16, 0.08, 128)
            info.append(dict(F=F, k=k, ponto=tag, turing_linear=turing,
                             sigma_rede=None if lg is None else lg[0],
                             lam_prevista=None if lg is None else lg[2]))
            tasks += [(F, k, r, amp) for r in range(reps)]
    with Pool(2) as pool:
        res = pool.map(run_linear, tasks)
    df = pd.DataFrame(res).merge(pd.DataFrame(info), on=["F", "k"])
    df.to_csv(OUT / "linear.csv", index=False)
    return df


def F_k_points(F):
    """Três valores de k por F: dentro da faixa de Turing, abaixo dela e abaixo dela com mais folga."""
    import theory
    ks = np.linspace(0.058, 0.0650, 7001)
    inside = [k for k in ks if (lambda s: bool(s and s[0]["turing"]))(theory.turing_unstable(F, k, 0.16, 0.08))]
    k_mid = 0.5 * (min(inside) + max(inside))
    return {"dentro": round(float(k_mid), 5),
            "abaixo_1": round(float(min(inside) - 0.0010), 5),
            "abaixo_2": round(float(min(inside) - 0.0030), 5)}


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "coarse"
    if mode == "coarse":
        coarse()
    elif mode == "reference":
        reference()
    elif mode == "sensitivity":
        sensitivity()
    elif mode == "linear":
        print(linear().groupby(["F", "ponto"])[["k", "std_2000", "std_20000", "lam_20000", "lam_prevista"]].mean())
    elif mode == "quick":   # verificação rápida de alguns pontos
        base = asdict(Config())
        pts = [(0.037, 0.065), (0.029, 0.057), (0.039, 0.058), (0.026, 0.051), (0.014, 0.054), (0.062, 0.0609), (0.02, 0.07)]
        df = run_all([("quick", F, k, 0, base) for F, k in pts], "quick", keep_fields=True)
        print(df[df["T"] == 20000][["F", "k", "classe", "phi", "f_fg", "f_bg", "n_fg", "n_bg", "lam", "c4", "activity"]].to_string())
        print(df[["F", "k", "T", "classe", "activity"]].to_string())
