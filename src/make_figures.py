"""Regenera as figuras 1-5 a partir de experiments/results/.

Uso:  python3 src/make_figures.py [pasta_de_saida]
Requer os campos salvos (coarse_fields.npz, reference_fields.npz), gerados por
`python3 src/experiments.py coarse` e `... reference`. A Figura 4 é re-simulada (7 simulações, ~10 s).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import analysis as A
import rd
from rd import Config

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "experiments" / "results"
if len(sys.argv) > 1:
    A.FIG = Path(sys.argv[1])
A.FIG.mkdir(parents=True, exist_ok=True)

coarse = pd.read_csv(RES / "coarse.csv")
cs = A.cell_summary(coarse)
fields = np.load(RES / "coarse_fields.npz")
F_vals = sorted(coarse["F"].unique())
K_vals = sorted(coarse["k"].unique())
refs = json.load(open(RES / "reference_points.json"))

A.fig_montage(fields, F_vals, K_vals)
A.fig_classmap(cs)
A.fig_lambda(cs)

sens = pd.read_csv(RES / "sensitivity.csv")
ref = pd.read_csv(RES / "reference.csv")
rt = A.ref_table(ref)
ref_modal = dict(zip(rt['ponto'], rt['classe_modal']))
A.fig_sens(A.variant_table(sens, ref_modal))

# Figura 4: evolução temporal (réplica 0) dos pontos de referência; colunas = pontos, linhas = tempo
times = (100, 500, 2000, 20000)
cfg = Config()
fig, axes = plt.subplots(len(times), len(refs), figsize=(2.1 * len(refs), 2.1 * len(times) + 0.4))
for c, (name, (F, k)) in enumerate(refs.items()):
    snaps = rd.simulate(F, k, 0, cfg, times)
    for r, t in enumerate(times):
        ax = axes[r, c]
        ax.imshow(snaps[t], cmap="magma", vmin=0, vmax=0.45)
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        if r == 0:
            ax.set_title(f"{name.replace('dinamico_', 'dinâmico ').replace('limitrofe', 'limítrofe')}\nF={F}, k={k}", fontsize=8)
        if c == 0:
            ax.set_ylabel(f"t = {t}", fontsize=8)
A.save(fig, "fig4_evolucao_pontos_referencia")
print("figuras em", A.FIG)
