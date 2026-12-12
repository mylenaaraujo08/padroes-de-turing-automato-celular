"""Análises estatísticas e figuras a partir dos CSVs/campos gerados por experiments.py."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

import metrics
import theory

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RES, FIG = ROOT / "experiments" / "results", ROOT / "figures"
FIG.mkdir(exist_ok=True)

CLASSES = ["extinto", "uniforme", "esparso", "pontos", "listras/labirinto", "buracos", "misto", "dinâmico"]
COLORS = {"extinto": "#2b2b2b", "uniforme": "#9e9e9e", "esparso": "#c9b458", "pontos": "#d95f02",
          "listras/labirinto": "#1b9e77", "buracos": "#7570b3", "misto": "#e7298a", "dinâmico": "#e6ab02"}
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})


def ci95(x):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if len(x) < 2:
        return np.nan
    return stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))


def modal(s):
    return s.value_counts().idxmax()


def agreement(s):
    return s.value_counts().iloc[0] / len(s)


def cell_summary(df, T=20000):
    d = df[df["T"] == T]
    g = d.groupby(["F", "k"])
    out = g.agg(classe=("classe", modal), concord=("classe", agreement), lam=("lam", "median"),
                phi=("phi", "median"), activity=("activity", "median"), n=("rep", "count")).reset_index()
    return out


def save(fig, name):
    fig.savefig(FIG / f"{name}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_montage(fields, F_vals, K_vals, name="fig1_mosaico"):
    """Mosaico: um instantâneo (réplica 0) por combinação (F, k), com a curva sela-nó sobreposta."""
    L = next(iter(fields.values())).shape[0]
    pad = 2
    tile = L + pad
    img = np.full((len(F_vals) * tile, len(K_vals) * tile), np.nan)
    for i, F in enumerate(F_vals[::-1]):                    # F cresce de baixo para cima
        for j, k in enumerate(K_vals):
            key = f"coarse|{F}|{k}|0|v"
            f = fields[key].astype(float)
            img[i * tile:i * tile + L, j * tile:j * tile + L] = f
    cm = plt.get_cmap("magma").copy()
    cm.set_bad("white")
    fig, ax = plt.subplots(figsize=(8.2, 8.2))
    dk, dF = K_vals[1] - K_vals[0], F_vals[1] - F_vals[0]
    ext = (K_vals[0] - dk / 2, K_vals[-1] + dk / 2, F_vals[0] - dF / 2, F_vals[-1] + dF / 2)
    ax.imshow(np.ma.masked_invalid(img), cmap=cm, vmin=0, vmax=0.45, extent=ext, aspect="auto")
    Ff = np.linspace(ext[2], ext[3], 200)
    ax.plot(theory.k_saddle_node(Ff), Ff, color="cyan", lw=1.4, label=r"$k=\sqrt{F}/2-F$ (sela-nó)")
    ax.set_xlim(ext[0], ext[1])
    ax.set_ylim(ext[2], ext[3])
    ax.set_xlabel("k (taxa de remoção)")
    ax.set_ylabel("F (taxa de alimentação)")
    ax.legend(loc="upper left", frameon=True, fontsize=8)
    save(fig, name)


def fig_classmap(cs, name="fig2_mapa_classes"):
    F_vals, K_vals = np.sort(cs["F"].unique()), np.sort(cs["k"].unique())
    fig, ax = plt.subplots(figsize=(7.6, 5.6))
    dk, dF = K_vals[1] - K_vals[0], F_vals[1] - F_vals[0]
    for _, r in cs.iterrows():
        ax.add_patch(plt.Rectangle((r.k - dk / 2, r.F - dF / 2), dk, dF, facecolor=COLORS[r.classe],
                                   alpha=0.35 + 0.65 * (r.concord - 0.2) / 0.8, edgecolor="white", lw=0.6))
        if r.concord < 1:
            ax.text(r.k, r.F, f"{int(round(r.concord * r.n))}/{int(r.n)}", ha="center", va="center", fontsize=6)
    Ff = np.linspace(F_vals[0] - dF / 2, F_vals[-1] + dF / 2, 200)
    ax.plot(theory.k_saddle_node(Ff), Ff, color="black", lw=1.2, ls="--")
    ax.set_xlim(K_vals[0] - dk / 2, K_vals[-1] + dk / 2)
    ax.set_ylim(F_vals[0] - dF / 2, F_vals[-1] + dF / 2)
    ax.set_xlabel("k")
    ax.set_ylabel("F")
    handles = [plt.Rectangle((0, 0), 1, 1, color=COLORS[c]) for c in CLASSES if c in set(cs["classe"])]
    ax.legend(handles, [c for c in CLASSES if c in set(cs["classe"])], loc="center left",
              bbox_to_anchor=(1.01, 0.5), frameon=False, title="classe modal")
    save(fig, name)


def fig_lambda(cs, name="fig3_comprimento_onda"):
    F_vals, K_vals = np.sort(cs["F"].unique()), np.sort(cs["k"].unique())
    M = np.full((len(F_vals), len(K_vals)), np.nan)
    for _, r in cs.iterrows():
        if r.classe in ("pontos", "listras/labirinto", "buracos", "misto"):
            M[np.searchsorted(F_vals, r.F), np.searchsorted(K_vals, r.k)] = r.lam
    fig, ax = plt.subplots(figsize=(6.2, 5.0))
    dk, dF = K_vals[1] - K_vals[0], F_vals[1] - F_vals[0]
    im = ax.imshow(M, origin="lower", cmap="viridis", aspect="auto",
                   extent=(K_vals[0] - dk / 2, K_vals[-1] + dk / 2, F_vals[0] - dF / 2, F_vals[-1] + dF / 2))
    fig.colorbar(im, label="λ mediano (células)")
    ax.set_xlabel("k")
    ax.set_ylabel("F")
    save(fig, name)


# ---------------------------------------------------------------- pontos de referência / sensibilidade
def ref_table(ref, T=20000):
    d = ref[ref["T"] == T].copy()
    d["ponto"] = d["tag"].str.replace("ref:", "", regex=False)
    rows = []
    for p, g in d.groupby("ponto", sort=False):
        mc = modal(g["classe"])
        rows.append(dict(ponto=p, F=g.F.iloc[0], k=g.k.iloc[0], classe_modal=mc, concordancia=agreement(g["classe"]),
                         n_classes=g["classe"].nunique(), lam=g["lam"].mean(), lam_ic=ci95(g["lam"]),
                         lam_sd=g["lam"].std(), phi=g["phi"].mean(), phi_ic=ci95(g["phi"]),
                         ativ_med=g["activity"].median(), n_fg=g["n_fg"].median(), n_bg=g["n_bg"].median()))
    return pd.DataFrame(rows)


def variant_table(sens, ref_modal):
    d = sens[sens["T"] == 20000].copy()
    d[["variante", "ponto"]] = d["tag"].str.split("|", expand=True)
    rows = []
    for (v, p), g in d.groupby(["variante", "ponto"], sort=False):
        rows.append(dict(variante=v, ponto=p, concord_base=(g["classe"] == ref_modal[p]).mean(),
                         lam=g["lam"].median(), lam_ic=ci95(g["lam"]), phi=g["phi"].mean(), n=len(g)))
    return pd.DataFrame(rows)


def fig_sens(vt, name="fig5_sensibilidade"):
    lab_p = {"pontos": "pontos", "labirinto": "labirinto", "buracos": "buracos", "dinamico_1": "dinâmico 1",
             "dinamico_2": "dinâmico 2", "limitrofe": "limítrofe", "esparso": "esparso"}
    lab_v = {"base": "base", "vonneumann": "von Neumann (5 pt)", "contorno_neumann": "contorno de fluxo nulo",
             "dt0.5": "Δt = 0,5", "dt1.25": "Δt = 1,25", "L64": "L = 64", "L256": "L = 256",
             "sementes2": "2 perturbações", "sementes64": "64 perturbações"}
    variantes = list(dict.fromkeys(vt["variante"]))
    pontos = list(dict.fromkeys(vt["ponto"]))
    A = vt.pivot(index="variante", columns="ponto", values="concord_base").loc[variantes, pontos]
    base_lam = vt[vt.variante == "base"].set_index("ponto")["lam"]
    R = vt.pivot(index="variante", columns="ponto", values="lam").loc[variantes, pontos]
    R = R.div(base_lam.loc[pontos], axis=1) - 1
    R[["dinamico_2", "esparso"]] = np.nan          # λ não representa um espaçamento regular nesses pontos
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), sharey=True)
    for ax, M, ttl, cmap, vmin, vmax, fmt in [
            (axes[0], A, "Concordância da classe com a classe mais frequente da base", "YlGn", 0, 1, "{:.0%}"),
            (axes[1], R, "Variação relativa da mediana de λ em relação à base", "coolwarm", -0.1, 0.1, "{:+.1%}")]:
        cm = plt.get_cmap(cmap).copy()
        cm.set_bad("#eeeeee")
        ax.imshow(np.ma.masked_invalid(M.values), cmap=cm, vmin=vmin, vmax=vmax, aspect="auto")
        ax.set_xticks(range(len(pontos)))
        ax.set_xticklabels([lab_p[p] for p in pontos], rotation=40, ha="right")
        ax.set_yticks(range(len(variantes)))
        ax.set_yticklabels([lab_v[v] for v in variantes])
        ax.set_title(ttl, fontsize=9)
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                val = M.values[i, j]
                dark = (cmap == "YlGn" and val > 0.65)
                ax.text(j, i, "n/a" if np.isnan(val) else fmt.format(val), ha="center", va="center",
                        fontsize=7, color="white" if dark else "black")
    save(fig, name)


def fig_reference(ref_fields, refs, name="fig4_pontos_referencia"):
    fig, axes = plt.subplots(1, len(refs), figsize=(2.1 * len(refs), 2.6))
    for ax, (n, (F, k)) in zip(np.atleast_1d(axes), refs.items()):
        ax.imshow(ref_fields[f"ref:{n}|{F}|{k}|0|v"].astype(float), cmap="magma", vmin=0, vmax=0.45)
        ax.set_title(f"{n}\nF={F}, k={k}", fontsize=7)
        ax.axis("off")
    save(fig, name)
