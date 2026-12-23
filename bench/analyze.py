"""Analyse d'une campagne : tableaux avec intervalles de confiance à 95 % et graphiques (A1, A2).

    python -m bench.analyze results/<dossier>

Produit dans <dossier>/analyse/ : resume.csv, degradation.csv, par_type.csv, rapport.md, *.png
- taux de réussite : intervalle de Wilson ;
- jetons, latence, messages : moyenne ± t de Student ;
- baisse due à une panne : différence de proportions, IC de Newcombe (méthode 10).
Unité statistique : l'exécution (tâche × répétition). Limite à signaler dans le rapport :
les répétitions d'une même tâche ne sont pas indépendantes (voir --par-tache).
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

Z = 1.959964
TOPO_ORDER = ["sequentiel", "superviseur", "pair_a_pair"]
# Palette catégorielle validée (lisibilité daltoniens) — une couleur fixe par topologie
COLORS = {"sequentiel": "#257de0", "superviseur": "#f47230", "pair_a_pair": "#00b894"}


def wilson(k: int, n: int) -> tuple[float, float]:
    if n == 0:
        return (math.nan, math.nan)
    p = k / n
    den = 1 + Z**2 / n
    centre = (p + Z**2 / (2 * n)) / den
    half = Z * math.sqrt(p * (1 - p) / n + Z**2 / (4 * n**2)) / den
    return (max(0.0, centre - half), min(1.0, centre + half))


def mean_ci(x: pd.Series) -> tuple[float, float, float]:
    x = x.dropna().astype(float)
    n = len(x)
    if n == 0:
        return (math.nan,) * 3
    m = x.mean()
    if n < 2 or x.std(ddof=1) == 0:
        return (m, m, m)
    h = stats.t.ppf(0.975, n - 1) * x.std(ddof=1) / math.sqrt(n)
    return (m, m - h, m + h)


def newcombe_diff(k1, n1, k2, n2) -> tuple[float, float, float]:
    """p1 - p2 avec IC de Newcombe (scores de Wilson)."""
    p1, p2 = k1 / n1, k2 / n2
    l1, u1 = wilson(k1, n1)
    l2, u2 = wilson(k2, n2)
    d = p1 - p2
    return (d, d - math.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2),
            d + math.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2))


def load_runs(run_dir: Path) -> pd.DataFrame:
    df = pd.read_json(run_dir / "runs.jsonl", lines=True)
    return df.drop(columns=["messages"], errors="ignore")


def summarize(df: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    rows = []
    for keys, g in df.groupby(by, sort=False):
        keys = keys if isinstance(keys, tuple) else (keys,)
        k, n = int(g["success"].sum()), len(g)
        lo, hi = wilson(k, n)
        row = dict(zip(by, keys)) | {"n": n, "reussite": k / n, "reussite_ic_bas": lo, "reussite_ic_haut": hi}
        for col, name in [("tokens_total", "jetons"), ("latency_s", "latence_s"), ("n_messages", "messages")]:
            m, a, b = mean_ci(g[col])
            row |= {name: m, f"{name}_ic_bas": a, f"{name}_ic_haut": b}
        rows.append(row)
    return pd.DataFrame(rows)


def degradation(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for topo, g in df.groupby("topology", sort=False):
        base = g[g["fault_type"] == "aucune"]
        if base.empty:
            continue
        k0, n0 = int(base["success"].sum()), len(base)
        for fault, gf in g[g["fault_type"] != "aucune"].groupby("fault", sort=False):
            k1, n1 = int(gf["success"].sum()), len(gf)
            d, lo, hi = newcombe_diff(k0, n0, k1, n1)
            rows.append({"topology": topo, "fault": fault, "reussite_sans_panne": k0 / n0,
                         "reussite_avec_panne": k1 / n1, "baisse": d, "baisse_ic_bas": lo,
                         "baisse_ic_haut": hi, "baisse_pts": 100 * d, "baisse_pts_bas": 100 * lo,
                         "baisse_pts_haut": 100 * hi, "n_base": n0, "n_panne": n1})
    return pd.DataFrame(rows)


def _order(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:  # ex. degradation() sans configuration de panne
        return df
    df = df.copy()
    df["_o"] = df["topology"].map({t: i for i, t in enumerate(TOPO_ORDER)}).fillna(99)
    return df.sort_values(["_o"] + [c for c in ("fault",) if c in df]).drop(columns="_o")


def md_table(df: pd.DataFrame, cols: dict[str, str], fmt: dict[str, str]) -> str:
    head = "| " + " | ".join(cols.values()) + " |"
    sep = "|" + "|".join("---" for _ in cols) + "|"
    lines = [head, sep]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            cells.append(fmt[c].format(**r) if c in fmt else str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def plot_grouped(summary: pd.DataFrame, metric: str, ylabel: str, path: Path, pct=False) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    faults = list(dict.fromkeys(summary["fault"]))
    topos = [t for t in TOPO_ORDER if t in set(summary["topology"])]
    x = np.arange(len(faults))
    w = 0.8 / max(1, len(topos))
    fig, ax = plt.subplots(figsize=(1.9 * len(faults) + 2, 4.2), dpi=150)
    for i, t in enumerate(topos):
        s = summary[summary["topology"] == t].set_index("fault").reindex(faults)
        y = s[metric].to_numpy(dtype=float)
        lo = y - s[f"{metric}_ic_bas"].to_numpy(dtype=float)
        hi = s[f"{metric}_ic_haut"].to_numpy(dtype=float) - y
        k = 100 if pct else 1
        bars = ax.bar(x + (i - (len(topos) - 1) / 2) * w, y * k, w * 0.92, label=t,
                      color=COLORS.get(t, "#888888"), edgecolor="white", linewidth=1.5)
        ax.errorbar(x + (i - (len(topos) - 1) / 2) * w, y * k, yerr=[lo * k, hi * k],
                    fmt="none", ecolor="#444444", elinewidth=1, capsize=3)
        for b, v, top in zip(bars, y, y + np.nan_to_num(hi)):
            if not np.isnan(v):  # étiquette au-dessus de la barre d'erreur : pas de chevauchement
                ax.annotate(f"{v * k:.0f}{'%' if pct else ''}", (b.get_x() + b.get_width() / 2, top * k),
                            xytext=(0, 3), textcoords="offset points", ha="center",
                            fontsize=7, color="#333333")
    ax.set_xticks(x, faults, fontsize=8)
    ax.set_ylabel(ylabel)
    if pct:
        ax.set_ylim(0, 112)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.yaxis.grid(True, color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=8, ncols=len(topos), loc="upper center", bbox_to_anchor=(0.5, 1.12))
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def analyze(run_dir: str | Path, per_task: bool = False) -> Path:
    run_dir = Path(run_dir)
    out = run_dir / "analyse"
    out.mkdir(exist_ok=True)
    df = load_runs(run_dir)
    if per_task:  # agrège d'abord les répétitions : unité = tâche (plus prudent)
        df = (df.groupby(["topology", "fault", "fault_type", "task_id", "task_type"], as_index=False)
                .agg(success=("success", "mean"), tokens_total=("tokens_total", "mean"),
                     latency_s=("latency_s", "mean"), n_messages=("n_messages", "mean")))
        df["success"] = df["success"] >= 0.5

    summ = _order(summarize(df, ["topology", "fault"]))
    deg = _order(degradation(df))
    by_type = _order(summarize(df[df["fault_type"] == "aucune"], ["topology", "task_type"]))
    summ.to_csv(out / "resume.csv", index=False)
    deg.to_csv(out / "degradation.csv", index=False)
    by_type.to_csv(out / "par_type.csv", index=False)

    plot_grouped(summ, "reussite", "Taux de réussite (%)", out / "reussite.png", pct=True)
    plot_grouped(summ, "jetons", "Jetons par exécution", out / "jetons.png")
    plot_grouped(summ, "latence_s", "Latence par exécution (s)", out / "latence.png")
    plot_grouped(summ, "messages", "Messages par exécution", out / "messages.png")

    pct = "{reussite:.0%} [{reussite_ic_bas:.0%} ; {reussite_ic_haut:.0%}]"
    report = [
        f"# Résultats — {run_dir.name}", "",
        f"{len(df)} exécutions. IC à 95 % entre crochets.", "",
        "## A1 — Performance par topologie et par panne", "",
        md_table(summ, {"topology": "Topologie", "fault": "Panne", "n": "n", "reussite": "Réussite",
                        "jetons": "Jetons", "latence_s": "Latence (s)", "messages": "Messages"},
                 {"reussite": pct,
                  "jetons": "{jetons:.0f} [{jetons_ic_bas:.0f} ; {jetons_ic_haut:.0f}]",
                  "latence_s": "{latence_s:.2f} [{latence_s_ic_bas:.2f} ; {latence_s_ic_haut:.2f}]",
                  "messages": "{messages:.1f} [{messages_ic_bas:.1f} ; {messages_ic_haut:.1f}]"}),
        "", "## A2 — Baisse de réussite due à chaque panne", "",
        md_table(deg, {"topology": "Topologie", "fault": "Panne", "reussite_sans_panne": "Sans panne",
                       "reussite_avec_panne": "Avec panne", "baisse_pts": "Baisse (points de %)"},
                 {"reussite_sans_panne": "{reussite_sans_panne:.0%}",
                  "reussite_avec_panne": "{reussite_avec_panne:.0%}",
                  "baisse_pts": "{baisse_pts:+.0f} [{baisse_pts_bas:+.0f} ; {baisse_pts_haut:+.0f}]"})
        if not deg.empty else "_Pas de configuration sans panne : baisse non calculable._",
        "", "## Pour A4 — Réussite par type de tâche (sans panne)", "",
        md_table(by_type, {"topology": "Topologie", "task_type": "Type", "n": "n", "reussite": "Réussite",
                           "jetons": "Jetons"},
                 {"reussite": pct, "jetons": "{jetons:.0f}"}) if not by_type.empty else "_—_",
        "", "Graphiques : reussite.png, jetons.png, latence.png, messages.png", "",
    ]
    (out / "rapport.md").write_text("\n".join(report), encoding="utf-8")
    print(f"[analyse] -> {out}")
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("run_dir")
    p.add_argument("--par-tache", action="store_true", help="unité statistique = tâche")
    a = p.parse_args()
    analyze(a.run_dir, per_task=a.par_tache)


if __name__ == "__main__":
    main()
