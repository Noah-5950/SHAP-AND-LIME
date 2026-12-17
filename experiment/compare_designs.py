"""
Compare Experiment A (retrained model) with Experiment B (fixed clean model).

Experiment A: results/raw_results.csv  (wide: delta_k5, delta_k10, masking)
Experiment B: results/fixed_raw.csv    (long: k, delta_mask, delta_perm)

Outputs:
  results/design_comparison.csv      cell means, long format
  results/design_anova.csv           ANOVA interaction terms per design/metric/k
  results/table_design.tex           compact LaTeX table for the report
  results/fig4_design_comparison.pdf two-panel figure (k=5, k=10)

Usage:
  python compare_designs.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RES = HERE / "results"


def long_from_a(path: Path) -> pd.DataFrame:
    d = pd.read_csv(path)
    frames = []
    for k in (5, 10):
        col = f"delta_k{k}"
        if col not in d:
            continue
        x = d[["rep", "noise_ratio", "method", col]].copy()
        x = x.rename(columns={col: "value"})
        x["k"] = k
        x["metric"] = "mask"
        frames.append(x)
    return pd.concat(frames, ignore_index=True)


def long_from_b(path: Path) -> pd.DataFrame:
    d = pd.read_csv(path)
    frames = []
    for metric, col in (("mask", "delta_mask"), ("perm", "delta_perm"),
                        ("perm_i", "delta_perm_instance")):
        if col not in d:
            continue
        x = d[["rep", "noise_ratio", "method", "k", col]].copy()
        x = x.rename(columns={col: "value"})
        x["metric"] = metric
        frames.append(x)
    return pd.concat(frames, ignore_index=True)


def anova_interaction(cell: pd.DataFrame) -> dict:
    from statsmodels.stats.anova import AnovaRM

    d = cell.dropna(subset=["value"]).copy()
    n_noise = d["noise_ratio"].nunique()
    n_method = d["method"].nunique()
    counts = d.groupby("rep").size()
    keep = counts[counts == n_noise * n_method].index
    d = d[d["rep"].isin(keep)]
    if d["rep"].nunique() < 3:
        return {}
    res = AnovaRM(d, depvar="value", subject="rep",
                  within=["noise_ratio", "method"]).fit().anova_table
    out = {}
    for term, r in res.iterrows():
        f, df1, df2 = r["F Value"], r["Num DF"], r["Den DF"]
        out[term] = {
            "F": f, "df1": df1, "df2": df2, "p": r["Pr > F"],
            "eta2": (f * df1) / (f * df1 + df2),
        }
    return out


def main() -> int:
    a = long_from_a(RES / "raw_results.csv")
    a["design"] = "A: retrained"
    b = long_from_b(RES / "fixed_raw.csv")
    b["design"] = "B: fixed model"
    both = pd.concat([a, b], ignore_index=True)

    cell = (both.groupby(["design", "metric", "k", "noise_ratio", "method",
                          "rep"], as_index=False)["value"].mean())

    means = (cell.groupby(["design", "metric", "k", "noise_ratio", "method"])
                 .agg(mean=("value", "mean"), sd=("value", "std"),
                      n=("rep", "nunique")).reset_index())
    means.to_csv(RES / "design_comparison.csv", index=False)

    an_rows = []
    for (design, metric, k), sub in cell.groupby(["design", "metric", "k"]):
        stats = anova_interaction(sub)
        if not stats:
            continue
        for term, s in stats.items():
            an_rows.append({"design": design, "metric": metric, "k": k,
                            "term": term, "F": s["F"], "df1": s["df1"],
                            "df2": s["df2"], "p": s["p"], "eta2": s["eta2"]})
    an = pd.DataFrame(an_rows)
    an.to_csv(RES / "design_anova.csv", index=False)

    print("=== Interaction terms (method x noise) ===")
    inter = an[an.term.str.contains(":")] if len(an) else an
    for _, r in inter.iterrows():
        print(f"{r.design:16s} {r.metric:4s} k={r.k:<3d} "
              f"F({r.df1:.0f},{r.df2:.0f})={r.F:6.2f} p={r.p:.3g} "
              f"eta2={r.eta2:.3f}")

    print("\n=== Cell means (masking) ===")
    m = means[(means.metric == "mask")]
    for (design, k), sub in m.groupby(["design", "k"]):
        print(f"\n{design}, k={k}")
        print(sub.pivot_table(index="noise_ratio", columns="method",
                              values="mean").round(4))

    write_table(means, RES / "table_design.tex")
    write_sensitivity_table(an, RES / "table_sensitivity.tex")
    make_figure(cell, RES / "fig4_design_comparison")
    print(f"\n[compare] wrote {RES/'design_comparison.csv'}, "
          f"{RES/'design_anova.csv'}, fig4")
    return 0


def write_table(means: pd.DataFrame, path: Path):
    m = means[(means.metric == "mask") & (means.k == 5)].copy()
    m["noise"] = m["noise_ratio"].map(lambda x: f"{x:.0%}")
    m["cell"] = m.apply(lambda r: f"{r['mean']:.3f} ({r['sd']:.3f})", axis=1)
    tab = m.pivot_table(index=["design", "noise"], columns="method",
                        values="cell", aggfunc="first").reset_index()
    tab.columns.name = None
    tab = tab[["design", "noise", "SHAP", "LIME"]]
    tab.columns = ["Design", "Noise", "SHAP", "LIME"]
    path.write_text(
        tab.to_latex(index=False, escape=False,
                     column_format="l l c c"), encoding="utf-8")


def write_sensitivity_table(an: pd.DataFrame, path: Path):
    """Compact table of the method x noise interaction across configurations."""
    if not len(an):
        return
    inter = an[an["term"].str.contains(":")].copy()
    inter = inter[inter["F"] > 0]                 # drop degenerate fits
    if not len(inter):
        return
    inter["Design"] = inter["design"].map(
        {"A: retrained": "A (retrained)", "B: fixed model": "B (fixed)"})
    inter["Metric"] = inter["metric"].map(
        {"mask": "Masking", "perm": "Permutation (union)",
         "perm_i": "Permutation (per instance)"})
    inter["F"] = inter["F"].map(lambda x: f"{x:.2f}")
    inter["p"] = inter["p"].map(lambda x: f"{x:.3g}")
    inter["eta"] = inter["eta2"].map(lambda x: f"{x:.3f}")
    inter = inter[["Design", "Metric", "k", "F", "p", "eta"]]
    inter.columns = ["Design", "Metric", "$k$", "$F$", "$p$",
                     "$\\eta_p^2$"]
    path.write_text(
        inter.to_latex(index=False, escape=False,
                       column_format="l l r r r r"), encoding="utf-8")


def make_figure(cell: pd.DataFrame, stem: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.alpha": 0.25, "figure.dpi": 150,
        "savefig.dpi": 300, "savefig.bbox": "tight", "legend.frameon": False,
    })

    colors = {"SHAP": "#1f4e79", "LIME": "#c55a11"}
    styles = {"A: retrained": "-", "B: fixed model": "--"}
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=True)
    for ax, k in zip(axes, (5, 10)):
        sub = cell[(cell.metric == "mask") & (cell.k == k)]
        for (design, method), s in sub.groupby(["design", "method"]):
            g = s.groupby("noise_ratio")["value"]
            mean, se = g.mean(), g.std(ddof=1) / np.sqrt(g.count())
            ax.errorbar(mean.index * 100, mean, yerr=1.96 * se,
                        marker="o", ms=3, lw=1.4, capsize=2,
                        color=colors[method], linestyle=styles[design],
                        label=f"{method} ({'A' if design.startswith('A') else 'B'})")
        ax.set_title(f"$k={k}$", fontsize=9)
        ax.set_xlabel("Injected noise (%)")
    axes[0].set_ylabel(r"Mean $\Delta P(\hat{y})$")
    axes[0].legend(fontsize=7, ncol=2)
    fig.savefig(f"{stem}.png")
    fig.savefig(f"{stem}.pdf")
    plt.close(fig)


if __name__ == "__main__":
    raise SystemExit(main())
