"""
JC3007 Project Report - Analysis
================================
Reads results/raw_results.csv and produces everything the Results section
needs: descriptive statistics, a two-way repeated-measures ANOVA
(noise x method), Holm-corrected post-hoc tests, effect sizes, confidence
intervals, three figures, and LaTeX tables.

Usage:
  python analysis.py
  python analysis.py --k 5 --outdir results

Outputs (in results/):
  descriptives.csv / .tex
  anova.txt
  posthoc.csv / .tex
  summary.txt              <- human-readable answers to RQ1-RQ4
  fig1_faithfulness_vs_noise.png/.pdf
  fig2_deletion_curves.png/.pdf
  fig3_boxplots.png/.pdf
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def ci95(x: np.ndarray) -> tuple[float, float]:
    x = np.asarray(x, dtype=float)
    n = len(x)
    if n < 2:
        return (np.nan, np.nan)
    h = stats.t.ppf(0.975, n - 1) * x.std(ddof=1) / np.sqrt(n)
    return (x.mean() - h, x.mean() + h)


def holm(pvals: list[float]) -> list[float]:
    p = np.asarray(pvals, dtype=float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        val = (m - rank) * p[idx]
        running = max(running, val)
        adj[idx] = min(1.0, running)
    return adj.tolist()


def cohens_dz(diff: np.ndarray) -> float:
    diff = np.asarray(diff, dtype=float)
    sd = diff.std(ddof=1)
    return float(diff.mean() / sd) if sd > 0 else np.nan


def stars(p: float) -> str:
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return "n.s."


# ---------------------------------------------------------------------------
# Main analysis
# ---------------------------------------------------------------------------
def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, default=HERE / "results" / "raw_results.csv")
    ap.add_argument("--outdir", type=Path, default=HERE / "results")
    ap.add_argument("--k", type=int, default=5, help="primary deletion depth")
    args = ap.parse_args(argv)

    args.outdir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(args.input)
    kcol = f"delta_k{args.k}"
    if kcol not in df.columns:
        raise SystemExit(f"{kcol} not found in {args.input}")

    df = df.dropna(subset=[kcol])
    noise_levels = sorted(df["noise_ratio"].unique())
    methods = ["SHAP", "LIME"]

    # ---- per-replication cell means ---------------------------------------
    cell = (df.groupby(["rep", "noise_ratio", "method"], as_index=False)[kcol]
              .mean().rename(columns={kcol: "delta"}))

    # Keep only replications with a complete 2 x 4 design.
    complete = (cell.groupby("rep")["delta"].count() == len(noise_levels) * 2)
    keep_reps = complete[complete].index
    cell = cell[cell["rep"].isin(keep_reps)]
    n_reps = cell["rep"].nunique()

    # ---- descriptive table ------------------------------------------------
    rows = []
    for noise in noise_levels:
        for method in methods:
            v = cell[(cell.noise_ratio == noise) & (cell.method == method)]["delta"]
            lo, hi = ci95(v)
            rows.append({
                "noise_ratio": noise,
                "method": method,
                "n_reps": len(v),
                "mean": v.mean(),
                "sd": v.std(ddof=1),
                "se": v.std(ddof=1) / np.sqrt(len(v)),
                "ci_low": lo,
                "ci_high": hi,
            })
    desc = pd.DataFrame(rows)
    desc.to_csv(args.outdir / "descriptives.csv", index=False)
    desc.round(4).to_csv(args.outdir / "descriptives_rounded.csv", index=False)

    # ---- two-way repeated-measures ANOVA ----------------------------------
    anova_txt = "Two-way repeated-measures ANOVA (noise x method)\n"
    anova_txt += f"Subject = replication, n = {n_reps}, depvar = mean delta P(predicted class) at k={args.k}\n\n"
    anova_rows = []
    try:
        from statsmodels.stats.anova import AnovaRM
        aov = AnovaRM(cell, depvar="delta", subject="rep",
                      within=["noise_ratio", "method"]).fit()
        tbl = aov.anova_table
        anova_txt += tbl.to_string(float_format=lambda x: f"{x:.4g}") + "\n"
        for term, r in tbl.iterrows():
            f = r["F Value"]
            df1 = r["Num DF"]
            df2 = r["Den DF"]
            eta = (f * df1) / (f * df1 + df2)
            anova_rows.append({
                "term": term,
                "F": f,
                "df1": df1,
                "df2": df2,
                "p": r["Pr > F"],
                "partial_eta2": eta,
            })
    except Exception as exc:                       # pragma: no cover
        anova_txt += f"ANOVA failed: {exc}\n"
    (args.outdir / "anova.txt").write_text(anova_txt, encoding="utf-8")
    anova = pd.DataFrame(anova_rows)

    # ---- assumption checks ------------------------------------------------
    assume = []
    for noise in noise_levels:
        for method in methods:
            v = cell[(cell.noise_ratio == noise) & (cell.method == method)]["delta"]
            if len(v) >= 3:
                w, p = stats.shapiro(v)
                assume.append({"noise_ratio": noise, "method": method,
                               "shapiro_W": w, "shapiro_p": p})
    assume = pd.DataFrame(assume)

    # ---- post-hoc: SHAP vs LIME at each noise level (paired) --------------
    ph_rows = []
    raw_p = []
    for noise in noise_levels:
        s = cell[(cell.noise_ratio == noise) & (cell.method == "SHAP")].set_index("rep")["delta"]
        l = cell[(cell.noise_ratio == noise) & (cell.method == "LIME")].set_index("rep")["delta"]
        common = s.index.intersection(l.index)
        diff = (s.loc[common] - l.loc[common]).to_numpy()
        t, p = stats.ttest_rel(s.loc[common], l.loc[common])
        raw_p.append(p)
        ph_rows.append({"contrast": f"SHAP - LIME @ {noise:.0%}",
                        "noise_ratio": noise, "mean_diff": diff.mean(),
                        "cohens_dz": cohens_dz(diff), "t": t, "p_raw": p})
    adj = holm(raw_p)
    for r, a in zip(ph_rows, adj):
        r["p_holm"] = a

    # ---- post-hoc: each noise level vs baseline, within method ------------
    raw_p2 = []
    ph2 = []
    for method in methods:
        base = cell[(cell.noise_ratio == 0.0) & (cell.method == method)].set_index("rep")["delta"]
        for noise in noise_levels:
            if noise == 0.0:
                continue
            cur = cell[(cell.noise_ratio == noise) & (cell.method == method)].set_index("rep")["delta"]
            common = base.index.intersection(cur.index)
            diff = (cur.loc[common] - base.loc[common]).to_numpy()
            t, p = stats.ttest_rel(cur.loc[common], base.loc[common])
            raw_p2.append(p)
            ph2.append({"contrast": f"{method} {noise:.0%} vs 0%",
                        "method": method, "noise_ratio": noise,
                        "mean_diff": diff.mean(), "cohens_dz": cohens_dz(diff),
                        "t": t, "p_raw": p})
    adj2 = holm(raw_p2)
    for r, a in zip(ph2, adj2):
        r["p_holm"] = a

    posthoc = pd.DataFrame(ph_rows + ph2)
    posthoc.to_csv(args.outdir / "posthoc.csv", index=False)

    # Empirical threshold: first noise level significantly different from 0%.
    thresholds = {}
    for method in methods:
        sub = posthoc[(posthoc.method == method) & (posthoc.p_holm < 0.05)] \
            if "method" in posthoc else pd.DataFrame()
        if len(sub):
            thresholds[method] = float(sub["noise_ratio"].min())

    # ---- AUC summary ------------------------------------------------------
    auc = (df.groupby(["noise_ratio", "method"])["auc"].mean()
             .unstack().round(4))

    # ---- human-readable summary ------------------------------------------
    lines = []
    lines.append(f"n_reps = {n_reps}, k = {args.k}, "
                 f"noise levels = {[f'{x:.0%}' for x in noise_levels]}")
    lines.append("")
    lines.append("Cell means (delta P(predicted class), mean +/- SD):")
    for noise in noise_levels:
        bits = []
        for method in methods:
            v = cell[(cell.noise_ratio == noise) & (cell.method == method)]["delta"]
            bits.append(f"{method} {v.mean():.4f} +/- {v.std(ddof=1):.4f}")
        lines.append(f"  {noise:>4.0%}: " + " | ".join(bits))
    lines.append("")
    lines.append("ANOVA:")
    for r in anova_rows:
        lines.append(f"  {r['term']:<18} F({r['df1']:.0f},{r['df2']:.0f}) = "
                     f"{r['F']:.2f}, p = {r['p']:.3g}, partial eta2 = "
                     f"{r['partial_eta2']:.3f} {stars(r['p'])}")
    lines.append("")
    lines.append("Post-hoc (Holm):")
    for r in ph_rows:
        lines.append(f"  {r['contrast']:<22} diff = {r['mean_diff']:+.4f}, "
                     f"dz = {r['cohens_dz']:+.2f}, p_holm = {r['p_holm']:.3g} "
                     f"{stars(r['p_holm'])}")
    for r in ph2:
        lines.append(f"  {r['contrast']:<22} diff = {r['mean_diff']:+.4f}, "
                     f"dz = {r['cohens_dz']:+.2f}, p_holm = {r['p_holm']:.3g} "
                     f"{stars(r['p_holm'])}")
    lines.append("")
    for m in methods:
        if m in thresholds:
            lines.append(f"Empirical threshold ({m}): first significant change "
                         f"from baseline at {thresholds[m]:.0%} noise")
        else:
            lines.append(f"Empirical threshold ({m}): no significant change "
                         f"from baseline detected")
    lines.append("")
    lines.append("Mean AUC by condition:")
    lines.append(auc.to_string())
    (args.outdir / "summary.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))

    # ---- LaTeX tables -----------------------------------------------------
    desc_tex = desc.copy()
    desc_tex["noise"] = desc_tex["noise_ratio"].map(lambda x: f"{x:.0%}")
    desc_tex["mean (SD)"] = desc_tex.apply(
        lambda r: f"{r['mean']:.4f} ({r['sd']:.4f})", axis=1)
    desc_tex["95% CI"] = desc_tex.apply(
        lambda r: f"[{r['ci_low']:.4f}, {r['ci_high']:.4f}]", axis=1)
    desc_tex = desc_tex[["noise", "method", "n_reps", "mean (SD)", "95% CI"]]
    desc_tex.columns = ["Noise", "Method", "$n$", "Mean $\\Delta P$ (SD)", "95\\% CI"]
    (args.outdir / "table_descriptives.tex").write_text(
        desc_tex.to_latex(index=False, escape=False,
                          column_format="l l r c c"), encoding="utf-8")

    if len(anova):
        a = anova.copy()
        a["term"] = a["term"].replace({
            "noise_ratio": "Noise",
            "method": "Method",
            "noise_ratio:method": "Noise $\\times$ Method",
        })
        a["F"] = a["F"].map(lambda x: f"{x:.2f}")
        a["df1"] = a["df1"].map(lambda x: f"{x:.0f}")
        a["df2"] = a["df2"].map(lambda x: f"{x:.0f}")
        a["p"] = a["p"].map(lambda x: f"{x:.3g}")
        a["eta"] = a["partial_eta2"].map(lambda x: f"{x:.3f}")
        a = a[["term", "F", "df1", "df2", "p", "eta"]]
        a.columns = ["Effect", "$F$", "$df_1$", "$df_2$", "$p$", "$\\eta_p^2$"]
        (args.outdir / "table_anova.tex").write_text(
            a.to_latex(index=False, escape=False,
                       column_format="l r r r r r"), encoding="utf-8")

    p = posthoc.copy()
    p["diff"] = p["mean_diff"].map(lambda x: f"{x:+.4f}")
    p["dz"] = p["cohens_dz"].map(lambda x: f"{x:+.2f}")
    p["p"] = p["p_holm"].map(lambda x: f"{x:.3g}")
    p = p[["contrast", "diff", "dz", "p"]]
    p.columns = ["Contrast", "$\\Delta$", "$d_z$", "$p_{Holm}$"]
    (args.outdir / "table_posthoc.tex").write_text(
        p.to_latex(index=False, escape=False,
                   column_format="l r r r"), encoding="utf-8")

    # AUC by condition, for the "model performance" paragraph.
    auc_tex = auc.copy()
    auc_tex.index = [f"{x:.0%}" for x in auc_tex.index]
    auc_tex.index.name = "Noise"
    auc_tex = auc_tex.reset_index()[["Noise", "SHAP", "LIME"]]
    (args.outdir / "table_auc.tex").write_text(
        auc_tex.to_latex(index=False, escape=False,
                         float_format="%.4f",
                         column_format="l r r"), encoding="utf-8")


    # ---- figures ----------------------------------------------------------
    make_figures(df, cell, desc, noise_levels, methods, args.k, args.outdir)
    print(f"\n[analysis] wrote tables and figures to {args.outdir}")
    return 0


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def _style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "legend.frameon": False,
    })
    return plt


COLORS = {"SHAP": "#1f4e79", "LIME": "#c55a11"}


def make_figures(df, cell, desc, noise_levels, methods, k, outdir):
    plt = _style()
    x = np.array(noise_levels) * 100

    # Figure 1: mean faithfulness vs noise, 95% CI
    fig, ax = plt.subplots(figsize=(5.6, 3.2))
    for method in methods:
        sub = desc[desc.method == method].sort_values("noise_ratio")
        ax.errorbar(sub.noise_ratio * 100, sub["mean"],
                    yerr=[sub["mean"] - sub["ci_low"], sub["ci_high"] - sub["mean"]],
                    marker="o", ms=4, lw=1.5, capsize=2.5,
                    color=COLORS[method], label=method)
    ax.set_xlabel("Injected noise (% of original features)")
    ax.set_ylabel(r"Faithfulness: mean $\Delta P(\hat{y})$")
    ax.set_xticks(x)
    ax.legend()
    fig.savefig(outdir / "fig1_faithfulness_vs_noise.png")
    fig.savefig(outdir / "fig1_faithfulness_vs_noise.pdf")
    plt.close(fig)

    # Figure 2: deletion curves, one panel per noise level
    kcols = [c for c in df.columns if c.startswith("delta_k")]
    ks = sorted(int(c.replace("delta_k", "")) for c in kcols)
    fig, axes = plt.subplots(2, 2, figsize=(6.6, 4.6), sharex=True, sharey=True)
    for ax, noise in zip(axes.ravel(), noise_levels):
        for method in methods:
            sub = df[(df.noise_ratio == noise) & (df.method == method)]
            means = [sub[f"delta_k{kk}"].mean() for kk in ks]
            sems = [sub[f"delta_k{kk}"].std(ddof=1) / np.sqrt(len(sub))
                    for kk in ks]
            ax.errorbar(ks, means, yerr=1.96 * np.array(sems), marker="o",
                        ms=3, lw=1.3, capsize=2, color=COLORS[method],
                        label=method)
        ax.set_title(f"{noise:.0%} noise", fontsize=8)
        ax.set_xticks(ks)
    for ax in axes[-1]:
        ax.set_xlabel("Number of masked top-ranked features $k$")
    for ax in axes[:, 0]:
        ax.set_ylabel(r"$\Delta P(\hat{y})$")
    axes[0, 0].legend()
    fig.savefig(outdir / "fig2_deletion_curves.png")
    fig.savefig(outdir / "fig2_deletion_curves.pdf")
    plt.close(fig)

    # Figure 3: per-replication distributions
    fig, ax = plt.subplots(figsize=(5.8, 3.2))
    positions, data, colors = [], [], []
    for i, noise in enumerate(noise_levels):
        for j, method in enumerate(methods):
            v = cell[(cell.noise_ratio == noise) & (cell.method == method)]["delta"]
            positions.append(i * 3 + j)
            data.append(v.to_numpy())
            colors.append(COLORS[method])
    bp = ax.boxplot(data, positions=positions, widths=0.7, patch_artist=True,
                    showfliers=False, medianprops=dict(color="black"))
    for patch, c in zip(bp["boxes"], colors):
        patch.set_facecolor(c)
        patch.set_alpha(0.55)
    ax.set_xticks([i * 3 + 0.5 for i in range(len(noise_levels))])
    ax.set_xticklabels([f"{n:.0%}" for n in noise_levels])
    ax.set_xlabel("Injected noise")
    ax.set_ylabel(r"Per-replication mean $\Delta P(\hat{y})$")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(facecolor=COLORS[m], alpha=0.55, label=m)
                       for m in methods])
    fig.savefig(outdir / "fig3_boxplots.png")
    fig.savefig(outdir / "fig3_boxplots.pdf")
    plt.close(fig)


if __name__ == "__main__":
    raise SystemExit(main())
