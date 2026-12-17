# JC3007 Project Report — experiment workspace

Effect of label-irrelevant feature noise on the faithfulness of SHAP and LIME.
Everything here implements the design in the submitted research proposal, with
the amendments listed at the bottom (all of which must be justified in the
report's Methodology section).

## Files

| File | Purpose |
|---|---|
| `experiment.py` | Full pipeline: load Adult → split → standardise → inject noise → fit RF → TreeSHAP / LIME → faithfulness → `results/raw_results.csv` |
| `analysis.py` | Descriptive stats, two-way repeated-measures ANOVA, Holm post-hoc, effect sizes, CIs, 3 figures, LaTeX tables → `results/` |
| `experiment_fixed.py` | Experiment B (the submitted proposal's design): one clean model per replication, noise appended only at explanation time, masking **and** permutation metrics |
| `compare_designs.py` | A vs B comparison: interaction ANOVA per design/metric/k, `table_sensitivity.tex`, `fig4_design_comparison.pdf` |
| `manipulation_check.py` | Share of tree splits on the injected noise features |
| `main.tex` | Report skeleton (official template, sections + word budget + figure/table hooks) |
| `REPORT_OUTLINE.md` | **Narrative order and exact numbers to quote** — the submitted proposal's protocol first, amended protocol second |
| `references.bib` | Proposal references + SHAP/LIME/RF/Adult originals |
| `results/` | All generated outputs (checkpointed after every replication) |

## Run

```powershell
cd D:\SCNU\3.0\科\report

# smoke test (~20 s)
python experiment.py --reps 1 --n-eval 5 --lime-samples 100 --lime-repeats 1 --out results/smoke.csv

# full run (~75 min, checkpointed every replication)
python experiment.py --reps 30 --n-eval 60 --lime-samples 1000 --lime-repeats 3 --out results/raw_results.csv

# analysis + figures + tables
python analysis.py
```

`analysis.py` prints the answers to RQ1–RQ4 and writes `results/summary.txt`;
read that file first when drafting the Results section.

## Locked design decisions

| Decision | Choice | Why |
|---|---|---|
| Dataset | UCI Adult, `adult.data` + `adult.test` combined, complete cases only | 45,222 rows, 12 features, standard tabular benchmark |
| Dropped columns | `fnlwgt` (sampling weight), `education` (duplicate of `education_num`) | neither is a substantive predictor |
| Encoding | ordinal, then standardised (mean 0, sd 1) | keeps the feature space at 12 dimensions; one-hot would make "50% noise" meaningless and LIME slow |
| Noise | $k$ iid $N(0,1)$ columns appended, $k=\mathrm{round}(r\times 12)$ → 0, 1, 4, 6 for 0/10/30/50% | standardising first makes a noise column comparable in scale to a real feature |
| Model | RandomForest, 300 trees | TreeSHAP is exact for tree ensembles, so SHAP-side approximation variance is removed |
| LIME | 1,000 samples, all features, **3 independent draws averaged** | otherwise LIME's own sampling noise is confounded with the noise manipulation |
| Faithfulness | drop in $P(\hat{y})$ after masking the top-$k$ features supporting the **predicted class** | standard "comprehensiveness"; a $P(y=1)$-only version gives negative drops for samples predicted 0 |
| Evaluation size | 60 instances per condition (30 reps x 60 = 1,800 per cell) | SHAP costs ~0.45 s/instance for a 300-tree forest; 60 keeps the full run under 1.5 h without hurting precision |
| Masking | replace with training mean (= 0 after standardisation) | no retraining; the trained forest stays fixed |
| $k$ | 5 primary; 1, 2, 3, 5, 8, 10 for deletion curves | conclusions must not depend on one arbitrary depth |
| Replication | 30; own split + own noise draw; both explainers share inputs | paired design, much higher power |
| Stats | two-way RM-ANOVA + partial $\eta^2$ + Holm paired $t$ + Cohen's $d_z$ + 95% CI | matches the proposal, fixes its independence assumption |

## Amendments to the proposal (state these in the report)

1. **Standardisation before noise injection.** The proposal appended $N(0,1)$
   columns to raw features; on Adult, `capital_gain` ranges to 99,999, so a
   unit-variance column would be effectively invisible to the forest. All
   features are therefore standardised first.
2. **Paired, repeated-measures analysis.** The proposal specified a two-way
   ANOVA, which assumes independent cells. Both methods see identical data in
   each replication, so a repeated-measures model (replication as subject) is
   the correct test and is more powerful.
3. **LIME repeats.** Each LIME explanation is averaged over three independent
   draws, so a method difference cannot be explained by LIME's own randomness.
4. **Feature count fixed at 12.** `fnlwgt` and `education` are dropped, so the
   noise percentages map to a known number of columns.

## Results (complete)

Full run finished 2026-12-07 19:49: 30 replications, 14,400 rows.
**Read `results/RESULTS_SUMMARY.md` first** — it has every number, the
hypothesis verdicts, and a paragraph-by-paragraph plan for Results/Discussion.

Headline: H1 rejected in the *opposite* direction (LIME 0.750 > SHAP 0.693 at
0% noise), H2 supported but small (about -0.03 at 50% noise), H3 null in the
primary configuration but **not robust** (interaction eta_p^2 ranges from
0.006 to 0.667 across design, metric and k), H4 only a detection point at 10%.

Experiment B (`fixed_raw.csv`) is the submitted proposal's design. There SHAP
is constant by construction, and the permutation metric cannot tell the two
methods apart (difference < 0.002) -- see `results/table_sensitivity.tex` and
`results/fig4_design_comparison.pdf`.

Generated artefacts:

* `results/fig1_faithfulness_vs_noise.pdf` — means with 95% CI
* `results/fig2_deletion_curves.pdf` — 2x2 deletion curves
* `results/fig3_boxplots.pdf` — per-replication distributions
* `results/table_descriptives.tex`, `table_anova.tex`, `table_auc.tex`,
  `table_posthoc.tex`
* `results/summary.txt` — plain-text ANOVA + post-hoc output
* `results/manipulation_check.csv` — share of splits on noise features

## Still to do

- [ ] Write the report body in `main.tex` (all `TODO.` markers). The section
      order and guide lengths already match the official template.
- [ ] Compile on Overleaf (no local LaTeX engine on this machine).
- [ ] Word count 2,000–2,500; filename
      `JC3007_Project-Report_Yang_Binhao_50098933.pdf`; submit by
      2026-12-11 23:59 Beijing time.
