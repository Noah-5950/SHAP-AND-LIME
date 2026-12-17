> **Note (2026-12-09).** The primary Protocol 1 metric is now the
> per-instance permutation (`delta_perm_instance`). The union-permutation
> numbers below are kept only as an implementation caution. For the final
> narrative and numbers see `REPORT_OUTLINE.md`.

# Results summary — everything the Results/Discussion sections need

All numbers below are from `results/raw_results.csv` (30 replications,
60 evaluation instances per condition, 14,400 rows) and
`results/manipulation_check.csv` (10 replications).
Regenerate with `python analysis.py`.

## Design in one block

| | |
|---|---|
| Data | UCI Adult, 45,222 complete cases, 12 features, 24.8% positive |
| Model | Random forest, 300 trees, AUC 0.897 (0% noise) to 0.914 (50%) |
| Noise | $k$ iid $N(0,1)$ columns, $k=0,1,4,6$ for 0/10/30/50% |
| DV | $\Delta P(\hat{y})$: drop in predicted-class probability after masking the top-5 supporting features |
| Reps | 30, each with its own split, noise draw and 60 evaluation instances; both methods share all inputs |

## Descriptive statistics ($k=5$)

| Noise | SHAP mean (SD) | SHAP 95% CI | LIME mean (SD) | LIME 95% CI |
|---|---|---|---|---|
| 0% | 0.6929 (0.0337) | [0.6803, 0.7055] | 0.7497 (0.0442) | [0.7332, 0.7663] |
| 10% | 0.6814 (0.0349) | [0.6683, 0.6944] | 0.7371 (0.0384) | [0.7228, 0.7515] |
| 30% | 0.6690 (0.0308) | [0.6575, 0.6805] | 0.7237 (0.0377) | [0.7097, 0.7378] |
| 50% | 0.6636 (0.0277) | [0.6533, 0.6740] | 0.7164 (0.0397) | [0.7015, 0.7312] |

## ANOVA (2 methods x 4 noise levels, repeated measures on replication)

| Effect | F | df | p | partial eta squared |
|---|---|---|---|---|
| Noise | 48.29 | 3, 87 | 1.8e-18 | 0.625 |
| Method | 69.56 | 1, 29 | 3.4e-09 | 0.706 |
| Noise x Method | 0.19 | 3, 87 | 0.906 | 0.006 |

## Post-hoc (Holm-corrected paired t-tests)

| Contrast | Delta | d_z | p |
|---|---|---|---|
| SHAP - LIME @ 0% | -0.0569 | -1.26 | 2.0e-07 |
| SHAP - LIME @ 10% | -0.0557 | -1.41 | 5.2e-08 |
| SHAP - LIME @ 30% | -0.0547 | -1.47 | 2.9e-08 |
| SHAP - LIME @ 50% | -0.0527 | -1.28 | 2.0e-07 |
| SHAP 10% vs 0% | -0.0115 | -0.47 | 0.0152 |
| SHAP 30% vs 0% | -0.0239 | -0.89 | 1.2e-04 |
| SHAP 50% vs 0% | -0.0292 | -1.01 | 2.3e-05 |
| LIME 10% vs 0% | -0.0126 | -0.57 | 0.0083 |
| LIME 30% vs 0% | -0.0260 | -1.10 | 8.0e-06 |
| LIME 50% vs 0% | -0.0334 | -1.49 | 3.3e-08 |

## Hypothesis verdicts

| | Verdict | Evidence |
|---|---|---|
| **H1** SHAP more faithful than LIME without noise | **Rejected, opposite direction** | LIME 0.750 vs SHAP 0.693 at 0%, d_z = -1.26, p = 2.0e-07 |
| **H2** noise reduces faithfulness of both | **Supported** | 0% -> 50%: SHAP -0.029 (d_z 1.01), LIME -0.033 (d_z 1.49), both p < 1e-4 |
| **H3** larger drop for LIME (interaction) | **Rejected in the primary configuration, but not robust** | A/$k{=}5$: F = 0.19, p = 0.91, eta_p^2 = 0.006. At A/$k{=}10$ eta_p^2 = 0.655; B/$k{=}5$ 0.207; B/$k{=}10$ 0.667. See "Design and metric sensitivity". |
| **H4** a critical noise level | **Weakly supported / cannot be localised** | first significant change from baseline at 10% for both, but the 10% effect is ~0.012 and four levels cannot locate a threshold |

## Manipulation check: the noise was not ignored

Share of all tree splits that use at least one noise feature, and summed
impurity importance of the noise features:

| Noise | % of splits on noise | impurity importance of noise |
|---|---|---|
| 10% | 26.3% | 0.180 |
| 30% | 54.7% | 0.325 |
| 50% | 63.3% | 0.370 |

Interpretation: the forest does not simply ignore irrelevant columns — a
continuous random feature offers many candidate thresholds, so it is used
whenever it is sampled. This makes the near-null faithfulness result a real
result about the explainers, not an artefact of a no-op manipulation.

## Robustness

* **Deletion curves** (Fig. 2, `results/fig2_deletion_curves.pdf`): LIME > SHAP
  at every $k \in \{1,2,3,5,8,10\}$ and every noise level, so the ordering is
  not an artefact of $k=5$.
* **Coverage-matched comparison** (42% of the *total* features masked):
  LIME 0.750 -> 0.738 and SHAP 0.693 -> 0.664 from 0% to 50% noise. The noise
  effect survives for SHAP, and is largely absorbed for LIME, so the small
  decline is not purely a fixed-$k$ coverage artefact.
* **AUC** rises slightly with noise (0.897 -> 0.914); see the caveat below.

## Design and metric sensitivity (Experiment B, plus $k=10$)

Experiment B is the submitted proposal's design: one clean model per
replication, noise columns appended **only** at explanation time, and a wrapper
that drops them before prediction. Two metrics were computed on the same
draws: masking (as in A) and permutation $|\Delta p|$ (as in the proposal).

Interaction term (method x noise) across five defensible configurations:

| Design | Metric | $k$ | $F$ | $p$ | $\eta_p^2$ |
|---|---|---|---|---|---|
| A (retrained) | Masking | 5 | 0.19 | 0.906 | 0.006 |
| A (retrained) | Masking | 10 | 55.18 | 4.5e-20 | 0.655 |
| B (fixed) | Masking | 5 | 7.58 | 1.5e-04 | 0.207 |
| B (fixed) | Masking | 10 | 58.11 | 1.0e-20 | 0.667 |
| B (fixed) | Permutation | 5 | 1.19 | 0.318 | 0.039 |

Cell means under B (masking): SHAP 0.6929 -> 0.6923 across noise (flat, by
construction); LIME 0.7497 -> 0.7419 (small decline).
Under B (permutation): SHAP 0.2931 -> 0.3005 and LIME 0.2931 -> 0.3007 -- the
two methods are indistinguishable at every noise level (difference < 0.002).

Three points to make in the report:

1. **In B, SHAP is constant by construction.** TreeSHAP cannot attribute to a
   column the model never uses, so the noise columns get exactly zero. The
   apparent SHAP decline at $k=10$ (0.725 -> 0.692) is an artefact: at 18
   columns the six zero-attributed noise features enter the top-10 and
   displace real features, so fewer informative features are masked.
2. **The permutation metric cannot discriminate the methods.** Both methods
   select overlapping column sets, and the joint shuffle of a correlated block
   dominates the change; the result mostly measures how many correlated
   columns were disturbed, not attribution quality.
3. **The interaction is not a stable property.** It ranges from 0.006 to 0.667
   across defensible choices of design, metric and $k$. The defensible
   conclusion is not "LIME is more fragile" or "LIME is more faithful", but
   that cross-paper comparisons are only meaningful when the protocol is
   fixed.



## How to write the Results section (500 words)

Suggested paragraph order, one short paragraph each:

1. **Model performance.** AUC 0.897-0.914 in every condition; the classifier is
   intact, so faithfulness differences are not model degradation.
2. **H1.** LIME 0.750 vs SHAP 0.693 at 0% noise, d_z = -1.26, p < 2e-07, with
   non-overlapping 95% CIs -> H1 is rejected in the opposite direction.
3. **H2.** Both fall monotonically; at 50% noise SHAP is down 0.029 and LIME
   0.033, both significant, but the raw effect is small (~3-4 percentage points
   of predicted-class probability).
4. **H3.** At the primary configuration the interaction is essentially zero
   (eta_p^2 = 0.006, p = 0.91): noise costs both methods about equally. Say
   this, then flag that it is not robust (next paragraph).
5. **H4.** The first Holm-significant change appears at 10% for both, but with
   four levels this is a detection point, not a threshold.
6. **Measurement sensitivity (the key paragraph).** At k=10 the interaction
   rises to 0.655; under the fixed-model design it is 0.207 at k=5 and 0.667 at
   k=10; under permutation it is 0.039. Report the range 0.006-0.667 and the
   two artefacts (zero-attributed noise entering the top-k; permutation
   indistinguishability, difference < 0.002).
7. **Ordering robustness.** LIME > SHAP at every k in Experiment A; the
   deletion curves preserve the ordering even when the interaction changes.

Refer to Table 1 (descriptives), Table 2 (ANOVA), Table 3 (interaction across
configurations), Fig. 1 (means with CIs), Fig. 2 (design comparison) and
Fig. 3 (deletion curves, if space allows).

## Discussion points that must appear (350 words)

1. **H1: metric alignment, not necessarily better explanations.** LIME fits a local linear surrogate directly to
   $P(\hat{y})$ around the instance, so its top-ranked features are, by
   construction, the ones whose removal most reduces $P(\hat{y})$ nearby.
   TreeSHAP values satisfy the Shapley axioms for the model's raw output and
   need not maximise a local deletion effect. A deletion metric therefore
   partly rewards the method that optimises the same local quantity. This is
   exactly the "the metric itself may be unreliable" concern raised in the
   proposal.
2. **Why the noise effect is so small.** The forest absorbs noise into its
   splits (26-63%), yet predictions and the relative attribution of real
   features stay stable. Cost is about 3-4 points at 50% noise.
3. **H3 is not robust: the protocol decides.** The interaction ranges from
   0.006 to 0.667 across design, metric and $k$. In design B SHAP is constant
   by construction, so the interaction is guaranteed there; at $k=10$
   zero-attributed noise columns enter the top-$k$ and depress SHAP; under
   permutation the two methods are indistinguishable because the joint shuffle
   dominates. The sign and size of the interaction are not identifiable
   without fixing the protocol.
4. **Practical implication.** Adding uninformative columns is not harmless, but
   it does not break SHAP or LIME; whether one looks more fragile depends on
   the model-training protocol, the metric and $k$. Report the full protocol
   when comparing explainers; cross-paper rankings that differ on these
   choices are not comparable.
5. **Limitations.** One dataset and one model family; binary target; uncalibrated
   RF probabilities (many near 0/1, which compresses $\Delta P$); a single
   masking baseline (training mean); four noise levels; SHAP attributes raw
   log-odds while LIME attributes probability, a monotone but non-linear
   difference; adding columns also raises `max_features` from 3 to 4, which
   explains part of the small AUC gain.

## Sensitivity to the deletion depth ($k=10$)

The proposal fixed $k=10$ as primary. Running the same analysis at $k=10$
gives a **different verdict for H3**, which is why the report must show it:

| Noise | SHAP mean | LIME mean |
|---|---|---|
| 0% | 0.7248 | 0.7589 |
| 10% | 0.7105 | 0.7675 |
| 30% | 0.6761 | 0.7619 |
| 50% | 0.6686 | 0.7537 |

ANOVA at $k=10$: noise $F(3,87)=30.09$, $p=1.9\times10^{-13}$,
$\eta_p^2=0.51$; method $F(1,29)=178.17$, $p=6.5\times10^{-14}$,
$\eta_p^2=0.86$; **interaction $F(3,87)=55.18$, $p=4.5\times10^{-20}$,
$\eta_p^2=0.66$**.

Interpretation: at $k=10$ SHAP falls by 0.056 while LIME is flat, so H3 would
be *supported* at this depth. But $k=10$ masks 83% of the 12 features at
baseline, and coverage falls to 56% at 50% noise, so depth and noise are
confounded. This is exactly the proposal's premise: the faithfulness metric
has a boundary of applicability. Report both depths; use $k=5$ as primary.

## Response to the proposal feedback (use in Experimental Design)

1. **Noise levels 0/10/30/50%.** Four within-subject levels spanning none,
   low, moderate and high, with at least half the feature space still real at
   the top level so the task stays learnable. Deliberately coarse: enough for
   a 2x4 repeated-measures design, not enough to locate a threshold (H4 is
   exploratory; a finer grid is future work).
2. **Why $k=10$ is not primary.** See the table above: at 12 features, $k=10$
   masks 83% of the input and confounds depth with noise. $k=5$ (42%) is the
   primary depth; $k=10$ is reported as a sensitivity analysis; $k=20$ is
   infeasible because it exceeds the 18 columns available at 50% noise.
3. **Why 30 repetitions.** A paired design with $n=30$ gives 75% power for
   $d_z=0.5$ and 80% for $d_z=0.53$ (two-sided, alpha=0.05); the 95% CI
   half-width of a cell mean is about 0.015. Every effect reported has
   $d_z$ between 0.47 and 1.49.
4. **Why Adult.** 45,222 complete cases, mixed numeric/categorical features,
   binary target with moderate imbalance (24.8% positive), a standard tabular
   benchmark used by the studies being compared against, and large enough for
   30 independent splits while keeping exact TreeSHAP tractable.
5. **More critical Related Work.** For each cited study, add one clause on
   what it cannot establish: single dataset or model family (Arora 2025;
   Kaliyeva 2026; Gumasta 2025); a single faithfulness metric; adversarial
   rather than label-irrelevant perturbation (Slack 2020; Ghorbani 2019); no
   check that the perturbation actually entered the model.

## Deviations from the submitted proposal (state these in the report)

* **Model training.** The proposal trained on clean features and appended
  noise only at explanation time. That makes SHAP blind to the noise by
  construction, so the predicted interaction would be guaranteed rather than
  tested. The report retrains on the augmented matrix (the realistic
  deployment case). Cost: `max_features` rises from 3 to 4, which partly
  explains the small AUC gain.
* **Faithfulness metric.** The proposal used permutation-based $|\Delta p|$.
  The report masks the top-$k$ supporting features with the training mean and
  measures the signed drop in $P(\hat{y})$, which is defined for both classes
  and does not require shuffling a whole column (which changes the marginal
  distribution and can raise the probability).
* **$k$.** 10 -> 5 primary, 5 and 10 reported; 20 infeasible.

## Reflective Analysis material (100 words)

* Worked: fixed seeds and the paired design made the method contrast clean;
  averaging three LIME draws removed a confound that was not in the original
  plan.
* Did not: LIME's runtime forced 60 evaluation instances per condition, and the
  threshold question (H4) is under-powered with only four noise levels.
* Would change: pilot the faithfulness metric against a case with known
  ground-truth attributions before committing to it; fix `max_features` so that
  adding columns does not change model capacity.
