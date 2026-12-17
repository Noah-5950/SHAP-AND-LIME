"""
JC3007 Project Report - Experiment B (the submitted proposal's design)
======================================================================
This is the design written in the submitted proposal (proposal/3/main.tex):

  * the random forest is trained ONCE on the 12 clean features;
  * noise columns are appended only to the matrices handed to the explainers,
    and a wrapper drops them before the model sees the data, so the model is
    held constant across noise levels;
  * faithfulness is measured by permuting the top-k features across the test
    set and recording |delta p| (plus the masking metric, so that Experiment B
    can be compared with Experiment A under the same metric).

Because the model has no noise inputs, TreeSHAP cannot attribute anything to
the noise columns: their attribution is exactly zero and the SHAP ranking is
identical at every noise level.  The method x noise interaction is therefore
guaranteed by construction in this design.  That is the point of running it:
it shows how much of the published "LIME is more fragile" result is a property
of the design rather than of the explainers.

k = 20 from the proposal is infeasible here: at 50% noise there are only 18
columns, so k in {5, 10} is used.

Output: results/fixed_raw.csv

Usage:
  python experiment_fixed.py --reps 30 --n-eval 60
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from experiment import (
    K_LIST, NOISE_RATIOS, RESULTS_DIR, add_noise, load_adult, noise_k,
    prepare_xy, shap_attributions,
)

K_REPORT = [5, 10]          # k = 20 infeasible (max 18 columns)


# ---------------------------------------------------------------------------
# Faithfulness metrics
# ---------------------------------------------------------------------------
def mask_delta(model, X_aug, attr, p_pred, k):
    """Mask top-k features with the training mean (0 in standardised space)."""
    order = np.argsort(-attr, axis=1)[:, :k]
    masked = X_aug.copy()
    rows = np.arange(len(masked))[:, None]
    masked[rows, order] = 0.0
    p1m = model.predict_proba(masked[:, :model.n_features_in_])[:, 1]
    p_pred_m = np.where(p_pred >= 0.5, p1m, 1.0 - p1m)
    return p_pred - p_pred_m


def permutation_delta(model, X_aug_full, eval_idx, attr, k, rng):
    """Permute the union of the top-k features across the test set, |delta p|."""
    order = np.argsort(-attr, axis=1)[:, :k]
    cols = np.unique(order)
    p1 = model.predict_proba(X_aug_full[eval_idx, :model.n_features_in_])[:, 1]
    permuted = X_aug_full.copy()
    for c in cols:
        permuted[:, c] = rng.permutation(permuted[:, c])
    p2 = model.predict_proba(permuted[eval_idx, :model.n_features_in_])[:, 1]
    return np.abs(p1 - p2)


def permutation_delta_instance(model, X_eval_aug, perm_full, eval_idx, attr, k):
    """Per-instance reading of the proposal's metric.

    Each instance uses *its own* top-k columns; those columns are replaced by
    values shuffled across the test set (the same shuffled matrix is used for
    both explainers).  This avoids the union-over-instances saturation of
    `permutation_delta`, where 60 instances together cover every real column.
    """
    order = np.argsort(-attr, axis=1)[:, :k]
    Xp = X_eval_aug.copy()
    for i in range(len(Xp)):
        cols = order[i]
        Xp[i, cols] = perm_full[eval_idx[i], cols]
    p1 = model.predict_proba(X_eval_aug[:, :model.n_features_in_])[:, 1]
    p2 = model.predict_proba(Xp[:, :model.n_features_in_])[:, 1]
    return np.abs(p1 - p2)


# ---------------------------------------------------------------------------
# LIME on the augmented space, model blind to the noise columns
# ---------------------------------------------------------------------------
def lime_augmented(model, X_train_aug, X_eval_aug, pred, lime_samples,
                   lime_repeats, seed):
    from lime.lime_tabular import LimeTabularExplainer

    n_total = X_train_aug.shape[1]

    def predict_fn(X):
        return model.predict_proba(X[:, :model.n_features_in_])

    draws = []
    for r in range(lime_repeats):
        explainer = LimeTabularExplainer(
            X_train_aug,
            feature_names=[f"f{i}" for i in range(n_total)],
            class_names=["<=50K", ">50K"],
            discretize_continuous=False,
            mode="classification",
            random_state=seed + r,
        )
        out = np.zeros((len(X_eval_aug), n_total))
        for i, x in enumerate(X_eval_aug):
            label = int(pred[i])
            exp = explainer.explain_instance(
                x, predict_fn, num_features=n_total,
                num_samples=lime_samples, labels=(label,),
            )
            for idx, weight in exp.local_exp[label]:
                out[i, idx] = weight
        draws.append(out)
    return np.mean(draws, axis=0)


# ---------------------------------------------------------------------------
def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=30)
    ap.add_argument("--n-eval", type=int, default=60)
    ap.add_argument("--lime-samples", type=int, default=1000)
    ap.add_argument("--lime-repeats", type=int, default=3)
    ap.add_argument("--n-trees", type=int, default=300)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out", type=Path,
                    default=RESULTS_DIR / "fixed_raw.csv")
    ap.add_argument("--pilot", action="store_true")
    args = ap.parse_args(argv)

    if args.pilot:
        args.reps, args.n_eval = 1, 20
        args.lime_samples, args.lime_repeats = 300, 1

    args.out.parent.mkdir(parents=True, exist_ok=True)

    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler

    df = load_adult()
    X, y, feature_names, _ = prepare_xy(df)
    n_real = X.shape[1]

    rows = []
    t_start = time.time()

    for rep in range(args.reps):
        seed = args.seed + 137 * rep
        X_tr, X_te, y_tr, y_te = train_test_split(
            X, y, test_size=0.20, stratify=y, random_state=seed)
        scaler = StandardScaler().fit(X_tr)
        X_tr = scaler.transform(X_tr)
        X_te = scaler.transform(X_te)

        # One clean model per replication, held fixed across noise levels.
        model = RandomForestClassifier(
            n_estimators=args.n_trees, n_jobs=-1, random_state=seed,
        ).fit(X_tr, y_tr)
        auc = roc_auc_score(y_te, model.predict_proba(X_te)[:, 1])

        rng_eval = np.random.default_rng(seed + 7)
        eval_idx = np.sort(rng_eval.choice(
            len(X_te), size=min(args.n_eval, len(X_te)), replace=False))

        X_eval_clean = X_te[eval_idx]
        p1 = model.predict_proba(X_eval_clean)[:, 1]
        pred = (p1 >= 0.5).astype(int)
        p_pred = np.where(pred == 1, p1, 1.0 - p1)

        # SHAP depends only on the clean model and clean inputs: compute once.
        sv = shap_attributions(model, X_eval_clean, pred)   # (n, 12)

        for noise_i, ratio in enumerate(NOISE_RATIOS):
            k = noise_k(ratio, n_real)
            rng_noise = np.random.default_rng(seed + 1000 + noise_i)
            X_tr_aug, X_te_aug = add_noise(X_tr, X_te, k, rng_noise)
            X_eval_aug = X_te_aug[eval_idx]

            # One shuffled copy of the test matrix, shared by both explainers.
            perm_full = X_te_aug.copy()
            rng_perm = np.random.default_rng(seed + 7000 + noise_i)
            for c in range(X_te_aug.shape[1]):
                perm_full[:, c] = rng_perm.permutation(perm_full[:, c])

            # SHAP: zero attribution for every noise column.
            shap_attr = np.hstack([sv, np.zeros((len(sv), k))])

            t0 = time.time()
            lime_attr = lime_augmented(
                model, X_tr_aug, X_eval_aug, pred,
                args.lime_samples, args.lime_repeats, seed)
            t_lime = time.time() - t0

            for method, attr in (("SHAP", shap_attr), ("LIME", lime_attr)):
                for kk in K_REPORT:
                    mask = mask_delta(model, X_eval_aug, attr, p_pred, kk)
                    rng_p = np.random.default_rng(seed + 5000 + noise_i)
                    perm = permutation_delta(
                        model, X_te_aug, eval_idx, attr, kk, rng_p)
                    perm_i = permutation_delta_instance(
                        model, X_eval_aug, perm_full, eval_idx, attr, kk)
                    for j, sample_id in enumerate(eval_idx):
                        row = {
                            "rep": rep,
                            "noise_ratio": ratio,
                            "n_noise": k,
                            "method": method,
                            "sample_id": int(sample_id),
                            "y_true": int(y_te[sample_id]),
                            "pred": int(pred[j]),
                            "p_pred": float(p_pred[j]),
                            "auc": float(auc),
                            "k": kk,
                            "delta_mask": float(mask[j]),
                            "delta_perm": float(perm[j]),
                            "delta_perm_instance": float(perm_i[j]),
                        }
                        rows.append(row)

            print(f"[rep {rep+1}/{args.reps}] noise={ratio:.0%} (k={k}) "
                  f"AUC={auc:.4f} LIME={t_lime:.1f}s "
                  f"elapsed={time.time()-t_start:.0f}s", flush=True)

        pd.DataFrame(rows).to_csv(args.out, index=False)

    meta = {
        "design": "fixed_model_clean_features",
        "reps": args.reps, "n_eval": args.n_eval,
        "lime_samples": args.lime_samples, "lime_repeats": args.lime_repeats,
        "n_trees": args.n_trees, "seed": args.seed,
        "noise_ratios": NOISE_RATIOS,
        "noise_k": [noise_k(r, n_real) for r in NOISE_RATIOS],
        "k_report": K_REPORT,
        "features": feature_names,
        "runtime_seconds": round(time.time() - t_start, 1),
    }
    (args.out.parent / "fixed_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"[done] {len(rows)} rows -> {args.out} "
          f"({time.time()-t_start:.0f}s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
