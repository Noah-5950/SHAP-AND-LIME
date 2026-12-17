"""
Manipulation check: do the injected noise features actually enter the model?

If a forest never splits on the N(0,1) columns, then "noise does not change
SHAP faithfulness" is not a property of SHAP -- it is a property of the model
ignoring the noise.  This script quantifies that, so the Results section can
make the mechanism claim instead of assuming it.

For each replication and noise level it records:
  * share of all tree splits that use a noise feature
  * summed impurity importance of the noise features
  * same quantities for the real features, for comparison

Output: results/manipulation_check.csv

Usage:
  python manipulation_check.py --reps 10
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out", type=Path,
                    default=Path(__file__).resolve().parent / "results" /
                    "manipulation_check.csv")
    args = ap.parse_args(argv)

    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler

    from experiment import NOISE_RATIOS, add_noise, load_adult, noise_k, prepare_xy

    df = load_adult()
    X, y, names, _ = prepare_xy(df)
    n_features = X.shape[1]

    rows = []
    for rep in range(args.reps):
        seed = args.seed + 137 * rep
        X_tr, X_te, y_tr, y_te = train_test_split(
            X, y, test_size=0.20, stratify=y, random_state=seed)
        scaler = StandardScaler().fit(X_tr)
        X_tr = scaler.transform(X_tr)

        for noise_i, ratio in enumerate(NOISE_RATIOS):
            k = noise_k(ratio, n_features)
            rng = np.random.default_rng(seed + 1000 + noise_i)
            X_tr_n, _ = add_noise(X_tr, X_tr, k, rng)

            model = RandomForestClassifier(
                n_estimators=300, n_jobs=-1, random_state=seed,
            ).fit(X_tr_n, y_tr)

            # Count splits per feature across all trees.
            counts = np.zeros(X_tr_n.shape[1])
            for est in model.estimators_:
                f = est.tree_.feature
                f = f[f >= 0]
                counts += np.bincount(f, minlength=len(counts))
            total = counts.sum()

            imp = model.feature_importances_
            rows.append({
                "rep": rep,
                "noise_ratio": ratio,
                "n_noise": k,
                "n_features": X_tr_n.shape[1],
                "split_share_noise": counts[n_features:].sum() / total if k else 0.0,
                "importance_noise": imp[n_features:].sum() if k else 0.0,
                "split_share_real": counts[:n_features].sum() / total,
                "importance_real": imp[:n_features].sum(),
            })
            print(f"[rep {rep+1}/{args.reps}] noise={ratio:.0%} "
                  f"split_share_noise={rows[-1]['split_share_noise']:.4f} "
                  f"importance_noise={rows[-1]['importance_noise']:.4f}",
                  flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.out, index=False)
    print(f"[done] -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
