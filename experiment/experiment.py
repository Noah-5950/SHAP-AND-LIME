"""
JC3007 Project Report - Experiment 1
====================================
Effect of irrelevant feature noise on the faithfulness of SHAP and LIME.

Design (locked 2026-12-07, see README.md):
  * Dataset      : UCI Adult (adult.data + adult.test, complete cases)
  * Features     : 12 original attributes (fnlwgt and education dropped)
  * Encoding     : ordinal for categoricals, then standardised (mean 0, sd 1)
  * Noise        : k iid N(0,1) columns appended; k = round(ratio * 12)
                   ratios 0.0 / 0.1 / 0.3 / 0.5  ->  k = 0 / 1 / 4 / 6
  * Model        : RandomForestClassifier (300 trees), fixed per condition
  * Explainers   : exact TreeSHAP, and LIME (num_samples, repeated R times,
                   weights averaged to damp LIME's sampling variance)
  * Faithfulness : drop in the probability of the model's *predicted* class
                   after masking the top-k features that support that class.
                   Masking = replace with the training mean, i.e. 0 in
                   standardised space.  This is the standard
                   "comprehensiveness" definition: it is defined for both
                   classes, unlike a P(y=1) variant.
  * Replication  : each rep has its own train/test split and its own noise
                   draw; both explainers see exactly the same split, noise
                   matrix, and evaluation instances (paired design).

Outputs (one row per rep x noise x method x evaluation instance):
  results/raw_results.csv
  results/run_meta.json

Usage:
  python experiment.py --pilot              # fast end-to-end check
  python experiment.py --reps 30            # full run
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

# ----------------------------------------------------------------------------
# Paths and constants
# ----------------------------------------------------------------------------
HERE = Path(__file__).resolve().parent
DATA_DIR = HERE.parent / "DB" / "adult"
RESULTS_DIR = HERE / "results"

ADULT_COLS = [
    "age", "workclass", "fnlwgt", "education", "education_num",
    "marital_status", "occupation", "relationship", "race", "sex",
    "capital_gain", "capital_loss", "hours_per_week", "native_country",
    "income",
]

CATEGORICAL = [
    "workclass", "marital_status", "occupation", "relationship",
    "race", "sex", "native_country",
]

# fnlwgt is a sampling weight, education is redundant with education_num.
DROP_COLS = ["fnlwgt", "education"]

NOISE_RATIOS = [0.0, 0.1, 0.3, 0.5]
K_LIST = [1, 2, 3, 5, 8, 10]      # deletion depths reported
K_PRIMARY = 5


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------
def _read_adult_file(path: Path, skip_header: bool) -> pd.DataFrame:
    df = pd.read_csv(
        path,
        header=None,
        names=ADULT_COLS,
        skipinitialspace=True,
        na_values="?",
        skiprows=1 if skip_header else 0,
    )
    # adult.test labels carry a trailing full stop ("<=50K.")
    df["income"] = df["income"].astype(str).str.strip().str.rstrip(".")
    return df


def load_adult() -> pd.DataFrame:
    frames = [_read_adult_file(DATA_DIR / "adult.data", skip_header=False)]
    test_path = DATA_DIR / "adult.test"
    if test_path.exists():
        frames.append(_read_adult_file(test_path, skip_header=True))
    df = pd.concat(frames, ignore_index=True)

    n0 = len(df)
    df = df.dropna().reset_index(drop=True)
    df = df.drop(columns=DROP_COLS)
    df = df[df["income"].isin(["<=50K", ">50K"])].reset_index(drop=True)
    print(f"[data] {n0} rows read, {len(df)} complete rows kept, "
          f"{df.shape[1] - 1} features")
    return df


def prepare_xy(df: pd.DataFrame):
    from sklearn.preprocessing import OrdinalEncoder

    y = (df["income"] == ">50K").to_numpy(dtype=np.int8)
    X = df.drop(columns=["income"]).copy()

    enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    X[CATEGORICAL] = enc.fit_transform(X[CATEGORICAL])
    X = X.astype(np.float64)
    return X.to_numpy(), y, list(X.columns), enc


# ----------------------------------------------------------------------------
# Noise
# ----------------------------------------------------------------------------
def noise_k(ratio: float, n_features: int) -> int:
    return int(round(ratio * n_features))


def add_noise(X_train, X_test, k: int, rng: np.random.Generator):
    """Append k iid N(0,1) columns to the (already standardised) matrices."""
    if k == 0:
        return X_train, X_test
    noise_tr = rng.standard_normal((len(X_train), k))
    noise_te = rng.standard_normal((len(X_test), k))
    return (np.hstack([X_train, noise_tr]), np.hstack([X_test, noise_te]))


# ----------------------------------------------------------------------------
# Explainers
# ----------------------------------------------------------------------------
def shap_attributions(model, X_eval, pred):
    """Exact TreeSHAP attribution **towards the predicted class**.

    Returns (n_eval, n_features).  Ranking under the predicted class is the
    ranking of "features that support this prediction".
    """
    import shap

    explainer = shap.TreeExplainer(model)
    sv = explainer.shap_values(X_eval, check_additivity=False)
    n = len(X_eval)
    if isinstance(sv, list):                     # [class0, class1]
        sv = np.stack([sv[0], sv[1]], axis=-1)
    sv = np.asarray(sv)
    if sv.ndim == 3:                             # (n, f, 2)
        return sv[np.arange(n), :, pred]
    # (n, f): class-1 values only
    sign = np.where(pred == 1, 1.0, -1.0)[:, None]
    return sv * sign


def lime_attributions(model, X_train, X_eval, pred, n_features, n_samples,
                      repeats, seed):
    """LIME weights for the *predicted* class, averaged over `repeats` draws."""
    from lime.lime_tabular import LimeTabularExplainer

    draws = []
    for r in range(repeats):
        explainer = LimeTabularExplainer(
            X_train,
            feature_names=[f"f{i}" for i in range(X_train.shape[1])],
            class_names=["<=50K", ">50K"],
            discretize_continuous=False,
            mode="classification",
            random_state=seed + r,
        )
        out = np.zeros((len(X_eval), n_features))
        for i, x in enumerate(X_eval):
            label = int(pred[i])
            exp = explainer.explain_instance(
                x, model.predict_proba, num_features=n_features,
                num_samples=n_samples, labels=(label,),
            )
            for idx, weight in exp.local_exp[label]:
                if idx < n_features:
                    out[i, idx] = weight
        draws.append(out)
    return np.mean(draws, axis=0)


# ----------------------------------------------------------------------------
# Faithfulness
# ----------------------------------------------------------------------------
def delta_prob(model, X_eval, attributions, p_pred, k_list):
    """Drop in P(predicted class) after masking top-k supporting features."""
    order = np.argsort(-attributions, axis=1)     # descending
    result = {}
    for k in k_list:
        if k > X_eval.shape[1]:
            continue
        masked = X_eval.copy()
        rows = np.arange(len(masked))[:, None]
        masked[rows, order[:, :k]] = 0.0          # 0 == training mean
        p1m = model.predict_proba(masked)[:, 1]
        p_pred_m = np.where(p_pred >= 0.5, p1m, 1.0 - p1m)
        result[k] = p_pred - p_pred_m
    return result


# ----------------------------------------------------------------------------
# One condition
# ----------------------------------------------------------------------------
def run_condition(model, X_train, X_test, eval_idx, n_features, seed,
                  lime_samples, lime_repeats):
    X_eval = X_test[eval_idx]
    p1 = model.predict_proba(X_eval)[:, 1]
    pred = (p1 >= 0.5).astype(int)
    p_pred = np.where(pred == 1, p1, 1.0 - p1)

    t0 = time.time()
    sv = shap_attributions(model, X_eval, pred)
    t_shap = time.time() - t0

    t0 = time.time()
    lv = lime_attributions(model, X_train, X_eval, pred, n_features,
                           lime_samples, lime_repeats, seed)
    t_lime = time.time() - t0

    return {
        "SHAP": {"attr": sv, "seconds": t_shap},
        "LIME": {"attr": lv, "seconds": t_lime},
        "p_pred": p_pred,
        "pred": pred,
        "p1": p1,
    }


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reps", type=int, default=30)
    p.add_argument("--n-eval", type=int, default=60,
                   help="evaluation instances per condition")
    p.add_argument("--lime-samples", type=int, default=1000)
    p.add_argument("--lime-repeats", type=int, default=3)
    p.add_argument("--n-trees", type=int, default=300)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--out", type=Path, default=RESULTS_DIR / "raw_results.csv")
    p.add_argument("--pilot", action="store_true")
    args = p.parse_args(argv)

    if args.pilot:
        args.reps = min(args.reps, 1)
        args.n_eval = min(args.n_eval, 20)
        args.lime_samples = min(args.lime_samples, 300)
        args.lime_repeats = min(args.lime_repeats, 1)

    args.out.parent.mkdir(parents=True, exist_ok=True)

    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler

    df = load_adult()
    X, y, feature_names, _ = prepare_xy(df)
    n_features = X.shape[1]
    print(f"[data] positive rate {y.mean():.3f}, n_features={n_features}")

    all_rows = []
    t_start = time.time()

    for rep in range(args.reps):
        seed = args.seed + 137 * rep
        X_tr, X_te, y_tr, y_te = train_test_split(
            X, y, test_size=0.20, stratify=y, random_state=seed)

        scaler = StandardScaler().fit(X_tr)
        X_tr = scaler.transform(X_tr)
        X_te = scaler.transform(X_te)

        rng_eval = np.random.default_rng(seed + 7)
        eval_idx = np.sort(rng_eval.choice(
            len(X_te), size=min(args.n_eval, len(X_te)), replace=False))

        for noise_i, ratio in enumerate(NOISE_RATIOS):
            k = noise_k(ratio, n_features)
            rng_noise = np.random.default_rng(seed + 1000 + noise_i)
            X_tr_n, X_te_n = add_noise(X_tr, X_te, k, rng_noise)

            model = RandomForestClassifier(
                n_estimators=args.n_trees, n_jobs=-1, random_state=seed,
            ).fit(X_tr_n, y_tr)
            auc = roc_auc_score(y_te, model.predict_proba(X_te_n)[:, 1])

            res = run_condition(model, X_tr_n, X_te_n, eval_idx,
                                n_features + k, seed,
                                args.lime_samples, args.lime_repeats)

            for method in ("SHAP", "LIME"):
                d = res[method]
                delta = delta_prob(model, X_te_n[eval_idx], d["attr"],
                                   res["p_pred"], K_LIST)
                for j, sample_id in enumerate(eval_idx):
                    row = {
                        "rep": rep,
                        "noise_ratio": ratio,
                        "n_noise": k,
                        "method": method,
                        "sample_id": int(sample_id),
                        "y_true": int(y_te[sample_id]),
                        "pred": int(res["pred"][j]),
                        "p_pred": float(res["p_pred"][j]),
                        "auc": float(auc),
                        "seconds": float(d["seconds"]),
                    }
                    for kk in K_LIST:
                        if kk in delta:
                            row[f"delta_k{kk}"] = float(delta[kk][j])
                    all_rows.append(row)

            print(f"[rep {rep+1}/{args.reps}] noise={ratio:.1f} (k={k}) "
                  f"AUC={auc:.4f} SHAP={res['SHAP']['seconds']:.1f}s "
                  f"LIME={res['LIME']['seconds']:.1f}s "
                  f"elapsed={time.time()-t_start:.0f}s", flush=True)

        pd.DataFrame(all_rows).to_csv(args.out, index=False)

    meta = {
        "reps": args.reps, "n_eval": args.n_eval,
        "lime_samples": args.lime_samples, "lime_repeats": args.lime_repeats,
        "n_trees": args.n_trees, "seed": args.seed,
        "noise_ratios": NOISE_RATIOS,
        "noise_k": [noise_k(r, n_features) for r in NOISE_RATIOS],
        "k_list": K_LIST, "k_primary": K_PRIMARY,
        "features": feature_names, "n_features": n_features,
        "rows": len(all_rows),
        "started": time.strftime("%Y-%m-%d %H:%M:%S"),
        "runtime_seconds": round(time.time() - t_start, 1),
    }
    (args.out.parent / "run_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"[done] {len(all_rows)} rows -> {args.out} "
          f"({time.time()-t_start:.0f}s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
