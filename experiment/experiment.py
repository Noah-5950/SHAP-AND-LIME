"""
主实验：
faithfulness定义：comprehensiveness（删除/掩码后预测概率的下降）
Adult 数据集本身的任务：就是预测一个人的年收入是否超过 5 万美元
核心步骤：
1.拿到数据集，用完整特征跑一次模型，得出原始预测概率
2.

"""

from __future__ import annotations
# ？让类型注解延迟求值，避免运行前解析类型

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

# =====================路径与常量定义=========================

# 一.数据准备
HERE = Path(__file__).resolve().parent    #当前脚本所在目录
DATA_DIR = HERE.parent / "DB" / "adult"    #数据目录
RESULTS_DIR = HERE / "results"   #结果目录

# adult数据集的列（原始的：其中有两个不要，放在DROP_COLS里了）
# income是标签（答案），其他的作为特征（输入）
ADULT_COLS = [
    "age", "workclass", "fnlwgt", "education", "education_num",
    "marital_status", "occupation", "relationship", "race", "sex",
    "capital_gain", "capital_loss", "hours_per_week", "native_country",
    "income",
]

# ？类别型列
CATEGORICAL = [
    "workclass", "marital_status", "occupation", "relationship",
    "race", "sex", "native_country",
]

# fnlwgt is a sampling weight（采样权重）, education is redundant with education_num.
DROP_COLS = ["fnlwgt", "education"]     #用于def load_adult()合并后的删列

NOISE_RATIOS = [0.0, 0.1, 0.3, 0.5]     #噪声比例
K_LIST = [1, 2, 3, 5, 8, 10]      # deletion depths reported，计算删除曲线时使用的top-k深度（即算comprehensiveness时删除的top-k个特征）
K_PRIMARY = 5    # 主要删除深度，即删除的特征数量


# ===========================数据读取与预处理=======================
# 处理Adult数据集，读取文件并进行清洗 （原adult数据集是一堆字符堆在一起）
def _read_adult_file(path: Path, skip_header: bool) -> pd.DataFrame:
    df = pd.read_csv(           #df是dataframe
        path,
        header=None,            # 【原始数据集没有表头
        names=ADULT_COLS,       # 所以用定义的14个列名】
        skipinitialspace=True,    # 跳过逗号后面的空格
        na_values="?",    #把数据集中表示缺失的“?”标记为NaN
        skiprows=1 if skip_header else 0,       #因为训练集第一行没有表头，验证集有，所以通过这个跳过
    )
    # adult.test labels carry a trailing full stop ("<=50K.")  adult.test 的标签末尾多了一个句号（如 <=50K.），而训练集是 <=50K
    df["income"] = df["income"].astype(str).str.strip().str.rstrip(".")    #把标签转成字符串、去前后空格、再去掉末尾的“.”
    return df

#把前面的原始数据集合并起来，去掉缺失值，去掉不需要的列，得到干净的用于训练的数据表
def load_adult() -> pd.DataFrame:
    frames = [_read_adult_file(DATA_DIR / "adult.data", skip_header=False)]     #原验证集不用跳头
    test_path = DATA_DIR / "adult.test"
    if test_path.exists():
        frames.append(_read_adult_file(test_path, skip_header=True))        #把验证集和训练集合并，不用官方给的划分，注：验证机要跳头
    df = pd.concat(frames, ignore_index=True)       #concat函数：纵向合并（把两个集拼起来）

    n0 = len(df)        #记录清洗前原始行数
    df = df.dropna().reset_index(drop=True)        #dropna函数：去掉含NaN的行
    df = df.drop(columns=DROP_COLS)     #删列（采样权重和education）
    df = df[df["income"].isin(["<=50K", ">50K"])].reset_index(drop=True)        #只保留<=50K和>50K的行，再重置索引
    print(f"[data] {n0} rows read, {len(df)} complete rows kept, "      #打印读取行数、保留行数和特征数
          f"{df.shape[1] - 1} features")                                #？`df.shape[1] - 1` 因为包含`income`（Income是标签，不作为特征）
    return df

# 拆成xy，x对应特征，y对应标签
def prepare_xy(df: pd.DataFrame):
    from sklearn.preprocessing import OrdinalEncoder

    y = (df["income"] == ">50K").to_numpy(dtype=np.int8)    #income是y
    X = df.drop(columns=["income"]).copy()          # income之外的就是x

    enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)      #有一些是文字类型的，通过OrdinalEncoder编码映射成数字。-1防训练时没见过的，防报错
    X[CATEGORICAL] = enc.fit_transform(X[CATEGORICAL])          #fit_transform: fit+transform: 先学习类别型列的映射关系，再映射
    X = X.astype(np.float64)          # 把所有特征都转成浮点数，标准化
    return X.to_numpy(), y, list(X.columns), enc    #分别为：输入矩阵，0/1标签，特征名列表，编码器（特征与数字编号的映射关系）



# ===============================Noise 噪声注入=================================
#一整列一整列的注入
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
