"""
실험 1: 모델 비교 (RF vs XGBoost / LightGBM / SVM / LR)

입력: CSV 한 개. 행 = 1개 윈도우.
  - subject 열 : 참가자 ID (예: S2, S3 ...)
  - label 열   : 이진 라벨 (1 = 스트레스, 0 = 그 외)  ※ 아래 LABEL_COL / POSITIVE 수정
  - 나머지 숫자 열 = 피처

평가: LOSO (참가자 1명을 통째로 평가에 사용) + 안쪽에서 참가자 단위 GroupKFold로 튜닝
      -> 튜닝 때문에 평가 참가자 정보가 새는 것을 막음 (nested CV)
출력: results_per_subject.csv, summary.csv, stat_tests.csv, boxplot_f1.png, shap_importance.png

사용:
  1) VS Code의 ▶ 버튼으로 그냥 실행해도 됨 (이 파일과 같은 폴더의 wesad_features_with_hrv.csv를 읽고,
     같은 폴더의 out_exp1 에 결과를 저장. 전체 그리드라 몇 분 걸릴 수 있음)
  2) 터미널에서 옵션을 줄 수도 있음
     python exp1_model_comparison.py --csv features.csv --out out_exp1
     python exp1_model_comparison.py --fast        # 작은 그리드로 빠르게 동작 확인
"""
import argparse
import os
import warnings

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (balanced_accuracy_score, confusion_matrix, f1_score,
                             fbeta_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, GroupKFold, LeaveOneGroupOut
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

warnings.filterwarnings("ignore")

# ---- 데이터에 맞게 수정하는 부분 ----------------------------------------
SUBJECT_COL = "subject"
LABEL_COL = "label"
POSITIVE = 2            # 스트레스에 해당하는 라벨 값 (WESAD 원본: 2=stress, 3=amusement)
REFERENCE = "RF"        # 통계검정에서 기준으로 삼을 모델
SEED = 42
# --------------------------------------------------------------------------


def build_models(pos_ratio, fast):
    from lightgbm import LGBMClassifier
    from xgboost import XGBClassifier

    spw = (1 - pos_ratio) / max(pos_ratio, 1e-9)  # 클래스 불균형 보정(전체 비율만 사용)

    def g(full, small):
        return small if fast else full

    return {
        # 아무것도 학습하지 않고 항상 다수 클래스만 답하는 기준선 (모델이 이걸 넘는지 확인용)
        "Majority": (DummyClassifier(strategy="most_frequent"),
                     {"strategy": ["most_frequent"]}),
        "RF": (
            RandomForestClassifier(class_weight="balanced", random_state=SEED, n_jobs=-1),
            g({"n_estimators": [200, 500], "max_depth": [None, 10], "min_samples_leaf": [1, 5]},
              {"n_estimators": [100], "max_depth": [None, 10]}),
        ),
        "XGBoost": (
            XGBClassifier(scale_pos_weight=spw, eval_metric="logloss", random_state=SEED,
                          n_jobs=-1, verbosity=0),
            g({"n_estimators": [200, 400], "max_depth": [3, 6], "learning_rate": [0.05, 0.1]},
              {"n_estimators": [100], "max_depth": [3]}),
        ),
        "LightGBM": (
            LGBMClassifier(class_weight="balanced", random_state=SEED, n_jobs=-1, verbose=-1),
            g({"n_estimators": [200, 400], "num_leaves": [15, 31], "learning_rate": [0.05, 0.1]},
              {"n_estimators": [100], "num_leaves": [15]}),
        ),
        "SVM": (
            Pipeline([("sc", StandardScaler()), ("m", SVC(class_weight="balanced"))]),
            g({"m__C": [0.1, 1, 10], "m__gamma": ["scale", 0.01]},
              {"m__C": [1]}),
        ),
        "LR": (
            Pipeline([("sc", StandardScaler()),
                      ("m", LogisticRegression(class_weight="balanced", max_iter=2000))]),
            g({"m__C": [0.01, 0.1, 1, 10]},
              {"m__C": [1]}),
        ),
    }


def scores_of(model, X):
    """AUC 계산용 연속 점수"""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return model.decision_function(X)


def subject_metrics(y_true, y_pred, y_score):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "F1": f1_score(y_true, y_pred, zero_division=0),
        "F2": fbeta_score(y_true, y_pred, beta=2, zero_division=0),  # 미탐을 더 크게 벌점
        "BalAcc": balanced_accuracy_score(y_true, y_pred),  # 클래스 비율에 흔들리지 않는 정확도
        "AUC": roc_auc_score(y_true, y_score) if len(np.unique(y_true)) == 2 else np.nan,
        "FPR": fp / (fp + tn) if (fp + tn) else np.nan,   # 오탐률
        "FNR": fn / (fn + tp) if (fn + tp) else np.nan,   # 미탐률
        "n_test": len(y_true),
    }


def run_loso(X, y, groups, models, inner_splits):
    rows = []
    pooled = {name: ([], []) for name in models}   # 모든 참가자 예측을 합친 혼동행렬용
    logo = LeaveOneGroupOut()
    for tr, te in logo.split(X, y, groups):
        subj = groups[te][0]
        n_inner = min(inner_splits, len(np.unique(groups[tr])))
        for name, (est, grid) in models.items():
            gs = GridSearchCV(est, grid, scoring="f1", cv=GroupKFold(n_splits=n_inner), n_jobs=-1)
            gs.fit(X[tr], y[tr], groups=groups[tr])        # 안쪽: 참가자 단위 분할로 튜닝
            pred = gs.predict(X[te])
            score = scores_of(gs.best_estimator_, X[te])
            pooled[name][0].extend(y[te])
            pooled[name][1].extend(pred)
            rows.append({"subject": subj, "model": name, "best_params": str(gs.best_params_),
                         **subject_metrics(y[te], pred, score)})
        print(f"  done subject {subj}")
    prow = []
    for name, (yt, yp) in pooled.items():
        tn, fp, fn, tp = confusion_matrix(yt, yp, labels=[0, 1]).ravel()
        prow.append({"model": name, "TN": tn, "FP": fp, "FN": fn, "TP": tp,
                     "pooled_F1": f1_score(yt, yp, zero_division=0),
                     "pooled_BalAcc": balanced_accuracy_score(yt, yp)})
    return pd.DataFrame(rows), pd.DataFrame(prow)


def stat_tests(res, metrics=("F1", "BalAcc", "AUC")):
    """REFERENCE 모델 대비 paired 검정. 실제 모델끼리는 Holm 보정,
    Majority(기준선)는 '모델이 기준선을 넘는가' 점검용이라 보정 묶음에서 제외."""
    from statsmodels.stats.multitest import multipletests
    all_out = []
    for metric in metrics:
        wide = res.pivot(index="subject", columns="model", values=metric)
        base = wide[REFERENCE]
        rows = []
        for m in wide.columns:
            if m == REFERENCE:
                continue
            pair = pd.concat([wide[m], base], axis=1).dropna()
            x, r = pair.iloc[:, 0], pair.iloc[:, 1]
            t_p = stats.ttest_rel(x, r).pvalue
            try:
                w_p = stats.wilcoxon(x, r).pvalue
            except ValueError:      # 모든 차이가 0이면 검정 불가
                w_p = np.nan
            rows.append({"metric": metric, "model": m, "vs": REFERENCE,
                         "mean_diff": (x - r).mean(), "paired_t_p": t_p, "wilcoxon_p": w_p,
                         "is_baseline": m == "Majority"})
        df = pd.DataFrame(rows)
        real = ~df["is_baseline"]
        for col in ["paired_t_p", "wilcoxon_p"]:
            adj = np.full(len(df), np.nan)
            mask = real & df[col].notna()
            if mask.any():
                adj[mask.values] = multipletests(df.loc[mask, col], method="holm")[1]
            df[col + "_holm"] = adj
        all_out.append(df)
    return pd.concat(all_out, ignore_index=True)


def plot_box(res, path, metric="F1"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    wide = res.pivot(index="subject", columns="model", values=metric)
    plt.figure(figsize=(7, 4))
    plt.boxplot([wide[c].dropna() for c in wide.columns], labels=wide.columns)
    plt.ylabel(f"{metric} (per held-out subject)")
    plt.title("LOSO model comparison")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def lr_coefficients(models, X, y, groups, feat_names, path, n_inner):
    """LR은 트리가 아니라 SHAP 대신 '표준화 계수'를 본다 (양수 = 스트레스 쪽으로 기여).
    StandardScaler가 파이프라인 안에 있어서 피처 간 크기 비교가 가능. 해석용이며 성능 평가에는 쓰지 않음."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    est, grid = models["LR"]
    gs = GridSearchCV(est, grid, scoring="f1", cv=GroupKFold(n_splits=n_inner), n_jobs=-1)
    gs.fit(X, y, groups=groups)
    coef = pd.Series(gs.best_estimator_.named_steps["m"].coef_[0], index=feat_names)
    coef = coef.reindex(coef.abs().sort_values(ascending=False).index)
    show = coef[::-1]
    plt.figure(figsize=(6, 5))
    plt.barh(show.index, show.values, color=["tab:red" if v > 0 else "tab:blue" for v in show.values])
    plt.axvline(0, color="k", lw=0.8)
    plt.xlabel("standardized coefficient (+ = toward stress)")
    plt.title(f"LR coefficients (C={gs.best_params_['m__C']})")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    return coef


def shap_importance(best_name, models, X, y, groups, feat_names, path, n_inner):
    """최고 모델(트리 계열)을 전체 데이터로 학습한 뒤 SHAP 평균 절댓값 계산.
    주의: 해석용. 성능 평가에는 쓰지 않음."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import shap

    if best_name not in ("RF", "XGBoost", "LightGBM"):
        print(f"SHAP: {best_name} 은 트리 계열이 아니라 건너뜀 (LR이면 계수를 보면 됨)")
        return None
    est, grid = models[best_name]
    gs = GridSearchCV(est, grid, scoring="f1", cv=GroupKFold(n_splits=n_inner), n_jobs=-1)
    gs.fit(X, y, groups=groups)
    rng = np.random.RandomState(SEED)
    idx = rng.choice(len(X), size=min(2000, len(X)), replace=False)
    sv = shap.TreeExplainer(gs.best_estimator_).shap_values(X[idx])
    if isinstance(sv, list):
        sv = sv[1]
    elif getattr(sv, "ndim", 2) == 3:
        sv = sv[:, :, 1]
    imp = pd.Series(np.abs(sv).mean(axis=0), index=feat_names).sort_values(ascending=False)
    top = imp.head(15)[::-1]
    plt.figure(figsize=(6, 5))
    plt.barh(top.index, top.values)
    plt.xlabel("mean |SHAP|")
    plt.title(f"SHAP importance ({best_name})")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    return imp


def main():
    ap = argparse.ArgumentParser()
    here = os.path.dirname(os.path.abspath(__file__))
    ap.add_argument("--csv", default=os.path.join(here, "wesad_features_with_hrv.csv"))
    ap.add_argument("--out", default=os.path.join(here, "out_exp1"))
    ap.add_argument("--fast", action="store_true", help="작은 그리드로 빠른 동작 확인")
    ap.add_argument("--inner_splits", type=int, default=5)
    ap.add_argument("--shap_model", default=None, choices=["RF", "XGBoost", "LightGBM"],
                    help="SHAP을 볼 모델. 생략하면 최고 모델(트리 계열일 때만 계산)")
    ap.add_argument("--shap_only", action="store_true",
                    help="LOSO 평가는 건너뛰고 해석(SHAP + LR 계수)만 빠르게 계산")
    a = ap.parse_args()
    if not os.path.exists(a.csv):
        raise SystemExit(f"CSV를 찾을 수 없음: {a.csv}\n--csv 로 경로를 지정하거나, 이 파일과 같은 폴더에 두세요.")
    os.makedirs(a.out, exist_ok=True)

    df = pd.read_csv(a.csv)
    y = (df[LABEL_COL] == POSITIVE).astype(int).values
    groups = df[SUBJECT_COL].astype(str).values
    feat_names = [c for c in df.columns if c not in (SUBJECT_COL, LABEL_COL)]
    X = df[feat_names].values.astype(float)
    print(f"windows={len(df)}, subjects={len(np.unique(groups))}, features={len(feat_names)}, "
          f"positive ratio={y.mean():.3f}")

    models = build_models(y.mean(), a.fast)
    if a.shap_only:
        n_inner = min(a.inner_splits, len(np.unique(groups)))
        name = a.shap_model or "RF"
        imp = shap_importance(name, models, X, y, groups, feat_names,
                              f"{a.out}/shap_importance.png", n_inner)
        imp.to_csv(f"{a.out}/shap_importance.csv")
        print(f"\nSHAP 상위 ({name}):\n", imp.round(4).to_string())
        coef = lr_coefficients(models, X, y, groups, feat_names, f"{a.out}/lr_coefficients.png", n_inner)
        coef.to_csv(f"{a.out}/lr_coefficients.csv")
        print("\nLR 표준화 계수 (+ = 스트레스 쪽):\n", coef.round(3).to_string())
        return
    res, pooled = run_loso(X, y, groups, models, a.inner_splits)
    res.to_csv(f"{a.out}/results_per_subject.csv", index=False)
    pooled.round(4).to_csv(f"{a.out}/pooled_confusion.csv", index=False)
    print("\n=== 전체 예측을 합친 혼동행렬 (Majority = 항상 다수 클래스) ===")
    print(pooled.round(4).to_string(index=False))

    metrics = ["F1", "F2", "BalAcc", "AUC", "FPR", "FNR"]
    summ = res.groupby("model")[metrics].agg(["mean", "std"]).round(4)
    summ.to_csv(f"{a.out}/summary.csv")
    print("\n=== 요약 (참가자별 값의 평균/표준편차) ===")
    print(summ)

    tests = stat_tests(res)
    tests.to_csv(f"{a.out}/stat_tests.csv", index=False)
    for metric, g in tests.groupby("metric", sort=False):
        print(f"\n=== {REFERENCE} 대비 paired 검정 ({metric}; 실제 모델끼리 Holm 보정, Majority는 보정 제외) ===")
        print(g.drop(columns=["metric", "vs"]).round(4).to_string(index=False))

    plot_box(res, f"{a.out}/boxplot_f1.png")

    real = res[res["model"] != "Majority"]
    best = real.groupby("model")["BalAcc"].mean().idxmax()
    print(f"\n평균 Balanced Accuracy 기준 최고 모델: {best}  (Majority 기준선 제외)")
    n_inner = min(a.inner_splits, len(np.unique(groups)))
    shap_name = a.shap_model or best
    imp = shap_importance(shap_name, models, X, y, groups, feat_names,
                          f"{a.out}/shap_importance.png", n_inner)
    if imp is not None:
        imp.to_csv(f"{a.out}/shap_importance.csv")
        print("\nSHAP 상위 10:\n", imp.head(10).round(4))
    if "LR" in models and (best == "LR" or a.shap_model is None):
        coef = lr_coefficients(models, X, y, groups, feat_names, f"{a.out}/lr_coefficients.png", n_inner)
        coef.to_csv(f"{a.out}/lr_coefficients.csv")
        print("\nLR 표준화 계수 (+ = 스트레스 쪽):\n", coef.round(3).to_string())


if __name__ == "__main__":
    main()